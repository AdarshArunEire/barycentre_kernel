# STUDY.md: 90 minutes to own this repo

Goal: be able to explain every step, defend every number, and answer "why" for
each design choice. Open the file named in each block next to this page. All
numbers are from `results/bench.md` (n = 4096, single thread, Apple M6).

---

## The walkthrough

### 0–10 min: the problem (`src/kernels.h`, `src/boundary.cpp`)

* **What:** `Y_i = R S_i R` for a batch of 20×20 SPD matrices with one shared R.
  In RFD it is `irX @ S @ irX` (Karcher/AIRM, `spd.py:229`, R = X^(-1/2)), and the
  same sandwich with `rX = X^(1/2)` in the BW barycentre (`spd.py:558`).
* **Why it matters:** it runs (iterations × batch) times per fit, for example
  50 iterations × 8,760 hourly matrices, which is about 440k sandwiches.
* **Why fp64:** the fixed point stops at a residual of about 1e-12. fp32 has
  about 7 significant digits, so it can never get there.
* **The contract:** M = 20 is fixed, R and S are symmetric and S is SPD, data is
  64-byte aligned, and Y does not alias the inputs.
  **Checked once at the boundary, trusted in the loop.** S never changes during a
  fit, so it is checked once per fit. R changes every iteration, so it is checked
  once per iteration. Say this sentence out loud. It is the core design idea.
* A 20×20 matrix is 3,200 bytes, which is exactly 50 cache lines. So if the batch
  is aligned, every matrix in it is.

### 10–20 min: the baselines (`step0_accelerate.cpp`, `bench/step0_numpy.py`, `step1_naive.cpp`)

* Accelerate takes **657 ns** for two dgemm calls. dgemm is brilliant for large
  matrices, but a 20×20 product is only about 16k flops, so the fixed cost of
  each call (argument checks, choosing a code path) is a big share of the time.
  We pay it twice. **That baseline is unfair.** R is shared, so the whole batch
  can be 2 dgemm calls if S's rows are re-ordered once per fit
  (`step0_accelerate_batched.cpp`): **152 ns. That beats every kernel here.**
  Re-ordering on every call instead: 524 ns.
* NumPy batched `R @ S @ R` takes **798 ns**. A Python loop over the matrices
  takes **2,427 ns**. That loop overhead is why the BW fit is slow: the cost is
  the Python around the maths, not the maths.
* Naive i-j-k takes **4,146 ns**. Three reasons: (1) the inner loop walks *down a
  column*, a 160-byte stride, so it can't vectorise; (2) a single running sum
  means each FMA waits for the one before; (3) the size is only known at runtime,
  so nothing unrolls.

### 20–35 min: telling the compiler things (`step2_template.cpp`, `step3_symmetric.cpp`)

* Step 2 (**709 ns, 5.85×**) uses i-k-j order, so the inner loop runs along rows.
  `template<int M>` gives fixed trip counts, `__restrict` rules out aliasing, and
  `__builtin_assume_aligned` passes on the alignment.
  In the assembly, one row of C sits in **10 NEON registers** for the whole k
  loop: 10 `fmla` per k and no stores.
* Step 3 (**1,529 ns, 0.46×: SLOWER**) computes only the upper triangle of Y,
  because Y is symmetric. That is 24% fewer flops (32,000 → 24,400).
  But the row length `20 - i` is now known only at runtime. The compiler can't
  keep the row in registers any more, so every k it loads C, does the FMAs and
  stores C back. The loop is now limited by L1 traffic instead of FMA throughput.
* **Lesson:** fewer flops only help if the loop keeps a regular, register-resident
  shape.
* Try it yourself:
  `clang++ -std=c++20 -O3 -mcpu=apple-m4 -S src/step2_template.cpp -o - | grep -c fmla`

### 35–50 min: fusion, register blocking, intrinsics (`step4_fused.cpp`, `step5_neon.cpp`)

* **Fusion:** row i of Y = (row i of R·S) · R. Build one row of T, use it straight
  away and throw it away. The full 20×20 T never exists; only 2 rows (320 B) are
  alive at a time.
* **2-row blocking:** each S row loaded once feeds two T rows. The register budget
  for phase 1 is 2 × 10 accumulators + 2 R pairs + 1 S load = 23 of the
  32 NEON registers. Four rows would need 40 and spill.
* **Compile-time row pair:** `template<int P>` plus a fold expression
  `(row_pair<P>(...), ...)` gives each row pair a constant start column. That
  fixes step 3's problem.
* Step 4 (**936 ns**) is plain C++, and the compiler emitted **0 `fmla`, 696
  scalar `fmadd`**. Its cost model declined to vectorise
  (`-Rpass-missed=loop-vectorize`), and forcing it with a pragma was *slower*.
* Step 5 (**427 ns, 2.19×; beats per-call Accelerate 1.5×, loses to batched 2.8×**) is the same
  algorithm written in NEON intrinsics:
  `vld1q_f64`, `vfmaq_laneq_f64(acc, b, a, lane)`, `vst1q_f64`. Taking R two
  entries at a time and choosing the lane means no scalar loads.
* **Free mirror:** NEON transposes a 2×2 block of doubles with
  `vtrn1q_f64` / `vtrn2q_f64`. Each upper 2×2 block in registers is also stored
  transposed into the lower triangle. That removes the separate strided mirror
  loop, and Y comes out exactly symmetric.

### 50–70 min: SME (`step6_sme.cpp`), in plain words

* **SME** (Scalable Matrix Extension) adds a 2-D register array called **ZA**.
  For doubles it is 8 tiles (ZA0–ZA7) of 8×8. The instruction **FMOPA**
  (`svmopa_za64_f64_m`) does `tile += u · wᵀ`, an *outer product*: 64 FMAs in one
  instruction, against 2 for a NEON `fmla`.
* **A matmul is a sum of outer products:** C = Σ_k (column k of A)(row k of B).
* **Columns are a problem, and symmetry solves it:** a column is strided in
  memory, but for a symmetric matrix column k equals row k. So
  T = S·R = Σ (row l of S)(row l of R) and Y = R·T = Σ (row k of R)(row k of T).
  Every load is contiguous. That is why the order here is R(SR), not (RS)R.
* **Tiling:** 20 = 8 + 8 + 4. **Predicates** (`svbool_t`, one bit per lane) turn
  off lanes 4–7 of the last block. Y has 3×3 blocks, and its upper triangle needs
  only 6 of them, which fits in ZA0–ZA5. T needs all 9 blocks (it isn't
  symmetric), so it is built one row block at a time and stored to a 3.2 KB stack
  buffer.
* **Free mirror again:** tiles can be stored by rows (`svst1_hor_za64`) or by
  *columns* (`svst1_ver_za64`). Storing an off-diagonal tile by columns writes its
  transpose, which is the lower triangle.
* **Streaming mode:** SME instructions only run in streaming mode.
  `__arm_locally_streaming` on `step6_sme` switches in once per batch.
  `__arm_new("za")` gives it a fresh ZA. NEON is not allowed inside streaming
  mode, and the compiler handles that.
  Measured: switching once per matrix costs only **+16 ns**, which is cheaper than
  expected.
* **Detection:** `sysctlbyname("hw.optional.arm.FEAT_SME")`, plus `FEAT_SME_F64F64`
  (fp64 FMOPA), plus `svcntsd() == 8` (512-bit vectors). These are checked once.
* Result: **192 ns**: 3.3× per-call Accelerate, but **1.26× slower than batched
  Accelerate (152 ns)**. Varies between runs, about 190–245 ns.
* Sources: the ACLE SME chapter (arm-software.github.io/acle), Arm's "SME
  Introduction" blog series, and Apple's "Determining instruction set
  characteristics" page for the sysctl names.

### 70–80 min: threads and measurement (`bench/bench.cpp`)

* The kernel is single-threaded. One sandwich takes about 200 ns, and splitting
  it across threads would cost more in synchronisation than it saves.
  Parallelism goes over **chunks of the batch**.
* NEON: 5.4× on 12 threads. SME: only 1.75×, and from 8 threads up **NEON on
  every core beats SME on every core**. Reading: SME hardware is shared per
  cluster of cores, not per core. Present it as a hypothesis that fits the data.
* Method: warm up, grow repetitions until one sample is ≥ 2 ms, take the median
  of 15 samples, use `steady_clock`, and force Accelerate single-threaded
  (`BLASSetThreading`). Correctness is checked against naive *and* NumPy
  (< 1e-12, actual ≤ 2.6e-14). If any check fails, no numbers are printed.

### 80–90 min: rehearse

Say the pitch out loud twice. Answer each Q&A below without looking.

---

## Interview Q&A

**1. Why not just call BLAS?**
Honestly, you should, if you call it right. Per matrix, dgemm pays its fixed
cost twice per 20×20, and SME beats that 3.3×. But R is shared, so the whole
batch is 2 big dgemms once S's rows are re-ordered (once per fit): 152 ns, which
beats my SME kernel (192). Mine wins only when S changes every call and you
can't pre-pack (524 vs 192). The lesson: I benchmarked against a weak baseline
first, then built the fair one and reported that it beats me.

**2. Step 3 does 24% fewer flops. Why is it 2× slower?**
The start column became a runtime value, so the compiler couldn't keep the row
accumulators in registers. It loads and stores them on every k, which makes the
loop limited by memory traffic rather than FMAs. I confirmed it in the
assembly. The fix (steps 4–5) makes the start a compile-time constant per row
pair and keeps the accumulators in registers explicitly.

**3. How is SME different from NEON, and what does streaming mode cost?**
NEON is 128-bit SIMD: one `fmla` does 2 fp64 FMAs. SME's FMOPA does a whole
8×8 outer product, 64 FMAs, into the ZA tile array. It runs only in streaming
mode, where normal NEON isn't available, and switching has a cost. I switch once
per batch. I measured the per-matrix switch at about 16 ns (8%), so here it
matters less than I expected. It is still the right default: doing it once is
free, and I measured rather than assumed.

**4. Why not fp32? It would be twice as fast.**
The estimator iterates to a residual of about 1e-12, and fp32 rounding is about
1e-7. The iteration would stall long before converging, or report false
convergence. Speed doesn't help if the answer is wrong. Mixed precision would
need a careful error analysis first, so it's a "next step" at best.

**5. Why doesn't SME scale across threads?**
NEON scales 5.4× on 12 threads, but SME tops out around 1.75×. That fits a
shared SME unit per core cluster rather than one per core. So for maximum
throughput I'd run one SME thread per cluster and NEON on the remaining cores.
That is the hybrid listed in Next steps. I'd confirm with hardware counters
before building it.

**6. How do you know it's correct, and why "check once, trust in the loop"?**
Every kernel is compared to the naive version and to NumPy via ctypes, with
relative Frobenius error < 1e-12 (actual ≤ 2.6e-14). I also test that steps 3–6
give bit-exact symmetric output. Benchmark numbers aren't printed unless all of
that passes, and only on arm64 + Apple clang. The input checks (SPD by Cholesky,
symmetry, alignment, aliasing) would cost about as much as the kernel itself if
done per call. The inputs can't change inside the loop, so I check S once per
fit and R once per iteration.

---

## 30-second pitch

> "In my covariance-forecasting project, every iteration of a Riemannian mean
> computes R·S·R for thousands of 20×20 matrices, in fp64 because it iterates
> to 1e-12. I wrote it in six measured steps. The surprises were the
> lessons: using symmetry made it 2× *slower* until I fixed the register usage,
> and the compiler wouldn't vectorise my fused loop, so I wrote NEON intrinsics.
> Then on SME I used symmetry to turn columns into rows, so the outer products
> read contiguous memory: 192 ns, 3× faster than calling Accelerate per matrix.
> Then I built the fair baseline, the whole batch in two big dgemm calls, and it
> beat me at 152 ns. So the real lesson was: batch the problem first, then
> hand-tune."
