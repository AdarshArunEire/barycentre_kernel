# barycentre_kernel

Batched SPD "sandwich" kernels in C++ for Apple silicon (Arm): NEON and SME
through ACLE intrinsics, in fp64.

```
Y_i = R · S_i · R      i = 0 … n-1,   R shared,   S_i 20×20 SPD covariances
```

This is the `irX @ S @ irX` step from
[Riemannian-Factor-Dynamics](https://github.com/AdarshArunEire/Riemannian-Factor-Dynamics)
(`rfd/_maths/spd.py`). In the Karcher (AIRM) mean, line 229, R = X^(-1/2). In the
Bures–Wasserstein barycentre, line 558, the same sandwich appears with R = X^(1/2).
It runs on every iteration of the fixed point, for every matrix in the batch. The
estimator is iterated to convergence (tolerance around 1e-12), so everything stays
in fp64.

The code is laid out as a progression: one heavily commented file per step. Each
file states the **assumption** it adds, **why** that should make it faster, and
what was **measured**. Where the measurement contradicts the theory (steps 3 and 4),
the file explains why.

## Build and run

```sh
make venv    # once: local .venv with NumPy, used only for the step-0 reference
make bench   # checks the machine, builds, runs everything, writes results/*.md
```

`make bench` first runs `scripts/env.sh`. That script logs the machine and compiler
and **refuses to produce numbers unless the machine is arm64 and the compiler is
Apple clang**. The benchmark also refuses to print any timing if a kernel fails
correctness.

## Results

### Machine and compiler (`results/env.txt`, logged before building)

```
$ uname -m
arm64
$ clang --version
Apple clang version 21.0.0 (clang-2100.4.1.1)
Target: arm64-apple-darwin27.0.0
Thread model: posix
InstalledDir: /Library/Developer/CommandLineTools/usr/bin
$ sysctl -n machdep.cpu.brand_string
Apple M6
$ sysctl hw.optional.arm.FEAT_SME
hw.optional.arm.FEAT_SME: 1
```

Also relevant: FEAT_SME2 = 1 and FEAT_SME_F64F64 = 1. The streaming vector is
512 bits (8 doubles). The chip has 2 Super, 4 Performance and 6 Efficiency cores.
The flags are `-std=c++20 -O3 -mcpu=apple-m4`.

### Single thread, ns per matrix (lower is better)

Inputs are synthetic hourly crypto covariances: 20 assets, 48 hours each, from a
3-factor model with a volatility regime per matrix. R = X^(-1/2) of their mean.
Each number is the median of 15 samples. Every kernel is checked against step 1
**and** against NumPy (via ctypes), with relative error < 1e-12 (actual: ≤ 2.6e-14).
GFLOP/s always uses the nominal 4·20³ = 32,000 flops per matrix, so it is
proportional to speed even for the steps that skip work.

| step | file | what it assumes / changes | n = 256 | n = 4096 | GFLOP/s (4096) | × vs Accelerate | × vs previous |
|---|---|---|---|---|---|---|---|
| 0 | `bench/step0_numpy.py` | NumPy `R @ S @ R`, batched (what RFD runs) | 585 | 798 | 40 | — | — |
| 0 | `bench/step0_numpy.py` | NumPy, Python loop over matrices | 2,343 | 2,427 | 13 | — | — |
| **0** | `src/step0_accelerate.cpp` | **Accelerate `cblas_dgemm` ×2 per matrix (baseline)** | **598** | **657** | **49** | **1.00** | — |
| 1 | `src/step1_naive.cpp` | naive i-j-k, size at runtime | 4,206 | 4,146 | 7.7 | 0.16 | 0.16 |
| 2 | `src/step2_template.cpp` | `template<int M>`, i-k-j, `__restrict`, 64 B aligned | 708 | 709 | 45 | 0.93 | 5.85 |
| 3 | `src/step3_symmetric.cpp` | symmetric: upper triangle + mirror | 1,501 | 1,529 | 21 | 0.43 | **0.46** |
| 4 | `src/step4_fused.cpp` | fuse: T never stored; 2-row blocking | 937 | 936 | 34 | 0.70 | 1.63 |
| 5 | `src/step5_neon.cpp` | NEON `float64x2_t` intrinsics | 427 | 427 | 75 | 1.54 | 2.19 |
| 6 | `src/step6_sme.cpp` | SME `FMOPA` za64 tiles, streaming once per batch | 240 | **196** | **163** | **3.35** | 2.18 |

The "× vs" columns use the n = 4096 numbers. Full output is in
`results/bench.md` and `results/numpy.md`.

**Noise.** Steps 0–5 repeat to within about 2% between runs. Step 6 varies between
about 190 and 245 ns per matrix from run to run. A separate test showed this does
**not** depend on batch size. macOS cannot pin a thread to a core, so we could not
isolate the cause. Read step 6 as "≈ 2.5–3.4× Accelerate".

### Step 6: does entering streaming mode once per batch matter?

| variant | ns/matrix |
|---|---|
| `SMSTART` once per batch (as shipped) | 192 |
| `SMSTART` once per matrix | 208 |

It helps, but only by about 16 ns per switch on this chip, which is less than expected.

### Thread scaling (kernel single-threaded, batch split across `std::thread`s)

n = 8192 matrices, about one year of hourly covariances (26 MB in, 26 MB out).
The time includes creating the threads.

| threads | step 5 NEON ns/matrix | speedup | step 6 SME ns/matrix | speedup |
|---|---|---|---|---|
| 1 | 431 | 1.00 | 243 | 1.00 |
| 2 | 220 | 1.96 | 200 | 1.21 |
| 4 | 143 | 3.02 | 178 | 1.36 |
| 6 | 104 | 4.16 | 160 | 1.52 |
| 8 | 94 | 4.59 | 138 | 1.76 |
| 12 | 79 | 5.43 | 139 | 1.75 |

NEON scales with cores. SME barely does: from 8 threads up, all cores running
NEON beat all cores running SME. This fits SME being one unit per **cluster** of
cores rather than one per core. That is our reading of the numbers, not something
Apple documents. The practical rule: one thread on SME is the fastest per core,
and many threads on NEON give the most throughput.

## Design decisions

* **The kernel is single-threaded on purpose.** A 20×20 sandwich takes 200–400 ns.
  Splitting one sandwich across threads would cost more in synchronisation than it
  saves. Parallelism goes *outside* the kernel, over chunks of the batch (shown
  above) or over independent fits and seeds.
* **Assumptions are checked once, at the boundary, then trusted.**
  `src/boundary.cpp` checks M = 20 (compile time), symmetry, SPD (Cholesky),
  64-byte alignment and no aliasing. The S_i never change during a fit, so
  `check_batch` runs once per fit. R changes on every iteration, so
  `check_sandwich` runs once per iteration: one matrix, not one per S_i. The
  kernels themselves contain no checks.
* **fp64 throughout.** The fixed point is driven to a residual of about 1e-12, and
  fp32 (about 1e-7) cannot get there. That rules out the fp32 SME/NEON paths,
  which have more throughput.
* **The output is exactly symmetric** in steps 3–6, bit for bit. The downstream
  `spd_log` / `spd_sqrt` eigendecompositions want that. The Python code calls
  `sym()` to get it.
* **Clarity over peak speed.** Kernels use only ACLE intrinsics (`arm_neon.h`,
  `arm_sme.h`), with no assembly, no bit tricks and no dependencies beyond
  Accelerate and the standard library.
* **Two honest regressions are kept.** Step 3 does 24% fewer flops but runs 2×
  slower. Step 4 is slower than step 2 because the compiler emitted scalar code;
  this was checked in the assembly. Both are explained in their files. They are
  the main lessons of the series.

### Beyond scope

Nothing. Every step stays within the limits: ACLE intrinsics only, plain C++20,
Accelerate and the standard library, CPU only.

## How this fits the bigger picture

Reported context from RFD development: a Bures–Wasserstein fit takes about 17 s
against about 1.1 s for AIRM. That time goes mostly to Python loops over tiny
20×20 problems, not to BLAS. The table above shows the same effect at small
scale: a Python loop costs about 2.4 µs per sandwich, against 0.6–0.8 µs for
NumPy's batched matmul and 0.2 µs for the SME kernel. **This repo speeds up one
step of the iteration.** The eigendecompositions (`spd_sqrt`, `spd_log`) are
separate and probably cost more. No end-to-end speedup of a fit is claimed.

## Next steps (not done; scope stops at step 6)

* Keep R's three SME vectors per row live across the batch, and build T two row
  blocks at a time, to cut reloads in step 6.
* A hybrid scheduler: one SME thread per cluster plus NEON threads on the
  remaining cores, guided by the scaling table.
* A persistent thread pool instead of creating threads on every call.
* Batch the eigendecompositions too (Jacobi sweeps on 20×20 fit in registers
  and ZA). That is where the rest of an iteration's time goes.
* Use the real RFD crypto covariances instead of synthetic ones. Speed should not
  change, but it closes the loop.
* Work out the SME timing variance, for example with Instruments CPU counters.

## Layout

```
src/kernels.h            interface, contract, constants
src/boundary.cpp         the checks (once per fit / once per iteration)
src/step0_accelerate.cpp ... src/step6_sme.cpp   one step per file
bench/bench.cpp          correctness + speed + streaming + thread scaling
bench/step0_numpy.py     NumPy reference, cross-check via ctypes
scripts/env.sh           machine/compiler log and arm64 + Apple clang gate
STUDY.md                 90-minute walkthrough, interview Q&A, pitch
```
