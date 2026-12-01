# barycentre_kernel

a tiny C++ kernel that does one thing fast on an Apple M6:

```
Y_i = R · S_i · R      for a whole batch of 20×20 covariance matrices, fp64, one shared R
```

it's the inner loop of the Karcher mean (R = X^-1/2) and the Bures–Wasserstein
barycentre (R = X^1/2) in my covariance forecaster,
[RFD](https://github.com/AdarshArunEire/Riemannian-Factor-Dynamics). fits were
too slow to sweep seeds overnight, so i went down the rabbit hole.

## main result

> **SME kernel: 192 ns per matrix on one M6 core.** 3.3× faster than calling
> Accelerate per matrix, 4× faster than NumPy.
>
> **but** batched Accelerate (whole batch = 2 dgemm calls) does **152 ns** if you
> re-order S once per fit. so if your S is fixed, use that. the SME kernel wins
> (192 vs 524) when S is new every call and you can't pre-pack.

## results

single thread, Apple M6, n = 4096 matrices, ns per matrix (lower = better).
every kernel checked against naive + NumPy, rel err ≤ 3.3e-14.

| step | what changed | ns | why |
|---|---|---:|---|
| numpy | `R @ S @ R` in a Python loop | 2,489 | python overhead ≫ the actual maths |
| numpy | batched `R @ S @ R` | 775 | one call, but still generic |
| **0** | Accelerate, 2 dgemm per matrix | **638** | old baseline. pays dgemm setup 2n times |
| **0b** | **Accelerate, whole batch in 2 dgemm, S packed once** | **152** | **the fair baseline. beats me** |
| 0c | same, but packing S every call | 524 | packing = a full copy of S through memory |
| 1 | naive i-j-k, size at runtime | 4,123 | column walk + one FMA chain (waits ~4 cycles each) |
| 2 | `template<20>`, i-k-j, `__restrict`, aligned | 705 | rows contiguous, row of C in 10 NEON regs = 10 chains |
| 3 | upper triangle only (Y symmetric) | 1,451 | **slower!** 24% fewer flops but start col unknown → spills |
| 4 | fused + 2-row blocking, start cols at compile time | 924 | compiler emitted 0 `fmla`, 696 scalar `fmadd` |
| 5 | hand-written NEON intrinsics | 426 | forced the vectorisation the compiler refused |
| **6** | **SME `FMOPA` 8×8 fp64 outer products** | **192** | 64 FMAs/instr. R symmetric → rows = columns |

runs vary: step 6 lands anywhere 190–245 ns. the rest within ~2%.

### why SME is "only" 2.2× NEON when FMOPA does 32× the work

- 20 = 8 + 8 + 4 → padded to 24
- tiles need zeroing + copying out of ZA, and T goes through a buffer
- FMOPA doesn't issue every cycle
- 20×20 is tiny, fixed overhead is a big chunk

### threads (n = 8192, batch split into chunks)

| threads | NEON ns | SME ns |
|---:|---:|---:|
| 1 | 425 | 244 |
| 4 | 142 | 179 |
| 12 | **77** (5.5×) | 140 (1.7×) |

NEON scales, SME doesn't. my guess: one SME unit shared per cluster, not per core
(not documented by Apple, just what the numbers look like).

## using it

```cpp
#include "kernels.h"

if (auto why = check_batch(S, n)) die(why);          // once per fit: symmetric, SPD, aligned
// every iteration:
if (auto why = check_sandwich(R, S, Y, n)) die(why); // R ok, no aliasing
sme_available() ? step6_sme(R, S, Y, n)               // SME + fp64 tiles + 512-bit vectors
                : step5_neon(R, S, Y, n);
```

rules: M = 20, everything symmetric, 64-byte aligned, Y doesn't overlap R or S.
checked once at the boundary, then trusted inside the loop.

who else could use this: anyone averaging lots of small covariance matrices on
the SPD manifold, e.g. risk models in finance, EEG brain–computer interfaces
(Riemannian classifiers), radar / signal covariance tracking.

## build

```sh
make venv    # once, NumPy for the reference
make bench   # builds, checks correctness, runs everything → results/*.md
```

needs arm64 + Apple clang (it refuses otherwise). flags: `-std=c++20 -O3 -mcpu=apple-m4`.

## files

```
src/kernels.h                   interface + the rules
src/boundary.cpp                the checks
src/step0_accelerate*.cpp … src/step6_sme.cpp   one step per file, comments explain each
bench/bench.cpp                 correctness + timing + threads
results/                        raw output
```

## gotchas i know about

- the old headline "3.35× Accelerate" was vs per-matrix dgemm. vs batched it loses ~1.3×.
- `__restrict` isn't ISO C++, it's a compiler extension. lie to it = UB.
- Apple cache lines are 128 B, not 64. 64 B alignment is just for the vector loads.
- fp64 on purpose: the fixed point converges to ~1e-12, fp32 can't get there.
