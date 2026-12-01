## Correctness (n = 4096, max relative Frobenius error vs step 1)

| kernel | max rel err | Y exactly symmetric? | result |
|---|---|---|---|
| 0 Accelerate 2x cblas_dgemm | 0.00e+00 | no | PASS |
| 0b Accelerate batched, S packed once per fit | 3.25e-14 | no | PASS |
| 0c Accelerate batched, S packed every call | 3.25e-14 | no | PASS |
| 1 naive ijk (runtime m) | 0.00e+00 | no | PASS |
| 2 template<20> ikj restrict aligned | 0.00e+00 | no | PASS |
| 3 symmetry: upper triangle + mirror | 2.30e-14 | yes | PASS |
| 4 fused R*S rows, 2-row blocking | 2.30e-14 | yes | PASS |
| 5 NEON float64x2 intrinsics | 2.30e-14 | yes | PASS |
| 6 SME FMOPA za64, streaming per batch | 2.30e-14 | yes | PASS |

## Speed, n = 256 (single thread; GFLOP/s uses nominal 32000 flops/matrix)

| kernel | ns/matrix | GFLOP/s | x vs step 0 | x vs previous |
|---|---|---|---|---|
| 0 Accelerate 2x cblas_dgemm | 577.8 | 55.39 | 1.00 | - |
| 0b Accelerate batched, S packed once per fit | 133.0 | 240.59 | 4.34 | 4.34 |
| 0c Accelerate batched, S packed every call | 265.6 | 120.47 | 2.18 | 0.50 |
| 1 naive ijk (runtime m) | 4140.2 | 7.73 | 0.14 | 0.06 |
| 2 template<20> ikj restrict aligned | 704.3 | 45.44 | 0.82 | 5.88 |
| 3 symmetry: upper triangle + mirror | 1476.5 | 21.67 | 0.39 | 0.48 |
| 4 fused R*S rows, 2-row blocking | 985.1 | 32.48 | 0.59 | 1.50 |
| 5 NEON float64x2 intrinsics | 428.2 | 74.73 | 1.35 | 2.30 |
| 6 SME FMOPA za64, streaming per batch | 235.6 | 135.84 | 2.45 | 1.82 |

## Speed, n = 4096 (single thread; GFLOP/s uses nominal 32000 flops/matrix)

| kernel | ns/matrix | GFLOP/s | x vs step 0 | x vs previous |
|---|---|---|---|---|
| 0 Accelerate 2x cblas_dgemm | 637.9 | 50.16 | 1.00 | - |
| 0b Accelerate batched, S packed once per fit | 152.2 | 210.31 | 4.19 | 4.19 |
| 0c Accelerate batched, S packed every call | 523.7 | 61.10 | 1.22 | 0.29 |
| 1 naive ijk (runtime m) | 4123.4 | 7.76 | 0.15 | 0.13 |
| 2 template<20> ikj restrict aligned | 705.0 | 45.39 | 0.90 | 5.85 |
| 3 symmetry: upper triangle + mirror | 1451.1 | 22.05 | 0.44 | 0.49 |
| 4 fused R*S rows, 2-row blocking | 923.9 | 34.64 | 0.69 | 1.57 |
| 5 NEON float64x2 intrinsics | 426.4 | 75.05 | 1.50 | 2.17 |
| 6 SME FMOPA za64, streaming per batch | 191.9 | 166.76 | 3.32 | 2.22 |

## Step 6: streaming mode entered once per batch vs once per matrix (n = 4096)

| variant | ns/matrix |
|---|---|
| once per batch (step 6 as shipped) | 189.2 |
| once per matrix | 197.5 |

## Thread scaling, n = 8192, kernel single-threaded, batch split into chunks (12 hardware threads)

| threads | step 5 NEON ns/matrix | speedup | step 6 SME ns/matrix | speedup |
|---|---|---|---|---|
| 1 | 425.3 | 1.00 | 244.0 | 1.00 |
| 2 | 220.1 | 1.93 | 205.4 | 1.19 |
| 4 | 141.8 | 3.00 | 179.2 | 1.36 |
| 6 | 102.6 | 4.15 | 159.2 | 1.53 |
| 8 | 92.8 | 4.58 | 131.7 | 1.85 |
| 12 | 76.6 | 5.55 | 140.0 | 1.74 |
