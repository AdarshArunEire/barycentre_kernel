## Correctness (n = 4096, max relative Frobenius error vs step 1)

| kernel | max rel err | Y exactly symmetric? | result |
|---|---|---|---|
| 0 Accelerate 2x cblas_dgemm | 0.00e+00 | no | PASS |
| 1 naive ijk (runtime m) | 0.00e+00 | no | PASS |
| 2 template<20> ikj restrict aligned | 0.00e+00 | no | PASS |
| 3 symmetry: upper triangle + mirror | 2.30e-14 | yes | PASS |
| 4 fused R*S rows, 2-row blocking | 2.30e-14 | yes | PASS |
| 5 NEON float64x2 intrinsics | 2.30e-14 | yes | PASS |
| 6 SME FMOPA za64, streaming per batch | 2.30e-14 | yes | PASS |

## Speed, n = 256 (single thread; GFLOP/s uses nominal 32000 flops/matrix)

| kernel | ns/matrix | GFLOP/s | x vs step 0 | x vs previous |
|---|---|---|---|---|
| 0 Accelerate 2x cblas_dgemm | 597.8 | 53.53 | 1.00 | - |
| 1 naive ijk (runtime m) | 4206.3 | 7.61 | 0.14 | 0.14 |
| 2 template<20> ikj restrict aligned | 708.4 | 45.17 | 0.84 | 5.94 |
| 3 symmetry: upper triangle + mirror | 1500.7 | 21.32 | 0.40 | 0.47 |
| 4 fused R*S rows, 2-row blocking | 937.3 | 34.14 | 0.64 | 1.60 |
| 5 NEON float64x2 intrinsics | 426.9 | 74.95 | 1.40 | 2.20 |
| 6 SME FMOPA za64, streaming per batch | 239.5 | 133.60 | 2.50 | 1.78 |

## Speed, n = 4096 (single thread; GFLOP/s uses nominal 32000 flops/matrix)

| kernel | ns/matrix | GFLOP/s | x vs step 0 | x vs previous |
|---|---|---|---|---|
| 0 Accelerate 2x cblas_dgemm | 656.6 | 48.74 | 1.00 | - |
| 1 naive ijk (runtime m) | 4146.3 | 7.72 | 0.16 | 0.16 |
| 2 template<20> ikj restrict aligned | 708.9 | 45.14 | 0.93 | 5.85 |
| 3 symmetry: upper triangle + mirror | 1529.2 | 20.93 | 0.43 | 0.46 |
| 4 fused R*S rows, 2-row blocking | 935.8 | 34.19 | 0.70 | 1.63 |
| 5 NEON float64x2 intrinsics | 426.6 | 75.02 | 1.54 | 2.19 |
| 6 SME FMOPA za64, streaming per batch | 195.8 | 163.41 | 3.35 | 2.18 |

## Step 6: streaming mode entered once per batch vs once per matrix (n = 4096)

| variant | ns/matrix |
|---|---|
| once per batch (step 6 as shipped) | 192.0 |
| once per matrix | 208.0 |

## Thread scaling, n = 8192, kernel single-threaded, batch split into chunks (12 hardware threads)

| threads | step 5 NEON ns/matrix | speedup | step 6 SME ns/matrix | speedup |
|---|---|---|---|---|
| 1 | 431.3 | 1.00 | 243.0 | 1.00 |
| 2 | 220.2 | 1.96 | 200.2 | 1.21 |
| 4 | 142.8 | 3.02 | 178.1 | 1.36 |
| 6 | 103.8 | 4.16 | 159.8 | 1.52 |
| 8 | 93.9 | 4.59 | 137.8 | 1.76 |
| 12 | 79.4 | 5.43 | 139.1 | 1.75 |
