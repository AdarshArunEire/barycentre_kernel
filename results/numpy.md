## NumPy reference (numpy 2.5.5, single process)

| n | `R @ S @ R` batched ns/matrix | Python loop ns/matrix |
|---|---|---|
| 256 | 735.1 | 2423.9 |
| 4096 | 774.9 | 2489.2 |

## C++ kernels vs NumPy via ctypes (n = 4096, rel err must be < 1e-12)

| kernel | max rel err vs NumPy | result |
|---|---|---|
| step0_accelerate | 2.64e-14 | PASS |
| step1_naive | 2.64e-14 | PASS |
| step2_template | 2.64e-14 | PASS |
| step3_symmetric | 1.87e-14 | PASS |
| step4_fused | 1.87e-14 | PASS |
| step5_neon | 1.87e-14 | PASS |
| step6_sme | 1.87e-14 | PASS |
