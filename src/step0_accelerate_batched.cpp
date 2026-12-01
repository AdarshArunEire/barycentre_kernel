// STEP 0b -- the FAIR Accelerate baseline: the whole batch in two dgemm calls.
//
// Step 0 calls dgemm twice per 20x20 matrix, so it pays dgemm's fixed cost
// 2n times. But R is shared by the whole batch, so the whole batch can be two
// big dgemms instead:
//
//   1. H = S_packed * R      one dgemm, (20n x 20) * (20 x 20)
//   2. Y = R * H             one dgemm, (20 x 20) * (20 x 20n)
//
// The catch: step 2 needs the T_i = S_i R side by side (20 x 20n), but step 1
// naturally stacks them on top of each other (20n x 20). Fix: re-order the rows
// of S once, so row r of S_i goes to row (r*n + i). Then step 1 writes row r of
// T_i straight to where a 20 x 20n row-major matrix wants it.
//
// S never changes during a fit, so the packing runs ONCE per fit (same idea
// as check_batch). R changes every iteration; that is just the two dgemms.
//
// Step 2 is written as column-major with B transposed: the output then lands
// as contiguous 20x20 blocks, each the transpose of Y_i -- and Y_i is
// symmetric, so that is Y_i itself, in the normal layout.

#include "kernels.h"

#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>

#include <algorithm>

extern "C" void accelerate_pack(const double* S, double* P, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i)
        for (int r = 0; r < M; ++r)
            std::copy(S + i * MM + r * M, S + i * MM + r * M + M, P + (r * n + i) * M);
}

extern "C" void step0_accelerate_batched(const double* R, const double* P, double* Y,
                                         std::size_t n, double* H) {
    const int wide = static_cast<int>(M * n);
    // H (20 x 20n, row-major): block i = S_i R
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, wide, M, M,
                1.0, P, M, R, M, 0.0, H, M);
    // Y blocks = R * (S_i R)
    cblas_dgemm(CblasColMajor, CblasNoTrans, CblasTrans, M, wide, M,
                1.0, R, M, H, wide, 0.0, Y, M);
}
