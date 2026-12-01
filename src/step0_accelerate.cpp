// STEP 0 -- Apple Accelerate baseline: two cblas_dgemm calls per matrix.
//
// ASSUMPTION
//   None: dgemm is the general-purpose, any-size, any-layout routine. This is
//   what you would write first in C++, and it is "the number to beat".
//
// WHAT IT DOES
//   T   = S_i * R      cblas_dgemm
//   Y_i = R * T        cblas_dgemm
//
// WHY BEATING IT IS POSSIBLE AT ALL
//   Accelerate's dgemm is extremely fast for large matrices (on Apple silicon
//   it uses the matrix hardware internally). But a 20x20 product is only
//   16,000 flops -- a few hundred nanoseconds of work -- and every call still
//   pays a fixed cost: argument checking, choosing a code path for the
//   size/transpose/layout, setting up and tearing down. At this size that fixed
//   cost is a large share of the time, and we pay it twice per matrix.
//   A kernel that knows "always 20x20, always symmetric, always aligned" can
//   skip all of it.
//
// The NumPy reference (bench/step0_numpy.py) is the other half of step 0: it
// shows what the original Python code (`irX @ S @ irX`) costs per matrix.
//
// MEASURED: see README results table (step 0 rows).

#include "kernels.h"

#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>

extern "C" void step0_accelerate(const double* R, const double* S, double* Y,
                                 std::size_t n) {
    alignas(kAlign) double T[MM];
    for (std::size_t i = 0; i < n; ++i) {
        // C = alpha * A * B + beta * C, row-major, no transposes.
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, M, M,
                    1.0, S + i * MM, M, R, M, 0.0, T, M);           // T = S_i R
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, M, M, M,
                    1.0, R, M, T, M, 0.0, Y + i * MM, M);           // Y_i = R T
    }
}
