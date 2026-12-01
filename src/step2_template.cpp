// STEP 2 -- tell the compiler what we know: fixed size, loop order, no
//           aliasing, alignment.
//
// ASSUMPTION (new in this step)
//   * M = 20 is fixed at compile time            (template<int N>)
//   * Y never overlaps R or S                    (__restrict)
//   * every matrix starts on a 64-byte boundary  (__builtin_assume_aligned)
//   All three were checked once in boundary.cpp.
//
// WHAT CHANGED vs step 1
//   1. Loop order i-k-j instead of i-j-k. The innermost loop now runs along
//      a ROW of B and a row of C:
//          C[i][0..N) += A[i][k] * B[k][0..N)
//      Both are contiguous in memory, so the compiler can load and store two
//      doubles at a time with NEON and stream through each cache line once.
//      There is also no single running sum any more: the 20 entries of C's row
//      are 20 independent accumulators, so FMAs no longer queue behind each
//      other.
//   2. template<int N>: the trip counts are constants, so the compiler can
//      fully unroll the j loop (20 doubles = 10 NEON registers) and drop all
//      loop-remainder code.
//   3. __restrict promises that writing C cannot change A or B, so the
//      compiler may keep values in registers across stores.
//   4. __builtin_assume_aligned(p, 64) tells the compiler where cache lines
//      start. (A 20x20 matrix is exactly 3200 bytes = 50 cache lines, so an
//      aligned batch gives aligned matrices. Individual ROWS are 160 bytes, so
//      only every other row starts a new line -- the hint matters less than
//      the other three changes.)
//
// WHAT STAYS THE SAME
//   Still two full matmuls (32,000 flops) and T is written to memory and read
//   back. Both of those are attacked in steps 3 and 4.
//
// MEASURED: see README results table (step 2 row).

#include "kernels.h"

namespace {

template <int N>
inline void matmul_ikj(const double* __restrict A, const double* __restrict B,
                       double* __restrict C) {
    A = static_cast<const double*>(__builtin_assume_aligned(A, kAlign));
    B = static_cast<const double*>(__builtin_assume_aligned(B, kAlign));
    C = static_cast<double*>(__builtin_assume_aligned(C, kAlign));

    for (int i = 0; i < N; ++i) {
        double* Ci = C + i * N;
        for (int j = 0; j < N; ++j) Ci[j] = 0.0;
        for (int k = 0; k < N; ++k) {
            const double a = A[i * N + k];           // one scalar, reused N times
            const double* Bk = B + k * N;
            for (int j = 0; j < N; ++j) Ci[j] += a * Bk[j];   // contiguous: vectorises
        }
    }
}

}  // namespace

extern "C" void step2_template(const double* __restrict R, const double* __restrict S,
                               double* __restrict Y, std::size_t n) {
    alignas(kAlign) double T[MM];                    // on the stack: stays in L1
    for (std::size_t i = 0; i < n; ++i) {
        matmul_ikj<M>(S + i * MM, R, T);             // T = S_i R
        matmul_ikj<M>(R, T, Y + i * MM);             // Y_i = R T
    }
}
