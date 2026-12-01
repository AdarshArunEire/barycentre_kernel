// STEP 3 -- use symmetry: compute only the upper triangle of Y, then mirror.
//
// ASSUMPTION (new in this step)
//   R and S_i are symmetric (checked in boundary.cpp). Then
//       Y^T = (R S R)^T = R^T S^T R^T = R S R = Y,
//   so Y is symmetric too and its lower triangle is a copy of the upper one.
//
// WHAT CHANGED vs step 2
//   T = S_i R is NOT symmetric, so the first product is still computed in full
//   (16,000 flops). For the second product Y = R T we only compute entries with
//   j >= i: row i needs columns i..19, i.e. 20-i of them.
//
//       flops for Y, upper only = sum_{i=0}^{19} 2*20*(20-i) = 2*20*210 = 8,400
//       total = 16,000 + 8,400 = 24,400    (vs 32,000: 24% less work)
//
//   Then 190 lower-triangle entries are copied from the upper triangle.
//   Best possible speedup from this step alone: 32,000 / 24,400 = 1.31x.
//
// MEASURED: IT GOT ~2x SLOWER THAN STEP 2. Less arithmetic, more time. Why:
//   Look at the assembly (clang++ -O3 -S). In step 2 the inner loop for one row
//   of C keeps all 20 accumulators in 10 NEON registers for the whole k loop:
//   per k it is 1 scalar load, 5 paired loads of B and 10 FMAs, NO stores.
//   Here the row length 20-i is a RUNTIME value, so the compiler can no longer
//   pin the row in registers. It emits a generic vector loop that, for every k,
//   LOADS C's row, does the FMAs, and STORES it back -- plus a scalar tail when
//   the length is odd. Each FMA now drags a load and a store with it, and the
//   code is limited by L1 load/store traffic instead of by FMA throughput.
//   The mirror (a strided column walk) adds a little more.
//
//   Lesson: fewer flops only helps if the loop keeps its regular,
//   register-resident shape. Step 4 restructures so it does, and step 5 makes
//   the start column a compile-time constant per row pair.
//
// Bonus: the output is EXACTLY symmetric (bit for bit), which the downstream
// eigendecomposition (spd_log / spd_sqrt) wants anyway. The Python code calls
// sym() on the result for this reason; here it comes for free.
//
// MEASURED: see README results table (step 3 row).

#include "kernels.h"

namespace {

// C = A * B, full, i-k-j order (same as step 2).
template <int N>
inline void matmul_full(const double* __restrict A, const double* __restrict B,
                        double* __restrict C) {
    for (int i = 0; i < N; ++i) {
        double* Ci = C + i * N;
        for (int j = 0; j < N; ++j) Ci[j] = 0.0;
        for (int k = 0; k < N; ++k) {
            const double a = A[i * N + k];
            const double* Bk = B + k * N;
            for (int j = 0; j < N; ++j) Ci[j] += a * Bk[j];
        }
    }
}

// Upper triangle (j >= i) of C = A * B, then copy it into the lower triangle.
template <int N>
inline void matmul_upper_mirror(const double* __restrict A, const double* __restrict B,
                                double* __restrict C) {
    for (int i = 0; i < N; ++i) {
        double* Ci = C + i * N;
        for (int j = i; j < N; ++j) Ci[j] = 0.0;
        for (int k = 0; k < N; ++k) {
            const double a = A[i * N + k];
            const double* Bk = B + k * N;
            for (int j = i; j < N; ++j) Ci[j] += a * Bk[j];    // only j >= i
        }
    }
    for (int i = 1; i < N; ++i)
        for (int j = 0; j < i; ++j) C[i * N + j] = C[j * N + i];   // lower := upper
}

}  // namespace

extern "C" void step3_symmetric(const double* __restrict R, const double* __restrict S,
                                double* __restrict Y, std::size_t n) {
    R = static_cast<const double*>(__builtin_assume_aligned(R, kAlign));
    S = static_cast<const double*>(__builtin_assume_aligned(S, kAlign));
    Y = static_cast<double*>(__builtin_assume_aligned(Y, kAlign));

    alignas(kAlign) double T[MM];
    for (std::size_t i = 0; i < n; ++i) {
        matmul_full<M>(S + i * MM, R, T);                  // T = S_i R   (full)
        matmul_upper_mirror<M>(R, T, Y + i * MM);          // Y_i = R T   (upper + mirror)
    }
}
