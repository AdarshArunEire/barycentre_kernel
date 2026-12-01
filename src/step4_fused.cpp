// STEP 4 -- fuse the two products; work on two rows at a time in registers.
//
// ASSUMPTION
//   Same as step 3 (fixed M, symmetric, aligned, no aliasing). Nothing new is
//   assumed; this step only reorganises the work. Still plain C++: the
//   compiler chooses the NEON instructions.
//
// THE IDEA: ROW i OF Y ONLY NEEDS ROW i OF T
//   Write Y = (R S) R. Let t_i be row i of R S:
//       t_i = sum_k R[i][k] * S[k][:]        (20 numbers)
//       Y[i][:] = sum_k t_i[k] * R[k][:]
//   So we never need the whole 20x20 temporary: build ONE row of R S, use it
//   at once to make one row of Y, throw it away. The 3,200-byte T of steps
//   2-3 is never written to memory; only 2 rows (320 bytes) are alive at any
//   time, in registers or (for the scalar reads in phase 2) the stack's L1.
//
// 2-ROW REGISTER BLOCKING
//   One row is 20 doubles = 10 NEON registers (each holds 2 doubles). We do
//   rows i and i+1 together:
//     phase 1: each row S[k][:] is loaded ONCE and used for BOTH t_i and t_i+1
//              (20 accumulator registers, every FMA independent of its
//              neighbours, so all the core's FMA pipes can stay busy)
//     phase 2: each row R[k][:] is loaded once and used for both Y rows
//   Two rows is the sweet spot: 2 x 10 accumulators + a few load registers
//   fits in the 32 NEON registers; 4 rows would need 40 and spill.
//
// FIXING STEP 3's PROBLEM
//   Rows (2P, 2P+1) need Y columns 2P..19 (upper triangle; row 2P+1 also
//   computes its one lower entry at column 2P, which the mirror overwrites).
//   P is a TEMPLATE parameter, so 2P is a compile-time constant in each copy
//   of the function: the loops have fixed trip counts, are fully unrolled,
//   and the accumulators stay in registers -- unlike step 3's runtime start.
//   The fold expression in step4_fused() stamps out the 10 copies P = 0..9.
//
//   flops: phase 1 = 16,000; phase 2 = sum_P 2 rows * (20-2P) * 20 * 2 = 8,800
//   total 24,800 (step 3: 24,400 -- the extra 400 are those lower entries).
//
// MEASURED: ~1.6x faster than step 3, but still SLOWER than step 2. Why:
//   The plan above assumes the compiler turns the 20-wide j loops into NEON.
//   It did not. `clang++ -O3 -S` shows 696 scalar `fmadd` and ZERO vector
//   `fmla` in this file, plus ~450 stack spills: the compiler fully unrolled
//   the j loops, turned t0/t1/y0/y1 into 80+ separate scalars, and then its
//   cost model declined to re-vectorise (-Rpass-missed=loop-vectorize says
//   "vectorization is not beneficial"). Forcing it with
//   `#pragma clang loop vectorize(enable)` made it slower still (~1400 ns).
//   Step 2 got NEON for free only because its loop shape happened to suit the
//   auto-vectoriser.
//
//   So the restructuring is right (fewer flops, no T, fixed shapes) but we
//   cannot rely on the compiler to map it onto registers. Step 5 writes the
//   same algorithm with NEON intrinsics, so the register plan is explicit.

#include "kernels.h"

#include <utility>

namespace {

template <int P>
inline void row_pair(const double* __restrict R, const double* __restrict S,
                     double* __restrict Y) {
    constexpr int i0 = 2 * P, i1 = 2 * P + 1;
    constexpr int c0 = 2 * P;          // first column of Y we need
    constexpr int W = M - c0;          // how many columns: 20, 18, ..., 2

    // Phase 1: rows i0, i1 of T = R S.
    alignas(kAlign) double t0[M] = {}, t1[M] = {};
    for (int k = 0; k < M; ++k) {
        const double a0 = R[i0 * M + k], a1 = R[i1 * M + k];
        const double* Sk = S + k * M;
        for (int j = 0; j < M; ++j) {
            t0[j] += a0 * Sk[j];
            t1[j] += a1 * Sk[j];
        }
    }

    // Phase 2: Y[i0][c0..] = t0 R, Y[i1][c0..] = t1 R.
    double y0[W] = {}, y1[W] = {};
    for (int k = 0; k < M; ++k) {
        const double* Rk = R + k * M + c0;   // c0 is even, so 16-byte aligned
        for (int j = 0; j < W; ++j) {
            y0[j] += t0[k] * Rk[j];
            y1[j] += t1[k] * Rk[j];
        }
    }
    for (int j = 0; j < W; ++j) {
        Y[i0 * M + c0 + j] = y0[j];
        Y[i1 * M + c0 + j] = y1[j];
    }
}

// (row_pair<0>(...), row_pair<1>(...), ..., row_pair<9>(...)) -- C++17 fold.
template <int... P>
inline void all_row_pairs(const double* __restrict R, const double* __restrict S,
                          double* __restrict Y, std::integer_sequence<int, P...>) {
    (row_pair<P>(R, S, Y), ...);
}

inline void mirror_upper_to_lower(double* __restrict Y) {
    for (int i = 1; i < M; ++i)
        for (int j = 0; j < i; ++j) Y[i * M + j] = Y[j * M + i];
}

}  // namespace

extern "C" void step4_fused(const double* __restrict R, const double* __restrict S,
                            double* __restrict Y, std::size_t n) {
    R = static_cast<const double*>(__builtin_assume_aligned(R, kAlign));
    S = static_cast<const double*>(__builtin_assume_aligned(S, kAlign));
    Y = static_cast<double*>(__builtin_assume_aligned(Y, kAlign));

    for (std::size_t i = 0; i < n; ++i) {
        double* Yi = Y + i * MM;
        all_row_pairs(R, S + i * MM, Yi, std::make_integer_sequence<int, M / 2>{});
        mirror_upper_to_lower(Yi);
    }
}
