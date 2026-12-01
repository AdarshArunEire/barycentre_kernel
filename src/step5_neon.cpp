// STEP 5 -- the step 4 algorithm, written with NEON intrinsics.
//
// ASSUMPTION (new in this step)
//   The CPU has NEON (Advanced SIMD). Every Armv8-A application core does, so
//   on Apple silicon this is always true; no runtime check needed.
//   Same contract as before: M = 20, symmetric, aligned, no aliasing.
//
// WHY: step 4 showed the compiler will NOT reliably map our plan onto vector
// registers (it emitted scalar code). Intrinsics are ordinary C++ functions
// that each become one known instruction, so the register plan is now written
// down instead of hoped for. Reference: Arm "Neon Intrinsics Reference",
// https://developer.arm.com/architectures/instruction-sets/intrinsics/
//
// THE NEON VOCABULARY USED (all from <arm_neon.h>)
//   float64x2_t                  one 128-bit register = 2 doubles
//   vld1q_f64(p)                 load p[0], p[1]
//   vst1q_f64(p, v)              store v to p[0], p[1]
//   vdupq_n_f64(x)               {x, x}
//   vfmaq_laneq_f64(acc, b, a, L) acc + b * a[L]   (fused multiply-add, one
//                                rounding; L must be a constant 0 or 1)
//   vtrn1q_f64(a, b)             {a[0], b[0]}     -- 2x2 transpose, top row
//   vtrn2q_f64(a, b)             {a[1], b[1]}     -- 2x2 transpose, bottom row
//   vcopyq_laneq_f64(a, i, b, j) a with lane i replaced by b[j]
//
// REGISTER PLAN for one row pair (rows 2P, 2P+1); there are 32 NEON registers
//   phase 1, T rows = R[2P..2P+1][:] * S:
//     t0[10], t1[10]    20 accumulators (two full rows of T)
//     a0, a1             2 registers: R[2P][k..k+1], R[2P+1][k..k+1]
//     s                  1 register: two entries of a row of S
//     -> 23 live. Each S row is loaded once and feeds 2 FMAs.
//     Taking R two entries at a time and using vfmaq_laneq means no scalar
//     loads at all: lane 0 serves k, lane 1 serves k+1.
//   phase 2, Y rows = T rows * R, only columns 2P..19:
//     y0[10-P], y1[10-P] up to 20 accumulators
//     tp0, tp1           2 registers: t0[k..k+1], t1[k..k+1]
//     ra, rb             2 registers: rows k and k+1 of R
//     -> at most 24 live. t0/t1 go through a 320-byte stack buffer between
//     phases (20 + 20 would not fit next to 20 y accumulators).
//
// MIRROR WITHOUT A SECOND PASS
//   Step 4 copied the lower triangle with a strided scalar loop afterwards.
//   Here, the 2x2 block of Y at rows (2P, 2P+1), columns (2Q, 2Q+1) is
//   {y0[v], y1[v]} with v = Q - P. Its transpose is the block at rows
//   (2Q, 2Q+1), columns (2P, 2P+1), and NEON transposes a 2x2 block of doubles
//   in two instructions (vtrn1q/vtrn2q). So each row pair writes its own
//   mirror image straight from registers. On the diagonal block the one lower
//   entry Y[2P+1][2P] is replaced by Y[2P][2P+1], so Y is exactly symmetric.
//
// MEASURED: see README results table (step 5 row).

#include "kernels.h"

#include <arm_neon.h>

#include <utility>

namespace {

constexpr int V = M / 2;   // 10 NEON registers per row of 20 doubles

template <int P>
inline void row_pair(const double* __restrict R, const double* __restrict S,
                     double* __restrict Y) {
    constexpr int i0 = 2 * P, i1 = 2 * P + 1;
    constexpr int W = V - P;               // vector columns needed: 2P..19

    // ---- phase 1: rows i0, i1 of T = R * S ----------------------------------
    float64x2_t t0[V], t1[V];
    for (int v = 0; v < V; ++v) t0[v] = t1[v] = vdupq_n_f64(0.0);

    for (int kk = 0; kk < V; ++kk) {                      // k = 2kk and 2kk+1
        const float64x2_t a0 = vld1q_f64(R + i0 * M + 2 * kk);   // R[i0][k], R[i0][k+1]
        const float64x2_t a1 = vld1q_f64(R + i1 * M + 2 * kk);
        const double* Sk0 = S + (2 * kk) * M;                    // row k of S
        const double* Sk1 = Sk0 + M;                             // row k+1
        for (int v = 0; v < V; ++v) {
            const float64x2_t s0 = vld1q_f64(Sk0 + 2 * v);
            t0[v] = vfmaq_laneq_f64(t0[v], s0, a0, 0);
            t1[v] = vfmaq_laneq_f64(t1[v], s0, a1, 0);
            const float64x2_t s1 = vld1q_f64(Sk1 + 2 * v);
            t0[v] = vfmaq_laneq_f64(t0[v], s1, a0, 1);
            t1[v] = vfmaq_laneq_f64(t1[v], s1, a1, 1);
        }
    }

    alignas(kAlign) double tbuf0[M], tbuf1[M];
    for (int v = 0; v < V; ++v) {
        vst1q_f64(tbuf0 + 2 * v, t0[v]);
        vst1q_f64(tbuf1 + 2 * v, t1[v]);
    }

    // ---- phase 2: Y[i0][2P..], Y[i1][2P..] = t * R -------------------------
    float64x2_t y0[W], y1[W];
    for (int v = 0; v < W; ++v) y0[v] = y1[v] = vdupq_n_f64(0.0);

    for (int kk = 0; kk < V; ++kk) {
        const float64x2_t tp0 = vld1q_f64(tbuf0 + 2 * kk);     // t0[k], t0[k+1]
        const float64x2_t tp1 = vld1q_f64(tbuf1 + 2 * kk);
        const double* Ra = R + (2 * kk) * M + 2 * P;            // row k of R, from col 2P
        const double* Rb = Ra + M;                              // row k+1
        for (int v = 0; v < W; ++v) {
            const float64x2_t ra = vld1q_f64(Ra + 2 * v);
            const float64x2_t rb = vld1q_f64(Rb + 2 * v);
            y0[v] = vfmaq_laneq_f64(y0[v], ra, tp0, 0);
            y0[v] = vfmaq_laneq_f64(y0[v], rb, tp0, 1);
            y1[v] = vfmaq_laneq_f64(y1[v], ra, tp1, 0);
            y1[v] = vfmaq_laneq_f64(y1[v], rb, tp1, 1);
        }
    }

    // ---- store: upper part, and its mirror image ---------------------------
    // Diagonal 2x2 block: force Y[i1][2P] = Y[i0][2P+1] (exact symmetry).
    vst1q_f64(Y + i0 * M + 2 * P, y0[0]);
    vst1q_f64(Y + i1 * M + 2 * P, vcopyq_laneq_f64(y1[0], 0, y0[0], 1));
    for (int v = 1; v < W; ++v) {
        const int q = P + v;                                    // block column
        vst1q_f64(Y + i0 * M + 2 * q, y0[v]);                   // upper block
        vst1q_f64(Y + i1 * M + 2 * q, y1[v]);
        vst1q_f64(Y + (2 * q) * M + 2 * P, vtrn1q_f64(y0[v], y1[v]));      // its transpose
        vst1q_f64(Y + (2 * q + 1) * M + 2 * P, vtrn2q_f64(y0[v], y1[v]));
    }
}

template <int... P>
inline void all_row_pairs(const double* __restrict R, const double* __restrict S,
                          double* __restrict Y, std::integer_sequence<int, P...>) {
    (row_pair<P>(R, S, Y), ...);
}

}  // namespace

extern "C" void step5_neon(const double* __restrict R, const double* __restrict S,
                           double* __restrict Y, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i)
        all_row_pairs(R, S + i * MM, Y + i * MM, std::make_integer_sequence<int, V>{});
}
