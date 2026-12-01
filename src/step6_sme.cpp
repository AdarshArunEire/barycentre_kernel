// STEP 6 -- SME: outer products into the ZA tile array.
//
// ASSUMPTION (new in this step)
//   * The CPU has SME with fp64 outer products (FEAT_SME + FEAT_SME_F64F64),
//     and the streaming vector length is 512 bits = 8 doubles.
//     sme_available() checks all three ONCE (sysctl + svcntsd); the caller must
//     not call step6_sme otherwise (it would die with an illegal instruction).
//   * Plus the usual contract: M = 20, R and S symmetric, aligned, no aliasing.
//     Symmetry is used twice here (below), not just for the triangle.
//
// SOURCES (all public):
//   Arm C Language Extensions, SME chapter:
//     https://arm-software.github.io/acle/main/acle.html#arm_sme.h
//   Arm, "Arm Scalable Matrix Extension (SME) Introduction" blog series:
//     https://community.arm.com/arm-community-blogs/b/architectures-and-processors-blog/posts/arm-scalable-matrix-extension-introduction
//   Apple's sysctl names for CPU features (hw.optional.arm.FEAT_*):
//     https://developer.apple.com/documentation/kernel/1387446-sysctlbyname/determining_instruction_set_characteristics
//
// WHAT SME GIVES US
//   ZA is a 2-D register array. Viewed as fp64 it is 8 tiles, ZA0..ZA7, each
//   8x8 doubles. One instruction, FMOPA (svmopa_za64_f64_m), does
//       ZAt += u * w^T          (u, w: vectors of 8 doubles)
//   i.e. 64 fused multiply-adds at once, vs 2 per NEON fmla. A matrix
//   product C = A B is a sum of outer products: C = sum_k (column k of A)(row k of B).
//
// WHY Y = R (S R) AND WHY SYMMETRY MATTERS
//   The outer-product form wants a COLUMN of the left matrix and a ROW of the
//   right one. Rows are contiguous in memory; columns are not. But for a
//   symmetric matrix, column k == row k. So:
//       T = S R  = sum_l (column l of S)(row l of R) = sum_l (row l of S)(row l of R)
//       Y = R T  = sum_k (column k of R)(row k of T) = sum_k (row k of R)(row k of T)
//   Every vector we load is a contiguous piece of a row. That is why the
//   product is ordered R (S R) here rather than (R S) R as in steps 4-5.
//
// TILING 20x20 WITH 8x8 TILES
//   20 = 8 + 8 + 4, so blocks 0, 1, 2 with block 2 half-empty. Predicates
//   (svbool_t, one bit per lane) switch off lanes 4..7 of the last block:
//   pfull = all 8 lanes, ptail = lanes 0..3.
//   Y is symmetric, so of its 3x3 blocks we compute only the 6 on or above
//   the diagonal -> exactly fits in ZA0..ZA5:
//         col block:  0     1     2
//       row block 0: ZA0   ZA1   ZA2
//       row block 1:   .   ZA3   ZA4
//       row block 2:   .     .   ZA5
//   T is not symmetric (9 blocks > 8 tiles), so it is built one row block at a
//   time in ZA0..ZA2 and stored to a 3,200-byte stack buffer (stays in L1).
//
// THE MIRROR IS FREE
//   A tile can be stored by rows (horizontal slices, svst1_hor_za64) or by
//   COLUMNS (vertical slices, svst1_ver_za64). Storing column c of the tile at
//   block (0,1) as a row gives exactly the transposed block (1,0). So each
//   off-diagonal tile is stored twice -- once by rows, once by columns -- and
//   the lower triangle costs no arithmetic. On diagonal tiles the lower half
//   is overwritten from the upper half the same way, so Y is exactly symmetric.
//
// STREAMING MODE
//   SME instructions only run in "streaming mode", and switching in or out
//   (SMSTART/SMSTOP) costs time and saves/restores state. step6_sme is marked
//   __arm_locally_streaming, so it switches ONCE per call: the whole batch
//   runs inside. __arm_new("za") gives the function a fresh ZA.
//   Inside streaming mode ordinary NEON instructions are not allowed; the
//   compiler knows this and uses only SVE/SME or scalar code here.
//
// MEASURED: see README results table (step 6 row).

#include "kernels.h"

#include <arm_sme.h>
#include <sys/sysctl.h>

namespace {

constexpr int VL = 8;   // doubles per streaming vector (512-bit SVL), checked in sme_available()

// ---- storing tiles ---------------------------------------------------------
// The tile number must be a compile-time constant in every ZA intrinsic, so
// the helpers take it as a template parameter.

// Rows of tile -> Y[row0 + r][col0 ...]   (the block itself)
template <int Tile>
inline void store_rows(double* __restrict Y, int row0, int col0, int nrows,
                       svbool_t pcols) __arm_streaming __arm_in("za") {
    for (int r = 0; r < nrows; ++r)
        svst1_hor_za64(Tile, r, pcols, Y + (row0 + r) * M + col0);
}

// Columns of tile -> Y[col0 + c][row0 ...]   (the transposed block, below the diagonal)
template <int Tile>
inline void store_cols(double* __restrict Y, int row0, int col0, int ncols,
                       svbool_t prows) __arm_streaming __arm_in("za") {
    for (int c = 0; c < ncols; ++c)
        svst1_ver_za64(Tile, c, prows, Y + (col0 + c) * M + row0);
}

// Diagonal tile: copy its upper half onto its lower half, so Y is exactly symmetric.
// Column c, lanes 0..c-1, are entries above the diagonal; store them as row c.
template <int Tile>
inline void mirror_diag(double* __restrict Y, int d0, int size) __arm_streaming __arm_in("za") {
    for (int c = 1; c < size; ++c)
        svst1_ver_za64(Tile, c, svwhilelt_b64(0, c), Y + (d0 + c) * M + d0);
}

// ---- one matrix ------------------------------------------------------------
inline void sandwich_one(const double* __restrict R, const double* __restrict S,
                         double* __restrict Y, double* __restrict T)
    __arm_streaming __arm_inout("za") {
    const svbool_t pfull = svptrue_b64();          // lanes 0..7
    const svbool_t ptail = svwhilelt_b64(0, M - 2 * VL);   // lanes 0..3 (block 2 = cols 16..19)

    // ---- T = S R, one row block of T at a time (3 tiles) -------------------
    for (int bi = 0; bi < 3; ++bi) {
        const svbool_t prow = (bi < 2) ? pfull : ptail;
        svzero_za();
        for (int l = 0; l < M; ++l) {
            const svfloat64_t s  = svld1_f64(prow,  S + l * M + bi * VL);  // S[l][block bi] = column l of S
            const svfloat64_t r0 = svld1_f64(pfull, R + l * M);
            const svfloat64_t r1 = svld1_f64(pfull, R + l * M + VL);
            const svfloat64_t r2 = svld1_f64(ptail, R + l * M + 2 * VL);
            svmopa_za64_f64_m(0, prow, pfull, s, r0);
            svmopa_za64_f64_m(1, prow, pfull, s, r1);
            svmopa_za64_f64_m(2, prow, ptail, s, r2);
        }
        const int nrows = (bi < 2) ? VL : M - 2 * VL;
        store_rows<0>(T, bi * VL, 0,      nrows, pfull);
        store_rows<1>(T, bi * VL, VL,     nrows, pfull);
        store_rows<2>(T, bi * VL, 2 * VL, nrows, ptail);
    }

    // ---- Y = R T, upper-triangle blocks only (6 tiles) ---------------------
    svzero_za();
    for (int k = 0; k < M; ++k) {
        const svfloat64_t r0 = svld1_f64(pfull, R + k * M);          // row k of R = column k
        const svfloat64_t r1 = svld1_f64(pfull, R + k * M + VL);
        const svfloat64_t r2 = svld1_f64(ptail, R + k * M + 2 * VL);
        const svfloat64_t t0 = svld1_f64(pfull, T + k * M);          // row k of T
        const svfloat64_t t1 = svld1_f64(pfull, T + k * M + VL);
        const svfloat64_t t2 = svld1_f64(ptail, T + k * M + 2 * VL);
        svmopa_za64_f64_m(0, pfull, pfull, r0, t0);   // block (0,0)
        svmopa_za64_f64_m(1, pfull, pfull, r0, t1);   // block (0,1)
        svmopa_za64_f64_m(2, pfull, ptail, r0, t2);   // block (0,2)
        svmopa_za64_f64_m(3, pfull, pfull, r1, t1);   // block (1,1)
        svmopa_za64_f64_m(4, pfull, ptail, r1, t2);   // block (1,2)
        svmopa_za64_f64_m(5, ptail, ptail, r2, t2);   // block (2,2)
    }

    constexpr int tail = M - 2 * VL;   // 4
    // diagonal blocks: rows, then lower half from upper half
    store_rows<0>(Y, 0, 0, VL, pfull);                 mirror_diag<0>(Y, 0, VL);
    store_rows<3>(Y, VL, VL, VL, pfull);               mirror_diag<3>(Y, VL, VL);
    store_rows<5>(Y, 2 * VL, 2 * VL, tail, ptail);     mirror_diag<5>(Y, 2 * VL, tail);
    // off-diagonal blocks: rows (upper) and columns (lower, transposed)
    store_rows<1>(Y, 0, VL, VL, pfull);                store_cols<1>(Y, 0, VL, VL, pfull);
    store_rows<2>(Y, 0, 2 * VL, VL, ptail);            store_cols<2>(Y, 0, 2 * VL, tail, pfull);
    store_rows<4>(Y, VL, 2 * VL, VL, ptail);           store_cols<4>(Y, VL, 2 * VL, tail, pfull);
}

bool sysctl_flag(const char* name) {
    int value = 0;
    std::size_t size = sizeof value;
    return sysctlbyname(name, &value, &size, nullptr, 0) == 0 && value == 1;
}

}  // namespace

extern "C" int sme_available(void) {
    if (!sysctl_flag("hw.optional.arm.FEAT_SME")) return 0;
    if (!sysctl_flag("hw.optional.arm.FEAT_SME_F64F64")) return 0;   // fp64 FMOPA
    return svcntsd() == VL ? 1 : 0;   // streaming vector length; safe to ask once SME exists
}

// Enter streaming mode once for the whole batch.
extern "C" __arm_locally_streaming __arm_new("za")
void step6_sme(const double* __restrict R, const double* __restrict S,
                          double* __restrict Y, std::size_t n) {
    alignas(kAlign) double T[MM];
    for (std::size_t i = 0; i < n; ++i)
        sandwich_one(R, S + i * MM, Y + i * MM, T);
}
