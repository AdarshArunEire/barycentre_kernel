// kernels.h -- the one interface every step implements.
//
// THE OPERATION
//   Y_i = R * S_i * R      for i = 0 .. n-1
//
//   R    : one symmetric 20x20 matrix, shared by the whole batch.
//          In the Karcher (AIRM) mean R = X^(-1/2); in the Bures-Wasserstein
//          barycentre the same sandwich appears with R = X^(1/2).
//   S_i  : n symmetric positive-definite 20x20 covariance matrices
//          (hourly returns of 20 crypto assets).
//   Y_i  : n output matrices, also symmetric.
//
// This is the `irX @ S @ irX` line of rfd/_maths/spd.py in
// Riemannian-Factor-Dynamics. It runs once per iteration of the fixed point,
// so it is executed (iterations x batch size) times per fit.
//
// MEMORY LAYOUT (same for every kernel)
//   Row-major, fp64. A batch is n matrices stored back to back:
//   S[i*400 + r*20 + c] is row r, column c of S_i.
//   One matrix is 20*20*8 = 3200 bytes, a multiple of 64, so if the batch
//   starts on a 64-byte boundary, EVERY matrix does. (Apple's cache line is
//   128 B, and 3200 is NOT a multiple of 128: every other matrix starts
//   mid-line. Doesn't matter here, it all streams.)
//
// THE CONTRACT (checked once by the functions in boundary.cpp, then trusted)
//   * M == 20, fixed at compile time (except step 1, which takes m at runtime)
//   * R and every S_i are symmetric; S_i are SPD
//   * R, S, Y start on 64-byte boundaries
//   * Y does not overlap R or S (no aliasing)
// The kernels themselves do no checking: they sit inside a loop that runs
// thousands of times, and the inputs cannot change between iterations.

#pragma once
#include <cstddef>

constexpr int M = 20;                 // matrix dimension (number of assets)
constexpr std::size_t MM = M * M;     // doubles per matrix
constexpr std::size_t kAlign = 64;    // bytes; enough for any vector load. NOT Apple's line size (128 B)

// Nominal flop count for one sandwich done as two dense matmuls: 2 * (2*M^3).
// GFLOP/s in the benchmark always uses this number, even for the steps that
// skip work by using symmetry, so GFLOP/s stays proportional to speed.
constexpr double kFlopsPerMatrix = 4.0 * M * M * M;   // 32,000

extern "C" {

// ---- boundary checks (boundary.cpp) ---------------------------------------
// Each returns nullptr when the inputs are fine, otherwise a short message.
//
// In a fit, the S_i never change, so check_batch runs ONCE per fit.
// R changes every iteration, so check_sandwich (one matrix plus pointer
// checks, ~O(M^3) once) runs once per iteration -- not once per matrix.
const char* check_batch(const double* S, std::size_t n);
const char* check_sandwich(const double* R, const double* S, const double* Y,
                           std::size_t n);

// ---- the kernels, one file each --------------------------------------------
void step0_accelerate(const double* R, const double* S, double* Y, std::size_t n);
// 0b: whole batch in two dgemms. P = S re-ordered by accelerate_pack (once per
// fit, n*400 doubles); H is scratch, n*400 doubles.
void accelerate_pack(const double* S, double* P, std::size_t n);
void step0_accelerate_batched(const double* R, const double* P, double* Y,
                              std::size_t n, double* H);
void step1_naive     (const double* R, const double* S, double* Y, std::size_t n, int m);
void step2_template  (const double* R, const double* S, double* Y, std::size_t n);
void step3_symmetric (const double* R, const double* S, double* Y, std::size_t n);
void step4_fused     (const double* R, const double* S, double* Y, std::size_t n);
void step5_neon      (const double* R, const double* S, double* Y, std::size_t n);
void step6_sme       (const double* R, const double* S, double* Y, std::size_t n);

// 1 if this CPU can run step6_sme (SME + fp64 outer products + 512-bit
// streaming vectors), else 0. Uses sysctl, so it is cheap but not free:
// call it once at start-up.
int sme_available(void);

}  // extern "C"
