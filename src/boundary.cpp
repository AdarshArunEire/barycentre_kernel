// boundary.cpp -- every assumption the kernels rely on, checked in one place.
//
// The idea: a kernel that runs 10^5-10^6 times per fit should not re-check
// its inputs each time. Instead we check them once, at the boundary where
// data enters, and the kernels trust them. If a check fails we return a
// message and the caller must not run the kernels.
//
// Which assumption each kernel uses:
//   fixed M = 20     -> steps 2-6 (loop bounds are compile-time constants)
//   symmetric R, S   -> steps 3-6 (only the upper triangle of Y is computed;
//                       step 6 also reads rows of R and S as if they were columns)
//   SPD              -> not needed for the arithmetic, but it is what the
//                       estimator guarantees; a non-SPD input means a bug upstream
//   64-byte aligned  -> steps 2-6 tell the compiler / use aligned vector loads
//   no aliasing      -> steps 2-6 use __restrict, so writing Y must never
//                       change R or S underneath the kernel

#include "kernels.h"

#include <cmath>
#include <cstdint>

namespace {

bool aligned(const void* p) {
    return reinterpret_cast<std::uintptr_t>(p) % kAlign == 0;
}

// Symmetric to within rounding: |A_rc - A_cr| <= 1e-12 * max|A|.
// The benchmark builds exactly symmetric inputs, but data coming from NumPy
// may carry last-bit differences, which this tolerance accepts.
bool symmetric(const double* A) {
    double biggest = 0.0;
    for (std::size_t k = 0; k < MM; ++k) biggest = std::fmax(biggest, std::fabs(A[k]));
    for (int r = 0; r < M; ++r)
        for (int c = r + 1; c < M; ++c)
            if (std::fabs(A[r * M + c] - A[c * M + r]) > 1e-12 * biggest) return false;
    return true;
}

// SPD test by attempting a Cholesky factorisation A = L L^T.
// It succeeds (every pivot > 0) exactly when a symmetric A is positive definite.
// ~M^3/3 = 2,700 flops: fine once per fit, too slow to do per iteration.
bool positive_definite(const double* A) {
    double L[MM] = {};
    for (int j = 0; j < M; ++j) {
        double d = A[j * M + j];
        for (int k = 0; k < j; ++k) d -= L[j * M + k] * L[j * M + k];
        if (!(d > 0.0)) return false;           // also catches NaN
        L[j * M + j] = std::sqrt(d);
        for (int i = j + 1; i < M; ++i) {
            double s = A[i * M + j];
            for (int k = 0; k < j; ++k) s -= L[i * M + k] * L[j * M + k];
            L[i * M + j] = s / L[j * M + j];
        }
    }
    return true;
}

// Do [a, a+na) and [b, b+nb) share any element?
bool overlap(const double* a, std::size_t na, const double* b, std::size_t nb) {
    return a < b + nb && b < a + na;
}

}  // namespace

extern "C" const char* check_batch(const double* S, std::size_t n) {
    if (S == nullptr || n == 0) return "empty batch";
    if (!aligned(S)) return "S is not 64-byte aligned";
    for (std::size_t i = 0; i < n; ++i) {
        const double* Si = S + i * MM;
        if (!symmetric(Si)) return "some S_i is not symmetric";
        if (!positive_definite(Si)) return "some S_i is not positive definite";
    }
    return nullptr;
}

extern "C" const char* check_sandwich(const double* R, const double* S,
                                      const double* Y, std::size_t n) {
    if (R == nullptr || S == nullptr || Y == nullptr || n == 0) return "null pointer or empty batch";
    if (!aligned(R) || !aligned(S) || !aligned(Y)) return "R, S and Y must be 64-byte aligned";
    if (overlap(Y, n * MM, S, n * MM)) return "Y overlaps S";
    if (overlap(Y, n * MM, R, MM)) return "Y overlaps R";
    if (!symmetric(R)) return "R is not symmetric";
    if (!positive_definite(R)) return "R is not positive definite";
    return nullptr;
}
