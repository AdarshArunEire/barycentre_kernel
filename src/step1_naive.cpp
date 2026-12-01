// STEP 1 -- naive triple loop, size known only at runtime.
//
// ASSUMPTION
//   None beyond "square, row-major". m is a runtime argument, so this works
//   for any size. This is the textbook i-j-k loop and the CORRECTNESS
//   REFERENCE: every faster step is checked against it (rel. error < 1e-12).
//
// WHAT IT DOES
//   T = S_i * R        (20x20 temporary)
//   Y_i = R * T
//   Same association as NumPy's `R @ S @ R`, which evaluates (R @ S) @ R...
//   the other way round, but in exact arithmetic it is the same matrix and in
//   fp64 the two orders differ only around 1e-16 relative.
//
// WHY IT IS SLOW
//   * In the innermost loop k walks DOWN a column of the right-hand matrix:
//     B[k*m + j] jumps m doubles (160 bytes) every step. Each load touches a
//     different cache line, and the compiler cannot use 2-wide NEON loads
//     because the elements it needs are not next to each other.
//   * acc is a single running sum: every FMA must wait for the previous one
//     (about 4 cycles on Apple cores), so the core's FMA units sit mostly idle.
//   * m is unknown at compile time, so nothing can be fully unrolled.
//   * The compiler must assume Y might overlap R or S (aliasing), which
//     blocks reordering loads and stores.
//
// MEASURED: see README results table (step 1 row).

#include "kernels.h"

#include <vector>

namespace {

// C = A * B, all m x m, the textbook way.
void matmul_ijk(const double* A, const double* B, double* C, int m) {
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < m; ++j) {
            double acc = 0.0;
            for (int k = 0; k < m; ++k)
                acc += A[i * m + k] * B[k * m + j];   // B walked down a column
            C[i * m + j] = acc;
        }
}

}  // namespace

extern "C" void step1_naive(const double* R, const double* S, double* Y,
                            std::size_t n, int m) {
    std::vector<double> T(static_cast<std::size_t>(m) * m);   // one allocation per batch
    const std::size_t mm = static_cast<std::size_t>(m) * m;
    for (std::size_t i = 0; i < n; ++i) {
        matmul_ijk(S + i * mm, R, T.data(), m);      // T = S_i R
        matmul_ijk(R, T.data(), Y + i * mm, m);      // Y_i = R T
    }
}
