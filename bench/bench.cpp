// bench.cpp -- correctness and speed for every step, one table.
//
// 1. Build n = 4096 synthetic crypto covariance matrices S_i (20 assets,
//    48 hourly returns each, from a 3-factor model with a volatility regime
//    per matrix) and R = X^(-1/2) with X = mean(S_i): exactly the inputs of
//    one Karcher-mean iteration.
// 2. Check the contract once at the boundary (check_batch, check_sandwich).
// 3. Correctness: every kernel vs step 1 (naive), max over the batch of
//    ||Y_i - Yref_i||_F / ||Yref_i||_F, must be < 1e-12. If any kernel fails,
//    NO timings are printed.
// 4. Speed: ns per matrix at n = 256 (batch fits in L1+L2) and n = 4096
//    (13 MB in + 13 MB out, beyond the private caches). Median of 15 samples,
//    each sample long enough (>= 2 ms) that timer resolution does not matter.

#include "kernels.h"

#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <thread>
#include <vector>

namespace {

using Kernel = void (*)(const double*, const double*, double*, std::size_t);

void naive20(const double* R, const double* S, double* Y, std::size_t n) {
    step1_naive(R, S, Y, n, M);
}

struct Entry {
    const char* name;
    Kernel fn;
    bool available;
};

// 64-byte aligned array of doubles, freed automatically.
struct Buffer {
    double* p = nullptr;
    explicit Buffer(std::size_t count) {
        std::size_t bytes = (count * sizeof(double) + kAlign - 1) / kAlign * kAlign;
        p = static_cast<double*>(std::aligned_alloc(kAlign, bytes));
        if (!p) { std::fprintf(stderr, "out of memory\n"); std::exit(1); }
        std::fill(p, p + count, 0.0);
    }
    ~Buffer() { std::free(p); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

// Synthetic hourly crypto returns: r_t = vol * (B f_t) + idiosyncratic noise.
// S = (1/T) sum_t r_t r_t^T. Each entry is computed as the same sum in the same
// order for (a,b) and (b,a), so S is EXACTLY symmetric, and with T = 48 > 20
// observations it is positive definite.
void make_covariances(double* S, std::size_t n, unsigned seed) {
    constexpr int T = 48, F = 3;
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> z(0.0, 1.0);
    double B[M][F];
    for (auto& row : B) for (double& b : row) b = 0.01 * (1.0 + 0.5 * z(rng));
    for (std::size_t i = 0; i < n; ++i) {
        const double vol = std::exp(0.5 * z(rng));          // calm vs stressed hour
        double r[T][M];
        for (int t = 0; t < T; ++t) {
            double f[F];
            for (double& v : f) v = z(rng);
            for (int a = 0; a < M; ++a) {
                double common = 0.0;
                for (int k = 0; k < F; ++k) common += B[a][k] * f[k];
                r[t][a] = vol * common + 0.005 * z(rng);
            }
        }
        double* Si = S + i * MM;
        for (int a = 0; a < M; ++a)
            for (int b = 0; b < M; ++b) {
                double s = 0.0;
                for (int t = 0; t < T; ++t) s += r[t][a] * r[t][b];
                Si[a * M + b] = s / T;
            }
    }
}

// R = X^(-1/2), X = mean of the batch, via an eigendecomposition (Accelerate
// LAPACK dsyev). Then symmetrised exactly so the contract holds bit-for-bit.
void make_R(const double* S, std::size_t n, double* R) {
    double X[MM] = {};
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t k = 0; k < MM; ++k) X[k] += S[i * MM + k] / static_cast<double>(n);

    double w[M], work[16 * M];
    __LAPACK_int dim = M, lwork = 16 * M, info = 0;
    dsyev_("V", "U", &dim, X, &dim, w, work, &lwork, &info);
    if (info != 0) { std::fprintf(stderr, "dsyev failed (%d)\n", static_cast<int>(info)); std::exit(1); }
    // X is symmetric, so column-major vs row-major does not matter on input.
    // On output, eigenvector j is column j in column-major = row j here.
    for (int r = 0; r < M; ++r)
        for (int c = 0; c < M; ++c) {
            double s = 0.0;
            for (int j = 0; j < M; ++j) s += X[j * M + r] * X[j * M + c] / std::sqrt(w[j]);
            R[r * M + c] = s;
        }
    for (int r = 0; r < M; ++r)
        for (int c = r + 1; c < M; ++c)
            R[r * M + c] = R[c * M + r] = 0.5 * (R[r * M + c] + R[c * M + r]);
}

double max_rel_err(const double* Y, const double* Yref, std::size_t n) {
    double worst = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        double num = 0.0, den = 0.0;
        for (std::size_t k = 0; k < MM; ++k) {
            const double d = Y[i * MM + k] - Yref[i * MM + k];
            num += d * d;
            den += Yref[i * MM + k] * Yref[i * MM + k];
        }
        worst = std::max(worst, std::sqrt(num / den));
    }
    return worst;
}

bool exactly_symmetric(const double* Y, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i)
        for (int r = 0; r < M; ++r)
            for (int c = r + 1; c < M; ++c)
                if (Y[i * MM + r * M + c] != Y[i * MM + c * M + r]) return false;
    return true;
}

double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// Median ns per matrix.
double time_kernel(Kernel fn, const double* R, const double* S, double* Y, std::size_t n) {
    fn(R, S, Y, n);                                    // warm caches and branch predictors
    int reps = 1;
    for (;;) {                                         // grow until one sample >= 2 ms
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r) fn(R, S, Y, n);
        if (seconds_since(t0) >= 2e-3) break;
        reps *= 2;
    }
    std::vector<double> ns;
    for (int s = 0; s < 15; ++s) {
        auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r) fn(R, S, Y, n);
        ns.push_back(seconds_since(t0) * 1e9 / (static_cast<double>(reps) * n));
    }
    std::sort(ns.begin(), ns.end());
    return ns[ns.size() / 2];
}

// Step 6 called with n = 1 for each matrix: switches streaming mode on and off
// per matrix instead of once per batch. Used only to measure that switch.
void sme_one_call_per_matrix(const double* R, const double* S, double* Y, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) step6_sme(R, S + i * MM, Y + i * MM, 1);
}

// Split the batch into `threads` contiguous chunks, one std::thread each.
// The kernel itself stays single-threaded: a 20x20 problem is far too small
// to split, so parallelism lives OUTSIDE it, over independent matrices.
// Thread creation is included in the time, as it would be in simple real code.
double time_threads(Kernel fn, const double* R, const double* S, double* Y,
                    std::size_t n, int threads) {
    auto run = [&] {
        std::vector<std::thread> pool;
        const std::size_t chunk = n / threads;
        for (int t = 0; t < threads; ++t) {
            const std::size_t begin = t * chunk;
            const std::size_t end = (t == threads - 1) ? n : begin + chunk;
            pool.emplace_back(fn, R, S + begin * MM, Y + begin * MM, end - begin);
        }
        for (std::thread& th : pool) th.join();
    };
    run();
    std::vector<double> ns;
    for (int s = 0; s < 11; ++s) {
        auto t0 = std::chrono::steady_clock::now();
        run();
        ns.push_back(seconds_since(t0) * 1e9 / static_cast<double>(n));
    }
    std::sort(ns.begin(), ns.end());
    return ns[ns.size() / 2];
}

// Batched Accelerate, timed two ways. Packing S depends on n, so it is cached
// per (S, n); the timer's warm-up call does the packing for "once per fit".
std::vector<double> g_pack, g_scratch;
const double* g_packed_for = nullptr;
std::size_t g_packed_n = 0;

void accel_batched_packed_once(const double* R, const double* S, double* Y, std::size_t n) {
    if (g_pack.size() < n * MM) { g_pack.resize(n * MM); g_scratch.resize(n * MM); }
    if (S != g_packed_for || n != g_packed_n) {
        accelerate_pack(S, g_pack.data(), n);
        g_packed_for = S; g_packed_n = n;
    }
    step0_accelerate_batched(R, g_pack.data(), Y, n, g_scratch.data());
}

void accel_batched_pack_every_call(const double* R, const double* S, double* Y, std::size_t n) {
    if (g_pack.size() < n * MM) { g_pack.resize(n * MM); g_scratch.resize(n * MM); }
    accelerate_pack(S, g_pack.data(), n);
    g_packed_for = nullptr;
    step0_accelerate_batched(R, g_pack.data(), Y, n, g_scratch.data());
}

}  // namespace

int main() {
    // Accelerate may otherwise spread work over several threads; every kernel
    // here is measured single-threaded, so make the baseline single-threaded too.
    BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);

    const std::vector<Entry> kernels = {
        {"0 Accelerate 2x cblas_dgemm", step0_accelerate, true},
        {"0b Accelerate batched, S packed once per fit", accel_batched_packed_once, true},
        {"0c Accelerate batched, S packed every call", accel_batched_pack_every_call, true},
        {"1 naive ijk (runtime m)", naive20, true},
        {"2 template<20> ikj restrict aligned", step2_template, true},
        {"3 symmetry: upper triangle + mirror", step3_symmetric, true},
        {"4 fused R*S rows, 2-row blocking", step4_fused, true},
        {"5 NEON float64x2 intrinsics", step5_neon, true},
        {"6 SME FMOPA za64, streaming per batch", step6_sme, sme_available() == 1},
    };

    constexpr std::size_t kMaxN = 4096;
    Buffer S(kMaxN * MM), Y(kMaxN * MM), Yref(kMaxN * MM), R(MM);
    make_covariances(S.p, kMaxN, 2025);
    make_R(S.p, kMaxN, R.p);

    // ---- the boundary: check once, then trust -------------------------------
    if (const char* why = check_batch(S.p, kMaxN)) { std::printf("REFUSING: %s\n", why); return 1; }
    if (const char* why = check_sandwich(R.p, S.p, Y.p, kMaxN)) { std::printf("REFUSING: %s\n", why); return 1; }

    // ---- correctness ---------------------------------------------------------
    naive20(R.p, S.p, Yref.p, kMaxN);
    std::printf("## Correctness (n = %zu, max relative Frobenius error vs step 1)\n\n", kMaxN);
    std::printf("| kernel | max rel err | Y exactly symmetric? | result |\n|---|---|---|---|\n");
    bool all_ok = true;
    for (const Entry& e : kernels) {
        if (!e.available) { std::printf("| %s | - | - | skipped (not supported here) |\n", e.name); continue; }
        std::fill(Y.p, Y.p + kMaxN * MM, 0.0);
        e.fn(R.p, S.p, Y.p, kMaxN);
        const double err = max_rel_err(Y.p, Yref.p, kMaxN);
        const bool ok = err < 1e-12;
        all_ok = all_ok && ok;
        std::printf("| %s | %.2e | %s | %s |\n", e.name, err,
                    exactly_symmetric(Y.p, kMaxN) ? "yes" : "no", ok ? "PASS" : "FAIL");
    }
    if (!all_ok) { std::printf("\nREFUSING to report timings: a kernel failed correctness.\n"); return 1; }

    // ---- speed ---------------------------------------------------------------
    for (std::size_t n : {std::size_t{256}, kMaxN}) {
        std::printf("\n## Speed, n = %zu (single thread; GFLOP/s uses nominal %.0f flops/matrix)\n\n",
                    n, kFlopsPerMatrix);
        std::printf("| kernel | ns/matrix | GFLOP/s | x vs step 0 | x vs previous |\n|---|---|---|---|---|\n");
        double base = 0.0, prev = 0.0;
        for (const Entry& e : kernels) {
            if (!e.available) continue;
            const double ns = time_kernel(e.fn, R.p, S.p, Y.p, n);
            if (base == 0.0) base = ns;
            char vs_prev[16] = "-";
            if (prev != 0.0) std::snprintf(vs_prev, sizeof vs_prev, "%.2f", prev / ns);
            std::printf("| %s | %.1f | %.2f | %.2f | %s |\n", e.name, ns, kFlopsPerMatrix / ns,
                        base / ns, vs_prev);
            prev = ns;
        }
    }

    // ---- what "enter streaming mode once per batch" is worth ----------------
    if (sme_available()) {
        std::printf("\n## Step 6: streaming mode entered once per batch vs once per matrix (n = %zu)\n\n", kMaxN);
        std::printf("| variant | ns/matrix |\n|---|---|\n");
        std::printf("| once per batch (step 6 as shipped) | %.1f |\n", time_kernel(step6_sme, R.p, S.p, Y.p, kMaxN));
        std::printf("| once per matrix | %.1f |\n", time_kernel(sme_one_call_per_matrix, R.p, S.p, Y.p, kMaxN));
    }

    // ---- thread scaling: parallel over batch chunks -------------------------
    // 8192 matrices ~ one year of hourly covariances (8760): 26 MB in, 26 MB out.
    constexpr std::size_t kThreadN = 8192;
    Buffer St(kThreadN * MM), Yt(kThreadN * MM);
    make_covariances(St.p, kThreadN, 7);
    if (const char* why = check_batch(St.p, kThreadN)) { std::printf("REFUSING: %s\n", why); return 1; }
    if (const char* why = check_sandwich(R.p, St.p, Yt.p, kThreadN)) { std::printf("REFUSING: %s\n", why); return 1; }

    const unsigned hw = std::thread::hardware_concurrency();
    std::printf("\n## Thread scaling, n = %zu, kernel single-threaded, batch split into chunks (%u hardware threads)\n\n",
                kThreadN, hw);
    std::printf("| threads | step 5 NEON ns/matrix | speedup | step 6 SME ns/matrix | speedup |\n|---|---|---|---|---|\n");
    double neon1 = 0.0, sme1 = 0.0;
    for (int threads : {1, 2, 4, 6, 8, 12}) {
        if (static_cast<unsigned>(threads) > hw) break;
        const double neon = time_threads(step5_neon, R.p, St.p, Yt.p, kThreadN, threads);
        if (threads == 1) neon1 = neon;
        std::printf("| %d | %.1f | %.2f |", threads, neon, neon1 / neon);
        if (sme_available()) {
            const double sme = time_threads(step6_sme, R.p, St.p, Yt.p, kThreadN, threads);
            if (threads == 1) sme1 = sme;
            std::printf(" %.1f | %.2f |\n", sme, sme1 / sme);
        } else {
            std::printf(" - | - |\n");
        }
    }
    return 0;
}
