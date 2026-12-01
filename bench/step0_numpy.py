"""STEP 0 (Python half) -- the NumPy reference, and a cross-check via ctypes.

What RFD does today (rfd/_maths/spd.py, Karcher mean loop):

    logs = spd_log(sym(irX @ S @ irX), strict)

`irX @ S @ irX` with S of shape (n, 20, 20) is a batched matmul: NumPy
broadcasts irX and loops over the batch in C. We time:

  * batched:  R @ S @ R             (exactly what RFD runs)
  * loop:     for i: R @ S[i] @ R    (a Python loop over tiny problems -- the
                                     pattern that makes the BW fit slow)

Then we load build/libkernels.dylib with ctypes, run every C++ kernel on the
SAME arrays, and check each against NumPy (relative error < 1e-12). This is the
proof that the C++ kernels compute what the Python code computes.

ctypes is only the test harness here, not a binding: nothing is installed.
"""

import ctypes
import pathlib
import platform
import subprocess
import sys
import time

import numpy as np

M = 20
ROOT = pathlib.Path(__file__).resolve().parent.parent


def refuse_unless_apple_arm64():
    """Same rule as scripts/env.sh: no numbers off arm64 + Apple clang."""
    clang = subprocess.run(["clang", "--version"], capture_output=True, text=True).stdout
    if platform.machine() != "arm64" or not clang.startswith("Apple clang"):
        sys.exit("REFUSING: not arm64 + Apple clang, no numbers will be reported.")


def aligned_empty(shape, align=64):
    """float64 array whose data starts on a 64-byte boundary (the C++ contract).

    NumPy only promises 16-byte alignment, so over-allocate and slice.
    """
    count = int(np.prod(shape))
    raw = np.empty(count + align // 8, dtype=np.float64)
    offset = (-raw.ctypes.data % align) // 8
    return raw[offset:offset + count].reshape(shape)


def make_inputs(n, seed=7):
    """Synthetic hourly crypto covariances (3-factor model, regime vol)."""
    rng = np.random.default_rng(seed)
    T, F = 48, 3
    B = 0.01 * (1.0 + 0.5 * rng.standard_normal((M, F)))
    vol = np.exp(0.5 * rng.standard_normal(n))[:, None, None]
    f = rng.standard_normal((n, T, F))
    r = vol * (f @ B.T) + 0.005 * rng.standard_normal((n, T, M))
    S = aligned_empty((n, M, M))
    S[:] = r.transpose(0, 2, 1) @ r / T
    S[:] = 0.5 * (S + S.transpose(0, 2, 1))          # exact symmetry

    lam, V = np.linalg.eigh(S.mean(axis=0))
    R = aligned_empty((M, M))
    R[:] = (V / np.sqrt(lam)) @ V.T                  # X^(-1/2)
    R[:] = 0.5 * (R + R.T)
    return R, S


def median_ns_per_matrix(fn, n, samples=15):
    fn()
    reps = 1
    while True:
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        if time.perf_counter() - t0 >= 0.02:
            break
        reps *= 2
    times = []
    for _ in range(samples):
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        times.append((time.perf_counter() - t0) / (reps * n) * 1e9)
    return float(np.median(times))


def rel_err(Y, Yref):
    num = np.linalg.norm(Y - Yref, axis=(1, 2))
    den = np.linalg.norm(Yref, axis=(1, 2))
    return float(np.max(num / den))


def load_kernels():
    lib = ctypes.CDLL(str(ROOT / "build" / "libkernels.dylib"))
    ptr = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    size_t = ctypes.c_size_t
    lib.check_batch.argtypes = [ptr, size_t]
    lib.check_batch.restype = ctypes.c_char_p
    lib.check_sandwich.argtypes = [ptr, ptr, ptr, size_t]
    lib.check_sandwich.restype = ctypes.c_char_p
    lib.step1_naive.argtypes = [ptr, ptr, ptr, size_t, ctypes.c_int]

    kernels = {}
    for name in ("step0_accelerate", "step1_naive", "step2_template", "step3_symmetric",
                 "step4_fused", "step5_neon", "step6_sme"):
        if not hasattr(lib, name):
            continue                                  # step not written yet
        fn = getattr(lib, name)
        if name == "step1_naive":
            kernels[name] = lambda R, S, Y, n, fn=fn: fn(R, S, Y, n, M)
        else:
            fn.argtypes = [ptr, ptr, ptr, size_t]
            kernels[name] = fn
    if hasattr(lib, "sme_available"):
        lib.sme_available.restype = ctypes.c_int
        if not lib.sme_available():
            kernels.pop("step6_sme", None)
    return lib, kernels


def main():
    refuse_unless_apple_arm64()
    print(f"## NumPy reference (numpy {np.__version__}, single process)\n")

    print("| n | `R @ S @ R` batched ns/matrix | Python loop ns/matrix |")
    print("|---|---|---|")
    for n in (256, 4096):
        R, S = make_inputs(n)
        batched = median_ns_per_matrix(lambda: R @ S @ R, n)
        loop = median_ns_per_matrix(lambda: [R @ S[i] @ R for i in range(n)], n, samples=5)
        print(f"| {n} | {batched:.1f} | {loop:.1f} |")

    lib, kernels = load_kernels()
    n = 4096
    R, S = make_inputs(n)
    Y = aligned_empty((n, M, M))
    for msg in (lib.check_batch(S, n), lib.check_sandwich(R, S, Y, n)):
        if msg is not None:
            sys.exit(f"REFUSING: {msg.decode()}")

    Yref = R @ S @ R
    print(f"\n## C++ kernels vs NumPy via ctypes (n = {n}, rel err must be < 1e-12)\n")
    print("| kernel | max rel err vs NumPy | result |")
    print("|---|---|---|")
    failed = False
    for name, fn in kernels.items():
        Y[:] = 0.0
        fn(R, S, Y, n)
        err = rel_err(Y, Yref)
        ok = err < 1e-12
        failed |= not ok
        print(f"| {name} | {err:.2e} | {'PASS' if ok else 'FAIL'} |")
    if failed:
        sys.exit("a kernel disagrees with NumPy")


if __name__ == "__main__":
    main()
