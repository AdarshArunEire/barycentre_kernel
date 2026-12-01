# One command:  make bench
#   checks the machine (scripts/env.sh), builds everything, runs the C++
#   benchmark and the NumPy reference, and writes results/*.md.
#
# -mcpu=apple-m4 : Apple clang's newest Apple core target; enables NEON, SME
#                  and SME2 but NOT plain (non-streaming) SVE, which Apple
#                  cores do not have.
# -O3            : the compiler may auto-vectorise every step, including the
#                  "naive" one. Each step is measured as compiled, honestly.

CXX      := clang++
CXXFLAGS := -std=c++20 -O3 -mcpu=apple-m4 -Wall -Wextra
LDLIBS   := -framework Accelerate
SRC      := $(sort $(wildcard src/*.cpp))
HDR      := src/kernels.h
PY       := .venv/bin/python

all: build/bench build/libkernels.dylib

build/bench: bench/bench.cpp $(SRC) $(HDR) | build
	$(CXX) $(CXXFLAGS) -Isrc bench/bench.cpp $(SRC) $(LDLIBS) -o $@

# Shared library so the NumPy reference can call the same kernels via ctypes.
build/libkernels.dylib: $(SRC) $(HDR) | build
	$(CXX) $(CXXFLAGS) -shared -fPIC $(SRC) $(LDLIBS) -o $@

build:
	mkdir -p build

bench: all
	sh scripts/env.sh
	./build/bench | tee results/bench.md
	@if [ -x $(PY) ]; then $(PY) bench/step0_numpy.py | tee results/numpy.md; \
	 else echo "(no .venv: run 'make venv' to add the NumPy reference)"; fi

# Needs a recent Python: NumPy 2.0 (the newest for macOS's Python 3.9) prints
# spurious "divide by zero in matmul" warnings on this machine; 2.5 does not.
VENV_PYTHON := $(shell command -v python3.13 || command -v python3)
venv:
	$(VENV_PYTHON) -m venv .venv && $(PY) -m pip install -q numpy

clean:
	rm -rf build

.PHONY: all bench venv clean
