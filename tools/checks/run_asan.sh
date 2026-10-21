#!/bin/sh
# Build the C++ modules with ASan+UBSan (-Werror) and run the kernel-related tests against them.
# Needs the project venv: PATH must contain .venv/bin (cmake, ninja). Editable install is bypassed with `python -S`.
set -e
cd "$(dirname "$0")/../.."
export PATH="$PWD/.venv/bin:$PATH"
PY="$PWD/.venv/bin/python"
cmake -S . -B build/asan -G Ninja -DCMAKE_BUILD_TYPE=Debug -DCMAKE_OSX_ARCHITECTURES=arm64 \
  -DCMAKE_OSX_DEPLOYMENT_TARGET=11.0 -DCMAKE_CXX_STANDARD=17 -DCMAKE_CXX_STANDARD_REQUIRED=ON \
  -DCMAKE_CXX_EXTENSIONS=OFF -DCMAKE_CXX_COMPILER=/usr/bin/c++ \
  -DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-sanitize-recover=undefined -Werror" \
  -DPython_EXECUTABLE="$PY" -Dpybind11_DIR="$($PY -m pybind11 --cmakedir)"
cmake --build build/asan
rm -rf build/asan_pkg && mkdir -p build/asan_pkg && cp -R src/cafest build/asan_pkg/cafest
find build/asan_pkg -name "*.so" -delete
cp build/asan/_*.so build/asan_pkg/cafest/
RT="$(clang -print-file-name=libclang_rt.asan_osx_dynamic.dylib)"
SP="$($PY -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
DYLD_INSERT_LIBRARIES="$RT" ASAN_OPTIONS=detect_leaks=0 UBSAN_OPTIONS=print_stacktrace=1 "$PY" -S -c "
import sys
sys.path[:0] = ['$PWD/build/asan_pkg', '$PWD', '$SP']
import cafest._bank as b
assert 'asan_pkg' in b.__file__, b.__file__
import pytest
sys.exit(pytest.main(['-q', '-p', 'no:cacheprovider', 'tests/test_filterbank.py', 'tests/test_equivalence.py', 'tests/test_noiseless.py']))
"
