// Toolchain probe: reports the C++ standard and checks complex<double> layout.
#include <pybind11/pybind11.h>

#include <complex>

namespace py = pybind11;

static_assert(sizeof(std::complex<double>) == 2 * sizeof(double), "complex128 layout");

PYBIND11_MODULE(_probe, m) {
    m.def("cplusplus", [] { return static_cast<long>(__cplusplus); });
    m.def("native_release", [] {
#ifdef NDEBUG
        return true;
#else
        return false;
#endif
    });
    m.def("sizeof_complex", [] { return sizeof(std::complex<double>); });
}
