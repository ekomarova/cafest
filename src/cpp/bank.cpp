// Filter-bank construction (stage "pre" of filterbank): elementwise only, no FFT / linear algebra.
// h_f[M-1-k] = kref[k] * exp(-2 pi j * fmod(f*k, fs) / fs), zero padded to `width`;
// kref is the already conjugated reference (the conjugation is done in Python, see methods/common.py).
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cmath>
#include <complex>
#include <cstddef>
#include <stdexcept>

namespace py = pybind11;
using cplx = std::complex<double>;

static_assert(sizeof(cplx) == 2 * sizeof(double), "complex128 layout");
static_assert(alignof(cplx) == alignof(double), "complex128 alignment");

namespace {

constexpr double kTwoPi = 6.283185307179586476925286766559;

void bank_fill(const cplx* kref, std::size_t m, const double* freqs, std::size_t nf, double fs,
               std::size_t width, cplx* out) {
    for (std::size_t i = 0; i < nf; ++i) {
        const double f = freqs[i];
        cplx* row = out + i * width;
        for (std::size_t k = 0; k < m; ++k) {
            const double ph = std::fmod(f * static_cast<double>(k), fs);  // reduction before sin/cos
            const double ang = -kTwoPi * ph / fs;
            const double c = std::cos(ang);
            const double s = std::sin(ang);
            const cplx r = kref[k];
            row[m - 1 - k] = cplx(r.real() * c - r.imag() * s, r.real() * s + r.imag() * c);
        }
        for (std::size_t j = m; j < width; ++j) row[j] = cplx(0.0, 0.0);
    }
}

}  // namespace

PYBIND11_MODULE(_bank, mod) {
    using carr = py::array_t<cplx, py::array::c_style>;
    using darr = py::array_t<double, py::array::c_style>;
    mod.def(
        "bank_fill",
        [](const carr& ref, const darr& freqs, double fs, std::size_t width, carr& out) {
            if (ref.ndim() != 1 || freqs.ndim() != 1 || out.ndim() != 2) throw std::invalid_argument("bad ndim");
            const std::size_t m = static_cast<std::size_t>(ref.shape(0));
            const std::size_t nf = static_cast<std::size_t>(freqs.shape(0));
            if (static_cast<std::size_t>(out.shape(0)) != nf || static_cast<std::size_t>(out.shape(1)) != width ||
                width < m)
                throw std::invalid_argument("out must have shape (len(freqs), width) with width >= len(ref)");
            bank_fill(ref.data(), m, freqs.data(), nf, fs, width, out.mutable_data());
        },
        py::arg("ref").noconvert(), py::arg("freqs").noconvert(), py::arg("fs"), py::arg("width"),
        py::arg("out").noconvert());
}
