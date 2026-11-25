#include "vl/fft.hpp"

#include <cmath>
#include <numbers>

namespace vl {

Fft::Fft(std::size_t n) : n_(n), perm_(n), w_(n / 2) {
    if (n < 2 || !std::has_single_bit(n)) throw std::invalid_argument("fft size must be 2^k >= 2");
    const int bits = std::countr_zero(n);
    for (std::size_t i = 0; i < n; ++i) {
        std::size_t r = 0;
        for (int b = 0; b < bits; ++b) r |= ((i >> b) & 1u) << (bits - 1 - b);
        perm_[i] = r;
    }
    for (std::size_t k = 0; k < n / 2; ++k) {
        const double a = -2.0 * std::numbers::pi * static_cast<double>(k) / static_cast<double>(n);
        w_[k] = {std::cos(a), std::sin(a)};
    }
}

void Fft::inverse(std::span<cplx> a) const {
    run(a, true);
    const double s = 1.0 / static_cast<double>(n_);
    for (auto& x : a.first(n_)) x *= s;
}

void Fft::run(std::span<cplx> a, bool inv) const {
    if (a.size() < n_) throw std::invalid_argument("fft input shorter than the transform");
    for (std::size_t i = 0; i < n_; ++i)
        if (i < perm_[i]) std::swap(a[i], a[perm_[i]]);
    for (std::size_t len = 2; len <= n_; len <<= 1) {
        const std::size_t half = len / 2, step = n_ / len;
        for (std::size_t i = 0; i < n_; i += len)
            for (std::size_t j = 0; j < half; ++j) {
                const cplx w = inv ? std::conj(w_[j * step]) : w_[j * step];
                const cplx b = a[i + j + half];
                const cplx u = a[i + j];
                const cplx v{b.real() * w.real() - b.imag() * w.imag(),
                             b.real() * w.imag() + b.imag() * w.real()};
                a[i + j] = u + v;
                a[i + j + half] = u - v;
            }
    }
}

}
