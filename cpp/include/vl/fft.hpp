#pragma once

#include <algorithm>
#include <bit>
#include <complex>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <vector>

namespace vl {

using cplx = std::complex<double>;

class Fft {
public:
    explicit Fft(std::size_t n);
    std::size_t size() const noexcept { return n_; }
    std::size_t perm(std::size_t i) const noexcept { return perm_[i]; }
    cplx twiddle(std::size_t k) const noexcept { return w_[k]; }
    void forward(std::span<cplx> a) const { run(a, false); }
    void inverse(std::span<cplx> a) const;

private:
    void run(std::span<cplx> a, bool inv) const;
    std::size_t n_;
    std::vector<std::size_t> perm_;
    std::vector<cplx> w_;
};

template <std::size_t L>
class LaneConvolution {
public:
    struct Work {
        std::vector<double> re, im;
    };

    LaneConvolution(std::size_t n, std::span<const std::vector<double>> kernels)
        : n_(n), fft_(std::bit_ceil(std::max<std::size_t>(2 * n, 2))) {
        if (n == 0) throw std::invalid_argument("convolution length must be positive");
        if (kernels.empty() || kernels.size() > 2)
            throw std::invalid_argument("one or two kernels per convolution");
        spec_.assign(fft_.size(), cplx{});
        for (std::size_t k = 0; k < kernels.size(); ++k)
            for (std::size_t t = 0; t < std::min(kernels[k].size(), n); ++t)
                spec_[t] += k ? cplx(0.0, kernels[k][t]) : cplx(kernels[k][t], 0.0);
        fft_.forward(spec_);
    }

    std::size_t length() const noexcept { return n_; }

    Work work() const {
        return {std::vector<double>(fft_.size() * L), std::vector<double>(fft_.size() * L)};
    }

    void apply(std::span<const double> x, std::span<double> y0, std::span<double> y1,
               Work& w) const {
        const std::size_t N = fft_.size(), m = n_ * L;
        if (x.size() < m || y0.size() < m || (!y1.empty() && y1.size() < m) ||
            w.re.size() < N * L || w.im.size() < N * L)
            throw std::invalid_argument("convolution buffers too short");
        std::copy_n(x.begin(), m, w.re.begin());
        std::fill(w.re.begin() + static_cast<std::ptrdiff_t>(m), w.re.end(), 0.0);
        std::fill(w.im.begin(), w.im.end(), 0.0);
        transform(w, false);
        for (std::size_t f = 0; f < N; ++f) {
            const double sr = spec_[f].real(), si = spec_[f].imag();
            double* re = w.re.data() + f * L;
            double* im = w.im.data() + f * L;
            for (std::size_t p = 0; p < L; ++p) {
                const double a = re[p], b = im[p];
                re[p] = a * sr - b * si;
                im[p] = a * si + b * sr;
            }
        }
        transform(w, true);
        const double s = 1.0 / static_cast<double>(N);
        for (std::size_t i = 0; i < m; ++i) y0[i] = s * w.re[i];
        if (!y1.empty())
            for (std::size_t i = 0; i < m; ++i) y1[i] = s * w.im[i];
    }

private:
    void transform(Work& w, bool inv) const {
        const std::size_t N = fft_.size();
        double* re = w.re.data();
        double* im = w.im.data();
        for (std::size_t i = 0; i < N; ++i) {
            const std::size_t r = fft_.perm(i);
            if (i < r) {
                std::swap_ranges(re + i * L, re + i * L + L, re + r * L);
                std::swap_ranges(im + i * L, im + i * L + L, im + r * L);
            }
        }
        for (std::size_t len = 2; len <= N; len <<= 1) {
            const std::size_t half = len / 2, step = N / len;
            for (std::size_t i = 0; i < N; i += len)
                for (std::size_t j = 0; j < half; ++j) {
                    const cplx tw = fft_.twiddle(j * step);
                    const double wr = tw.real(), wi = inv ? -tw.imag() : tw.imag();
                    double* __restrict ar = re + (i + j) * L;
                    double* __restrict ai = im + (i + j) * L;
                    double* __restrict br = re + (i + j + half) * L;
                    double* __restrict bi = im + (i + j + half) * L;
                    for (std::size_t p = 0; p < L; ++p) {
                        const double vr = br[p] * wr - bi[p] * wi;
                        const double vi = br[p] * wi + bi[p] * wr;
                        br[p] = ar[p] - vr;
                        bi[p] = ai[p] - vi;
                        ar[p] += vr;
                        ai[p] += vi;
                    }
                }
        }
    }

    std::size_t n_;
    Fft fft_;
    std::vector<cplx> spec_;
};

}
