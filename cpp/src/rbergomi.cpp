#include "vl/rbergomi.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <optional>
#include <stdexcept>

#include "vl/dual.hpp"
#include "vl/fft.hpp"
#include "vl/parallel.hpp"
#include "vl/paths.hpp"
#include "vl/ziggurat.hpp"

namespace vl {
namespace {

constexpr int kLanes = 8;
static_assert(kBlock % kLanes == 0);

template <class R>
struct PairCov {
    R c00, c01, c11;
};

template <class R>
PairCov<R> pair_cov(const R& H, double dt) {
    using std::pow;
    const R a = H - 0.5;
    return {R(dt), pow(dt, a + 1.0) / (a + 1.0), pow(dt, 2.0 * a + 1.0) / (2.0 * a + 1.0)};
}

template <class R>
R bstar_of(int k, const R& alpha) {
    using std::pow;
    const R a1 = alpha + 1.0;
    return pow((pow(static_cast<double>(k), a1) - pow(k - 1.0, a1)) / a1, 1.0 / alpha);
}

template <class R>
std::vector<R> kernel_of(const R& H, double dt, int n) {
    using std::pow;
    std::vector<R> g(n + 1, R(0.0));
    for (int k = 2; k <= n; ++k) g[k] = pow(bstar_of(k, H - 0.5) * dt, H - 0.5);
    return g;
}

template <class R>
std::vector<R> variance_of(const R& H, double dt, int n) {
    const auto g = kernel_of(H, dt, n);
    std::vector<R> v(n + 1, R(0.0));
    R acc = pair_cov(H, dt).c11;
    for (int m = 1; m <= n; ++m) {
        if (m >= 2) acc += dt * g[m] * g[m];
        v[m] = 2.0 * H * acc;
    }
    return v;
}

double ncdf(double x) noexcept { return 0.5 * std::erfc(-x / std::numbers::sqrt2); }

double black_otm(double f, double log_f, double K, double k, double w, double s) noexcept {
    if (!(w > 0.0)) return std::max(s * (f - K), 0.0);
    const double sd = std::sqrt(w);
    const double d1 = (log_f - k) / sd + 0.5 * sd;
    return s * (f * ncdf(s * d1) - K * ncdf(s * (d1 - sd)));
}

constexpr std::size_t kFftFrom = 512;

template <std::size_t K>
class Volterra {
public:
    using Work = LaneConvolution<kLanes>::Work;

    Volterra(const std::array<std::vector<double>, K>& g, std::size_t n) : n_(n) {
        for (std::size_t k = 0; k < K; ++k) rev_[k].assign(g[k].rbegin(), g[k].rend());
        if (n * K >= kFftFrom) fft_.emplace(n, std::span(g));
    }

    Work work() const { return fft_ ? fft_->work() : Work{}; }

    void operator()(const std::vector<double>& dW, std::array<std::vector<double>, K>& out,
                    Work& w) const {
        if (fft_) {
            fft_->apply(dW, out[0], K == 2 ? std::span<double>(out[K - 1]) : std::span<double>(),
                        w);
            return;
        }
        for (auto& o : out) std::fill_n(o.begin(), kLanes, 0.0);
        for (std::size_t t = 1; t < n_; ++t) {
            double acc[K][kLanes] = {};
            for (std::size_t j = 0; j + 1 < t; ++j)
                for (std::size_t k = 0; k < K; ++k) {
                    const double gk = rev_[k][n_ - t + j];
                    for (int p = 0; p < kLanes; ++p) acc[k][p] += gk * dW[j * kLanes + p];
                }
            for (std::size_t k = 0; k < K; ++k)
                std::copy_n(acc[k], kLanes, out[k].data() + t * kLanes);
        }
    }

private:
    std::size_t n_;
    std::array<std::vector<double>, K> rev_;
    std::optional<LaneConvolution<kLanes>> fft_;
};

std::size_t samples(std::size_t n, bool antithetic) {
    if (antithetic && n % 2)
        throw std::invalid_argument("antithetic output needs an even number of paths");
    return antithetic ? n / 2 : n;
}

}

double bstar(int k, double alpha) { return bstar_of(k, alpha); }

std::vector<double> hybrid_kernel(double H, double dt, int n) { return kernel_of(H, dt, n); }

std::vector<double> hybrid_variance(double H, double dt, int n) {
    return variance_of(H, dt, n);
}

void rbergomi(const RoughBergomi& m, double T, std::span<const double> xi, bool antithetic,
              std::uint64_t seed, unsigned threads, const RBPaths& out) {
    if (!(m.H > 0.0 && m.H < 0.5 && m.eta >= 0.0 && std::fabs(m.rho) <= 1.0))
        throw std::invalid_argument("rough bergomi parameters out of range");
    if (!(T > 0.0) || xi.empty())
        throw std::invalid_argument("need T > 0 and at least one step");
    if (!std::all_of(xi.begin(), xi.end(), [](double x) { return x >= 0.0 && std::isfinite(x); }))
        throw std::invalid_argument("forward variance must be finite and non-negative");
    if (out.log_s.size() != out.qv.size() || out.log_s1.size() != out.qv.size())
        throw std::invalid_argument("output arrays differ in length");

    const int n = static_cast<int>(xi.size());
    const double dt = T / n;
    const Volterra<1> volterra({hybrid_kernel(m.H, dt, n)}, static_cast<std::size_t>(n));
    const auto var = hybrid_variance(m.H, dt, n);
    std::vector<double> drift(n);
    for (int i = 0; i < n; ++i) drift[i] = xi[i] * std::exp(-0.5 * m.eta * m.eta * var[i]);

    const auto c = pair_cov(m.H, dt);
    const double l00 = std::sqrt(c.c00), l10 = c.c01 / l00;
    const double l11 = std::sqrt(c.c11 - l10 * l10);
    const double scale = std::sqrt(2.0 * m.H);
    const double sd_perp = std::sqrt((1.0 - m.rho * m.rho) * dt);
    const std::size_t paths = samples(out.qv.size(), antithetic);
    const Ziggurat& normal = ziggurat();

    for_blocks(paths, seed, threads, [&](Xoshiro256& gen, std::size_t begin, std::size_t end) {
        constexpr int L = kLanes;
        std::vector<double> dW(n * L), w1(n * L), dB(n * L), Y(n * L);
        std::array<std::vector<double>, 1> conv{std::vector<double>(n * L)};
        auto work = volterra.work();
        auto write = [&](int p, std::size_t idx, double s) {
            double ls = 0.0, ls1 = 0.0, q = 0.0;
            for (int t = 0; t < n; ++t) {
                const double V = drift[t] * std::exp(s * m.eta * Y[t * L + p]);
                const double sv = s * std::sqrt(V);
                q += V;
                ls1 += sv * dW[t * L + p];
                ls += sv * (m.rho * dW[t * L + p] + dB[t * L + p]);
            }
            q *= dt;
            out.log_s[idx] = ls - 0.5 * q;
            out.log_s1[idx] = m.rho * ls1 - 0.5 * m.rho * m.rho * q;
            out.qv[idx] = q;
        };
        for (std::size_t i = begin; i < end; i += L) {
            const int lanes = static_cast<int>(std::min<std::size_t>(L, end - i));
            std::fill(dW.begin(), dW.end(), 0.0);
            std::fill(w1.begin(), w1.end(), 0.0);
            for (int p = 0; p < lanes; ++p) {
                for (int j = 0; j < n; ++j) {
                    const double z0 = normal(gen), z1 = normal(gen);
                    dW[j * L + p] = l00 * z0;
                    w1[j * L + p] = l10 * z0 + l11 * z1;
                }
                for (int j = 0; j < n; ++j) dB[j * L + p] = sd_perp * normal(gen);
            }
            volterra(dW, conv, work);
            std::fill_n(Y.begin(), L, 0.0);
            for (int t = 1; t < n; ++t)
                for (int p = 0; p < L; ++p)
                    Y[t * L + p] = scale * (w1[(t - 1) * L + p] + conv[0][t * L + p]);
            for (int p = 0; p < lanes; ++p) {
                write(p, i + p, 1.0);
                if (antithetic) write(p, paths + i + p, -1.0);
            }
        }
    });
}

void rbergomi_greeks(const RoughBergomi& m, double T, std::span<const double> xi,
                     std::span<const double> k, bool antithetic, std::uint64_t seed,
                     unsigned threads, std::size_t n_paths, const RBGreeks& out) {
    if (!(m.H > 0.0 && m.H < 0.5 && m.eta >= 0.0 && std::fabs(m.rho) < 1.0))
        throw std::invalid_argument("rough bergomi parameters out of range");
    if (!(T > 0.0) || xi.empty()) throw std::invalid_argument("need T > 0 and at least one step");
    if (!std::all_of(xi.begin(), xi.end(), [](double x) { return x > 0.0 && std::isfinite(x); }))
        throw std::invalid_argument("greeks need a positive forward variance");
    const std::size_t n = xi.size(), n_in = 3 + n, n_k = k.size(), cols = n_k * (1 + n_in);
    if (out.price.size() != n_k || out.price_se.size() != n_k || out.grad.size() != n_k * n_in ||
        out.grad_se.size() != n_k * n_in)
        throw std::invalid_argument("output spans do not match the strikes and inputs");
    const std::size_t paths = samples(n_paths, antithetic);
    if (paths < 2) throw std::invalid_argument("need at least two samples");

    using D = fwd::Dual<1>;
    const int ni = static_cast<int>(n);
    const double dt = T / ni;
    const D H = D::seed(m.H, 0);
    const auto g = kernel_of(H, dt, ni);
    const auto var = variance_of(H, dt, ni);
    const auto c = pair_cov(H, dt);
    const D l00 = sqrt(c.c00), l10 = c.c01 / l00, l11 = sqrt(c.c11 - l10 * l10);
    const D scale = sqrt(2.0 * H);
    const double eta = m.eta, rho = m.rho, r2 = rho * rho, rb2 = 1.0 - r2;
    const double inv_sqrt_2pi = std::numbers::inv_sqrtpi / std::numbers::sqrt2;

    const std::size_t width = 2 * cols;
    std::vector<double> sums((paths + kBlock - 1) / kBlock * width, 0.0);
    const Ziggurat& normal = ziggurat();

    std::array<std::vector<double>, 2> parts{std::vector<double>(n + 1),
                                             std::vector<double>(n + 1)};
    for (std::size_t i = 0; i <= n; ++i) {
        parts[0][i] = g[i].v;
        parts[1][i] = g[i].d[0];
    }
    const Volterra<2> volterra(parts, n);

    for_blocks(paths, seed, threads, [&](Xoshiro256& gen, std::size_t begin, std::size_t end) {
        constexpr int L = kLanes;
        double* acc = sums.data() + begin / kBlock * width;
        std::vector<double> dW(n * L), w1(n * L), w1h(n * L), Y(n * L), Yh(n * L);
        std::vector<double> res(cols), lg(n_in), qg(n_in);
        std::array<std::vector<double>, 2> conv{std::vector<double>(n * L),
                                                std::vector<double>(n * L)};
        auto work = volterra.work();
        const auto path = [&](int p, double s, double weight) {
            double q = 0.0, S1 = 0.0;
            std::fill(lg.begin(), lg.end(), 0.0);
            std::fill(qg.begin(), qg.end(), 0.0);
            for (std::size_t t = 0; t < n; ++t) {
                const double y = s * Y[t * L + p], dw = s * dW[t * L + p];
                const double e = std::exp(eta * y - 0.5 * eta * eta * var[t].v);
                const double V = xi[t] * e, sv = std::sqrt(V);
                const double le = y - eta * var[t].v;
                const double lh = eta * s * Yh[t * L + p] - 0.5 * eta * eta * var[t].d[0];
                q += V;
                S1 += sv * dw;
                qg[0] += V * le;
                qg[1] += V * lh;
                lg[0] += 0.5 * sv * le * dw;
                lg[1] += 0.5 * sv * lh * dw;
                qg[3 + t] = e;
                lg[3 + t] = 0.5 * dw * e / sv;
            }
            q *= dt;
            for (std::size_t i = 0; i < n_in; ++i) {
                qg[i] *= dt;
                lg[i] = rho * lg[i] - 0.5 * r2 * qg[i];
            }
            lg[2] = S1 - rho * q;
            const double ls1 = rho * S1 - 0.5 * r2 * q, f = std::exp(ls1);
            const double w = rb2 * q, sd = std::sqrt(w);
            for (std::size_t j = 0; j < n_k; ++j) {
                const double kj = k[j], sg = kj < 0.0 ? -1.0 : 1.0;
                const double d1 = (ls1 - kj) / sd + 0.5 * sd, n1 = ncdf(sg * d1);
                const double pl = sg * f * n1;
                const double pw = f * std::exp(-0.5 * d1 * d1) * inv_sqrt_2pi / (2.0 * sd);
                double* o = res.data() + j * (1 + n_in);
                o[0] += weight * sg * (f * n1 - std::exp(kj) * ncdf(sg * (d1 - sd)));
                for (std::size_t i = 0; i < n_in; ++i)
                    o[1 + i] += weight * (pl * lg[i] + pw * rb2 * qg[i]);
                o[3] -= weight * pw * 2.0 * rho * q;
            }
        };
        for (std::size_t i = begin; i < end; i += L) {
            const int lanes = static_cast<int>(std::min<std::size_t>(L, end - i));
            std::fill(dW.begin(), dW.end(), 0.0);
            std::fill(w1.begin(), w1.end(), 0.0);
            std::fill(w1h.begin(), w1h.end(), 0.0);
            for (int p = 0; p < lanes; ++p) {
                for (std::size_t j = 0; j < n; ++j) {
                    const double z0 = normal(gen), z1 = normal(gen);
                    dW[j * L + p] = l00.v * z0;
                    w1[j * L + p] = l10.v * z0 + l11.v * z1;
                    w1h[j * L + p] = l10.d[0] * z0 + l11.d[0] * z1;
                }
                for (std::size_t j = 0; j < n; ++j) normal(gen);
            }
            volterra(dW, conv, work);
            std::fill_n(Y.begin(), L, 0.0);
            std::fill_n(Yh.begin(), L, 0.0);
            for (std::size_t t = 1; t < n; ++t)
                for (int p = 0; p < L; ++p) {
                    const std::size_t at = t * L + p;
                    const double base = w1[at - L] + conv[0][at];
                    Y[at] = scale.v * base;
                    Yh[at] = scale.d[0] * base + scale.v * (w1h[at - L] + conv[1][at]);
                }
            for (int p = 0; p < lanes; ++p) {
                std::fill(res.begin(), res.end(), 0.0);
                path(p, 1.0, antithetic ? 0.5 : 1.0);
                if (antithetic) path(p, -1.0, 0.5);
                for (std::size_t e = 0; e < cols; ++e) {
                    acc[2 * e] += res[e];
                    acc[2 * e + 1] += res[e] * res[e];
                }
            }
        }
    });

    const double N = static_cast<double>(paths);
    for (std::size_t e = 0; e < cols; ++e) {
        double s = 0.0, s2 = 0.0;
        for (std::size_t b = 0; b * width < sums.size(); ++b) {
            s += sums[b * width + 2 * e];
            s2 += sums[b * width + 2 * e + 1];
        }
        const double mean = s / N, se = std::sqrt(std::max(s2 / N - mean * mean, 0.0) / (N - 1.0));
        const std::size_t j = e / (1 + n_in), i = e % (1 + n_in);
        if (i == 0) {
            out.price[j] = mean;
            out.price_se[j] = se;
        } else {
            out.grad[j * n_in + i - 1] = mean;
            out.grad_se[j * n_in + i - 1] = se;
        }
    }
}

constexpr double kControlZ = 5.0;

void mixed_otm(std::span<const double> log_s1, std::span<const double> qv, double rho,
               bool antithetic, std::span<const double> k, unsigned threads,
               std::span<double> price, std::span<double> se) {
    if (log_s1.size() != qv.size()) throw std::invalid_argument("log_s1 and qv differ in length");
    if (price.size() != k.size() || se.size() != k.size())
        throw std::invalid_argument("one price and one standard error per strike");
    if (!(std::fabs(rho) <= 1.0)) throw std::invalid_argument("rho must lie in [-1, 1]");
    const std::size_t n = samples(qv.size(), antithetic);
    if (n < 2) throw std::invalid_argument("need at least two samples");

    const double q_max = *std::max_element(qv.begin(), qv.end());
    const double r2 = rho * rho, rb2 = 1.0 - r2;
    parallel_for(k.size(), threads, [&](std::size_t j) {
        const double kj = k[j], K = std::exp(kj), s = kj < 0.0 ? -1.0 : 1.0;
        auto sample = [&](std::size_t i, double& x, double& y) {
            const double f = std::exp(log_s1[i]);
            x = black_otm(f, log_s1[i], K, kj, rb2 * qv[i], s);
            y = black_otm(f, log_s1[i], K, kj, r2 * (q_max - qv[i]), s);
        };
        double x0 = 0.0, y0 = 0.0, sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0, syy = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
            double x, y;
            sample(i, x, y);
            if (antithetic) {
                double xa, ya;
                sample(n + i, xa, ya);
                x = 0.5 * (x + xa);
                y = 0.5 * (y + ya);
            }
            if (i == 0) {
                x0 = x;
                y0 = y;
            }
            const double dx = x - x0, dy = y - y0;
            sx += dx;
            sy += dy;
            sxx += dx * dx;
            sxy += dx * dy;
            syy += dy * dy;
        }
        const double N = static_cast<double>(n);
        const double cxx = sxx - sx * sx / N, cxy = sxy - sx * sy / N, cyy = syy - sy * sy / N;
        const double dy = y0 + sy / N - black_otm(1.0, 0.0, K, kj, r2 * q_max, s);
        const bool usable = cyy > 0.0 && dy * dy * N * (N - 1.0) < kControlZ * kControlZ * cyy;
        const double alpha = usable ? -cxy / cyy : 0.0;
        price[j] = x0 + sx / N + alpha * dy;
        const double v = (cxx + 2.0 * alpha * cxy + alpha * alpha * cyy) / (N - 1.0);
        se[j] = std::sqrt(std::max(v, 0.0) / N);
    });
}

}
