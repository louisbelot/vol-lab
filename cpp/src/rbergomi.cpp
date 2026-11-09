#include "vl/rbergomi.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>

#include "vl/parallel.hpp"
#include "vl/paths.hpp"
#include "vl/ziggurat.hpp"

namespace vl {
namespace {

constexpr int kLanes = 8;
static_assert(kBlock % kLanes == 0);

struct PairCov {
    double c00, c01, c11;
};

PairCov pair_cov(double H, double dt) {
    const double a = H - 0.5;
    return {dt, std::pow(dt, a + 1.0) / (a + 1.0), std::pow(dt, 2.0 * a + 1.0) / (2.0 * a + 1.0)};
}

double ncdf(double x) noexcept { return 0.5 * std::erfc(-x / std::numbers::sqrt2); }

double black_otm(double f, double log_f, double K, double k, double w, double s) noexcept {
    if (!(w > 0.0)) return std::max(s * (f - K), 0.0);
    const double sd = std::sqrt(w);
    const double d1 = (log_f - k) / sd + 0.5 * sd;
    return s * (f * ncdf(s * d1) - K * ncdf(s * (d1 - sd)));
}

std::size_t samples(std::size_t n, bool antithetic) {
    if (antithetic && n % 2)
        throw std::invalid_argument("antithetic output needs an even number of paths");
    return antithetic ? n / 2 : n;
}

}

double bstar(int k, double alpha) {
    const double a1 = alpha + 1.0;
    return std::pow((std::pow(k, a1) - std::pow(k - 1.0, a1)) / a1, 1.0 / alpha);
}

std::vector<double> hybrid_kernel(double H, double dt, int n) {
    std::vector<double> g(n + 1, 0.0);
    for (int k = 2; k <= n; ++k) g[k] = std::pow(bstar(k, H - 0.5) * dt, H - 0.5);
    return g;
}

std::vector<double> hybrid_variance(double H, double dt, int n) {
    const auto g = hybrid_kernel(H, dt, n);
    std::vector<double> v(n + 1, 0.0);
    double acc = pair_cov(H, dt).c11;
    for (int m = 1; m <= n; ++m) {
        if (m >= 2) acc += dt * g[m] * g[m];
        v[m] = 2.0 * H * acc;
    }
    return v;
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
    const auto g = hybrid_kernel(m.H, dt, n);
    const auto var = hybrid_variance(m.H, dt, n);
    std::vector<double> rev(n + 1), drift(n);
    for (int i = 0; i <= n; ++i) rev[i] = g[n - i];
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
            std::fill_n(Y.begin(), L, 0.0);
            for (int t = 1; t < n; ++t) {
                double acc[L] = {};
                const double* gt = rev.data() + (n - t);
                for (int j = 0; j + 1 < t; ++j)
                    for (int p = 0; p < L; ++p) acc[p] += gt[j] * dW[j * L + p];
                for (int p = 0; p < L; ++p) Y[t * L + p] = scale * (w1[(t - 1) * L + p] + acc[p]);
            }
            for (int p = 0; p < lanes; ++p) {
                write(p, i + p, 1.0);
                if (antithetic) write(p, paths + i + p, -1.0);
            }
        }
    });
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
