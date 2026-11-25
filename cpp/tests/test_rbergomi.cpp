#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

#include "vl/rbergomi.hpp"

namespace {

struct Out {
    std::vector<double> log_s, log_s1, qv;
    explicit Out(std::size_t n) : log_s(n), log_s1(n), qv(n) {}
    vl::RBPaths spans() { return {log_s, log_s1, qv}; }
};

Out simulate(const vl::RoughBergomi& m, double T, const std::vector<double>& xi, std::size_t n,
             bool antithetic, std::uint64_t seed, unsigned threads = 0) {
    Out o(n);
    vl::rbergomi(m, T, xi, antithetic, seed, threads, o.spans());
    return o;
}

double mean(const std::vector<double>& x) {
    return std::accumulate(x.begin(), x.end(), 0.0) / static_cast<double>(x.size());
}

double variance(const std::vector<double>& x) {
    const double mu = mean(x);
    double ss = 0.0;
    for (double v : x) ss += (v - mu) * (v - mu);
    return ss / static_cast<double>(x.size() - 1);
}

double stderr_of_mean(const std::vector<double>& x) {
    return std::sqrt(variance(x) / static_cast<double>(x.size()));
}

std::vector<double> exp_of(const std::vector<double>& x) {
    std::vector<double> out(x.size());
    std::transform(x.begin(), x.end(), out.begin(), [](double v) { return std::exp(v); });
    return out;
}

const vl::RoughBergomi kBLP{1.9, 0.07, -0.9};

}

TEST(RoughBergomi, BstarApproachesTheMidpoint) {
    for (double alpha : {-0.43, -0.2, 0.3}) {
        for (int k : {2, 5, 100, 1000}) {
            const double b = vl::bstar(k, alpha);
            EXPECT_GT(b, k - 1.0);
            EXPECT_LT(b, k);
            if (k >= 100) {
                const double mid = k - 0.5;
                EXPECT_NEAR(b - mid, (alpha - 1.0) / (24.0 * mid), 0.01 * (1.0 - alpha) / (24.0 * mid));
            }
        }
    }
}

TEST(RoughBergomi, HybridVarianceIsExactOnTheFirstStep) {
    const int n = 256;
    const double H = 0.07, dt = 1.0 / n;
    const auto v = vl::hybrid_variance(H, dt, n);
    EXPECT_EQ(v[0], 0.0);
    EXPECT_NEAR(v[1] / std::pow(dt, 2 * H), 1.0, 1e-14);
    for (int m = 1; m <= n; ++m) {
        const double ratio = v[m] / std::pow(m * dt, 2 * H);
        EXPECT_GT(ratio, 0.999);
        EXPECT_LT(ratio, 1.0 + 1e-12);
    }
}

TEST(RoughBergomi, NoVolOfVolIsBlackScholes) {
    const std::size_t n = 100'000;
    const double xi = 0.04, rho = -0.7;
    const auto o = simulate({0.0, 0.1, rho}, 1.0, std::vector<double>(8, xi), n, true, 3);
    for (std::size_t i = 0; i < n / 2; ++i) {
        EXPECT_NEAR(o.qv[i], xi, 1e-15);
        EXPECT_NEAR(o.log_s1[i] + o.log_s1[n / 2 + i], -rho * rho * xi, 1e-14);
    }
    EXPECT_NEAR(mean(o.log_s), -0.5 * xi, 1e-12);
    EXPECT_NEAR(variance(o.log_s), xi, 4 * xi * std::sqrt(2.0 / n));
}

class KeptSteps : public ::testing::TestWithParam<std::pair<std::size_t, std::size_t>> {};

TEST_P(KeptSteps, PricesAndForwardVarianceAreKept) {
    const auto [steps, n] = GetParam();
    std::vector<double> xi(steps, 0.02);
    std::fill(xi.begin() + static_cast<std::ptrdiff_t>(steps / 2), xi.end(), 0.05);
    const auto o = simulate(kBLP, 0.5, xi, n, false, 5);
    const auto S = exp_of(o.log_s), S1 = exp_of(o.log_s1);
    EXPECT_LT(std::fabs(mean(S) - 1.0), 4 * stderr_of_mean(S));
    EXPECT_LT(std::fabs(mean(S1) - 1.0), 4 * stderr_of_mean(S1));
    const double total = 0.5 / steps * std::accumulate(xi.begin(), xi.end(), 0.0);
    EXPECT_LT(std::fabs(mean(o.qv) - total), 4 * stderr_of_mean(o.qv));
}

INSTANTIATE_TEST_SUITE_P(DirectAndFft, KeptSteps,
                         ::testing::Values(std::pair{std::size_t{32}, std::size_t{200'000}},
                                           std::pair{std::size_t{640}, std::size_t{40'000}}));

TEST(RoughBergomi, IntegratedVarianceHasTheSchemeCovariance) {
    const int n = 16;
    const std::size_t paths = 400'000;
    const double H = 0.1, eta = 1.0, xi = 0.04, T = 1.0, dt = T / n;
    const auto o = simulate({eta, H, 0.3}, T, std::vector<double>(n, xi), paths, false, 7);

    const auto g = vl::hybrid_kernel(H, dt, n);
    const double a = H - 0.5, c01 = std::pow(dt, a + 1) / (a + 1);
    const double c11 = std::pow(dt, 2 * a + 1) / (2 * a + 1);
    auto cov = [&](int s, int t) {
        if (s > t) std::swap(s, t);
        if (s == 0) return 0.0;
        double c = s == t ? c11 : g[t - s + 1] * c01;
        for (int j = 0; j <= s - 2; ++j) c += dt * g[s - j] * g[t - j];
        return 2 * H * c;
    };
    double second = 0.0;
    for (int s = 0; s < n; ++s)
        for (int t = 0; t < n; ++t) second += std::exp(eta * eta * cov(s, t));
    second *= xi * xi * dt * dt;
    const double expected = second - xi * xi * T * T;

    const double mu = mean(o.qv);
    double m2 = 0.0, m4 = 0.0;
    for (double q : o.qv) {
        const double d = (q - mu) * (q - mu);
        m2 += d;
        m4 += d * d;
    }
    m2 /= paths;
    m4 /= paths;
    const double se = std::sqrt((m4 - m2 * m2) / paths);
    EXPECT_LT(std::fabs(m2 - expected), 4 * se);
    EXPECT_LT(se, 0.02 * expected);
}

TEST(RoughBergomi, SameResultOnAnyThreadCount) {
    const std::vector<double> xi(12, 0.04);
    const auto one = simulate(kBLP, 0.25, xi, 5000, true, 9, 1);
    for (unsigned t : {2u, 3u, 0u}) {
        const auto many = simulate(kBLP, 0.25, xi, 5000, true, 9, t);
        EXPECT_EQ(one.log_s, many.log_s);
        EXPECT_EQ(one.log_s1, many.log_s1);
        EXPECT_EQ(one.qv, many.qv);
    }
}

TEST(RoughBergomi, PathsDependOnlyOnTheirIndex) {
    const std::vector<double> xi(12, 0.04);
    const auto small = simulate(kBLP, 0.25, xi, 1500, false, 9);
    const auto large = simulate(kBLP, 0.25, xi, 6000, false, 9);
    EXPECT_TRUE(std::equal(small.log_s.begin(), small.log_s.end(), large.log_s.begin()));
}

TEST(RoughBergomi, RejectsBadInput) {
    Out o(10);
    const std::vector<double> xi(4, 0.04);
    EXPECT_THROW(vl::rbergomi({1.0, 0.5, 0.0}, 1.0, xi, false, 1, 1, o.spans()),
                 std::invalid_argument);
    EXPECT_THROW(vl::rbergomi({1.0, 0.1, -1.5}, 1.0, xi, false, 1, 1, o.spans()),
                 std::invalid_argument);
    EXPECT_THROW(vl::rbergomi(kBLP, 1.0, {}, false, 1, 1, o.spans()), std::invalid_argument);
    EXPECT_THROW(vl::rbergomi(kBLP, 1.0, std::vector<double>{0.04, -0.01}, false, 1, 1, o.spans()),
                 std::invalid_argument);
    Out odd(9);
    EXPECT_THROW(vl::rbergomi(kBLP, 1.0, xi, true, 1, 1, odd.spans()), std::invalid_argument);
}

TEST(MixedEstimator, ExactWithoutCorrelationOrVolOfVol) {
    const std::size_t n = 2000;
    const double xi = 0.04;
    const auto o = simulate({0.0, 0.1, 0.0}, 1.0, std::vector<double>(4, xi), n, true, 1);
    const std::vector<double> k{-0.2, 0.0, 0.3};
    std::vector<double> price(3), se(3);
    vl::mixed_otm(o.log_s1, o.qv, 0.0, true, k, 0, price, se);
    for (int j = 0; j < 3; ++j) {
        const double sd = std::sqrt(xi), d1 = -k[j] / sd + 0.5 * sd, K = std::exp(k[j]);
        auto N = [](double x) { return 0.5 * std::erfc(-x / std::sqrt(2.0)); };
        const double call = N(d1) - K * N(d1 - sd);
        EXPECT_NEAR(price[j], k[j] < 0 ? call - 1.0 + K : call, 1e-15);
        EXPECT_EQ(se[j], 0.0);
    }
}

TEST(MixedEstimator, DropsAControlThatMissesItsMean) {
    const std::size_t n = 200'000;
    const double xi = 0.0137, rho = -0.234;
    const auto o = simulate({0.189, 0.457, rho}, 1.0, std::vector<double>(64, xi), n, true, 3);
    const std::vector<double> k{-0.35, -0.3, -0.25, -0.19};
    std::vector<double> price(4), se(4);
    vl::mixed_otm(o.log_s1, o.qv, rho, true, k, 0, price, se);
    for (int j = 0; j < 4; ++j) {
        const double K = std::exp(k[j]);
        std::vector<double> pay(n / 2);
        for (std::size_t i = 0; i < n / 2; ++i)
            pay[i] = 0.5 * (std::max(K - std::exp(o.log_s[i]), 0.0) +
                            std::max(K - std::exp(o.log_s[n / 2 + i]), 0.0));
        EXPECT_GT(price[j], 0.0);
        EXPECT_LT(std::fabs(price[j] - mean(pay)), 4 * std::hypot(se[j], stderr_of_mean(pay)));
        if (j > 0) {
            EXPECT_GT(price[j], price[j - 1]);
        }
    }
}

TEST(MixedEstimator, AgreesWithThePlainEstimatorAndBeatsIt) {
    const std::size_t n = 200'000;
    const auto o = simulate(kBLP, 0.25, std::vector<double>(64, 0.235 * 0.235), n, true, 11);
    const std::vector<double> k{-0.1787, 0.0, 0.1041};
    std::vector<double> price(3), se(3);
    vl::mixed_otm(o.log_s1, o.qv, kBLP.rho, true, k, 0, price, se);
    for (int j = 0; j < 3; ++j) {
        const double K = std::exp(k[j]), s = k[j] < 0 ? -1.0 : 1.0;
        std::vector<double> pay(n / 2);
        for (std::size_t i = 0; i < n / 2; ++i)
            pay[i] = 0.5 * (std::max(s * (std::exp(o.log_s[i]) - K), 0.0) +
                            std::max(s * (std::exp(o.log_s[n / 2 + i]) - K), 0.0));
        const double base = mean(pay), base_se = stderr_of_mean(pay);
        EXPECT_LT(std::fabs(price[j] - base), 4 * std::hypot(se[j], base_se));
        EXPECT_LT(se[j], 0.6 * base_se);
    }
}

TEST(MixedEstimator, RejectsBadInput) {
    std::vector<double> ls(4, 0.0), qv(4, 0.01), k{0.0}, price(1), se(1), two(2);
    EXPECT_THROW(vl::mixed_otm(ls, qv, 1.5, false, k, 1, price, se), std::invalid_argument);
    EXPECT_THROW(vl::mixed_otm(ls, qv, 0.5, false, k, 1, two, se), std::invalid_argument);
    EXPECT_THROW(vl::mixed_otm(ls, std::vector<double>(3, 0.01), 0.5, false, k, 1, price, se),
                 std::invalid_argument);
    EXPECT_THROW(vl::mixed_otm(std::vector<double>(1, 0.0), std::vector<double>(1, 0.01), 0.5,
                               false, k, 1, price, se),
                 std::invalid_argument);
}

namespace {

struct Sens {
    std::vector<double> price, price_se, grad, grad_se;
};

Sens greeks(const vl::RoughBergomi& m, double T, const std::vector<double>& xi,
            const std::vector<double>& k, std::size_t n, bool antithetic = false,
            unsigned threads = 0) {
    const std::size_t ng = k.size() * (3 + xi.size());
    Sens s{std::vector<double>(k.size()), std::vector<double>(k.size()), std::vector<double>(ng),
           std::vector<double>(ng)};
    vl::rbergomi_greeks(m, T, xi, k, antithetic, 7, threads, n,
                        {s.price, s.price_se, s.grad, s.grad_se});
    return s;
}

double otm(double ls1, double w, double k) {
    const auto N = [](double x) { return 0.5 * std::erfc(-x / std::sqrt(2.0)); };
    const double s = k < 0.0 ? -1.0 : 1.0, sd = std::sqrt(w), f = std::exp(ls1);
    const double d1 = (ls1 - k) / sd + 0.5 * sd;
    return s * (f * N(s * d1) - std::exp(k) * N(s * (d1 - sd)));
}

const std::vector<double> kLogK{-0.2, -0.05, 0.0, 0.1};
const vl::RoughBergomi kSPX{1.5, 0.1, -0.7};

}

TEST(RoughBergomiGreeks, PricesAreTheMixedEstimatorsWithoutControl) {
    for (const auto& [steps, anti] :
         {std::pair{24, false}, {24, true}, {256, true}, {600, false}}) {
        const std::vector<double> xi(steps, 0.04);
        const std::size_t n = 4000;
        const auto s = greeks(kSPX, 0.5, xi, kLogK, n, anti);
        Out o(n);
        vl::rbergomi(kSPX, 0.5, xi, anti, 7, 0, o.spans());
        const std::size_t m = anti ? n / 2 : n;
        for (std::size_t j = 0; j < kLogK.size(); ++j) {
            double sum = 0.0;
            const double r2 = kSPX.rho * kSPX.rho;
            for (std::size_t i = 0; i < m; ++i) {
                double x = otm(o.log_s1[i], (1.0 - r2) * o.qv[i], kLogK[j]);
                if (anti) x = 0.5 * (x + otm(o.log_s1[m + i], (1.0 - r2) * o.qv[m + i], kLogK[j]));
                sum += x;
            }
            EXPECT_NEAR(s.price[j], sum / m, 1e-12 * sum / m) << steps << anti << j;
        }
    }
}

class GreeksSteps : public ::testing::TestWithParam<std::size_t> {};

TEST_P(GreeksSteps, MatchCommonRandomNumberBumps) {
    std::vector<double> xi(GetParam());
    for (std::size_t t = 0; t < xi.size(); ++t) xi[t] = 0.03 + 0.032 * t / xi.size();
    const auto s = greeks(kSPX, 0.5, xi, kLogK, 4000, true);
    const std::size_t n_in = 3 + xi.size();
    const auto bumped = [&](std::size_t i, double h) {
        auto m = kSPX;
        auto x = xi;
        if (i == 0) m.eta += h;
        if (i == 1) m.H += h;
        if (i == 2) m.rho += h;
        if (i >= 3) x[i - 3] += h;
        return greeks(m, 0.5, x, kLogK, 4000, true).price;
    };
    for (std::size_t i : {std::size_t{0}, std::size_t{1}, std::size_t{2}, std::size_t{3},
                          std::size_t{4}, 3 + xi.size() / 2, n_in - 1}) {
        const double h = 1e-5;
        const auto up = bumped(i, h), dn = bumped(i, -h);
        for (std::size_t j = 0; j < kLogK.size(); ++j) {
            const double fd = (up[j] - dn[j]) / (2.0 * h), g = s.grad[j * n_in + i];
            EXPECT_NEAR(g, fd, 1e-6 * (1.0 + std::fabs(fd))) << i << " " << j;
        }
    }
}

INSTANTIATE_TEST_SUITE_P(DirectAndFft, GreeksSteps, ::testing::Values(16, 256));

TEST(RoughBergomiGreeks, BlackScholesWithoutVolOfVolOrCorrelation) {
    const std::vector<double> xi{0.02, 0.03, 0.05, 0.04, 0.06, 0.03, 0.04, 0.05};
    const double T = 1.0, dt = T / xi.size();
    const auto s = greeks({0.0, 0.1, 0.0}, T, xi, kLogK, 2000);
    const double w = std::accumulate(xi.begin(), xi.end(), 0.0) * dt;
    const std::size_t n_in = 3 + xi.size();
    for (std::size_t j = 0; j < kLogK.size(); ++j) {
        const double k = kLogK[j], d1 = -k / std::sqrt(w) + 0.5 * std::sqrt(w);
        const double vega_w = std::exp(-0.5 * d1 * d1) / std::sqrt(2.0 * std::numbers::pi) /
                              (2.0 * std::sqrt(w));
        EXPECT_NEAR(s.price[j], otm(0.0, w, k), 1e-14);
        EXPECT_EQ(s.grad[j * n_in + 1], 0.0);
        for (std::size_t t = 0; t < xi.size(); ++t)
            EXPECT_NEAR(s.grad[j * n_in + 3 + t], vega_w * dt, 1e-13);
        for (std::size_t i : {0, 2})
            EXPECT_NEAR(s.grad[j * n_in + i], 0.0, 4.0 * s.grad_se[j * n_in + i]) << j << i;
    }
}

TEST(RoughBergomiGreeks, SameResultOnAnyThreadCount) {
    const std::vector<double> xi(20, 0.04);
    const auto one = greeks(kSPX, 0.25, xi, kLogK, 3000, true, 1);
    const auto many = greeks(kSPX, 0.25, xi, kLogK, 3000, true, 4);
    EXPECT_EQ(one.price, many.price);
    EXPECT_EQ(one.grad, many.grad);
    EXPECT_EQ(one.grad_se, many.grad_se);
}

TEST(RoughBergomiGreeks, RejectsBadInput) {
    const std::vector<double> xi(8, 0.04);
    EXPECT_THROW(greeks({1.5, 0.1, 1.0}, 1.0, xi, kLogK, 100), std::invalid_argument);
    EXPECT_THROW(greeks(kSPX, 1.0, {0.04, 0.0}, kLogK, 100), std::invalid_argument);
    EXPECT_THROW(greeks(kSPX, 1.0, xi, kLogK, 101, true), std::invalid_argument);
    std::vector<double> o(4);
    EXPECT_THROW(vl::rbergomi_greeks(kSPX, 1.0, xi, kLogK, false, 1, 1, 100, {o, o, o, o}),
                 std::invalid_argument);
}
