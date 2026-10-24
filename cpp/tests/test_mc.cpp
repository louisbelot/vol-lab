#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "vl/mc.hpp"

namespace {

struct Moments {
    double mean, se, var;
};

Moments moments(const std::vector<double>& x) {
    const double n = static_cast<double>(x.size());
    const double mean = std::accumulate(x.begin(), x.end(), 0.0) / n;
    double ss = 0.0;
    for (double v : x) ss += (v - mean) * (v - mean);
    const double var = ss / (n - 1.0);
    return {mean, std::sqrt(var / n), var};
}

const vl::Heston kCaseI{0.04, 0.5, 0.04, 1.0, -0.9};

vl::QEOptions opts(int n_steps, bool antithetic = false, double psi_c = 1.5) {
    vl::QEOptions o;
    o.n_steps = n_steps;
    o.antithetic = antithetic;
    o.psi_c = psi_c;
    return o;
}

struct Paths {
    std::vector<double> S, v;
};

Paths qe(const vl::Heston& h, std::size_t n, unsigned threads, vl::QEOptions opt = {},
         std::uint64_t seed = 11, double T = 1.0) {
    Paths p{std::vector<double>(n), std::vector<double>(n)};
    vl::heston_qe(h, 100.0, T, opt, seed, threads, p.S, p.v);
    return p;
}

TEST(HestonQE, SameResultOnAnyThreadCount) {
    const auto opt = opts(8, true);
    const auto one = qe(kCaseI, 6002, 1, opt);
    for (unsigned t : {2u, 3u, 0u}) {
        const auto many = qe(kCaseI, 6002, t, opt);
        EXPECT_EQ(one.S, many.S);
        EXPECT_EQ(one.v, many.v);
    }
}

TEST(HestonQE, PathsDependOnlyOnTheirIndex) {
    const auto small = qe(kCaseI, 1500, 0);
    const auto large = qe(kCaseI, 9000, 0);
    EXPECT_TRUE(std::equal(small.S.begin(), small.S.end(), large.S.begin()));
    EXPECT_NE(qe(kCaseI, 1500, 0, {}, 12).S, small.S);
}

TEST(HestonQE, KeepsTheForward) {
    const auto p = qe(kCaseI, 400'000, 0, opts(10), 5, 10.0);
    const auto m = moments(p.S);
    EXPECT_LT(std::fabs(m.mean - 100.0), 4.0 * m.se);
}

TEST(HestonQE, VarianceHasTheExactMean) {
    const vl::Heston h{0.09, 1.5, 0.04, 0.8, -0.6};
    const double T = 2.0;
    const auto p = qe(h, 400'000, 0, opts(4), 6, T);
    const auto m = moments(p.v);
    const double exact = h.theta + (h.v0 - h.theta) * std::exp(-h.kappa * T);
    EXPECT_LT(std::fabs(m.mean - exact), 4.0 * m.se);
    EXPECT_GE(*std::min_element(p.v.begin(), p.v.end()), 0.0);
}

TEST(HestonQE, AntitheticHalvesMirrorTheDraws) {
    const vl::Heston h{0.04, 1.0, 0.04, 1e-8, 0.0};
    const auto p = qe(h, 20'000, 0, opts(1, true));
    const double drift = std::log(100.0) - 0.5 * 0.04;
    for (std::size_t i = 0; i < 10'000; ++i)
        EXPECT_NEAR(std::log(p.S[i]) - drift, drift - std::log(p.S[10'000 + i]), 1e-6);
}

TEST(HestonQE, RejectsAnUndefinedCorrection) {
    const vl::Heston h{0.04, 4.0, 0.04, 4.0, 0.9};
    EXPECT_THROW(qe(h, 1000, 0, opts(1), 0, 4.0), std::domain_error);
    EXPECT_NO_THROW(qe(h, 1000, 0, opts(16), 0, 4.0));
}

TEST(HestonQE, RejectsBadInput) {
    EXPECT_THROW(qe(kCaseI, 1001, 0, opts(32, true)), std::invalid_argument);
    EXPECT_THROW(qe({0.04, -1.0, 0.04, 1.0, 0.0}, 10, 0), std::invalid_argument);
    EXPECT_THROW(qe(kCaseI, 10, 0, opts(32, false, 3.0)), std::invalid_argument);
    std::vector<double> S(10), v(9);
    EXPECT_THROW(vl::heston_qe(kCaseI, 100.0, 1.0, {}, 1, 0, S, v), std::invalid_argument);
}

struct Averages {
    std::vector<double> arith, geo;
};

Averages averages(double sigma, int n_fix, std::size_t n, bool antithetic = false) {
    Averages a{std::vector<double>(n), std::vector<double>(n)};
    vl::gbm_averages(100.0, 1.0, 0.05, 0.01, sigma, n_fix, antithetic, 9, 0, a.arith, a.geo);
    return a;
}

TEST(GbmAverages, ArithmeticMeanIsTheAverageForward) {
    const int n_fix = 12;
    const auto a = averages(0.3, n_fix, 200'000);
    double exact = 0.0;
    for (int k = 1; k <= n_fix; ++k) exact += 100.0 * std::exp(0.04 * k / n_fix) / n_fix;
    const auto m = moments(a.arith);
    EXPECT_LT(std::fabs(m.mean - exact), 4.0 * m.se);
}

TEST(GbmAverages, GeometricAverageIsLognormal) {
    const int n = 12;
    const double sigma = 0.3;
    const auto a = averages(sigma, n, 200'000);
    std::vector<double> lg(a.geo.size());
    std::transform(a.geo.begin(), a.geo.end(), lg.begin(), [](double g) { return std::log(g); });
    const auto m = moments(lg);
    const double mu = std::log(100.0) + (0.04 - 0.5 * sigma * sigma) * (n + 1) / (2.0 * n);
    const double var = sigma * sigma * (n + 1) * (2 * n + 1) / (6.0 * n * n);
    EXPECT_LT(std::fabs(m.mean - mu), 4.0 * m.se);
    EXPECT_NEAR(m.var / var, 1.0, 0.02);
}

TEST(GbmAverages, ZeroVolIsDeterministic) {
    const auto a = averages(0.0, 4, 3000, true);
    double exact = 0.0;
    for (int k = 1; k <= 4; ++k) exact += 100.0 * std::exp(0.04 * k / 4.0) / 4.0;
    for (double x : a.arith) EXPECT_NEAR(x, exact, 1e-11);
    for (double g : a.geo) EXPECT_NEAR(g, 100.0 * std::exp(0.04 * 5.0 / 8.0), 1e-11);
}

}
