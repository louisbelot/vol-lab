#include <gtest/gtest.h>

#include <cmath>
#include <random>
#include <stdexcept>
#include <tuple>
#include <vector>

#include "vl/lsv.hpp"

namespace {

double Phi(double x) { return 0.5 * std::erfc(-x / std::sqrt(2.0)); }

double black_call(double K, double sd) {
    const double d1 = -std::log(K) / sd + 0.5 * sd;
    return Phi(d1) - K * Phi(d1 - sd);
}

struct Particles {
    std::vector<double> x, y, s;
};

Particles particles(std::size_t n, unsigned seed) {
    std::mt19937_64 g(seed);
    std::normal_distribution<double> z;
    std::uniform_real_distribution<double> u(0.002, 0.02);
    Particles p;
    for (std::size_t i = 0; i < n; ++i) {
        p.x.push_back(0.1 * z(g));
        p.y.push_back(0.04 + 0.5 * p.x.back() * p.x.back());
        p.s.push_back(u(g));
    }
    return p;
}

std::vector<double> brute(const Particles& p, double h, const vl::UniformGrid& g, bool gauss) {
    std::vector<double> out(g.n);
    for (std::size_t j = 0; j < g.n; ++j) {
        double num = 0.0, den = 0.0;
        for (std::size_t i = 0; i < p.x.size(); ++i) {
            double w;
            if (gauss) {
                const double u = (g.at(j) - p.x[i]) / p.s[i];
                w = std::exp(-0.5 * u * u) / p.s[i];
            } else {
                const double u = (p.x[i] - g.at(j)) / h;
                w = std::fabs(u) <= 1.0 ? (1.0 - u * u) * (1.0 - u * u) : 0.0;
            }
            num += w * p.y[i];
            den += w;
        }
        out[j] = den > 0.0 ? num / den : std::nan("");
    }
    return out;
}

struct Table {
    std::vector<double> t, lv;
    vl::LsvSpec spec;
};

Table flat_table(double T, int n_steps, double sigma, vl::Regression reg) {
    Table tab;
    for (int i = 0; i <= n_steps; ++i) tab.t.push_back(T * i / n_steps);
    const std::size_t nk = 21;
    tab.lv.assign(static_cast<std::size_t>(n_steps) * nk, sigma * sigma);
    tab.spec.t = tab.t;
    tab.spec.lv = {{-2.0, 2.0, nk}, tab.lv};
    tab.spec.regression = reg;
    tab.spec.smooth = reg == vl::Regression::conditional ? 0.1 : 0.0;
    return tab;
}

struct Lev {
    std::vector<double> lo, hi, values;
    std::size_t n_lv;

    Lev(std::size_t n_steps, std::size_t nl)
        : lo(n_steps), hi(n_steps), values(n_steps * nl), n_lv(nl) {}
    vl::LeverageOut out() { return {lo, hi, values}; }
    vl::LeverageIn in(const std::vector<double>& t) const { return {t, lo, hi, values, n_lv}; }
};

Lev calibrate(const vl::Heston& h, const Table& tab, std::size_t n, unsigned threads) {
    Lev lev(tab.t.size() - 1, tab.spec.n_lv);
    vl::lsv_calibrate(h, tab.spec, n, 11, threads, lev.out());
    return lev;
}

const vl::Heston kBase{0.03, 2.0, 0.035, 0.8, -0.7};

struct Price {
    double mean, se;
};

Price atm_call(const vl::Heston& h, const Table& tab, std::size_t n) {
    const Lev lev = calibrate(h, tab, 100'000, 0);
    const int ns = static_cast<int>(tab.t.size() - 1);
    std::vector<double> x(2 * n);
    vl::lsv_paths(h, lev.in(tab.t), ns, ns, 12, 0, n, x);
    double m = 0.0, m2 = 0.0;
    for (std::size_t i = n; i < 2 * n; ++i) {
        const double pay = std::max(std::exp(x[i]) - 1.0, 0.0);
        m += pay;
        m2 += pay * pay;
    }
    m /= static_cast<double>(n);
    return {m, std::sqrt((m2 / static_cast<double>(n) - m * m) / static_cast<double>(n))};
}

}

TEST(Lsv, QuarticKernelMatchesBruteForce) {
    const Particles p = particles(10'000, 1);
    const vl::UniformGrid g{-0.25, 0.3, 23};
    std::vector<double> got(g.n);
    vl::conditional_mean(p.x, p.y, {}, 0.03, g, got, 3);
    const std::vector<double> want = brute(p, 0.03, g, false);
    for (std::size_t j = 0; j < g.n; ++j) EXPECT_NEAR(got[j], want[j], 1e-13) << j;
}

TEST(Lsv, GaussianWeightsMatchBruteForce) {
    const Particles p = particles(10'000, 2);
    const vl::UniformGrid g{-0.25, 0.3, 23};
    std::vector<double> got(g.n);
    vl::conditional_mean(p.x, p.y, p.s, 0.0, g, got, 3);
    const std::vector<double> want = brute(p, 0.0, g, true);
    for (std::size_t j = 0; j < g.n; ++j) EXPECT_NEAR(got[j], want[j], 1e-13) << j;
}

TEST(Lsv, EmptyWindowIsNaN) {
    const Particles p = particles(1000, 3);
    const vl::UniformGrid g{2.0, 3.0, 3};
    std::vector<double> got(g.n);
    vl::conditional_mean(p.x, p.y, {}, 0.05, g, got, 1);
    for (double a : got) EXPECT_TRUE(std::isnan(a));
}

TEST(Lsv, GridInterpolationClamps) {
    const vl::UniformGrid g{0.0, 1.0, 3};
    const std::vector<double> f{1.0, 3.0, 2.0};
    EXPECT_DOUBLE_EQ(g.interp(f, -1.0), 1.0);
    EXPECT_DOUBLE_EQ(g.interp(f, 0.25), 2.0);
    EXPECT_DOUBLE_EQ(g.interp(f, 0.75), 2.5);
    EXPECT_DOUBLE_EQ(g.interp(f, 5.0), 2.0);
    EXPECT_DOUBLE_EQ((vl::UniformGrid{0.4, 0.4, 3}).interp(f, 0.9), 1.0);
}

class Estimators : public ::testing::TestWithParam<vl::Regression> {};

TEST_P(Estimators, DeterministicVarianceGivesExactLeverage) {
    const vl::Heston h{0.02, 3.0, 0.05, 0.0, -0.5};
    const double sigma = 0.25, T = 0.5;
    const Table tab = flat_table(T, 40, sigma, GetParam());
    const Lev lev = calibrate(h, tab, 20'000, 4);
    for (std::size_t i = 0; i < 40; ++i) {
        const double v = h.theta + (h.v0 - h.theta) * std::exp(-h.kappa * tab.t[i]);
        for (std::size_t j = 0; j < lev.n_lv; ++j)
            ASSERT_NEAR(lev.values[i * lev.n_lv + j], sigma / std::sqrt(v), 1e-12) << i;
    }
}

TEST_P(Estimators, FlatLocalVolGivesBlackScholesMarginal) {
    const double sigma = 0.2, T = 0.5;
    const Table tab = flat_table(T, 100, sigma, GetParam());
    const Lev lev = calibrate(kBase, tab, 100'000, 0);
    const std::size_t n = 200'000;
    std::vector<double> x(2 * n);
    vl::lsv_paths(kBase, lev.in(tab.t), 100, 100, 12, 0, n, x);
    const double sd = sigma * std::sqrt(T);
    for (double K : {0.85, 1.0, 1.15}) {
        double m = 0.0, m2 = 0.0;
        for (std::size_t i = n; i < 2 * n; ++i) {
            const double pay = std::max(std::exp(x[i]) - K, 0.0);
            m += pay;
            m2 += pay * pay;
        }
        m /= n;
        const double se = std::sqrt((m2 / n - m * m) / n);
        EXPECT_NEAR(m, black_call(K, sd), 4.0 * se + 5e-4) << K;
    }
}

TEST_P(Estimators, ThreadCountDoesNotChangeTheResult) {
    const Table tab = flat_table(0.25, 20, 0.2, GetParam());
    const Lev a = calibrate(kBase, tab, 30'000, 1);
    const Lev b = calibrate(kBase, tab, 30'000, 5);
    EXPECT_EQ(a.values, b.values);
    EXPECT_EQ(a.lo, b.lo);
    EXPECT_EQ(a.hi, b.hi);
}

TEST(Lsv, ConditionalNeedsAFloorWhenFellerFails) {
    Table tab = flat_table(0.5, 100, 0.2, vl::Regression::conditional);
    tab.spec.smooth = 0.0;
    const double bs = black_call(1.0, 0.2 * std::sqrt(0.5));
    const Price bad = atm_call(kBase, tab, 200'000);
    EXPECT_LT(bad.mean, bs - 10.0 * bad.se);
    const Price good = atm_call({0.03, 2.0, 0.035, 0.3, -0.7}, tab, 200'000);
    EXPECT_NEAR(good.mean, bs, 4.0 * good.se + 2e-4);
}

TEST(Lsv, WidthFloorAlsoFixesFeller) {
    Table tab = flat_table(0.5, 100, 0.2, vl::Regression::conditional);
    tab.spec.floor = vl::Floor::width;
    const Price p = atm_call(kBase, tab, 200'000);
    EXPECT_NEAR(p.mean, black_call(1.0, 0.2 * std::sqrt(0.5)), 4.0 * p.se + 2e-4);
}

TEST_P(Estimators, WatchedParticlesArePathsWithTheSameSeed) {
    const Table tab = flat_table(0.25, 24, 0.2, GetParam());
    const std::size_t n = 10'000, every = 4, rows = 24 / every + 1;
    Lev lev(24, tab.spec.n_lv);
    std::vector<double> end(n), low(n), high(n);
    vl::lsv_calibrate(kBase, tab.spec, n, 11, 3, lev.out(), {end, low, high, every});
    std::vector<double> x(rows * n);
    vl::lsv_paths(kBase, lev.in(tab.t), 24, static_cast<int>(every), 11, 2, n, x);
    for (std::size_t p = 0; p < n; ++p) {
        double lo = x[n + p], hi = x[n + p];
        for (std::size_t r = 2; r < rows; ++r) {
            lo = std::min(lo, x[r * n + p]);
            hi = std::max(hi, x[r * n + p]);
        }
        ASSERT_EQ(end[p], x[(rows - 1) * n + p]) << p;
        ASSERT_EQ(low[p], lo) << p;
        ASSERT_EQ(high[p], hi) << p;
    }
}

INSTANTIATE_TEST_SUITE_P(Lsv, Estimators,
                         ::testing::Values(vl::Regression::kernel, vl::Regression::conditional));

TEST(Lsv, FirstStepIsUnconditional) {
    const Table tab = flat_table(0.25, 10, 0.3, vl::Regression::kernel);
    const Lev lev = calibrate(kBase, tab, 1000, 1);
    EXPECT_EQ(lev.lo[0], 0.0);
    EXPECT_EQ(lev.hi[0], 0.0);
    EXPECT_NEAR(lev.values[0], 0.3 / std::sqrt(kBase.v0), 1e-12);
    EXPECT_LT(lev.lo[1], 0.0);
    EXPECT_GT(lev.hi[1], 0.0);
}

TEST(Lsv, ConstantLeverageIsExactGaussian) {
    const vl::Heston h{0.04, 1.0, 0.04, 0.0, 0.0};
    const std::vector<double> t{0.0, 0.25, 0.5, 0.75, 1.0};
    const std::vector<double> lo(4, -1.0), hi(4, 1.0), values(8, 1.0);
    const std::size_t n = 100'000;
    std::vector<double> x(3 * n);
    vl::lsv_paths(h, {t, lo, hi, values, 2}, 4, 2, 5, 0, n, x);
    for (std::size_t row = 0; row < 3; ++row) {
        double m = 0.0, m2 = 0.0;
        for (std::size_t i = row * n; i < (row + 1) * n; ++i) {
            m += x[i];
            m2 += x[i] * x[i];
        }
        m /= n;
        const double var = m2 / n - m * m, T = 0.5 * row;
        EXPECT_NEAR(m, -0.02 * T, 4.0 * std::sqrt(0.04 * T / n) + 1e-15);
        EXPECT_NEAR(var, 0.04 * T, 4.0 * 0.04 * T * std::sqrt(2.0 / n) + 1e-15);
    }
}

TEST(Lsv, RejectsBadInput) {
    Table tab = flat_table(0.25, 10, 0.2, vl::Regression::conditional);
    Lev lev(10, tab.spec.n_lv);
    EXPECT_THROW(vl::lsv_calibrate({0.03, 2.0, 0.035, 0.8, -1.0}, tab.spec, 100, 1, 1, lev.out()),
                 std::invalid_argument);
    tab.spec.lv.values = std::span(tab.lv).first(20);
    EXPECT_THROW(vl::lsv_calibrate(kBase, tab.spec, 100, 1, 1, lev.out()), std::invalid_argument);
    tab.spec.lv.values = tab.lv;
    std::vector<double> e(100), l(100), u(99);
    EXPECT_THROW(vl::lsv_calibrate(kBase, tab.spec, 100, 1, 1, lev.out(), {e, l, u, 1}),
                 std::invalid_argument);
    u.resize(100);
    EXPECT_THROW(vl::lsv_calibrate(kBase, tab.spec, 100, 1, 1, lev.out(), {e, l, u, 3}),
                 std::invalid_argument);
    tab.t[3] = tab.t[2];
    EXPECT_THROW(vl::lsv_calibrate(kBase, tab.spec, 100, 1, 1, lev.out()), std::invalid_argument);
    std::vector<double> x(4 * 10);
    const std::vector<double> t{0.0, 0.1, 0.2, 0.3};
    const std::vector<double> lo(3, 0.0), hi(3, 0.0), values(3, 1.0);
    EXPECT_THROW(vl::lsv_paths(kBase, {t, lo, hi, values, 1}, 3, 2, 1, 1, 10, x),
                 std::invalid_argument);
    EXPECT_THROW(vl::lsv_paths(kBase, {t, lo, hi, values, 1}, 4, 1, 1, 1, 10, x),
                 std::invalid_argument);
}

namespace {

struct Lift {
    std::vector<double> drift, c, decay, root;
    vl::LiftedBergomi model;

    Lift(const std::vector<double>& t, double xi, double eta, double rho)
        : c{0.6, 1.4}, decay(2), root(9, 0.0) {
        const std::vector<double> x{0.8, 25.0};
        const double dt = t[1] - t[0];
        auto gram = [&](std::size_t j, std::size_t k, double u) {
            return -std::expm1(-(x[j] + x[k]) * u) / (x[j] + x[k]);
        };
        for (double u : t) {
            double var = 0.0;
            for (std::size_t j = 0; j < 2; ++j)
                for (std::size_t k = 0; k < 2; ++k) var += c[j] * c[k] * gram(j, k, u);
            drift.push_back(xi * std::exp(-0.5 * eta * eta * var));
        }
        double C[3][3];
        C[0][0] = dt;
        for (std::size_t j = 0; j < 2; ++j) {
            decay[j] = std::exp(-x[j] * dt);
            C[0][j + 1] = C[j + 1][0] = -std::expm1(-x[j] * dt) / x[j];
            for (std::size_t k = 0; k < 2; ++k) C[j + 1][k + 1] = gram(j, k, dt);
        }
        for (std::size_t i = 0; i < 3; ++i)
            for (std::size_t j = 0; j <= i; ++j) {
                double s = C[i][j];
                for (std::size_t k = 0; k < j; ++k) s -= root[i * 3 + k] * root[j * 3 + k];
                root[i * 3 + j] = i == j ? std::sqrt(s) : s / root[j * 3 + j];
            }
        model = {drift, c, decay, root, eta, rho};
    }
};

Lev rough_calibrate(const Lift& lf, const Table& tab, std::size_t n, unsigned threads) {
    Lev lev(tab.t.size() - 1, tab.spec.n_lv);
    vl::rlsv_calibrate(lf.model, tab.spec, n, 21, threads, lev.out());
    return lev;
}

}

class RoughEstimators : public ::testing::TestWithParam<vl::Regression> {};

TEST_P(RoughEstimators, DeterministicVarianceGivesExactLeverage) {
    const Table tab = flat_table(0.5, 40, 0.2, GetParam());
    const Lift lf(tab.t, 0.04, 0.0, -0.7);
    const Lev lev = rough_calibrate(lf, tab, 20'000, 2);
    for (double L : lev.values) EXPECT_NEAR(L, 1.0, 1e-12);
}

namespace {

void rotate(std::vector<double>& root) {
    for (std::size_t i = 0; i < 3; ++i) {
        const double s = root[i * 3] + root[i * 3 + 1] + root[i * 3 + 2];
        for (std::size_t j = 0; j < 3; ++j) root[i * 3 + j] -= 2.0 * s / 3.0;
    }
}

}

class RoughRoots : public ::testing::TestWithParam<std::tuple<vl::Regression, bool>> {};

TEST_P(RoughRoots, FlatLocalVolGivesBlackScholesMarginal) {
    const double T = 0.5, sigma = 0.2;
    const auto [reg, dense] = GetParam();
    const Table tab = flat_table(T, 50, sigma, reg);
    Lift lf(tab.t, 0.03, 1.5, -0.8);
    if (dense) rotate(lf.root);
    const Lev lev = rough_calibrate(lf, tab, 100'000, 0);
    const std::size_t n = 200'000;
    std::vector<double> x(2 * n);
    vl::rlsv_paths(lf.model, lev.in(tab.t), 50, 50, 22, 0, n, x);
    const double sd = sigma * std::sqrt(T);
    double fwd = 0.0;
    for (std::size_t i = n; i < 2 * n; ++i) fwd += std::exp(x[i]);
    EXPECT_NEAR(fwd / static_cast<double>(n), 1.0, 4.0 * sd / std::sqrt(static_cast<double>(n)));
    for (double K : {0.8, 1.0, 1.2}) {
        double m = 0.0, m2 = 0.0;
        for (std::size_t i = n; i < 2 * n; ++i) {
            const double pay = std::max(std::exp(x[i]) - K, 0.0);
            m += pay;
            m2 += pay * pay;
        }
        m /= static_cast<double>(n);
        const double se = std::sqrt((m2 / static_cast<double>(n) - m * m) / static_cast<double>(n));
        EXPECT_NEAR(m, black_call(K, sd), 4.0 * se + 5e-4) << K;
    }
}

TEST_P(RoughEstimators, ThreadCountDoesNotChangeTheResult) {
    const Table tab = flat_table(0.25, 20, 0.2, GetParam());
    const Lift lf(tab.t, 0.04, 1.2, -0.6);
    const Lev a = rough_calibrate(lf, tab, 30'000, 1), b = rough_calibrate(lf, tab, 30'000, 4);
    EXPECT_EQ(a.values, b.values);
    EXPECT_EQ(a.lo, b.lo);
    EXPECT_EQ(a.hi, b.hi);
}

INSTANTIATE_TEST_SUITE_P(Rlsv, RoughEstimators,
                         ::testing::Values(vl::Regression::kernel, vl::Regression::conditional));

INSTANTIATE_TEST_SUITE_P(Rlsv, RoughRoots,
                         ::testing::Combine(::testing::Values(vl::Regression::kernel,
                                                              vl::Regression::conditional),
                                            ::testing::Bool()));

TEST(Rlsv, RejectsBadInput) {
    Table tab = flat_table(0.5, 4, 0.2, vl::Regression::kernel);
    const Lift lf(tab.t, 0.04, 1.0, -0.7);
    Lev lev(4, tab.spec.n_lv);
    vl::LiftedBergomi m = lf.model;
    m.decay = std::span(lf.decay).first(1);
    EXPECT_THROW(vl::rlsv_calibrate(m, tab.spec, 100, 1, 1, lev.out()), std::invalid_argument);
    m = lf.model;
    m.drift = std::span(lf.drift).first(4);
    EXPECT_THROW(vl::rlsv_calibrate(m, tab.spec, 100, 1, 1, lev.out()), std::invalid_argument);
    tab.t[1] = 0.1;
    EXPECT_THROW(vl::rlsv_calibrate(lf.model, tab.spec, 100, 1, 1, lev.out()),
                 std::invalid_argument);
}
