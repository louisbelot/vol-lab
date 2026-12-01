#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "vl/greeks.hpp"
#include "vl/mc.hpp"
#include "vl/qe.hpp"

namespace {

struct Result {
    std::vector<double> price, price_se, grad, grad_se;
};

vl::QEOptions opts(int n_steps) {
    vl::QEOptions o;
    o.n_steps = n_steps;
    return o;
}

Result run(const std::vector<double>& theta, const std::vector<double>& K, vl::Sens mode,
           std::size_t n, int n_steps = 32, unsigned threads = 4, double bump = 1e-5,
           double xi = 0.9, bool mixed = false) {
    const std::size_t n_in = vl::greek_inputs(theta.size());
    Result r{std::vector<double>(K.size()), std::vector<double>(K.size()),
             std::vector<double>(K.size() * n_in), std::vector<double>(K.size() * n_in)};
    vl::heston_qe_greeks({0.04, 1.5, xi, -0.7, theta}, 100.0, 1.0, opts(n_steps), K,
                         {mode, mixed, bump}, 11, threads, n,
                         {r.price, r.price_se, r.grad, r.grad_se});
    return r;
}

const std::vector<double> kK{0.0, 80.0, 100.0, 120.0};

TEST(Greeks, PriceModeReproducesTheSimulator) {
    const std::size_t n = 5000;
    std::vector<double> S(n), v(n);
    vl::heston_qe({0.04, 1.5, 0.05, 0.9, -0.7}, 100.0, 1.0, opts(32), 11, 3, S, v);
    const auto r = run({0.05}, kK, vl::Sens::price, n);
    for (std::size_t j = 0; j < kK.size(); ++j) {
        double s = 0.0;
        for (double x : S) s += std::max(x - kK[j], 0.0);
        EXPECT_NEAR(r.price[j], s / n, 1e-12 * s / n);
    }
    EXPECT_TRUE(std::all_of(r.grad.begin(), r.grad.end(), [](double g) { return g == 0.0; }));
}

TEST(Greeks, PricesMatchAcrossModes) {
    const auto p = run({0.05}, kK, vl::Sens::price, 3000);
    for (auto mode : {vl::Sens::aad, vl::Sens::forward, vl::Sens::bump, vl::Sens::preacc}) {
        const auto r = run({0.05}, kK, mode, 3000);
        for (std::size_t j = 0; j < kK.size(); ++j)
            EXPECT_NEAR(r.price[j], p.price[j], 1e-11 * p.price[j]);
    }
}

TEST(Greeks, AdjointEqualsForwardMode) {
    const std::vector<double> theta{0.03, 0.05, 0.04, 0.06, 0.05, 0.02, 0.07, 0.04, 0.05, 0.03};
    const auto a = run(theta, kK, vl::Sens::aad, 4000, 40);
    const auto f = run(theta, kK, vl::Sens::forward, 4000, 40, 2);
    ASSERT_EQ(a.grad.size(), kK.size() * 15);
    for (std::size_t i = 0; i < a.grad.size(); ++i) {
        EXPECT_NEAR(a.grad[i], f.grad[i], 1e-11 * (1.0 + std::fabs(a.grad[i])));
        EXPECT_NEAR(a.grad_se[i], f.grad_se[i], 1e-9 * (1.0 + a.grad_se[i]));
    }
}

TEST(Greeks, PreaccumulatedStepsMatchTheFullTape) {
    const std::vector<double> theta{0.03, 0.05, 0.04, 0.06, 0.05, 0.02, 0.07, 0.04, 0.05, 0.03};
    const auto a = run(theta, kK, vl::Sens::aad, 4000, 40);
    const auto p = run(theta, kK, vl::Sens::preacc, 4000, 40);
    for (std::size_t j = 0; j < kK.size(); ++j)
        EXPECT_NEAR(p.price[j], a.price[j], 1e-12 * (1.0 + a.price[j]));
    for (std::size_t i = 0; i < a.grad.size(); ++i) {
        EXPECT_NEAR(p.grad[i], a.grad[i], 1e-11 * (1.0 + std::fabs(a.grad[i])));
        EXPECT_NEAR(p.grad_se[i], a.grad_se[i], 1e-9 * (1.0 + a.grad_se[i]));
    }
}

TEST(Greeks, AdjointMatchesBumpWithoutBranchSwitches) {
    const std::vector<double> K{0.0, 90.0, 100.0, 110.0};
    const auto a = run({0.05}, K, vl::Sens::aad, 20000, 32, 4, 1e-6, 0.25);
    const auto b = run({0.05}, K, vl::Sens::bump, 20000, 32, 4, 1e-6, 0.25);
    for (std::size_t i = 0; i < a.grad.size(); ++i)
        EXPECT_NEAR(a.grad[i], b.grad[i], 1e-3 * (1.0 + std::fabs(a.grad[i]))) << i;
}

TEST(Greeks, ForwardIsAMartingaleInEveryParameter) {
    const auto r = run({0.05}, {0.0}, vl::Sens::aad, 200000);
    EXPECT_NEAR(r.price[0], 100.0, 4.0 * r.price_se[0]);
    EXPECT_NEAR(r.grad[0], 1.0, 4.0 * r.grad_se[0]);
    for (std::size_t i = 1; i < r.grad.size(); ++i)
        EXPECT_NEAR(r.grad[i], 0.0, 4.0 * r.grad_se[i]) << i;
}

TEST(Greeks, BucketsSumToTheFlatTheta) {
    const auto flat = run({0.05}, kK, vl::Sens::aad, 3000);
    const auto split = run({0.05, 0.05, 0.05, 0.05}, kK, vl::Sens::aad, 3000);
    for (std::size_t j = 0; j < kK.size(); ++j) {
        EXPECT_DOUBLE_EQ(split.price[j], flat.price[j]);
        for (std::size_t i = 0; i < 5; ++i)
            EXPECT_NEAR(split.grad[j * 9 + i], flat.grad[j * 6 + i],
                        1e-12 * (1.0 + std::fabs(flat.grad[j * 6 + i])));
        double s = 0.0;
        for (std::size_t i = 5; i < 9; ++i) s += split.grad[j * 9 + i];
        EXPECT_NEAR(s, flat.grad[j * 6 + 5], 1e-10 * (1.0 + std::fabs(s)));
    }
}

TEST(Greeks, ThreadCountDoesNotChangeTheResult) {
    const auto one = run({0.04, 0.06}, kK, vl::Sens::aad, 5000, 32, 1);
    const auto many = run({0.04, 0.06}, kK, vl::Sens::aad, 5000, 32, 8);
    EXPECT_EQ(one.price, many.price);
    EXPECT_EQ(one.grad, many.grad);
}

TEST(Greeks, RejectsBadInput) {
    EXPECT_THROW(run({0.04, 0.05, 0.06}, kK, vl::Sens::aad, 100, 32), std::invalid_argument);
    EXPECT_THROW(run({-0.01}, kK, vl::Sens::aad, 100), std::invalid_argument);
    EXPECT_THROW(run({0.04}, kK, vl::Sens::bump, 100, 32, 1, 0.0), std::invalid_argument);
    std::vector<double> short_out(1);
    const std::vector<double> theta{0.04};
    EXPECT_THROW(vl::heston_qe_greeks({0.04, 1.5, 0.9, -0.7, theta}, 100.0, 1.0, opts(8), kK,
                                      {vl::Sens::aad}, 1, 1, 100,
                                      {short_out, short_out, short_out, short_out}),
                 std::invalid_argument);
}

}

namespace {

Result mixed(vl::Sens mode, std::size_t n, double xi, const std::vector<double>& K = kK,
             double bump = 1e-6) {
    return run({0.05}, K, mode, n, 32, 4, bump, xi, true);
}

TEST(MixedGreeks, AdjointEqualsForwardMode) {
    const auto a = mixed(vl::Sens::aad, 4000, 0.9);
    const auto f = mixed(vl::Sens::forward, 4000, 0.9);
    for (std::size_t i = 0; i < a.grad.size(); ++i)
        EXPECT_NEAR(a.grad[i], f.grad[i], 1e-11 * (1.0 + std::fabs(a.grad[i])));
}

TEST(MixedGreeks, PreaccumulatedStepsMatchTheFullTape) {
    const auto a = mixed(vl::Sens::aad, 4000, 0.9);
    const auto p = mixed(vl::Sens::preacc, 4000, 0.9);
    for (std::size_t i = 0; i < a.grad.size(); ++i)
        EXPECT_NEAR(p.grad[i], a.grad[i], 1e-11 * (1.0 + std::fabs(a.grad[i])));
}

TEST(MixedGreeks, AdjointMatchesBumpWithoutBranchSwitches) {
    const auto a = mixed(vl::Sens::aad, 20000, 0.25);
    const auto b = mixed(vl::Sens::bump, 20000, 0.25);
    for (std::size_t i = 0; i < a.grad.size(); ++i)
        EXPECT_NEAR(a.grad[i], b.grad[i], 1e-5 * (1.0 + std::fabs(a.grad[i]))) << i;
}

TEST(MixedGreeks, ConditionalForwardIsAMartingale) {
    const auto r = mixed(vl::Sens::aad, 100000, 0.9, {0.0});
    EXPECT_NEAR(r.price[0], 100.0, 4.0 * r.price_se[0]);
    EXPECT_NEAR(r.grad[0], 1.0, 4.0 * r.grad_se[0]);
    for (std::size_t i = 1; i < r.grad.size(); ++i)
        EXPECT_NEAR(r.grad[i], 0.0, 4.0 * r.grad_se[i]) << i;
}

TEST(MixedGreeks, AgreesWithPlainAndIsTighter) {
    const std::size_t n = 100000;
    const auto plain = run({0.05}, kK, vl::Sens::aad, n);
    const auto cond = mixed(vl::Sens::aad, n, 0.9);
    for (std::size_t j = 1; j < kK.size(); ++j) {
        const double se = std::hypot(plain.price_se[j], cond.price_se[j]);
        EXPECT_NEAR(plain.price[j], cond.price[j], 4.0 * se);
        EXPECT_LT(cond.price_se[j], plain.price_se[j]);
        for (std::size_t i = 0; i < 6; ++i) {
            const std::size_t c = j * 6 + i;
            const double se = std::hypot(plain.grad_se[c], cond.grad_se[c]);
            EXPECT_NEAR(plain.grad[c], cond.grad[c], 4.0 * se);
            EXPECT_LT(cond.grad_se[c], plain.grad_se[c]) << j << " " << i;
        }
    }
}

}

namespace {

struct Second {
    Result r;
    std::vector<double> h, h_se;
};

Second second(vl::Sens mode, const std::array<double, 5>& p, const std::vector<double>& theta,
              const std::vector<double>& K, std::size_t n, std::size_t row = 0,
              bool kink = false, int n_steps = 32, double T = 1.0) {
    const std::size_t ng = K.size() * vl::greek_inputs(theta.size());
    Second s{{std::vector<double>(K.size()), std::vector<double>(K.size()),
              std::vector<double>(ng), std::vector<double>(ng)},
             std::vector<double>(ng),
             std::vector<double>(ng)};
    vl::heston_qe_greeks({p[1], p[2], p[3], p[4], theta}, p[0], T, opts(n_steps), K,
                         {mode, true, 1e-6, row, kink}, 11, 4, n,
                         {s.r.price, s.r.price_se, s.r.grad, s.r.grad_se, s.h, s.h_se});
    return s;
}

const std::array<double, 5> kSoft{100.0, 0.04, 1.5, 0.25, -0.7};
const std::vector<double> kStrikes{80.0, 100.0, 120.0};

void expect_same(const std::vector<double>& a, const std::vector<double>& b) {
    ASSERT_EQ(a.size(), b.size());
    for (std::size_t i = 0; i < a.size(); ++i) EXPECT_NEAR(a[i], b[i], 1e-14 * std::abs(b[i])) << i;
}

TEST(MixedHessian, GammaMatchesDeltaDifferences) {
    const auto s = second(vl::Sens::preacc, kSoft, {0.05}, kStrikes, 20000);
    const double h = 0.01;
    auto up = kSoft, dn = kSoft;
    up[0] += h;
    dn[0] -= h;
    const auto u = second(vl::Sens::preacc, up, {0.05}, kStrikes, 20000);
    const auto d = second(vl::Sens::preacc, dn, {0.05}, kStrikes, 20000);
    for (std::size_t j = 0; j < kStrikes.size(); ++j) {
        const std::size_t o = j * 6;
        const double fd = (u.r.grad[o] - d.r.grad[o]) / (2.0 * h);
        EXPECT_GT(s.h[o], 0.0);
        EXPECT_NEAR(s.h[o], fd, 1e-6 * (1.0 + std::fabs(fd))) << j;
    }
}

TEST(MixedHessian, CrossTermsMatchDeltaDifferences) {
    const auto s = second(vl::Sens::preacc, kSoft, {0.05}, kStrikes, 20000);
    for (std::size_t i = 1; i < 6; ++i) {
        const double h = 1e-6;
        const auto bumped = [&](double sign) {
            auto p = kSoft;
            std::vector<double> theta{0.05};
            (i < 5 ? p[i] : theta[0]) += sign * h;
            return second(vl::Sens::preacc, p, theta, kStrikes, 20000);
        };
        const auto u = bumped(1.0), d = bumped(-1.0);
        for (std::size_t j = 0; j < kStrikes.size(); ++j) {
            const double fd = (u.r.grad[j * 6] - d.r.grad[j * 6]) / (2.0 * h);
            EXPECT_NEAR(s.h[j * 6 + i], fd, 1e-5 * (1.0 + std::fabs(fd))) << i << " " << j;
        }
    }
}

TEST(MixedHessian, ModesAgree) {
    const std::vector<double> theta{0.03, 0.05, 0.04, 0.06};
    const std::array<double, 5> p{100.0, 0.04, 1.5, 0.9, -0.7};
    const auto t = second(vl::Sens::aad, p, theta, kStrikes, 4000);
    for (auto mode : {vl::Sens::preacc, vl::Sens::forward}) {
        const auto s = second(mode, p, theta, kStrikes, 4000);
        for (std::size_t i = 0; i < t.h.size(); ++i) {
            EXPECT_NEAR(s.h[i], t.h[i], 1e-11 * (1.0 + std::fabs(t.h[i])));
            EXPECT_NEAR(s.h_se[i], t.h_se[i], 1e-9 * (1.0 + t.h_se[i]));
        }
    }
}

TEST(MixedHessian, BlackScholesLimit) {
    const std::array<double, 5> p{100.0, 0.04, 1.5, 1e-3, 0.0};
    const auto s = second(vl::Sens::preacc, p, {0.04}, {100.0}, 20000);
    const double phi = std::exp(-0.005) / std::sqrt(2.0 * std::numbers::pi);
    const double dw_dv0 = -std::expm1(-1.5) / 1.5;
    EXPECT_NEAR(s.h[0], phi / 20.0, 2e-4 * phi / 20.0);
    EXPECT_NEAR(s.h[1], phi * 1.25 * dw_dv0, 2e-3 * phi);
    EXPECT_NEAR(s.h[2], 0.0, 2e-3 * phi);
    EXPECT_NEAR(s.h[5], phi * 1.25 * (1.0 - dw_dv0), 2e-3 * phi);
}

TEST(MixedHessian, ForwardHasNoGamma) {
    const auto s = second(vl::Sens::aad, {100.0, 0.04, 1.5, 0.9, -0.7}, {0.05}, {0.0}, 100000);
    EXPECT_EQ(s.h[0], 0.0);
    for (std::size_t i = 1; i < 6; ++i) EXPECT_NEAR(s.h[i], 0.0, 4.0 * s.h_se[i]) << i;
}

TEST(MixedHessian, NeedsTheMixedEstimator) {
    std::vector<double> o(6);
    const vl::GreeksOut out{std::span(o).first(1), std::span(o).first(1), o, o, o, o};
    for (auto spec : {vl::GreeksSpec{vl::Sens::aad, false}, vl::GreeksSpec{vl::Sens::bump, true},
                      vl::GreeksSpec{vl::Sens::price, true}})
        EXPECT_THROW(vl::heston_qe_greeks({0.04, 1.5, 0.9, -0.7, std::span(kStrikes).first(1)},
                                          100.0, 1.0, opts(32), std::vector<double>{100.0}, spec,
                                          1, 1, 100, out),
                     std::invalid_argument);
}


TEST(MixedHessian, RowsMatchGradientDifferences) {
    const auto base = second(vl::Sens::preacc, kSoft, {0.05}, kStrikes, 20000);
    for (std::size_t q = 1; q < 6; ++q) {
        const auto s = second(vl::Sens::aad, kSoft, {0.05}, kStrikes, 20000, q);
        const double h = 1e-6;
        const auto bumped = [&](double sign) {
            auto p = kSoft;
            std::vector<double> theta{0.05};
            (q < 5 ? p[q] : theta[0]) += sign * h;
            return second(vl::Sens::preacc, p, theta, kStrikes, 20000);
        };
        const auto u = bumped(1.0), d = bumped(-1.0);
        for (std::size_t o = 0; o < s.h.size(); ++o) {
            const double fd = (u.r.grad[o] - d.r.grad[o]) / (2.0 * h);
            EXPECT_NEAR(s.h[o], fd, 1e-5 * (1.0 + std::fabs(fd))) << q << " " << o;
        }
        for (std::size_t o = 0; o < s.r.grad.size(); ++o) {
            const double g = base.r.grad[o];
            EXPECT_NEAR(s.r.grad[o], g, 1e-11 * (1.0 + std::fabs(g)));
        }
    }
}

TEST(MixedHessian, RowsAreSymmetric) {
    const std::array<double, 5> p{100.0, 0.04, 1.5, 0.9, -0.7};
    const std::vector<double> theta{0.03, 0.06};
    for (bool kink : {false, true}) {
        std::vector<Second> rows;
        for (std::size_t q = 0; q < 7; ++q)
            rows.push_back(second(vl::Sens::aad, p, theta, kStrikes, 4000, q, kink));
        for (std::size_t j = 0; j < kStrikes.size(); ++j)
            for (std::size_t q = 0; q < 7; ++q)
                for (std::size_t i = 0; i < q; ++i) {
                    const double a = rows[q].h[j * 7 + i], b = rows[i].h[j * 7 + q];
                    EXPECT_NEAR(a, b, 1e-9 * (1.0 + std::fabs(a))) << kink << j << q << i;
                }
    }
}

TEST(MixedHessian, BlackScholesVolga) {
    const std::array<double, 5> p{100.0, 0.04, 1.5, 1e-3, 0.0};
    const auto s = second(vl::Sens::aad, p, {0.04}, {100.0}, 20000, 1);
    const double w = 0.04, phi = std::exp(-w / 8.0) / std::sqrt(2.0 * std::numbers::pi);
    const double vega = 100.0 * phi / (2.0 * std::sqrt(w));
    const double dw = -std::expm1(-1.5) / 1.5;
    const double volga = vega * (-w / 4.0 - 1.0) / (2.0 * w) * dw * dw;
    EXPECT_NEAR(s.h[1], volga, 2e-3 * std::fabs(volga));
    EXPECT_NEAR(s.h[0], phi * 1.25 * dw, 2e-3 * phi);
}

TEST(MixedHessian, RejectsBadRows) {
    EXPECT_THROW(second(vl::Sens::aad, kSoft, {0.05}, kStrikes, 100, 6), std::invalid_argument);
    EXPECT_THROW(second(vl::Sens::forward, kSoft, {0.05}, kStrikes, 100, 1), std::invalid_argument);
}

TEST(MixedHessian, PreaccumulatedRowsMatchTheTape) {
    const std::array<double, 5> p{100.0, 0.04, 1.5, 0.9, -0.7};
    const std::vector<double> theta{0.03, 0.06};
    for (bool kink : {false, true})
        for (std::size_t q = 1; q < 7; ++q) {
            const auto t = second(vl::Sens::aad, p, theta, kStrikes, 4000, q, kink);
            const auto s = second(vl::Sens::preacc, p, theta, kStrikes, 4000, q, kink);
            for (std::size_t i = 0; i < t.h.size(); ++i) {
                EXPECT_NEAR(s.h[i], t.h[i], 1e-10 * (1.0 + std::fabs(t.h[i]))) << kink << q << i;
                EXPECT_NEAR(s.r.grad[i], t.r.grad[i], 1e-11 * (1.0 + std::fabs(t.r.grad[i])));
            }
        }
}

double mixed_call(double F, double a, double b, double K) {
    const double G = F * std::exp(a + 0.5 * b), sd = std::sqrt(b);
    const double d1 = (std::log(G / K) + 0.5 * b) / sd;
    const auto N = [](double x) { return 0.5 * std::erfc(-x / std::numbers::sqrt2); };
    return G * N(d1) - K * N(d1 - sd);
}

template <class F>
double simpson(F&& f, double lo, double hi, int n) {
    const double h = (hi - lo) / n;
    double s = f(lo) + f(hi);
    for (int i = 1; i < n; ++i) s += (i % 2 ? 4.0 : 2.0) * f(lo + i * h);
    return s * h / 3.0;
}

double one_step(const std::array<double, 6>& q, double K, double T) {
    const auto [F, v0, kappa, xi, rho, theta] = q;
    const vl::QEStep<double> step(kappa, xi, rho, T, 1.5, true);
    const auto l = step.law(v0, theta);
    const auto at = [&](double vn) {
        double v = v0, dx = 0.0, w = 0.0;
        step.pinned(v, theta, vn, dx, w);
        return mixed_call(F, dx, w, K);
    };
    if (l.quadratic) {
        const double c = std::sqrt(l.b2);
        return simpson(
            [&](double z) {
                const double y = c + z;
                return at(l.a * y * y) * std::exp(-0.5 * z * z) / std::sqrt(2.0 * std::numbers::pi);
            },
            -10.0, 10.0, 40000);
    }
    const double tail = simpson([&](double s) { return at(s / l.beta) * std::exp(-s); }, 0.0, 60.0,
                                40000);
    return l.p * at(0.0) + (1.0 - l.p) * tail;
}

double one_step_slope(std::array<double, 6> q, std::size_t i, double K, double T) {
    const double h = 1e-4 * std::max(std::fabs(q[i]), 1.0);
    auto up = q, dn = q;
    up[i] += h;
    dn[i] -= h;
    return (one_step(up, K, T) - one_step(dn, K, T)) / (2.0 * h);
}

double one_step_cross(std::array<double, 6> q, std::size_t i, std::size_t j, double K, double T) {
    const double hi = 1e-4 * std::max(std::fabs(q[i]), 1.0);
    const double hj = 1e-4 * std::max(std::fabs(q[j]), 1.0);
    const auto f = [&](double si, double sj) {
        auto r = q;
        r[i] += si * hi;
        r[j] += sj * hj;
        return one_step(r, K, T);
    };
    return (f(1, 1) - f(1, -1) - f(-1, 1) + f(-1, -1)) / (4.0 * hi * hj);
}

TEST(KinkTerm, OneStepRowMatchesQuadrature) {
    const std::array<double, 5> p{100.0, 0.02, 1.5, 0.9, -0.7};
    const std::array<double, 6> q{100.0, 0.02, 1.5, 0.9, -0.7, 0.04};
    const std::vector<double> K{90.0, 100.0, 110.0};
    const double T = 0.25;
    const auto with = second(vl::Sens::aad, p, {0.04}, K, 400000, 1, true, 1, T);
    const auto without = second(vl::Sens::aad, p, {0.04}, K, 400000, 1, false, 1, T);
    for (std::size_t j = 0; j < K.size(); ++j) {
        for (std::size_t i = 0; i < 6; ++i) {
            const double ref = one_step_cross(q, 1, i, K[j], T), se = with.h_se[j * 6 + i];
            EXPECT_NEAR(with.h[j * 6 + i], ref, 4.0 * se + 1e-4 * std::fabs(ref)) << j << i;
        }
        const double ref = one_step_cross(q, 1, 1, K[j], T);
        EXPECT_GT(std::fabs(without.h[j * 6 + 1] - ref), 20.0 * without.h_se[j * 6 + 1]) << j;
    }
}

TEST(KinkTerm, VanishesWithoutTheExponentialBranch) {
    const std::array<double, 5> p{100.0, 0.04, 1.5, 0.1, -0.7};
    for (std::size_t row = 1; row < 6; ++row) {
        const auto a = second(vl::Sens::aad, p, {0.04}, kStrikes, 4000, row, false);
        const auto b = second(vl::Sens::aad, p, {0.04}, kStrikes, 4000, row, true);
        EXPECT_EQ(a.h, b.h) << row;
        EXPECT_EQ(a.h_se, b.h_se) << row;
    }
}

TEST(KinkTerm, LeavesPricesAndGradientsAlone) {
    const std::array<double, 5> p{100.0, 0.04, 1.5, 0.9, -0.7};
    const auto a = second(vl::Sens::aad, p, {0.03, 0.06}, kStrikes, 4000, 2, false);
    const auto b = second(vl::Sens::aad, p, {0.03, 0.06}, kStrikes, 4000, 2, true);
    EXPECT_EQ(a.r.price, b.r.price);
    EXPECT_EQ(a.r.grad, b.r.grad);
    EXPECT_NE(a.h, b.h);
}

struct V0 {
    std::vector<double> price, price_se, sens, sens_se;
};

V0 v0_lr(const std::array<double, 5>& p, const std::vector<double>& theta,
         const std::vector<double>& K, std::size_t n, int n_steps, double T) {
    V0 r{std::vector<double>(K.size()), std::vector<double>(K.size()),
         std::vector<double>(3 * K.size()), std::vector<double>(3 * K.size())};
    vl::heston_qe_v0({p[1], p[2], p[3], p[4], theta}, p[0], T, opts(n_steps), K, 11, 4, n,
                     {r.price, r.price_se, r.sens, r.sens_se});
    return r;
}

void expect_one_step(const std::array<double, 5>& p, double theta, double T) {
    const std::array<double, 6> q{p[0], p[1], p[2], p[3], p[4], theta};
    const std::vector<double> K{90.0, 100.0, 110.0};
    const auto r = v0_lr(p, {theta}, K, 4000000, 1, T);
    for (std::size_t j = 0; j < K.size(); ++j) {
        const std::array<double, 3> ref{one_step_slope(q, 1, K[j], T),
                                        one_step_cross(q, 1, 1, K[j], T),
                                        one_step_cross(q, 1, 0, K[j], T)};
        for (std::size_t i = 0; i < 3; ++i) {
            const double se = r.sens_se[3 * j + i];
            EXPECT_NEAR(r.sens[3 * j + i], ref[i], 4.0 * se + 1e-4 * std::fabs(ref[i])) << j << i;
        }
    }
}

TEST(V0LikelihoodRatio, ExponentialStepMatchesQuadrature) {
    expect_one_step({100.0, 0.02, 1.5, 0.9, -0.7}, 0.04, 0.25);
}

TEST(V0LikelihoodRatio, QuadraticStepMatchesQuadrature) {
    expect_one_step({100.0, 0.04, 1.5, 0.3, -0.7}, 0.05, 0.25);
}

TEST(V0LikelihoodRatio, SamePathsAsThePriceMode) {
    const std::array<double, 5> p{100.0, 0.04, 1.5, 0.9, -0.7};
    const std::vector<double> theta{0.03, 0.06};
    const auto r = v0_lr(p, theta, kStrikes, 5000, 32, 1.0);
    const auto s = run(theta, kStrikes, vl::Sens::price, 5000, 32, 4, 1e-5, 0.9, true);
    expect_same(r.price, s.price);
    expect_same(r.price_se, s.price_se);
}

TEST(V0LikelihoodRatio, AgreesWithPathwiseAboveHalfFeller) {
    const std::array<double, 5> p{100.0, 0.04, 1.5, 0.3, -0.7};
    const auto r = v0_lr(p, {0.05}, kStrikes, 200000, 32, 1.0);
    const auto s = second(vl::Sens::aad, p, {0.05}, kStrikes, 200000, 1, true);
    for (std::size_t j = 0; j < kStrikes.size(); ++j) {
        const std::size_t o = 6 * j;
        const std::array<double, 3> pw{s.r.grad[o + 1], s.h[o + 1], s.h[o]};
        const std::array<double, 3> pw_se{s.r.grad_se[o + 1], s.h_se[o + 1], s.h_se[o]};
        for (std::size_t i = 0; i < 3; ++i) {
            const double tol = 4.0 * std::hypot(r.sens_se[3 * j + i], pw_se[i]);
            EXPECT_NEAR(r.sens[3 * j + i], pw[i], tol) << j << i;
        }
    }
}

TEST(V0LikelihoodRatio, RejectsBadInput) {
    std::vector<double> o(3);
    const vl::V0Out out{std::span(o).first(1), std::span(o).first(1), o, o};
    const std::vector<double> theta{0.04}, K{100.0};
    const auto run = [&](double v0, int n_steps, const vl::V0Out& to) {
        vl::heston_qe_v0({v0, 1.5, 0.9, -0.7, theta}, 100.0, 1.0, opts(n_steps), K, 1, 1, 100, to);
    };
    EXPECT_THROW(run(-0.01, 8, out), std::invalid_argument);
    EXPECT_THROW(run(0.04, 0, out), std::invalid_argument);
    EXPECT_THROW(run(0.04, 8, {o, o, o, o}), std::invalid_argument);
    EXPECT_NO_THROW(run(0.04, 8, out));
}

void expect_lr_one_step(const std::array<double, 5>& p, double theta, double T) {
    const std::array<double, 6> q{p[0], p[1], p[2], p[3], p[4], theta};
    const std::vector<double> K{90.0, 100.0, 110.0};
    for (std::size_t row : {2, 3, 5}) {
        const auto s = second(vl::Sens::lr, p, {theta}, K, 4000000, row, false, 1, T);
        for (std::size_t j = 0; j < K.size(); ++j)
            for (std::size_t i = 0; i < 6; ++i) {
                const std::size_t o = j * 6 + i;
                const double g = one_step_slope(q, i, K[j], T);
                const double h = one_step_cross(q, row, i, K[j], T);
                EXPECT_NEAR(s.r.grad[o], g, 4.0 * s.r.grad_se[o] + 1e-4 * std::fabs(g)) << j << i;
                EXPECT_NEAR(s.h[o], h, 4.0 * s.h_se[o] + 1e-4 * std::fabs(h)) << row << j << i;
            }
    }
}

TEST(LikelihoodRatio, ExponentialStepMatchesQuadrature) {
    expect_lr_one_step({100.0, 0.02, 1.5, 0.9, -0.7}, 0.04, 0.25);
}

TEST(LikelihoodRatio, QuadraticStepMatchesQuadrature) {
    expect_lr_one_step({100.0, 0.04, 1.5, 0.3, -0.7}, 0.05, 0.25);
}

TEST(LikelihoodRatio, SamePathsAsThePriceMode) {
    const std::vector<double> theta{0.03, 0.06};
    const auto r = run(theta, kStrikes, vl::Sens::lr, 5000, 32, 4, 1e-5, 0.9, true);
    const auto s = run(theta, kStrikes, vl::Sens::price, 5000, 32, 4, 1e-5, 0.9, true);
    expect_same(r.price, s.price);
    expect_same(r.price_se, s.price_se);
}

TEST(LikelihoodRatio, AgreesWithPathwiseAboveHalfFeller) {
    const std::array<double, 5> p{100.0, 0.04, 1.5, 0.3, -0.7};
    for (std::size_t row : {2, 3, 5}) {
        const auto r = second(vl::Sens::lr, p, {0.05}, kStrikes, 200000, row);
        const auto s = second(vl::Sens::aad, p, {0.05}, kStrikes, 200000, row, true);
        for (std::size_t o = 0; o < r.h.size(); ++o) {
            const double tg = 4.0 * std::hypot(r.r.grad_se[o], s.r.grad_se[o]);
            const double th = 4.0 * std::hypot(r.h_se[o], s.h_se[o]);
            EXPECT_NEAR(r.r.grad[o], s.r.grad[o], tg) << row << o;
            EXPECT_NEAR(r.h[o], s.h[o], th) << row << o;
        }
    }
}

TEST(LikelihoodRatio, RowsAreSymmetricAndShareTheGradient) {
    const std::array<double, 5> p{100.0, 0.04, 1.5, 0.9, -0.7};
    const std::vector<double> theta{0.03, 0.06};
    const auto flat = run(theta, kStrikes, vl::Sens::lr, 4000, 32, 4, 1e-5, 0.9, true);
    std::vector<Second> rows;
    for (std::size_t q = 0; q < 7; ++q)
        rows.push_back(second(vl::Sens::lr, p, theta, kStrikes, 4000, q));
    for (std::size_t q = 0; q < 7; ++q) EXPECT_EQ(rows[q].r.grad, flat.grad) << q;
    for (std::size_t j = 0; j < kStrikes.size(); ++j)
        for (std::size_t q = 0; q < 7; ++q)
            for (std::size_t i = 0; i < q; ++i) {
                const double a = rows[q].h[j * 7 + i], b = rows[i].h[j * 7 + q];
                EXPECT_NEAR(a, b, 1e-9 * (1.0 + std::fabs(a))) << j << q << i;
            }
}

TEST(LikelihoodRatio, BucketsSumToTheFlatTheta) {
    const auto flat = run({0.05}, kStrikes, vl::Sens::lr, 4000, 32, 4, 1e-5, 0.9, true);
    const auto split = run({0.05, 0.05}, kStrikes, vl::Sens::lr, 4000, 32, 4, 1e-5, 0.9, true);
    for (std::size_t j = 0; j < kStrikes.size(); ++j) {
        const double sum = split.grad[j * 7 + 5] + split.grad[j * 7 + 6];
        EXPECT_NEAR(sum, flat.grad[j * 6 + 5], 1e-9 * (1.0 + std::fabs(sum))) << j;
        for (std::size_t i = 0; i < 5; ++i)
            EXPECT_NEAR(split.grad[j * 7 + i], flat.grad[j * 6 + i], 1e-9) << j << i;
    }
}

TEST(LikelihoodRatio, NeedsTheMixedEstimator) {
    EXPECT_THROW(run({0.05}, kStrikes, vl::Sens::lr, 1000), std::invalid_argument);
    EXPECT_NO_THROW(second(vl::Sens::lr, kSoft, {0.05}, kStrikes, 1000, 3));
}

}
