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
              const std::vector<double>& K, std::size_t n, std::size_t row = 0) {
    const std::size_t ng = K.size() * vl::greek_inputs(theta.size());
    Second s{{std::vector<double>(K.size()), std::vector<double>(K.size()),
              std::vector<double>(ng), std::vector<double>(ng)},
             std::vector<double>(ng),
             std::vector<double>(ng)};
    vl::heston_qe_greeks({p[1], p[2], p[3], p[4], theta}, p[0], 1.0, opts(32), K,
                         {mode, true, 1e-6, row}, 11, 4, n,
                         {s.r.price, s.r.price_se, s.r.grad, s.r.grad_se, s.h, s.h_se});
    return s;
}

const std::array<double, 5> kSoft{100.0, 0.04, 1.5, 0.25, -0.7};
const std::vector<double> kStrikes{80.0, 100.0, 120.0};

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
    std::vector<Second> rows;
    for (std::size_t q = 0; q < 7; ++q)
        rows.push_back(second(vl::Sens::aad, p, theta, kStrikes, 4000, q));
    for (std::size_t j = 0; j < kStrikes.size(); ++j)
        for (std::size_t q = 0; q < 7; ++q)
            for (std::size_t i = 0; i < q; ++i) {
                const double a = rows[q].h[j * 7 + i], b = rows[i].h[j * 7 + q];
                EXPECT_NEAR(a, b, 1e-9 * (1.0 + std::fabs(a))) << j << " " << q << " " << i;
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
    EXPECT_THROW(second(vl::Sens::preacc, kSoft, {0.05}, kStrikes, 100, 1), std::invalid_argument);
}

}
