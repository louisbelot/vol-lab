#include <gtest/gtest.h>

#include <cmath>
#include <numbers>
#include <stdexcept>

#include "vl/pde.hpp"

namespace {

double Phi(double x) { return 0.5 * std::erfc(-x / std::sqrt(2.0)); }

double black_scholes(double S, double K, double T, double r, double sigma, double q, bool call) {
    const double sd = sigma * std::sqrt(T);
    const double d1 = (std::log(S / K) + (r - q) * T) / sd + 0.5 * sd;
    const double d2 = d1 - sd;
    const double w = call ? 1.0 : -1.0;
    return w * (S * std::exp(-q * T) * Phi(w * d1) - K * std::exp(-r * T) * Phi(w * d2));
}

vl::PDEGrid grid(int nx, int nt, int rannacher = 4) {
    vl::PDEGrid g;
    g.nx = nx;
    g.nt = nt;
    g.rannacher = rannacher;
    return g;
}

class European : public testing::TestWithParam<bool> {};

TEST_P(European, MatchesBlackScholes) {
    const bool call = GetParam();
    const double S = 100.0, K = 110.0, T = 0.5, r = 0.03, sigma = 0.3, q = 0.01;
    const auto res = vl::pde_price(S, K, T, r, sigma, q, call, false);
    const double sd = sigma * std::sqrt(T);
    const double d1 = (std::log(S / K) + (r - q) * T) / sd + 0.5 * sd;
    const double pdf = std::exp(-0.5 * d1 * d1) / std::sqrt(2.0 * std::numbers::pi);
    const double delta = std::exp(-q * T) * (call ? Phi(d1) : Phi(d1) - 1.0);
    const double gamma = std::exp(-q * T) * pdf / (S * sd);
    EXPECT_NEAR(res.price, black_scholes(S, K, T, r, sigma, q, call), 2e-4);
    EXPECT_NEAR(res.delta, delta, 5e-5);
    EXPECT_NEAR(res.gamma, gamma, 1e-6);
}

TEST_P(European, ConvergesAtSecondOrder) {
    const bool call = GetParam();
    const double exact = black_scholes(100.0, 95.0, 1.0, 0.04, 0.25, 0.0, call);
    double err[2];
    for (int i = 0; i < 2; ++i) {
        const int n = 100 << i;
        err[i] = std::fabs(vl::pde_price(100.0, 95.0, 1.0, 0.04, 0.25, 0.0, call, false,
                                         grid(n, n)).price - exact);
    }
    EXPECT_GT(err[0] / err[1], 3.0);
    EXPECT_LT(err[0] / err[1], 5.5);
}

INSTANTIATE_TEST_SUITE_P(Kinds, European, testing::Bool());

TEST(American, PutMatchesHull) {
    const auto res = vl::pde_price(50.0, 50.0, 5.0 / 12.0, 0.1, 0.4, 0.0, false, true,
                                   grid(800, 800));
    EXPECT_NEAR(res.price, 4.284171585833409, 1e-4);
    EXPECT_GT(res.price, black_scholes(50.0, 50.0, 5.0 / 12.0, 0.1, 0.4, 0.0, false) + 0.2);
}

TEST(American, CallWithoutDividendsIsEuropean) {
    const auto am = vl::pde_price(100.0, 105.0, 1.0, 0.05, 0.2, 0.0, true, true);
    const auto eu = vl::pde_price(100.0, 105.0, 1.0, 0.05, 0.2, 0.0, true, false);
    EXPECT_NEAR(am.price, eu.price, 1e-10);
    EXPECT_NEAR(am.delta, eu.delta, 1e-10);
}

TEST(American, CallWithDividendsIsWorthMore) {
    const auto am = vl::pde_price(100.0, 90.0, 1.0, 0.02, 0.2, 0.08, true, true);
    const auto eu = vl::pde_price(100.0, 90.0, 1.0, 0.02, 0.2, 0.08, true, false);
    EXPECT_GT(am.price, eu.price + 0.1);
    EXPECT_GE(am.price, 10.0);
}

TEST(PDE, RejectsBadInput) {
    EXPECT_THROW(vl::pde_price(100, 100, 1, 0, 0.2, 0, true, false, grid(400, 200, 3)),
                 std::invalid_argument);
    EXPECT_THROW(vl::pde_price(100, 100, 0, 0, 0.2, 0, true, false), std::invalid_argument);
    EXPECT_THROW(vl::pde_price(100, 100, 1, 0, 0.2, 0, true, false, grid(2, 200)),
                 std::invalid_argument);
}

}
