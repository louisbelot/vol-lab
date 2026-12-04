#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <vector>

#include "vl/divlattice.hpp"

namespace {

double Phi(double x) { return 0.5 * std::erfc(-x / std::sqrt(2.0)); }

double black_scholes(double S, double K, double T, double r, double sigma, double q, bool call) {
    const double sd = sigma * std::sqrt(T);
    const double d1 = (std::log(S / K) + (r - q) * T) / sd + 0.5 * sd;
    const double w = call ? 1.0 : -1.0;
    return w * (S * std::exp(-q * T) * Phi(w * d1) - K * std::exp(-r * T) * Phi(w * (d1 - sd)));
}

const std::vector<double> none;
const std::vector<double> paper_t{1.0, 2.0, 3.0}, paper_D{2.0, 2.0, 2.0};
const std::vector<double> quarterly_t{0.02, 0.31, 0.52}, quarterly_D{1.03, 1.03, 1.03};

vl::DividendOption option(double S, double T, double r, double q, bool call,
                          const std::vector<double>& t, const std::vector<double>& D,
                          vl::Exercise style, int n) {
    vl::DividendOption o{S, T, r, q, call, t, D};
    o.style = style;
    o.n = n;
    return o;
}

TEST(DividendLattice, EuropeanWithoutDividendsConvergesToBlackScholes) {
    for (bool call : {true, false}) {
        const double ref = black_scholes(100.0, 105.0, 1.0, 0.05, 0.3, 0.02, call);
        double prev = 1.0;
        for (int n : {100, 400, 1600}) {
            const vl::DividendLattice lat(
                option(100.0, 1.0, 0.05, 0.02, call, none, none, vl::Exercise::european, n));
            const double err = std::abs(lat.price(105.0, 0.3) - ref);
            EXPECT_LT(err, prev);
            prev = err;
        }
        EXPECT_LT(prev, 2e-4);
    }
}

TEST(DividendLattice, EuropeanSatisfiesParityWithCashDividends) {
    const double S = 165.0, T = 0.6, r = 0.04, q = 0.007;
    double pv = 0.0;
    for (std::size_t k = 0; k < quarterly_t.size(); ++k)
        pv += quarterly_D[k] * std::exp(-(r - q) * quarterly_t[k]);
    const auto call =
        option(S, T, r, q, true, quarterly_t, quarterly_D, vl::Exercise::european, 800);
    auto put = call;
    put.call = false;
    for (double K : {140.0, 165.0, 190.0}) {
        const double lhs = vl::DividendLattice(call).price(K, 0.3) -
                           vl::DividendLattice(put).price(K, 0.3);
        const double rhs = (S - pv) * std::exp(-q * T) - K * std::exp(-r * T);
        EXPECT_NEAR(lhs, rhs, 2e-3) << K;
    }
}

TEST(DividendLattice, PaperBenchmarkAmericanCalls) {
    const vl::DividendLattice lat80(
        option(80.0, 3.0, 0.05, 0.0, true, paper_t, paper_D, vl::Exercise::american, 400));
    const vl::DividendLattice lat100(
        option(100.0, 3.0, 0.05, 0.0, true, paper_t, paper_D, vl::Exercise::american, 400));
    const vl::DividendLattice lat120(
        option(120.0, 3.0, 0.05, 0.0, true, paper_t, paper_D, vl::Exercise::american, 400));
    EXPECT_NEAR(lat80.price(100.0, 0.2), 7.180, 1.5e-3);
    EXPECT_NEAR(lat100.price(100.0, 0.2), 18.526, 1.5e-3);
    EXPECT_NEAR(lat120.price(100.0, 0.2), 34.033, 1.5e-3);
}

TEST(DividendLattice, CallWithoutDividendsIsNeverExercised) {
    const auto o = option(100.0, 1.0, 0.05, 0.0, true, none, none, vl::Exercise::american, 300);
    auto e = o;
    e.style = vl::Exercise::european;
    for (double K : {80.0, 100.0, 130.0})
        EXPECT_NEAR(vl::DividendLattice(o).price(K, 0.25), vl::DividendLattice(e).price(K, 0.25),
                    1e-10);
}

TEST(DividendLattice, BermudanCallWithAnExDateIsAmerican) {
    const std::vector<double> t{0.5}, D{5.0}, dates{0.25, 0.5, 0.75};
    for (bool call : {true, false}) {
        auto o = option(100.0, 1.0, 0.05, 0.0, call, t, D, vl::Exercise::european, 400);
        const double euro = vl::DividendLattice(o).price(100.0, 0.3);
        o.style = vl::Exercise::american;
        const double amer = vl::DividendLattice(o).price(100.0, 0.3);
        o.style = vl::Exercise::bermudan;
        o.exercise_times = dates;
        const double berm = vl::DividendLattice(o).price(100.0, 0.3);
        EXPECT_LT(euro, berm);
        if (call)
            EXPECT_NEAR(berm, amer, 1e-9);
        else
            EXPECT_LT(berm, amer - 0.01);
    }
}

TEST(DividendLattice, AmericanAboveIntrinsicAndEuropean) {
    for (bool call : {true, false}) {
        auto o = option(165.0, 0.6, 0.04, 0.007, call, quarterly_t, quarterly_D,
                        vl::Exercise::american, 200);
        const vl::DividendLattice amer(o);
        o.style = vl::Exercise::european;
        const vl::DividendLattice euro(o);
        for (double K = 120.0; K <= 210.0; K += 5.0) {
            const double a = amer.price(K, 0.3);
            EXPECT_GE(a, euro.price(K, 0.3) - 1e-12) << K;
            EXPECT_GE(a, std::max(call ? 165.0 - K : K - 165.0, 0.0) - 1e-12) << K;
        }
    }
}

TEST(DividendLattice, BatchMatchesOneAtATime) {
    const vl::DividendLattice lat(option(165.0, 0.6, 0.04, 0.007, false, quarterly_t, quarterly_D,
                                         vl::Exercise::american, 200));
    const std::vector<double> K{140.0, 150.0, 160.0, 170.0, 180.0, 190.0};
    const std::vector<double> sigma{0.35, 0.32, 0.29, 0.27, 0.26, 0.25};
    std::vector<double> out(K.size());
    lat.price(K, sigma, out, 4);
    for (std::size_t k = 0; k < K.size(); ++k) EXPECT_EQ(out[k], lat.price(K[k], sigma[k]));
}

TEST(DividendLattice, RejectsBadInputs) {
    EXPECT_THROW(vl::DividendLattice(option(100.0, 0.0, 0.05, 0.0, true, none, none,
                                            vl::Exercise::american, 100)),
                 std::invalid_argument);
    const vl::DividendLattice lat(option(100.0, 1.0, 0.05, 0.0, true, none, none,
                                         vl::Exercise::american, 100));
    EXPECT_THROW(lat.price(100.0, 0.0), std::invalid_argument);
    const std::vector<double> K{90.0, 100.0, 110.0, 120.0}, sigma{0.2, 0.2, -0.1, 0.2};
    std::vector<double> out(K.size());
    EXPECT_THROW(lat.price(K, sigma, out, 4), std::invalid_argument);
}

}
