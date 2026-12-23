#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "vl/lifted.hpp"

namespace {

std::array<double, 5> besq_moments(double x, double z) {
    return {1.0, x, x * x + x * z, x * x * x + 3 * x * x * z + 1.5 * x * z * z,
            std::pow(x, 4) + 6 * std::pow(x, 3) * z + 9 * x * x * z * z + 3 * x * z * z * z};
}

struct Heston {
    double v0 = 0.04, lam = 1.5, theta = 0.05, nu = 0.6, rho = -0.7;
    std::vector<double> c{1.0}, x{0.0}, flow, shift;

    explicit Heston(double h) {
        const double e = std::exp(-lam * h);
        flow = {e};
        shift = {(theta - v0) * (1 - e)};
    }

    vl::LiftedHeston model() const { return {v0, lam, theta, nu, rho, c, x, flow, shift}; }
};

struct Paths {
    std::vector<double> x, lo, hi, v;

    explicit Paths(std::size_t n) : x(n), lo(n), hi(n), v(n) {}
    vl::Monitored out() { return {x, lo, hi, v}; }
};

double mean(const std::vector<double>& a) {
    return std::accumulate(a.begin(), a.end(), 0.0) / static_cast<double>(a.size());
}

double sd(const std::vector<double>& a) {
    const double m = mean(a);
    double s = 0.0;
    for (double v : a) s += (v - m) * (v - m);
    return std::sqrt(s / static_cast<double>(a.size() - 1));
}

}

TEST(ThreePoint, MatchesBesqMomentsToFourth) {
    for (double x : {0.0, 1e-6, 0.02, 0.3}) {
        const double z = 0.01;
        const vl::ThreePoint t = vl::three_point(x, z);
        const auto want = besq_moments(x, z);
        for (int k = 0; k < 5; ++k) {
            double got = 0.0;
            for (int i = 0; i < 3; ++i) got += t.p[i] * std::pow(t.y[i], k);
            EXPECT_NEAR(got, want[k], 1e-15 + 1e-12 * want[k]) << "x " << x << " k " << k;
        }
        EXPECT_GE(*std::min_element(t.y.begin(), t.y.end()), 0.0);
        EXPECT_GE(*std::min_element(t.p.begin(), t.p.end()), 0.0);
    }
}

TEST(ThreePoint, AbsorbsAtZero) {
    for (int i = 1; i <= 2000; ++i) {
        const vl::ThreePoint t = vl::three_point(0.0, i * 0.00037);
        EXPECT_EQ(t.y[0], 0.0);
        EXPECT_EQ(t.p[1], 0.0);
        EXPECT_EQ(t.p[2], 0.0);
        EXPECT_EQ(t.draw(0.999), 0.0);
    }
}

TEST(LiftedWeak, HestonLimitKeepsMeanAndPositivity) {
    const double T = 1.0;
    const int n = 8;
    const Heston h(0.5 * T / n);
    const std::size_t paths = 400'000;
    Paths r(paths);
    vl::lifted_weak(h.model(), T, n, 1, 11, 0, paths, r.out());
    const double ev = h.theta + (h.v0 - h.theta) * std::exp(-h.lam * T);
    EXPECT_NEAR(mean(r.v), ev, 3 * sd(r.v) / std::sqrt(paths));
    EXPECT_GE(*std::min_element(r.v.begin(), r.v.end()), 0.0);
    std::vector<double> s(paths);
    std::transform(r.x.begin(), r.x.end(), s.begin(), [](double x) { return std::exp(x); });
    EXPECT_NEAR(mean(s), 1.0, 3 * sd(s) / std::sqrt(paths));
    for (std::size_t p = 0; p < paths; ++p) {
        ASSERT_LE(r.lo[p], std::min(0.0, r.x[p]));
        ASSERT_GE(r.hi[p], std::max(0.0, r.x[p]));
    }
}

TEST(LiftedWeak, SameNumbersOnAnyThreadCount) {
    const Heston h(0.05);
    Paths a(10'000), b(10'000);
    vl::lifted_weak(h.model(), 1.0, 10, 2, 5, 1, 10'000, a.out());
    vl::lifted_weak(h.model(), 1.0, 10, 2, 5, 4, 10'000, b.out());
    EXPECT_EQ(a.x, b.x);
    EXPECT_EQ(a.lo, b.lo);
    EXPECT_EQ(a.v, b.v);
}

TEST(LiftedWeak, CoarserMonitoringSeesNarrowerRange) {
    const Heston h(0.025);
    Paths daily(20'000), weekly(20'000);
    vl::lifted_weak(h.model(), 1.0, 20, 1, 3, 0, 20'000, daily.out());
    vl::lifted_weak(h.model(), 1.0, 20, 5, 3, 0, 20'000, weekly.out());
    EXPECT_EQ(daily.x, weekly.x);
    for (std::size_t p = 0; p < 20'000; ++p) {
        ASSERT_LE(daily.lo[p], weekly.lo[p]);
        ASSERT_GE(daily.hi[p], weekly.hi[p]);
    }
}

TEST(LiftedWeak, RejectsBadInput) {
    Heston h(0.05);
    Paths r(10);
    EXPECT_THROW(vl::lifted_weak(h.model(), 1.0, 10, 3, 1, 1, 10, r.out()), std::invalid_argument);
    EXPECT_THROW(vl::lifted_weak(h.model(), 1.0, 10, 1, 1, 1, 9, r.out()), std::invalid_argument);
    h.nu = 0.0;
    EXPECT_THROW(vl::lifted_weak(h.model(), 1.0, 10, 1, 1, 1, 10, r.out()), std::invalid_argument);
}
