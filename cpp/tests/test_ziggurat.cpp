#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <vector>

#include "vl/normal.hpp"
#include "vl/rng.hpp"
#include "vl/ziggurat.hpp"

namespace {

double Phi(double x) { return 0.5 * std::erfc(-x / std::sqrt(2.0)); }

std::vector<double> draws(std::size_t n, std::uint64_t seed) {
    vl::Xoshiro256 g(seed);
    const auto& z = vl::ziggurat();
    std::vector<double> out(n);
    for (auto& x : out) x = z(g);
    return out;
}

TEST(Ziggurat, StripsHaveEqualArea) {
    const auto& z = vl::ziggurat();
    EXPECT_NEAR(z.top_area() / z.strip_area(), 1.0, 1e-11);
}

TEST(Ziggurat, Moments) {
    const auto x = draws(4'000'000, 1);
    const double n = static_cast<double>(x.size());
    double m1 = 0.0, m2 = 0.0, m4 = 0.0;
    for (double v : x) {
        m1 += v;
        m2 += v * v;
        m4 += v * v * v * v;
    }
    m1 /= n;
    m2 /= n;
    m4 /= n;
    EXPECT_LT(std::fabs(m1), 4.0 / std::sqrt(n));
    EXPECT_LT(std::fabs(m2 - 1.0), 4.0 * std::sqrt(2.0 / n));
    EXPECT_LT(std::fabs(m4 - 3.0), 4.0 * std::sqrt(96.0 / n));
}

TEST(Ziggurat, KolmogorovSmirnov) {
    auto x = draws(1'000'000, 2);
    std::sort(x.begin(), x.end());
    const double n = static_cast<double>(x.size());
    double D = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        const double F = Phi(x[i]);
        D = std::max({D, F - i / n, (i + 1) / n - F});
    }
    EXPECT_LT(D * std::sqrt(n), 1.63);
}

TEST(Ziggurat, EquiprobableBins) {
    const int bins = 100;
    std::vector<double> edges(bins - 1);
    for (int k = 1; k < bins; ++k) edges[k - 1] = vl::ndtri(static_cast<double>(k) / bins);
    std::vector<long> counts(bins);
    const auto x = draws(4'000'000, 3);
    for (double v : x) ++counts[std::upper_bound(edges.begin(), edges.end(), v) - edges.begin()];
    const double expected = static_cast<double>(x.size()) / bins;
    double chi2 = 0.0;
    for (long c : counts) chi2 += (c - expected) * (c - expected) / expected;
    EXPECT_LT(chi2, 99.0 + 4.0 * std::sqrt(2.0 * 99.0));
}

TEST(Ziggurat, TailMass) {
    const auto x = draws(4'000'000, 4);
    const double n = static_cast<double>(x.size());
    for (double t : {vl::Ziggurat::r, 4.5}) {
        const double p = 2.0 * Phi(-t);
        const auto k = std::count_if(x.begin(), x.end(), [t](double v) { return std::fabs(v) > t; });
        EXPECT_LT(std::fabs(k - n * p), 4.0 * std::sqrt(n * p)) << "t = " << t;
    }
}

}
