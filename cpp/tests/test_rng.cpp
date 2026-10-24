#include <gtest/gtest.h>

#include <cmath>
#include <vector>

#include "vl/normal.hpp"
#include "vl/rng.hpp"

namespace {

using vl::Xoshiro256;
using Bits = Xoshiro256::State;
using Columns = std::vector<Bits>;

Bits mul(const Columns& M, const Bits& v) {
    Bits out{};
    for (int j = 0; j < 256; ++j)
        if (v[j / 64] >> (j % 64) & 1)
            for (int w = 0; w < 4; ++w) out[w] ^= M[j][w];
    return out;
}

double Phi(double x) { return 0.5 * std::erfc(-x / std::sqrt(2.0)); }

TEST(Xoshiro, MatchesReferenceOutput) {
    Xoshiro256 g(Bits{1, 2, 3, 4});
    const std::vector<std::uint64_t> expected{11520, 0, 1509978240, 1215971899390074240ULL,
                                              1216172134540287360ULL, 607988272756665600ULL};
    for (auto e : expected) EXPECT_EQ(g(), e);
}

TEST(Xoshiro, JumpIsTwoToThe128Steps) {
    Columns M(256);
    for (int j = 0; j < 256; ++j) {
        Bits e{};
        e[j / 64] = 1ULL << (j % 64);
        Xoshiro256 g(e);
        g();
        M[j] = g.state();
    }
    for (int k = 0; k < 128; ++k) {
        Columns sq(256);
        for (int j = 0; j < 256; ++j) sq[j] = mul(M, M[j]);
        M = std::move(sq);
    }
    Xoshiro256 g(42);
    const Bits expected = mul(M, g.state());
    g.jump();
    EXPECT_EQ(g.state(), expected);
}

TEST(Xoshiro, StreamsAreSuccessiveJumps) {
    const auto five = vl::streams(7, 5);
    const auto three = vl::streams(7, 3);
    Xoshiro256 g(7);
    for (std::size_t i = 0; i < 5; ++i) {
        EXPECT_EQ(five[i], g);
        if (i < 3) {
            EXPECT_EQ(three[i], g);
        }
        g.jump();
    }
}

TEST(Xoshiro, UniformsAreOpenAndFlat) {
    Xoshiro256 g(3);
    const int n = 1'000'000;
    double s = 0.0, s2 = 0.0;
    for (int i = 0; i < n; ++i) {
        const double u = g.uniform();
        ASSERT_GT(u, 0.0);
        ASSERT_LT(u, 1.0);
        s += u;
        s2 += u * u;
    }
    const double mean = s / n, var = s2 / n - mean * mean;
    EXPECT_NEAR(mean, 0.5, 4.0 * std::sqrt(1.0 / 12.0 / n));
    EXPECT_NEAR(var, 1.0 / 12.0, 1e-3);
}

TEST(Ndtri, KnownValues) {
    EXPECT_EQ(vl::ndtri(0.5), 0.0);
    EXPECT_NEAR(vl::ndtri(0.975), 1.959963984540054, 1e-15);
    EXPECT_NEAR(vl::ndtri(0.001), -3.090232306167813, 1e-14);
    EXPECT_NEAR(vl::ndtri(1e-10), -6.361340902404056, 1e-13);
    EXPECT_EQ(vl::ndtri(0.0), -HUGE_VAL);
    EXPECT_EQ(vl::ndtri(1.0), HUGE_VAL);
    EXPECT_TRUE(std::isnan(vl::ndtri(-0.1)));
    EXPECT_TRUE(std::isnan(vl::ndtri(1.5)));
    EXPECT_TRUE(std::isnan(vl::ndtri(NAN)));
}

TEST(Ndtri, InvertsTheLowerTail) {
    for (double lp = -300.0; lp < std::log10(0.5); lp += 0.25) {
        const double p = std::pow(10.0, lp);
        const double z = vl::ndtri(p);
        EXPECT_NEAR(Phi(z) / p, 1.0, 1e-15 * (1.0 + z * z)) << "p = " << p;
    }
}

TEST(Ndtri, IsExactlyAntisymmetric) {
    for (double p = 0.5; p < 1.0; p += 0.0137) EXPECT_EQ(vl::ndtri(p), -vl::ndtri(1.0 - p));
}

}
