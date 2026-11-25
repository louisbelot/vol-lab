#include <gtest/gtest.h>

#include <cmath>
#include <numbers>
#include <random>
#include <stdexcept>
#include <vector>

#include "vl/fft.hpp"

namespace {

std::vector<double> direct(const std::vector<double>& g, const std::vector<double>& x) {
    std::vector<double> y(x.size(), 0.0);
    for (std::size_t t = 0; t < x.size(); ++t)
        for (std::size_t j = 0; j <= t && t - j < g.size(); ++j) y[t] += g[t - j] * x[j];
    return y;
}

std::vector<double> noise(std::size_t n, unsigned seed) {
    std::mt19937_64 gen(seed);
    std::normal_distribution<double> z;
    std::vector<double> x(n);
    for (auto& v : x) v = z(gen);
    return x;
}

}

TEST(Fft, MatchesTheDefinition) {
    const std::size_t n = 16;
    const auto re = noise(n, 1), im = noise(n, 2);
    std::vector<vl::cplx> a(n);
    for (std::size_t t = 0; t < n; ++t) a[t] = {re[t], im[t]};
    const auto x = a;
    vl::Fft(n).forward(a);
    for (std::size_t f = 0; f < n; ++f) {
        vl::cplx want{};
        for (std::size_t t = 0; t < n; ++t)
            want += x[t] * std::polar(1.0, -2.0 * std::numbers::pi * double(f * t) / double(n));
        EXPECT_NEAR(a[f].real(), want.real(), 1e-12);
        EXPECT_NEAR(a[f].imag(), want.imag(), 1e-12);
    }
}

TEST(Fft, InverseUndoesForward) {
    const std::size_t n = 1024;
    const auto re = noise(n, 3);
    std::vector<vl::cplx> a(re.begin(), re.end());
    const vl::Fft fft(n);
    fft.forward(a);
    fft.inverse(a);
    for (std::size_t t = 0; t < n; ++t) {
        EXPECT_NEAR(a[t].real(), re[t], 1e-13);
        EXPECT_NEAR(a[t].imag(), 0.0, 1e-13);
    }
}

TEST(Fft, RejectsSizesThatAreNotPowersOfTwo) {
    EXPECT_THROW(vl::Fft(12), std::invalid_argument);
    EXPECT_THROW(vl::Fft(1), std::invalid_argument);
}

constexpr std::size_t kL = 8;

class Lanes : public ::testing::TestWithParam<std::size_t> {};

TEST_P(Lanes, MatchesTheDirectSumOnEveryLaneForBothKernels) {
    const std::size_t n = GetParam();
    std::vector<double> g0(n + 1, 0.0), g1 = noise(n + 1, 7);
    for (std::size_t k = 2; k <= n; ++k) g0[k] = std::pow(double(k), -0.43);
    const std::vector<std::vector<double>> ks{g0, g1};
    const vl::LaneConvolution<kL> conv(n, ks);
    const auto x = noise(n * kL, 11);
    std::vector<double> y0(n * kL), y1(n * kL), alone(n * kL);
    auto work = conv.work();
    conv.apply(x, y0, y1, work);
    const vl::LaneConvolution<kL> first(n, std::span(ks).first(1));
    auto w1 = first.work();
    first.apply(x, alone, {}, w1);
    for (std::size_t p = 0; p < kL; ++p) {
        std::vector<double> lane(n);
        for (std::size_t t = 0; t < n; ++t) lane[t] = x[t * kL + p];
        const auto want0 = direct(g0, lane), want1 = direct(g1, lane);
        for (std::size_t t = 0; t < n; ++t) {
            EXPECT_NEAR(y0[t * kL + p], want0[t], 1e-12 * (1.0 + std::fabs(want0[t])));
            EXPECT_NEAR(y1[t * kL + p], want1[t], 1e-12 * (1.0 + std::fabs(want1[t])));
            EXPECT_NEAR(alone[t * kL + p], want0[t], 1e-12 * (1.0 + std::fabs(want0[t])));
        }
    }
}

INSTANTIATE_TEST_SUITE_P(Lengths, Lanes, ::testing::Values(1, 2, 37, 64, 300));

TEST(Lanes, RejectsBadKernelsAndShortBuffers) {
    const std::vector<std::vector<double>> three(3, std::vector<double>(9, 1.0));
    EXPECT_THROW(vl::LaneConvolution<kL>(8, three), std::invalid_argument);
    const vl::LaneConvolution<kL> conv(8, std::span(three).first(1));
    std::vector<double> x(8 * kL), y(8 * kL), shorter(8 * kL - 1);
    auto work = conv.work();
    EXPECT_THROW(conv.apply(shorter, y, {}, work), std::invalid_argument);
    EXPECT_THROW(conv.apply(x, y, shorter, work), std::invalid_argument);
    auto none = vl::LaneConvolution<kL>::Work{};
    EXPECT_THROW(conv.apply(x, y, {}, none), std::invalid_argument);
}
