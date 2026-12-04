#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <vector>

#include "vl/spline.hpp"

namespace {

double cubic(double x) { return 0.5 - 1.5 * x + 0.75 * x * x - 0.2 * x * x * x; }

TEST(Spline, ReproducesACubicOnUnevenKnots) {
    const std::vector<double> x{0.0, 0.3, 0.35, 1.1, 1.2, 2.0, 3.7};
    std::vector<double> y;
    for (double v : x) y.push_back(cubic(v));
    const vl::NotAKnotSpline f(x, y);
    for (double v = -0.5; v <= 4.0; v += 0.01) EXPECT_NEAR(f(v), cubic(v), 1e-12) << v;
}

TEST(Spline, InterpolatesTheData) {
    const std::vector<double> x{1.0, 2.0, 2.5, 4.0, 4.1};
    const std::vector<double> y{3.0, -1.0, 0.25, 7.0, 6.5};
    const vl::NotAKnotSpline f(x, y);
    for (std::size_t i = 0; i < x.size(); ++i) EXPECT_NEAR(f(x[i]), y[i], 1e-13);
}

double max_error(int n) {
    std::vector<double> x, y;
    for (int i = 0; i <= n; ++i) {
        x.push_back(std::exp(3.0 * i / n));
        y.push_back(std::sin(x.back()));
    }
    const vl::NotAKnotSpline f(x, y);
    double err = 0.0;
    for (double v = 1.0; v <= std::exp(3.0); v += 1e-3)
        err = std::max(err, std::abs(f(v) - std::sin(v)));
    return err;
}

TEST(Spline, ErrorFallsAtFourthOrder) {
    const double ratio = max_error(200) / max_error(400);
    EXPECT_GT(ratio, 13.0);
    EXPECT_LT(ratio, 19.0);
}

TEST(Spline, IntervalIsClosedOnTheLeft) {
    const std::vector<double> x{0.0, 1.0, 2.0, 3.0, 4.0};
    const vl::NotAKnotSpline f(x, x);
    EXPECT_EQ(f.interval(-1.0), 0u);
    EXPECT_EQ(f.interval(1.0), 1u);
    EXPECT_EQ(f.interval(2.5), 2u);
    EXPECT_EQ(f.interval(4.0), 3u);
    EXPECT_EQ(f.interval(9.0), 3u);
}

TEST(Spline, NeedsFourKnots) {
    const std::vector<double> x{0.0, 1.0, 2.0};
    EXPECT_THROW(vl::NotAKnotSpline(x, x), std::invalid_argument);
}

}
