#include "vl/spline.hpp"

#include <algorithm>
#include <stdexcept>

namespace vl {

void NotAKnotSpline::fit(std::span<const double> x, std::span<const double> y) {
    const std::size_t n = x.size();
    if (n < 4 || y.size() != n) throw std::invalid_argument("spline needs 4+ knots and values");
    x_.assign(x.begin(), x.end());
    diag_.resize(n);
    upper_.resize(n);
    rhs_.resize(n);
    c0_.resize(n - 1);
    c1_.resize(n - 1);
    c2_.resize(n - 1);
    c3_.assign(y.begin(), y.end() - 1);

    auto dx = [&](std::size_t i) { return x[i + 1] - x[i]; };
    auto slope = [&](std::size_t i) { return (y[i + 1] - y[i]) / dx(i); };

    const double d0 = x[2] - x[0];
    diag_[0] = dx(1);
    upper_[0] = d0;
    rhs_[0] = ((dx(0) + 2.0 * d0) * dx(1) * slope(0) + dx(0) * dx(0) * slope(1)) / d0;
    for (std::size_t i = 1; i + 1 < n; ++i) {
        const double lower = dx(i);
        const double m = lower / diag_[i - 1];
        diag_[i] = 2.0 * (dx(i - 1) + dx(i)) - m * upper_[i - 1];
        upper_[i] = dx(i - 1);
        rhs_[i] = 3.0 * (dx(i) * slope(i - 1) + dx(i - 1) * slope(i)) - m * rhs_[i - 1];
    }
    const double dn = x[n - 1] - x[n - 3];
    const double m = dn / diag_[n - 2];
    diag_[n - 1] = dx(n - 3) - m * upper_[n - 2];
    rhs_[n - 1] = (dx(n - 2) * dx(n - 2) * slope(n - 3) + (2.0 * dn + dx(n - 2)) * dx(n - 3) *
                   slope(n - 2)) / dn - m * rhs_[n - 2];

    auto& s = rhs_;
    s[n - 1] /= diag_[n - 1];
    for (std::size_t i = n - 1; i-- > 0;) s[i] = (s[i] - upper_[i] * s[i + 1]) / diag_[i];

    for (std::size_t i = 0; i + 1 < n; ++i) {
        const double h = dx(i), k = slope(i);
        const double t = (s[i] + s[i + 1] - 2.0 * k) / h;
        c0_[i] = t / h;
        c1_[i] = (k - s[i]) / h - t;
        c2_[i] = s[i];
    }
}

std::size_t NotAKnotSpline::interval(double x) const noexcept {
    const auto it = std::upper_bound(x_.begin() + 1, x_.end() - 1, x);
    return static_cast<std::size_t>(it - x_.begin()) - 1;
}

}
