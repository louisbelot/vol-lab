#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace vl {

class NotAKnotSpline {
public:
    NotAKnotSpline() = default;
    NotAKnotSpline(std::span<const double> x, std::span<const double> y) { fit(x, y); }

    void fit(std::span<const double> x, std::span<const double> y);

    std::size_t interval(double x) const noexcept;
    double eval(double x, std::size_t i) const noexcept {
        const double u = x - x_[i];
        return ((c0_[i] * u + c1_[i]) * u + c2_[i]) * u + c3_[i];
    }
    double operator()(double x) const noexcept { return eval(x, interval(x)); }

    std::span<const double> knots() const noexcept { return x_; }

private:
    std::vector<double> x_, c0_, c1_, c2_, c3_;
    std::vector<double> diag_, upper_, rhs_;
};

}
