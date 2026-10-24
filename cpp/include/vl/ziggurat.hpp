#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <numbers>

#include "vl/rng.hpp"

namespace vl {

class Ziggurat {
public:
    static constexpr int N = 256;
    static constexpr double r = 3.6541528853610088;

    Ziggurat() noexcept {
        v_ = r * f(r) + std::sqrt(std::numbers::pi / 2.0) * std::erfc(r / std::numbers::sqrt2);
        x_[0] = v_ / f(r);
        x_[1] = r;
        for (int i = 1; i < N - 1; ++i) x_[i + 1] = std::sqrt(-2.0 * std::log(v_ / x_[i] + f(x_[i])));
        x_[N] = 0.0;
        for (int i = 0; i <= N; ++i) f_[i] = f(x_[i]);
    }

    double operator()(Xoshiro256& g) const noexcept {
        for (;;) {
            const std::uint64_t bits = g();
            const int i = static_cast<int>(bits & 0xff);
            const bool neg = bits & 0x100;
            const double u = static_cast<double>(bits >> 11) * 0x1.0p-53;
            const double x = u * x_[i];
            if (x < x_[i + 1]) return neg ? -x : x;
            if (i == 0) {
                double a, b;
                do {
                    a = -std::log(g.uniform()) / r;
                    b = -std::log(g.uniform());
                } while (b + b < a * a);
                return neg ? -(r + a) : r + a;
            }
            if (f_[i] + g.uniform() * (f_[i + 1] - f_[i]) < f(x)) return neg ? -x : x;
        }
    }

    double strip_area() const noexcept { return v_; }
    double top_area() const noexcept { return x_[N - 1] * (1.0 - f_[N - 1]); }

private:
    static double f(double x) noexcept { return std::exp(-0.5 * x * x); }

    double v_;
    std::array<double, N + 1> x_, f_;
};

inline const Ziggurat& ziggurat() {
    static const Ziggurat z;
    return z;
}

}
