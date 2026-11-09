#pragma once

#include <array>
#include <cmath>
#include <cstddef>

namespace vl::fwd {

template <std::size_t N>
struct Dual {
    double v = 0.0;
    std::array<double, N> d{};

    Dual(double x = 0.0) noexcept : v(x) {}

    static Dual seed(double x, std::size_t i) noexcept {
        Dual r(x);
        r.d[i] = 1.0;
        return r;
    }

    Dual& operator+=(const Dual& y) noexcept {
        v += y.v;
        for (std::size_t i = 0; i < N; ++i) d[i] += y.d[i];
        return *this;
    }
    Dual& operator-=(const Dual& y) noexcept {
        v -= y.v;
        for (std::size_t i = 0; i < N; ++i) d[i] -= y.d[i];
        return *this;
    }
    Dual& operator*=(const Dual& y) noexcept { return *this = *this * y; }
    Dual& operator/=(const Dual& y) noexcept { return *this = *this / y; }

    friend Dual chain(double v, const Dual& x, double dx) noexcept {
        Dual r(v);
        for (std::size_t i = 0; i < N; ++i) r.d[i] = dx * x.d[i];
        return r;
    }
    friend Dual chain(double v, const Dual& x, double dx, const Dual& y, double dy) noexcept {
        Dual r(v);
        for (std::size_t i = 0; i < N; ++i) r.d[i] = dx * x.d[i] + dy * y.d[i];
        return r;
    }

    friend Dual operator+(Dual x, const Dual& y) noexcept { return x += y; }
    friend Dual operator-(Dual x, const Dual& y) noexcept { return x -= y; }
    friend Dual operator*(const Dual& x, const Dual& y) noexcept {
        return chain(x.v * y.v, x, y.v, y, x.v);
    }
    friend Dual operator/(const Dual& x, const Dual& y) noexcept {
        const double q = x.v / y.v;
        return chain(q, x, 1.0 / y.v, y, -q / y.v);
    }
    friend Dual operator-(const Dual& x) noexcept { return chain(-x.v, x, -1.0); }

    friend Dual operator+(Dual x, double y) noexcept { return x.v += y, x; }
    friend Dual operator+(double x, Dual y) noexcept { return y.v += x, y; }
    friend Dual operator-(Dual x, double y) noexcept { return x.v -= y, x; }
    friend Dual operator-(double x, const Dual& y) noexcept { return chain(x - y.v, y, -1.0); }
    friend Dual operator*(const Dual& x, double y) noexcept { return chain(x.v * y, x, y); }
    friend Dual operator*(double x, const Dual& y) noexcept { return chain(x * y.v, y, x); }
    friend Dual operator/(const Dual& x, double y) noexcept { return chain(x.v / y, x, 1.0 / y); }
    friend Dual operator/(double x, const Dual& y) noexcept {
        const double q = x / y.v;
        return chain(q, y, -q / y.v);
    }

    friend Dual exp(const Dual& x) noexcept {
        const double e = std::exp(x.v);
        return chain(e, x, e);
    }
    friend Dual expm1(const Dual& x) noexcept { return chain(std::expm1(x.v), x, std::exp(x.v)); }
    friend Dual log(const Dual& x) noexcept { return chain(std::log(x.v), x, 1.0 / x.v); }
    friend Dual sqrt(const Dual& x) noexcept {
        const double s = std::sqrt(x.v);
        return chain(s, x, 0.5 / s);
    }
};

template <std::size_t N>
double value(const Dual<N>& x) noexcept {
    return x.v;
}

}
