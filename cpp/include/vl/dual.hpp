#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <type_traits>

namespace vl::fwd {

template <std::size_t N, class T = double>
struct Dual {
    T v = 0.0;
    std::array<T, N> d{};

    Dual(double x = 0.0) : v(x) {}
    Dual(const T& x)
        requires(!std::is_same_v<T, double>)
        : v(x) {}

    static Dual seed(const T& x, std::size_t i) {
        Dual r(x);
        r.d[i] = 1.0;
        return r;
    }

    Dual& operator+=(const Dual& y) {
        v += y.v;
        for (std::size_t i = 0; i < N; ++i) d[i] += y.d[i];
        return *this;
    }
    Dual& operator-=(const Dual& y) {
        v -= y.v;
        for (std::size_t i = 0; i < N; ++i) d[i] -= y.d[i];
        return *this;
    }
    Dual& operator*=(const Dual& y) { return *this = *this * y; }
    Dual& operator/=(const Dual& y) { return *this = *this / y; }

    friend Dual chain(const T& v, const Dual& x, const T& dx) {
        Dual r(v);
        for (std::size_t i = 0; i < N; ++i) r.d[i] = dx * x.d[i];
        return r;
    }
    friend Dual chain(const T& v, const Dual& x, const T& dx, const Dual& y,
                      const T& dy) {
        Dual r(v);
        for (std::size_t i = 0; i < N; ++i) r.d[i] = dx * x.d[i] + dy * y.d[i];
        return r;
    }

    friend Dual operator+(Dual x, const Dual& y) { return x += y; }
    friend Dual operator-(Dual x, const Dual& y) { return x -= y; }
    friend Dual operator*(const Dual& x, const Dual& y) {
        return chain(x.v * y.v, x, y.v, y, x.v);
    }
    friend Dual operator/(const Dual& x, const Dual& y) {
        const T q = x.v / y.v;
        return chain(q, x, 1.0 / y.v, y, -q / y.v);
    }
    friend Dual operator-(const Dual& x) { return chain(-x.v, x, -1.0); }

    friend Dual operator+(Dual x, double y) { return x.v = x.v + y, x; }
    friend Dual operator+(double x, Dual y) { return y.v = y.v + x, y; }
    friend Dual operator-(Dual x, double y) { return x.v = x.v - y, x; }
    friend Dual operator-(double x, const Dual& y) { return chain(x - y.v, y, -1.0); }
    friend Dual operator*(const Dual& x, double y) { return chain(x.v * y, x, y); }
    friend Dual operator*(double x, const Dual& y) { return chain(x * y.v, y, x); }
    friend Dual operator/(const Dual& x, double y) { return chain(x.v / y, x, 1.0 / y); }
    friend Dual operator/(double x, const Dual& y) {
        const T q = x / y.v;
        return chain(q, y, -q / y.v);
    }

    friend Dual exp(const Dual& x) {
        using std::exp;
        const T e = exp(x.v);
        return chain(e, x, e);
    }
    friend Dual expm1(const Dual& x) {
        using std::exp, std::expm1;
        return chain(expm1(x.v), x, exp(x.v));
    }
    friend Dual log(const Dual& x) {
        using std::log;
        return chain(log(x.v), x, 1.0 / x.v);
    }
    friend Dual sqrt(const Dual& x) {
        using std::sqrt;
        const T s = sqrt(x.v);
        return chain(s, x, 0.5 / s);
    }

    friend double value(const Dual& x) {
        if constexpr (std::is_same_v<T, double>)
            return x.v;
        else
            return value(x.v);
    }
};

}
