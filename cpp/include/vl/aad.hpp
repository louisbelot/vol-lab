#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace vl::aad {

class Tape {
public:
    Tape() { clear(); }

    void clear() {
        start_.assign(2, 0);
        arg_.clear();
        d_.clear();
    }

    std::size_t size() const noexcept { return start_.size() - 1; }
    std::size_t edges() const noexcept { return arg_.size(); }

    void rewind(std::size_t mark) {
        start_.resize(mark + 1);
        arg_.resize(start_.back());
        d_.resize(start_.back());
    }

    void edge(std::uint32_t i, double d) {
        arg_.push_back(i);
        d_.push_back(d);
    }

    template <class F>
    std::uint32_t record(F&& leaves) {
        const std::uint32_t at = start_.back();
        leaves(*this);
        if (arg_.size() == at) return 0;
        start_.push_back(static_cast<std::uint32_t>(arg_.size()));
        return static_cast<std::uint32_t>(start_.size() - 2);
    }

    template <std::size_t N>
    void backward(const std::array<std::uint32_t, N>& from,
                  std::vector<std::array<double, N>>& adj) const {
        const std::uint32_t top = *std::max_element(from.begin(), from.end());
        adj.assign(top + 1, std::array<double, N>{});
        for (std::size_t k = 0; k < N; ++k) adj[from[k]][k] += 1.0;
        for (std::uint32_t i = top; i > 0; --i) {
            const std::array<double, N> w = adj[i];
            if (std::all_of(w.begin(), w.end(), [](double x) { return x == 0.0; })) continue;
            for (std::uint32_t j = start_[i]; j < start_[i + 1]; ++j) {
                std::array<double, N>& a = adj[arg_[j]];
                for (std::size_t k = 0; k < N; ++k) a[k] += d_[j] * w[k];
            }
        }
    }

private:
    std::vector<std::uint32_t> start_, arg_;
    std::vector<double> d_;
};

inline Tape& tape() {
    thread_local Tape t;
    return t;
}

template <class E>
concept Expression = requires(const E& e, Tape& t) {
    requires E::is_expression;
    { e.value() } -> std::same_as<double>;
    e.leaves(t, 1.0);
};

class Number;

template <class E>
using held = std::conditional_t<std::is_same_v<E, Number>, const Number&, const E>;

class Number {
public:
    static constexpr bool is_expression = true;

    Number(double v = 0.0) noexcept : v_(v), i_(0) {}

    template <Expression E>
        requires(!std::is_same_v<E, Number>)
    Number(const E& e) : v_(e.value()), i_(tape().record([&](Tape& t) { e.leaves(t, 1.0); })) {}

    static Number input(double v) {
        Tape& t = tape();
        return {v, t.record([](Tape& s) { s.edge(0, 0.0); })};
    }

    double value() const noexcept { return v_; }
    std::uint32_t index() const noexcept { return i_; }

    void leaves(Tape& t, double w) const {
        if (i_) t.edge(i_, w);
    }

    template <Expression E>
    Number& operator+=(const E& y) { return *this = *this + y; }
    template <Expression E>
    Number& operator-=(const E& y) { return *this = *this - y; }
    template <Expression E>
    Number& operator*=(const E& y) { return *this = *this * y; }
    template <Expression E>
    Number& operator/=(const E& y) { return *this = *this / y; }

private:
    Number(double v, std::uint32_t i) noexcept : v_(v), i_(i) {}

    double v_;
    std::uint32_t i_;
};

template <std::size_t N>
struct Local {
    static constexpr bool is_expression = true;

    double v;
    std::array<std::uint32_t, N> at;
    std::array<double, N> d;

    double value() const noexcept { return v; }
    void leaves(Tape& t, double w) const {
        for (std::size_t k = 0; k < N; ++k)
            if (at[k]) t.edge(at[k], w * d[k]);
    }
};

template <class Op, Expression L, Expression R>
class Binary {
public:
    static constexpr bool is_expression = true;

    Binary(const L& l, const R& r) : l_(l), r_(r), v_(Op::f(l.value(), r.value())) {}

    double value() const noexcept { return v_; }
    void leaves(Tape& t, double w) const {
        const double x = l_.value(), y = r_.value();
        l_.leaves(t, w * Op::dx(x, y, v_));
        r_.leaves(t, w * Op::dy(x, y, v_));
    }

private:
    held<L> l_;
    held<R> r_;
    double v_;
};

template <class Op, Expression E>
class Unary {
public:
    static constexpr bool is_expression = true;

    Unary(const E& e, double c = 0.0) : e_(e), c_(c), v_(Op::f(e.value(), c)) {}

    double value() const noexcept { return v_; }
    void leaves(Tape& t, double w) const { e_.leaves(t, w * Op::d(e_.value(), c_, v_)); }

private:
    held<E> e_;
    double c_, v_;
};

namespace op {

struct Add {
    static double f(double x, double y) { return x + y; }
    static double dx(double, double, double) { return 1.0; }
    static double dy(double, double, double) { return 1.0; }
};
struct Sub {
    static double f(double x, double y) { return x - y; }
    static double dx(double, double, double) { return 1.0; }
    static double dy(double, double, double) { return -1.0; }
};
struct Mul {
    static double f(double x, double y) { return x * y; }
    static double dx(double, double y, double) { return y; }
    static double dy(double x, double, double) { return x; }
};
struct Div {
    static double f(double x, double y) { return x / y; }
    static double dx(double, double y, double) { return 1.0 / y; }
    static double dy(double, double y, double q) { return -q / y; }
};

struct AddC {
    static double f(double x, double c) { return x + c; }
    static double d(double, double, double) { return 1.0; }
};
struct SubFromC {
    static double f(double x, double c) { return c - x; }
    static double d(double, double, double) { return -1.0; }
};
struct MulC {
    static double f(double x, double c) { return x * c; }
    static double d(double, double c, double) { return c; }
};
struct DivC {
    static double f(double x, double c) { return x / c; }
    static double d(double, double c, double) { return 1.0 / c; }
};
struct CDiv {
    static double f(double x, double c) { return c / x; }
    static double d(double x, double, double q) { return -q / x; }
};
struct Neg {
    static double f(double x, double) { return -x; }
    static double d(double, double, double) { return -1.0; }
};
struct Exp {
    static double f(double x, double) { return std::exp(x); }
    static double d(double, double, double e) { return e; }
};
struct Expm1 {
    static double f(double x, double) { return std::expm1(x); }
    static double d(double, double, double e) { return e + 1.0; }
};
struct Log {
    static double f(double x, double) { return std::log(x); }
    static double d(double x, double, double) { return 1.0 / x; }
};
struct Sqrt {
    static double f(double x, double) { return std::sqrt(x); }
    static double d(double, double, double s) { return 0.5 / s; }
};

}

template <Expression L, Expression R>
auto operator+(const L& x, const R& y) { return Binary<op::Add, L, R>(x, y); }
template <Expression L, Expression R>
auto operator-(const L& x, const R& y) { return Binary<op::Sub, L, R>(x, y); }
template <Expression L, Expression R>
auto operator*(const L& x, const R& y) { return Binary<op::Mul, L, R>(x, y); }
template <Expression L, Expression R>
auto operator/(const L& x, const R& y) { return Binary<op::Div, L, R>(x, y); }

template <Expression E>
auto operator+(const E& x, double c) { return Unary<op::AddC, E>(x, c); }
template <Expression E>
auto operator+(double c, const E& x) { return Unary<op::AddC, E>(x, c); }
template <Expression E>
auto operator-(const E& x, double c) { return Unary<op::AddC, E>(x, -c); }
template <Expression E>
auto operator-(double c, const E& x) { return Unary<op::SubFromC, E>(x, c); }
template <Expression E>
auto operator*(const E& x, double c) { return Unary<op::MulC, E>(x, c); }
template <Expression E>
auto operator*(double c, const E& x) { return Unary<op::MulC, E>(x, c); }
template <Expression E>
auto operator/(const E& x, double c) { return Unary<op::DivC, E>(x, c); }
template <Expression E>
auto operator/(double c, const E& x) { return Unary<op::CDiv, E>(x, c); }
template <Expression E>
auto operator-(const E& x) { return Unary<op::Neg, E>(x); }

template <Expression E>
auto exp(const E& x) { return Unary<op::Exp, E>(x); }
template <Expression E>
auto expm1(const E& x) { return Unary<op::Expm1, E>(x); }
template <Expression E>
auto log(const E& x) { return Unary<op::Log, E>(x); }
template <Expression E>
auto sqrt(const E& x) { return Unary<op::Sqrt, E>(x); }

inline double value(const Number& x) noexcept { return x.value(); }

}
