#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace vl::aad {

class Tape {
public:
    struct Node {
        std::uint32_t a, b;
        double da, db;
    };

    Tape() { clear(); }

    void clear() {
        nodes_.clear();
        nodes_.push_back({0, 0, 0.0, 0.0});
    }

    std::uint32_t push(std::uint32_t a, double da, std::uint32_t b, double db) {
        nodes_.push_back({a, b, da, db});
        return static_cast<std::uint32_t>(nodes_.size() - 1);
    }

    std::size_t size() const noexcept { return nodes_.size(); }
    void rewind(std::size_t mark) { nodes_.resize(mark); }

    void backward(std::uint32_t from, std::vector<double>& adj) const {
        adj.assign(from + 1, 0.0);
        adj[from] = 1.0;
        for (std::uint32_t i = from; i > 0; --i) {
            const double w = adj[i];
            if (w == 0.0) continue;
            const Node& n = nodes_[i];
            adj[n.a] += n.da * w;
            adj[n.b] += n.db * w;
        }
    }

private:
    std::vector<Node> nodes_;
};

inline Tape& tape() {
    thread_local Tape t;
    return t;
}

class Number {
public:
    Number(double v = 0.0) noexcept : v_(v), i_(0) {}

    static Number input(double v) { return {v, tape().push(0, 0.0, 0, 0.0)}; }

    double value() const noexcept { return v_; }
    std::uint32_t index() const noexcept { return i_; }

    friend Number unary(double v, const Number& x, double dx) {
        return x.i_ ? Number(v, tape().push(x.i_, dx, 0, 0.0)) : Number(v);
    }
    friend Number binary(double v, const Number& x, double dx, const Number& y, double dy) {
        return (x.i_ | y.i_) ? Number(v, tape().push(x.i_, dx, y.i_, dy)) : Number(v);
    }

    Number& operator+=(const Number& y) { return *this = *this + y; }
    Number& operator-=(const Number& y) { return *this = *this - y; }
    Number& operator*=(const Number& y) { return *this = *this * y; }
    Number& operator/=(const Number& y) { return *this = *this / y; }

    friend Number operator+(const Number& x, const Number& y) {
        return binary(x.v_ + y.v_, x, 1.0, y, 1.0);
    }
    friend Number operator-(const Number& x, const Number& y) {
        return binary(x.v_ - y.v_, x, 1.0, y, -1.0);
    }
    friend Number operator*(const Number& x, const Number& y) {
        return binary(x.v_ * y.v_, x, y.v_, y, x.v_);
    }
    friend Number operator/(const Number& x, const Number& y) {
        const double q = x.v_ / y.v_;
        return binary(q, x, 1.0 / y.v_, y, -q / y.v_);
    }
    friend Number operator-(const Number& x) { return unary(-x.v_, x, -1.0); }

    friend Number operator+(const Number& x, double y) { return unary(x.v_ + y, x, 1.0); }
    friend Number operator+(double x, const Number& y) { return unary(x + y.v_, y, 1.0); }
    friend Number operator-(const Number& x, double y) { return unary(x.v_ - y, x, 1.0); }
    friend Number operator-(double x, const Number& y) { return unary(x - y.v_, y, -1.0); }
    friend Number operator*(const Number& x, double y) { return unary(x.v_ * y, x, y); }
    friend Number operator*(double x, const Number& y) { return unary(x * y.v_, y, x); }
    friend Number operator/(const Number& x, double y) { return unary(x.v_ / y, x, 1.0 / y); }
    friend Number operator/(double x, const Number& y) {
        const double q = x / y.v_;
        return unary(q, y, -q / y.v_);
    }

    friend Number exp(const Number& x) {
        const double e = std::exp(x.v_);
        return unary(e, x, e);
    }
    friend Number expm1(const Number& x) { return unary(std::expm1(x.v_), x, std::exp(x.v_)); }
    friend Number log(const Number& x) { return unary(std::log(x.v_), x, 1.0 / x.v_); }
    friend Number sqrt(const Number& x) {
        const double s = std::sqrt(x.v_);
        return unary(s, x, 0.5 / s);
    }

private:
    Number(double v, std::uint32_t i) noexcept : v_(v), i_(i) {}

    double v_;
    std::uint32_t i_;
};

inline double value(const Number& x) noexcept { return x.value(); }

}
