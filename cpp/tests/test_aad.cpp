#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <vector>

#include "vl/aad.hpp"
#include "vl/dual.hpp"
#include "vl/qe.hpp"

namespace {

using vl::aad::Number;
using D2 = vl::fwd::Dual<2>;

template <class R>
R f(const R& x, const R& y) {
    return x * y + exp(x) / y - log(x) * sqrt(y) + expm1(-x * 0.5) - 3.0 / (1.0 + y);
}

double fx(double x, double y) {
    return y + std::exp(x) / y - std::sqrt(y) / x - 0.5 * std::exp(-0.5 * x);
}

double fy(double x, double y) {
    return x - std::exp(x) / (y * y) - std::log(x) * 0.5 / std::sqrt(y) +
           3.0 / ((1.0 + y) * (1.0 + y));
}

std::vector<double> adjoints(std::uint32_t from) {
    std::vector<std::array<double, 1>> adj;
    vl::aad::tape().backward<1>({from}, adj);
    std::vector<double> out;
    for (const auto& a : adj) out.push_back(a[0]);
    return out;
}

std::vector<double> gradient(Number x, Number y, const Number& out) {
    const auto adj = adjoints(out.index());
    return {adj[x.index()], adj[y.index()]};
}

TEST(Aad, MatchesAnalyticGradient) {
    vl::aad::tape().clear();
    const Number x = Number::input(1.3), y = Number::input(0.7);
    const Number out = f(x, y);
    EXPECT_DOUBLE_EQ(out.value(), f(1.3, 0.7));
    const auto g = gradient(x, y, out);
    EXPECT_NEAR(g[0], fx(1.3, 0.7), 1e-13);
    EXPECT_NEAR(g[1], fy(1.3, 0.7), 1e-13);
}

TEST(Aad, ConstantsLeaveNoNodes) {
    vl::aad::tape().clear();
    const Number a = 2.0, b = 3.0;
    const Number c = exp(a * b) + log(b) / a - 1.0;
    EXPECT_EQ(vl::aad::tape().size(), 1u);
    EXPECT_EQ(c.index(), 0u);
    EXPECT_DOUBLE_EQ(c.value(), std::exp(6.0) + std::log(3.0) / 2.0 - 1.0);
}

TEST(Aad, ReusedVariableAccumulates) {
    vl::aad::tape().clear();
    const Number x = Number::input(0.4);
    Number s = x;
    for (int i = 0; i < 9; ++i) s = s * x;
    const auto adj = adjoints(s.index());
    EXPECT_NEAR(adj[x.index()], 10.0 * std::pow(0.4, 9), 1e-15);
}

TEST(Aad, RewindReplaysThePath) {
    auto& tape = vl::aad::tape();
    tape.clear();
    const Number x = Number::input(1.1), y = Number::input(2.5);
    const std::size_t mark = tape.size();
    const auto first = gradient(x, y, f(x, y));
    for (int i = 0; i < 3; ++i) {
        tape.rewind(mark);
        EXPECT_EQ(gradient(x, y, f(x, y)), first);
    }
    EXPECT_GT(tape.size(), mark);
}

TEST(Aad, StatementIsOneNode) {
    auto& tape = vl::aad::tape();
    tape.clear();
    const Number x = Number::input(1.3), y = Number::input(0.7);
    const std::size_t nodes = tape.size(), edges = tape.edges();
    const Number out = x * y + exp(x) / y - 2.0 * sqrt(y);
    EXPECT_EQ(tape.size(), nodes + 1);
    EXPECT_EQ(tape.edges(), edges + 5);
    const auto g = gradient(x, y, out);
    EXPECT_NEAR(g[0], 0.7 + std::exp(1.3) / 0.7, 1e-14);
    EXPECT_NEAR(g[1], 1.3 - std::exp(1.3) / 0.49 - 1.0 / std::sqrt(0.7), 1e-13);
}

TEST(Aad, ConstantLeavesAreDropped) {
    auto& tape = vl::aad::tape();
    tape.clear();
    const Number x = Number::input(2.0), c = 3.0;
    const std::size_t edges = tape.edges();
    const Number out = c * x + c * c;
    EXPECT_EQ(tape.edges(), edges + 1);
    EXPECT_DOUBLE_EQ(adjoints(out.index())[x.index()], 3.0);
}

TEST(Aad, TwoLanesMatchTwoSweeps) {
    auto& tape = vl::aad::tape();
    tape.clear();
    const Number x = Number::input(0.9), y = Number::input(1.7);
    const Number a = f(x, y), b = a * x + log(y);
    std::vector<std::array<double, 2>> adj;
    tape.backward<2>({a.index(), b.index()}, adj);
    const auto ga = adjoints(a.index()), gb = adjoints(b.index());
    for (const Number& in : {x, y}) {
        EXPECT_DOUBLE_EQ(adj[in.index()][0], ga[in.index()]);
        EXPECT_DOUBLE_EQ(adj[in.index()][1], gb[in.index()]);
    }
}

TEST(Aad, LocalJacobianChainsLikeTheTape) {
    auto& tape = vl::aad::tape();
    tape.clear();
    const Number x = Number::input(0.6), y = Number::input(1.2);
    const Number inner = x * x * y;
    const Number full = exp(inner) + y;
    const double e = std::exp(0.6 * 0.6 * 1.2);
    const vl::aad::Local<2> jac{e, {x.index(), y.index()}, {e * 2.0 * 0.6 * 1.2, e * 0.36}};
    const Number pre = jac + y;
    const auto gf = adjoints(full.index()), gp = adjoints(pre.index());
    EXPECT_NEAR(gp[x.index()], gf[x.index()], 1e-14);
    EXPECT_NEAR(gp[y.index()], gf[y.index()], 1e-14);
    EXPECT_DOUBLE_EQ(pre.value(), full.value());
}

TEST(Dual, MatchesAad) {
    for (double x0 : {0.3, 1.0, 2.7}) {
        for (double y0 : {0.2, 1.5}) {
            const D2 out = f(D2::seed(x0, 0), D2::seed(y0, 1));
            EXPECT_NEAR(out.d[0], fx(x0, y0), 1e-12 * (1.0 + std::fabs(fx(x0, y0))));
            EXPECT_NEAR(out.d[1], fy(x0, y0), 1e-12 * (1.0 + std::fabs(fy(x0, y0))));
            vl::aad::tape().clear();
            const Number x = Number::input(x0), y = Number::input(y0);
            const auto g = gradient(x, y, f(x, y));
            EXPECT_NEAR(g[0], out.d[0], 1e-13 * (1.0 + std::fabs(g[0])));
            EXPECT_NEAR(g[1], out.d[1], 1e-13 * (1.0 + std::fabs(g[1])));
        }
    }
}

TEST(Dual, OverTheTapeGivesAHessianRow) {
    using Tangent = vl::fwd::Dual<1, Number>;
    for (double x0 : {0.3, 1.1}) {
        for (double y0 : {0.6, 2.0}) {
            vl::aad::tape().clear();
            const Number x = Number::input(x0), y = Number::input(y0);
            const Tangent tx = Tangent::seed(x, 0), ty(y);
            const Tangent g = exp(tx * ty) + tx * tx / ty;
            const double e = std::exp(x0 * y0);
            EXPECT_NEAR(g.d[0].value(), y0 * e + 2.0 * x0 / y0, 1e-13 * e);
            const auto adj = adjoints(g.d[0].index());
            EXPECT_NEAR(adj[x.index()], y0 * y0 * e + 2.0 / y0, 1e-12 * e);
            EXPECT_NEAR(adj[y.index()], e * (1.0 + x0 * y0) - 2.0 * x0 / (y0 * y0), 1e-12 * e);
        }
    }
}

using D5 = vl::fwd::Dual<5>;
constexpr double kDt = 1.0 / 16.0;

template <class R>
R qe_x(const std::array<R, 5>& p, double u, double z, bool martingale) {
    const vl::QEStep<R> step(p[0], p[1], p[2], kDt, 1.5, martingale);
    R x = 0.0, v = p[3];
    EXPECT_TRUE(step(x, v, p[4], u, z));
    return x;
}

double psi(const std::array<double, 5>& p) {
    const double e = std::exp(-p[0] * kDt), a = 1.0 - e;
    const double m = p[4] + (p[3] - p[4]) * e;
    return p[1] * p[1] / p[0] * a * (p[3] * e + 0.5 * p[4] * a) / (m * m);
}

TEST(QEStep, TapeAndDualAgreeWithBumps) {
    const double h = 1e-6;
    int quad = 0, expo = 0;
    for (double v0 : {0.001, 0.01, 0.04, 0.2}) {
        const std::array<double, 5> p{1.5, 0.9, -0.7, v0, 0.04};
        (psi(p) <= 1.5 ? quad : expo)++;
        for (double u : {0.05, 0.4, 0.93}) {
            for (bool mart : {true, false}) {
                const double z = 0.8 - u;
                const double x0 = qe_x(p, u, z, mart);

                std::array<D5, 5> d;
                for (std::size_t i = 0; i < 5; ++i) d[i] = D5::seed(p[i], i);
                const D5 xd = qe_x(d, u, z, mart);
                EXPECT_DOUBLE_EQ(xd.v, x0);

                vl::aad::tape().clear();
                std::array<Number, 5> in;
                for (std::size_t i = 0; i < 5; ++i) in[i] = Number::input(p[i]);
                const Number xa = qe_x(in, u, z, mart);
                EXPECT_DOUBLE_EQ(xa.value(), x0);
                const auto adj = adjoints(xa.index());

                for (std::size_t i = 0; i < 5; ++i) {
                    auto up = p, dn = p;
                    up[i] += h;
                    dn[i] -= h;
                    const double fd = (qe_x(up, u, z, mart) - qe_x(dn, u, z, mart)) / (2.0 * h);
                    EXPECT_NEAR(adj[in[i].index()], xd.d[i], 1e-12 * (1.0 + std::fabs(fd)));
                    EXPECT_NEAR(xd.d[i], fd, 1e-6 * (1.0 + std::fabs(fd)))
                        << i << " " << v0 << " " << u;
                }
            }
        }
    }
    EXPECT_GT(quad, 0);
    EXPECT_GT(expo, 0);
}

}
