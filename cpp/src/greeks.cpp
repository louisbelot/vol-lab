#include "vl/greeks.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "vl/aad.hpp"
#include "vl/dual.hpp"
#include "vl/paths.hpp"
#include "vl/qe.hpp"
#include "vl/rng.hpp"
#include "vl/ziggurat.hpp"

namespace vl {
namespace {

constexpr std::size_t kLanes = 8;
using Lane = fwd::Dual<kLanes>;

template <class R>
struct Probe {
    std::size_t k;
    bool hit = false;
    R p{}, m{};
    double v = 0.0, x = 0.0, b = 0.0;
};

template <class R>
class Path {
public:
    Path(std::vector<R> p, double T, const QEOptions& opt, bool mixed)
        : p_(std::move(p)),
          step_(p_[2], p_[3], p_[4], T / opt.n_steps, opt.psi_c, opt.martingale),
          per_(static_cast<std::size_t>(opt.n_steps) / (p_.size() - 5)),
          mixed_(mixed) {}

    [[gnu::flatten]] bool operator()(std::span<const double> u, std::span<const double> z, R& a,
                                     R& b, Probe<R>* probe = nullptr) const {
        R x = 0.0, v = p_[1];
        if (mixed_) {
            R dx = 0.0, w = 0.0;
            b = 0.0;
            for (std::size_t k = 0; k < u.size(); ++k) {
                const R& th = p_[5 + k / per_];
                if (probe && probe->k == k) {
                    const auto l = step_.law(v, th);
                    *probe = {k, !l.quadratic, l.p, l.m, value(v), value(x), value(b)};
                }
                if (!step_.variance(v, th, u[k], dx, w)) return false;
                x += dx;
                b += w;
            }
            a = x;
            return true;
        }
        for (std::size_t k = 0; k < u.size(); ++k)
            if (!step_(x, v, p_[5 + k / per_], u[k], z[k])) return false;
        a = p_[0] * exp(x);
        b = 0.0;
        return true;
    }

private:
    std::vector<R> p_;
    QEStep<R> step_;
    std::size_t per_;
    bool mixed_;
};

using Jet = fwd::Dual<5>;
using Tangent = fwd::Dual<1, aad::Number>;
using D1 = fwd::Dual<1>;

class Tail {
public:
    Tail(std::span<const double> p, double T, const QEOptions& opt)
        : theta_(p.begin() + 5, p.end()),
          step_(p[2], p[3], p[4], T / opt.n_steps, opt.psi_c, opt.martingale),
          per_(static_cast<std::size_t>(opt.n_steps) / theta_.size()) {}

    bool operator()(std::span<const double> u, const Probe<Tangent>& at, D1& a, D1& b) const {
        D1 v = at.v, dx, w;
        if (!step_.pinned(v, theta_[at.k / per_], D1::seed(0.0, 0), dx, w)) return false;
        a = at.x + dx;
        b = at.b + w;
        for (std::size_t k = at.k + 1; k < u.size(); ++k) {
            if (!step_.variance(v, theta_[k / per_], u[k], dx, w)) return false;
            a += dx;
            b += w;
        }
        return true;
    }

private:
    std::vector<D1> theta_;
    QEStep<D1> step_;
    std::size_t per_;
};

class StepPath {
public:
    StepPath(std::vector<aad::Number> p, double T, const QEOptions& opt, bool mixed)
        : p_(std::move(p)),
          step_(Jet::seed(p_[2].value(), 2), Jet::seed(p_[3].value(), 3),
                Jet::seed(p_[4].value(), 4), T / opt.n_steps, opt.psi_c, opt.martingale),
          per_(static_cast<std::size_t>(opt.n_steps) / (p_.size() - 5)),
          mixed_(mixed) {}

    [[gnu::flatten]] bool operator()(std::span<const double> u, std::span<const double> z,
                                     aad::Number& a, aad::Number& b) const {
        aad::Number x = 0.0, v = p_[1];
        b = 0.0;
        for (std::size_t k = 0; k < u.size(); ++k) {
            const aad::Number& th = p_[5 + k / per_];
            const std::array<std::uint32_t, 5> at{v.index(), th.index(), p_[2].index(),
                                                  p_[3].index(), p_[4].index()};
            Jet jv = Jet::seed(v.value(), 0), dx = 0.0, w = 0.0;
            if (!step_.variance(jv, Jet::seed(th.value(), 1), u[k], dx, w)) return false;
            if (mixed_)
                b += aad::Local<5>{w.v, at, w.d};
            else if (w.v > 0.0)
                dx += sqrt(w) * z[k];
            x += aad::Local<5>{dx.v, at, dx.d};
            v = aad::Local<5>{jv.v, at, jv.d};
        }
        if (mixed_)
            a = x;
        else
            a = p_[0] * exp(x);
        return true;
    }

private:
    std::vector<aad::Number> p_;
    QEStep<Jet> step_;
    std::size_t per_;
    bool mixed_;
};

using Jet2 = fwd::Dual<1, Jet>;

class StepRow {
public:
    StepRow(std::vector<aad::Number> p, std::size_t row, double T, const QEOptions& opt)
        : p_(std::move(p)),
          row_(row),
          step_(lift(2), lift(3), lift(4), T / opt.n_steps, opt.psi_c, opt.martingale),
          per_(static_cast<std::size_t>(opt.n_steps) / (p_.size() - 5)) {}

    [[gnu::flatten]] bool operator()(std::span<const double> u, std::span<const double>,
                                     Tangent& a, Tangent& b, Probe<Tangent>* probe) const {
        aad::Number x = 0.0, xd = 0.0, bv = 0.0, bd = 0.0, v = p_[1];
        aad::Number vd = row_ == 1 ? 1.0 : 0.0;
        for (std::size_t k = 0; k < u.size(); ++k) {
            const std::size_t j = 5 + k / per_;
            const aad::Number& th = p_[j];
            const std::array<std::uint32_t, 5> at{v.index(), th.index(), p_[2].index(),
                                                  p_[3].index(), p_[4].index()};
            const std::array<std::uint32_t, 6> at6{at[0], at[1], at[2], at[3], at[4], vd.index()};
            Jet2 jv(Jet::seed(v.value(), 0)), jth(Jet::seed(th.value(), 1)), dx = 0.0, w = 0.0;
            jv.d[0] = vd.value();
            jth.d[0] = row_ == j ? 1.0 : 0.0;
            if (probe && probe->k == k) {
                const auto l = step_.law(jv, jth);
                probe->hit = !l.quadratic;
                probe->p.v = aad::Local<5>{l.p.v.v, at, l.p.v.d};
                probe->p.d[0] = l.p.d[0].v;
                probe->m.v = l.m.v.v;
                probe->v = v.value();
                probe->x = x.value();
                probe->b = bv.value();
            }
            if (!step_.variance(jv, jth, u[k], dx, w)) return false;
            const auto val = [&](const Jet2& y) { return aad::Local<5>{y.v.v, at, y.v.d}; };
            const auto tan = [&](const Jet2& y) {
                const auto& h = y.d[0].d;
                return aad::Local<6>{y.d[0].v, at6, {h[0], h[1], h[2], h[3], h[4], y.v.d[0]}};
            };
            x += val(dx);
            xd += tan(dx);
            bv += val(w);
            bd += tan(w);
            v = val(jv);
            vd = tan(jv);
        }
        a.v = x;
        a.d[0] = xd;
        b.v = bv;
        b.d[0] = bd;
        return true;
    }

private:
    Jet2 lift(std::size_t i) const {
        Jet2 r(Jet::seed(p_[i].value(), i));
        r.d[0] = row_ == i ? 1.0 : 0.0;
        return r;
    }

    std::vector<aad::Number> p_;
    std::size_t row_;
    QEStep<Jet2> step_;
    std::size_t per_;
};

struct Payoff {
    double c, ca, cb, cF, caa = 0.0, cab = 0.0, cbb = 0.0, cFF = 0.0;
};

constexpr double kInvSqrt2 = 1.0 / std::numbers::sqrt2;
constexpr double kInvSqrt2Pi = std::numbers::inv_sqrtpi * kInvSqrt2;

double ndtr(double x) { return 0.5 * std::erfc(-x * kInvSqrt2); }

Payoff call(double F, double a, double b, double K, bool mixed) {
    if (!mixed) return a > K ? Payoff{a - K, 1.0, 0.0, 0.0} : Payoff{0.0, 0.0, 0.0, 0.0};
    const double G = F * std::exp(a + 0.5 * b);
    if (K <= 0.0 || !(b > 0.0)) {
        const double in = K <= 0.0 || G > K ? 1.0 : 0.0, g = in * G;
        return {K <= 0.0 ? G - K : std::max(G - K, 0.0), g, 0.5 * g, g / F, g, 0.5 * g,
                0.25 * g, 0.0};
    }
    const double sd = std::sqrt(b);
    const double d1 = (std::log(G / K) + 0.5 * b) / sd, d2 = d1 - sd;
    const double n1 = ndtr(d1), phi1 = kInvSqrt2Pi * std::exp(-0.5 * d1 * d1);
    const double vega = G * phi1 / (2.0 * sd), gb = -phi1 * d2 / (2.0 * b);
    const double gg = G * phi1 / sd;
    return {G * n1 - K * ndtr(d2),
            n1 * G,
            0.5 * n1 * G + vega,
            n1 * G / F,
            gg + n1 * G,
            0.5 * gg + G * gb + 0.5 * n1 * G,
            0.25 * gg + G * gb + 0.25 * n1 * G + vega * (d1 * d2 - 1.0) / (2.0 * b),
            gg / (F * F)};
}

void check(std::span<const double> p) {
    const bool theta_ok = std::all_of(p.begin() + 5, p.end(), [](double t) { return t > 0.0; });
    if (!(p[0] > 0.0 && p[1] >= 0.0 && p[2] > 0.0 && p[3] > 0.0 && std::fabs(p[4]) < 1.0 &&
          theta_ok))
        throw std::invalid_argument("heston parameters out of range");
}

class Sums {
public:
    Sums(std::span<double> s, std::size_t width) : s_(s), w_(width) {}

    void add(std::size_t j, double c, std::span<const double> g, std::span<const double> h) {
        double* a = s_.data() + j * w_;
        a[0] += c;
        a[1] += c * c;
        a += 2;
        for (double x : g) {
            *a++ += x;
            *a++ += x * x;
        }
        for (double x : h) {
            *a++ += x;
            *a++ += x * x;
        }
    }

private:
    std::span<double> s_;
    std::size_t w_;
};

void validate(std::size_t m, double T, const QEOptions& opt, std::size_t n_paths) {
    if (m == 0 || opt.n_steps < 1 || opt.n_steps % static_cast<int>(m))
        throw std::invalid_argument("n_steps must be a positive multiple of the theta buckets");
    if (!(T > 0.0) || n_paths < 2) throw std::invalid_argument("need T > 0 and two paths");
    if (!(opt.psi_c >= 1.0 && opt.psi_c <= 2.0))
        throw std::invalid_argument("psi_c must lie in [1, 2]");
    if (opt.antithetic) throw std::invalid_argument("greeks do not take antithetic paths");
}

void moments(std::span<const double> sums, std::size_t width, std::size_t col, std::size_t n,
             double& mean, double& se) {
    double s = 0.0, s2 = 0.0;
    for (std::size_t b = 0; b * width < sums.size(); ++b) {
        s += sums[b * width + col];
        s2 += sums[b * width + col + 1];
    }
    const double N = static_cast<double>(n);
    mean = s / N;
    se = std::sqrt(std::max(s2 / N - mean * mean, 0.0) / (N - 1.0));
}

using Hyper = fwd::Dual<1, D1>;

Hyper hyper(double x) {
    Hyper r(D1::seed(x, 0));
    r.d[0] = 1.0;
    return r;
}

constexpr const char* kNoMartingale =
    "martingale correction undefined at this step size, use a smaller dt";

class ScorePath {
public:
    ScorePath(std::span<const double> p, std::size_t row, double T, const QEOptions& opt)
        : p_(p.begin(), p.end()),
          row_(row),
          sim_(p[2], p[3], p[4], T / opt.n_steps, opt.psi_c, opt.martingale),
          step_(lift(2, 2), lift(3, 3), lift(4, 4), T / opt.n_steps, opt.psi_c, opt.martingale),
          per_(static_cast<std::size_t>(opt.n_steps) / (p.size() - 5)) {}

    [[gnu::flatten]] bool operator()(std::span<const double> u, double& a, double& b,
                                     std::span<double> d) const {
        std::fill(d.begin(), d.end(), 0.0);
        a = b = 0.0;
        double v = p_[1];
        for (std::size_t k = 0; k < u.size(); ++k) {
            const std::size_t j = 5 + k / per_;
            double vn = v, dx = 0.0, w = 0.0;
            if (!sim_.variance(vn, p_[j], u[k], dx, w)) return false;
            Jet2 jv = k == 0 ? lift(0, 1) : Jet2(v), jdx, jw, lq;
            if (!step_.scored(jv, lift(1, j), vn, jdx, jw, lq)) return false;
            const std::array<std::size_t, 5> at{1, j, 2, 3, 4};
            scatter(d, 0, at, jdx);
            scatter(d, 1, at, jw);
            scatter(d, 2, at, lq);
            a += dx;
            b += w;
            v = vn;
        }
        return true;
    }

private:
    Jet2 lift(std::size_t slot, std::size_t i) const {
        Jet2 r(Jet::seed(p_[i], slot));
        r.d[0] = row_ == i ? 1.0 : 0.0;
        return r;
    }

    void scatter(std::span<double> d, std::size_t q, const std::array<std::size_t, 5>& at,
                 const Jet2& y) const {
        const std::size_t n = p_.size();
        double* g = d.data() + q * n;
        double* r = d.data() + (3 + q) * n;
        for (std::size_t l = 0; l < 5; ++l) {
            g[at[l]] += y.v.d[l];
            r[at[l]] += y.d[0].d[l];
        }
    }

    std::vector<double> p_;
    std::size_t row_;
    QEStep<double> sim_;
    QEStep<Jet2> step_;
    std::size_t per_;
};

void likelihood_ratio(std::span<const double> p, double T, const QEOptions& opt,
                      std::span<const double> K, std::size_t row, std::uint64_t seed,
                      unsigned threads, std::size_t n_paths, const GreeksOut& out) {
    const std::size_t n_in = p.size(), n_k = K.size();
    const std::size_t steps = static_cast<std::size_t>(opt.n_steps);
    const bool second = !out.hess.empty();
    const double F = p[0];
    const ScorePath path(p, second ? row : n_in, T, opt);
    const Ziggurat& normal = ziggurat();
    std::atomic<bool> ok{true};

    const auto sweep = [&](std::uint64_t s, std::size_t n, const std::vector<double>* base,
                           std::size_t stride) {
        const std::size_t w = stride * n_k;
        std::vector<double> sums((n + kBlock - 1) / kBlock * w, 0.0);
        for_blocks(n, s, threads, [&](Xoshiro256& g, std::size_t begin, std::size_t end) {
            Sums acc{std::span<double>(sums).subspan(begin / kBlock * w, w), stride};
            std::vector<double> u(steps), d(6 * n_in), gk(n_in), e(n_in), hk(n_in);
            const double *da = d.data(), *db = da + n_in, *ds = db + n_in;
            const double *ra = ds + n_in, *rb = ra + n_in, *rs = rb + n_in;
            for (std::size_t i = begin; i < end; ++i) {
                for (std::size_t k = 0; k < steps; ++k) {
                    u[k] = g.uniform();
                    normal(g);
                }
                double a = 0.0, b = 0.0;
                if (!path(u, a, b, d)) {
                    ok.store(false, std::memory_order_relaxed);
                    return;
                }
                for (std::size_t j = 0; j < n_k; ++j) {
                    const Payoff c = call(F, a, b, K[j], true);
                    for (std::size_t q = 0; q < n_in; ++q) gk[q] = c.ca * da[q] + c.cb * db[q];
                    gk[0] += c.cF;
                    if (!base) {
                        acc.add(j, c.c, gk, {});
                        continue;
                    }
                    const double* gb = base->data() + j * (1 + n_in);
                    const double dc = c.c - gb[0];
                    for (std::size_t q = 0; q < n_in; ++q) e[q] = gk[q] + dc * ds[q];
                    if (second) {
                        const double aq = da[row], bq = db[row], sq = ds[row];
                        const double gq = gk[row] - gb[1 + row];
                        for (std::size_t q = 0; q < n_in; ++q)
                            hk[q] = c.caa * da[q] * aq + c.cab * (da[q] * bq + aq * db[q]) +
                                    c.cbb * db[q] * bq + c.ca * ra[q] + c.cb * rb[q] +
                                    gq * ds[q] + (gk[q] - gb[1 + q]) * sq +
                                    dc * (rs[q] + sq * ds[q]);
                        if (row == 0) {
                            for (std::size_t q = 0; q < n_in; ++q)
                                hk[q] += (c.caa * da[q] + c.cab * db[q]) / F;
                            hk[0] += c.cFF;
                        } else {
                            hk[0] += (c.caa * aq + c.cab * bq) / F;
                        }
                    }
                    acc.add(j, c.c, e, std::span<const double>(hk).first(second ? n_in : 0));
                }
            }
        });
        if (!ok) throw std::domain_error(kNoMartingale);
        return sums;
    };

    const std::size_t n_pilot = std::max<std::size_t>(n_paths / 16, 1024);
    const std::size_t pilot_stride = 2 + 2 * n_in;
    const auto pilot = sweep(seed ^ 0x6a09e667f3bcc909ULL, n_pilot, nullptr, pilot_stride);
    std::vector<double> base(n_k * (1 + n_in));
    for (std::size_t j = 0; j < n_k; ++j)
        for (std::size_t q = 0; q <= n_in; ++q) {
            double se = 0.0;
            moments(pilot, pilot_stride * n_k, j * pilot_stride + 2 * q, n_pilot,
                    base[j * (1 + n_in) + q], se);
        }

    const std::size_t stride = 2 + 2 * n_in * (second ? 2 : 1), w = stride * n_k;
    const auto sums = sweep(seed, n_paths, &base, stride);
    for (std::size_t j = 0; j < n_k; ++j) {
        const std::size_t at = j * stride;
        moments(sums, w, at, n_paths, out.price[j], out.price_se[j]);
        for (std::size_t i = 0; i < n_in; ++i) {
            const std::size_t o = j * n_in + i;
            moments(sums, w, at + 2 + 2 * i, n_paths, out.grad[o], out.grad_se[o]);
            if (second)
                moments(sums, w, at + 2 + 2 * (n_in + i), n_paths, out.hess[o], out.hess_se[o]);
        }
    }
}

}

void heston_qe_greeks(const HestonTerm& h, double F, double T, const QEOptions& opt,
                      std::span<const double> K, const GreeksSpec& spec, std::uint64_t seed,
                      unsigned threads, std::size_t n_paths, const GreeksOut& out) {
    const std::size_t m = h.theta.size(), n_in = greek_inputs(m), n_k = K.size();
    validate(m, T, opt, n_paths);
    if (out.price.size() != n_k || out.price_se.size() != n_k || out.grad.size() != n_k * n_in ||
        out.grad_se.size() != n_k * n_in)
        throw std::invalid_argument("output spans do not match the strikes and inputs");
    const bool second = !out.hess.empty();
    const std::size_t row = spec.row;
    if (second && (out.hess.size() != n_k * n_in || out.hess_se.size() != n_k * n_in))
        throw std::invalid_argument("hessian spans do not match the strikes and inputs");
    if (second && (!spec.mixed || spec.mode == Sens::price || spec.mode == Sens::bump))
        throw std::invalid_argument("a hessian row needs the mixed estimator and AD");
    if (second && row >= n_in) throw std::invalid_argument("hessian row out of range");
    if (second && row > 0 && spec.mode != Sens::aad && spec.mode != Sens::preacc &&
        spec.mode != Sens::lr)
        throw std::invalid_argument("hessian rows other than F need the aad tape");
    if (spec.mode == Sens::lr && !spec.mixed)
        throw std::invalid_argument("the likelihood ratio needs the mixed estimator");

    std::vector<double> p{F, h.v0, h.kappa, h.xi, h.rho};
    p.insert(p.end(), h.theta.begin(), h.theta.end());
    check(p);
    if (spec.mode == Sens::lr)
        return likelihood_ratio(p, T, opt, K, row, seed, threads, n_paths, out);

    std::vector<double> dh(n_in);
    std::vector<std::vector<double>> bumped;
    if (spec.mode == Sens::bump) {
        if (!(spec.bump > 0.0)) throw std::invalid_argument("bump must be positive");
        for (std::size_t i = 0; i < n_in; ++i) {
            dh[i] = spec.bump * std::max(std::fabs(p[i]), 1.0);
            for (double s : {1.0, -1.0}) {
                bumped.push_back(p);
                bumped.back()[i] += s * dh[i];
                check(bumped.back());
            }
        }
    }

    const bool mixed = spec.mixed;
    const std::size_t steps = static_cast<std::size_t>(opt.n_steps);
    const std::size_t stride = 2 + 2 * n_in * (second ? 2 : 1), w = stride * n_k;
    const std::size_t blocks = (n_paths + kBlock - 1) / kBlock;
    std::vector<double> sums(blocks * w, 0.0);
    std::atomic<bool> ok{true};
    const Ziggurat& normal = ziggurat();

    for_blocks(n_paths, seed, threads, [&](Xoshiro256& g, std::size_t begin, std::size_t end) {
        Sums acc{std::span<double>(sums).subspan(begin / kBlock * w, w), stride};
        std::vector<double> u(steps), z(steps), da(n_in), db(n_in), gk(n_in), hk(n_in);
        std::vector<double> dda(n_in), ddb(n_in), dp(n_in);
        struct {
            bool hit = false;
            double w = 0.0;
            D1 a, b;
        } atom;
        const auto draw = [&] {
            for (std::size_t k = 0; k < steps; ++k) {
                u[k] = g.uniform();
                z[k] = normal(g);
            }
        };
        const auto chain = [&](double a, double b, bool with_grad) {
            for (std::size_t j = 0; j < n_k; ++j) {
                const Payoff c = call(F, a, b, K[j], mixed);
                for (std::size_t i = 0; i < n_in; ++i) gk[i] = c.ca * da[i] + c.cb * db[i];
                gk[0] += c.cF;
                if (second) {
                    const double aq = da[row], bq = db[row];
                    for (std::size_t i = 0; i < n_in; ++i)
                        hk[i] = c.caa * da[i] * aq + c.cab * (da[i] * bq + aq * db[i]) +
                                c.cbb * db[i] * bq + c.ca * dda[i] + c.cb * ddb[i];
                    if (row == 0) {
                        for (std::size_t i = 0; i < n_in; ++i)
                            hk[i] += (c.caa * da[i] + c.cab * db[i]) / F;
                        hk[0] += c.cFF;
                    } else {
                        hk[0] += (c.caa * aq + c.cab * bq) / F;
                    }
                    if (atom.hit) {
                        const Payoff t = call(F, atom.a.v, atom.b.v, K[j], mixed);
                        const double lam = atom.w * (t.ca * atom.a.d[0] + t.cb * atom.b.d[0]);
                        for (std::size_t i = 0; i < n_in; ++i) hk[i] += lam * dp[i];
                    }
                }
                acc.add(j, c.c, std::span<const double>(gk).first(with_grad ? n_in : 0),
                        std::span<const double>(hk).first(second ? n_in : 0));
            }
        };
        const auto fail = [&] { ok.store(false, std::memory_order_relaxed); };

        switch (spec.mode) {
        case Sens::lr:
            break;
        case Sens::price: {
            const Path<double> path(p, T, opt, mixed);
            for (std::size_t i = begin; i < end; ++i) {
                draw();
                double a = 0.0, b = 0.0;
                if (!path(u, z, a, b)) return fail();
                chain(a, b, false);
            }
            break;
        }
        case Sens::aad:
        case Sens::preacc: {
            aad::Tape& tape = aad::tape();
            tape.clear();
            std::vector<aad::Number> in;
            for (double x : p) in.push_back(aad::Number::input(x));
            std::vector<std::array<double, 2>> adj2;
            std::vector<std::array<double, 1>> adj1;
            const auto pull = [&](const auto& adj, std::size_t lane, std::vector<double>& to) {
                for (std::size_t k = 0; k < n_in; ++k) {
                    const std::uint32_t j = in[k].index();
                    to[k] = j < adj.size() ? adj[j][lane] : 0.0;
                }
            };
            const auto run = [&](const auto& path) {
                const std::size_t mark = tape.size();
                for (std::size_t i = begin; i < end; ++i) {
                    draw();
                    tape.rewind(mark);
                    aad::Number a, b;
                    if (!path(u, z, a, b)) return false;
                    if (mixed) {
                        tape.backward<2>({a.index(), b.index()}, adj2);
                        pull(adj2, 0, da);
                        pull(adj2, 1, db);
                    } else {
                        tape.backward<1>({a.index()}, adj1);
                        pull(adj1, 0, da);
                    }
                    chain(a.value(), b.value(), true);
                }
                return true;
            };
            const auto run_row = [&](const auto& path) {
                const Tail tail(p, T, opt);
                const std::size_t mark = tape.size();
                std::vector<std::array<double, 4>> adj4;
                std::vector<std::array<double, 5>> adj5;
                const auto pick = [&](std::size_t i) {
                    std::uint64_t s = seed ^ (0xd1b54a32d192ed03ULL * (i + 1));
                    return static_cast<std::size_t>(splitmix64(s) % steps);
                };
                for (std::size_t i = begin; i < end; ++i) {
                    draw();
                    tape.rewind(mark);
                    Tangent a, b;
                    Probe<Tangent> at{pick(i)};
                    if (!path(u, z, a, b, spec.kink ? &at : nullptr)) return false;
                    const std::array<std::uint32_t, 4> out{a.v.index(), b.v.index(),
                                                           a.d[0].index(), b.d[0].index()};
                    atom.hit = spec.kink && at.hit;
                    if (atom.hit) {
                        if (!tail(u, at, atom.a, atom.b)) return false;
                        const double q = 1.0 - at.p.v.value();
                        atom.w = static_cast<double>(steps) * at.m.v.value() / (q * q) *
                                 at.p.d[0].value();
                        tape.backward<5>({out[0], out[1], out[2], out[3], at.p.v.index()}, adj5);
                        pull(adj5, 0, da);
                        pull(adj5, 1, db);
                        pull(adj5, 2, dda);
                        pull(adj5, 3, ddb);
                        pull(adj5, 4, dp);
                    } else {
                        tape.backward<4>(out, adj4);
                        pull(adj4, 0, da);
                        pull(adj4, 1, db);
                        pull(adj4, 2, dda);
                        pull(adj4, 3, ddb);
                    }
                    chain(a.v.value(), b.v.value(), true);
                }
                return true;
            };
            bool done = false;
            if (second && row > 0 && spec.mode == Sens::preacc) {
                done = run_row(StepRow(in, row, T, opt));
            } else if (second && row > 0) {
                std::vector<Tangent> tin;
                for (std::size_t k = 0; k < n_in; ++k)
                    tin.push_back(k == row ? Tangent::seed(in[k], 0) : Tangent(in[k]));
                done = run_row(Path<Tangent>(tin, T, opt, true));
            } else if (spec.mode == Sens::aad)
                done = run(Path<aad::Number>(in, T, opt, mixed));
            else
                done = run(StepPath(in, T, opt, mixed));
            if (!done) return fail();
            break;
        }
        case Sens::forward: {
            std::vector<Path<Lane>> group;
            for (std::size_t lo = 0; lo < n_in; lo += kLanes) {
                std::vector<Lane> in;
                for (std::size_t k = 0; k < n_in; ++k)
                    in.push_back(k >= lo && k < lo + kLanes ? Lane::seed(p[k], k - lo)
                                                            : Lane(p[k]));
                group.emplace_back(std::move(in), T, opt, mixed);
            }
            for (std::size_t i = begin; i < end; ++i) {
                draw();
                Lane a, b;
                for (std::size_t r = 0; r < group.size(); ++r) {
                    if (!group[r](u, z, a, b)) return fail();
                    for (std::size_t l = 0; l < kLanes && r * kLanes + l < n_in; ++l) {
                        da[r * kLanes + l] = a.d[l];
                        db[r * kLanes + l] = b.d[l];
                    }
                }
                chain(a.v, b.v, true);
            }
            break;
        }
        case Sens::bump: {
            const Path<double> base(p, T, opt, mixed);
            std::vector<Path<double>> shifted;
            for (const auto& q : bumped) shifted.emplace_back(q, T, opt, mixed);
            std::vector<double> sa(shifted.size()), sb(shifted.size());
            for (std::size_t i = begin; i < end; ++i) {
                draw();
                double a = 0.0, b = 0.0;
                if (!base(u, z, a, b)) return fail();
                for (std::size_t k = 0; k < shifted.size(); ++k)
                    if (!shifted[k](u, z, sa[k], sb[k])) return fail();
                for (std::size_t j = 0; j < n_k; ++j) {
                    for (std::size_t k = 0; k < n_in; ++k) {
                        const std::size_t up = 2 * k, dn = 2 * k + 1;
                        const double cu = call(bumped[up][0], sa[up], sb[up], K[j], mixed).c;
                        const double cd = call(bumped[dn][0], sa[dn], sb[dn], K[j], mixed).c;
                        gk[k] = (cu - cd) / (2.0 * dh[k]);
                    }
                    acc.add(j, call(F, a, b, K[j], mixed).c, gk, {});
                }
            }
            break;
        }
        }
    });
    if (!ok) throw std::domain_error(kNoMartingale);

    for (std::size_t j = 0; j < n_k; ++j) {
        const std::size_t at = j * stride;
        moments(sums, w, at, n_paths, out.price[j], out.price_se[j]);
        for (std::size_t i = 0; i < n_in; ++i) {
            const std::size_t o = j * n_in + i;
            moments(sums, w, at + 2 + 2 * i, n_paths, out.grad[o], out.grad_se[o]);
            if (second)
                moments(sums, w, at + 2 + 2 * (n_in + i), n_paths, out.hess[o], out.hess_se[o]);
        }
    }
}

void heston_qe_v0(const HestonTerm& h, double F, double T, const QEOptions& opt,
                  std::span<const double> K, std::uint64_t seed, unsigned threads,
                  std::size_t n_paths, const V0Out& out) {
    const std::size_t m = h.theta.size(), n_k = K.size();
    validate(m, T, opt, n_paths);
    if (out.price.size() != n_k || out.price_se.size() != n_k || out.sens.size() != 3 * n_k ||
        out.sens_se.size() != 3 * n_k)
        throw std::invalid_argument("output spans do not match the strikes");
    std::vector<double> p{F, h.v0, h.kappa, h.xi, h.rho};
    p.insert(p.end(), h.theta.begin(), h.theta.end());
    check(p);

    const std::size_t steps = static_cast<std::size_t>(opt.n_steps), per = steps / m;
    const double dt = T / opt.n_steps, th = h.theta[0];
    const QEStep<double> step(h.kappa, h.xi, h.rho, dt, opt.psi_c, opt.martingale);
    const QEStep<Hyper> first(h.kappa, h.xi, h.rho, dt, opt.psi_c, opt.martingale);
    const double vbar = th + (h.v0 - th) * std::exp(-h.kappa * dt);
    Hyper hv = hyper(h.v0), hdx, hw;
    if (!first.pinned(hv, th, vbar, hdx, hw)) throw std::domain_error(kNoMartingale);
    const double dx1 = hdx.v.d[0], dx2 = hdx.d[0].d[0], w1 = hw.v.d[0];

    const std::size_t stride = 8, w = stride * n_k;
    std::vector<double> sums((n_paths + kBlock - 1) / kBlock * w, 0.0);
    std::atomic<bool> ok{true};
    const Ziggurat& normal = ziggurat();

    for_blocks(n_paths, seed, threads, [&](Xoshiro256& g, std::size_t begin, std::size_t end) {
        Sums acc{std::span<double>(sums).subspan(begin / kBlock * w, w), stride};
        std::vector<double> u(steps);
        std::array<double, 3> s{};
        const auto rest = [&](double v, double& a, double& b) {
            double dx = 0.0, dw = 0.0;
            for (std::size_t k = 1; k < steps; ++k) {
                if (!step.variance(v, h.theta[k / per], u[k], dx, dw)) return false;
                a += dx;
                b += dw;
            }
            return true;
        };
        for (std::size_t i = begin; i < end; ++i) {
            for (std::size_t k = 0; k < steps; ++k) {
                u[k] = g.uniform();
                normal(g);
            }
            double v = h.v0, a = 0.0, b = 0.0, vc = h.v0, ac = 0.0, bc = 0.0;
            if (!step.variance(v, th, u[0], a, b) || !step.pinned(vc, th, vbar, ac, bc) ||
                !rest(v, a, b) || !rest(vc, ac, bc)) {
                ok.store(false, std::memory_order_relaxed);
                return;
            }
            const Hyper lq = first.log_density(hyper(h.v0), th, v);
            const double s1 = lq.v.d[0], s2 = lq.d[0].d[0];
            for (std::size_t j = 0; j < n_k; ++j) {
                const Payoff c = call(F, a, b, K[j], true), r = call(F, ac, bc, K[j], true);
                const double c0 = c.ca * dx1 + c.cb * w1, r0 = r.ca * dx1 + r.cb * w1;
                const double d = c.c - r.c;
                s[0] = d * s1 + c0;
                s[1] = d * (s1 * s1 + s2) + 2.0 * (c0 - r0) * s1 + c.caa * dx1 * dx1 +
                       2.0 * c.cab * dx1 * w1 + c.cbb * w1 * w1 + c.ca * dx2;
                s[2] = (c.cF - r.cF) * s1 + (c.caa * dx1 + c.cab * w1) / F;
                acc.add(j, c.c, s, {});
            }
        }
    });
    if (!ok) throw std::domain_error(kNoMartingale);

    for (std::size_t j = 0; j < n_k; ++j) {
        moments(sums, w, j * stride, n_paths, out.price[j], out.price_se[j]);
        for (std::size_t i = 0; i < 3; ++i)
            moments(sums, w, j * stride + 2 + 2 * i, n_paths, out.sens[3 * j + i],
                    out.sens_se[3 * j + i]);
    }
}

}
