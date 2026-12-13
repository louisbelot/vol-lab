#include "vl/lifted.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "vl/parallel.hpp"
#include "vl/rng.hpp"
#include "vl/ziggurat.hpp"

namespace vl {

namespace {

constexpr std::size_t kChunk = 4096;

using State = std::array<double, kMaxFactors>;

void check(const LiftedHeston& m) {
    const std::size_t n = m.c.size();
    if (n < 1 || n > kMaxFactors) throw std::invalid_argument("lift needs 1 to 16 factors");
    if (m.x.size() != n || m.flow.size() != n * n || m.shift.size() != n)
        throw std::invalid_argument("lift arrays disagree in size");
    if (!(m.nu > 0.0) || !(std::abs(m.rho) < 1.0) || !(m.v0 >= 0.0))
        throw std::invalid_argument("need nu > 0, |rho| < 1 and v0 >= 0");
}

class Stepper {
public:
    Stepper(const LiftedHeston& m, double h)
        : m_(m), n_(m.c.size()), h_(h), a_(std::sqrt(1.0 - m.rho * m.rho)),
          j_(static_cast<std::size_t>(std::min_element(m.x.begin(), m.x.end()) - m.x.begin())) {
        for (std::size_t i = 0; i < n_; ++i) cbar_ += m.c[i];
        z_ = m.nu * cbar_ * m.nu * cbar_ * h;
    }

    double variance(const State& s) const noexcept {
        double v = m_.v0;
        for (std::size_t i = 0; i < n_; ++i) v += m_.c[i] * s[i];
        return v;
    }

    void drift(const State& in, State& out) const noexcept {
        for (std::size_t i = 0; i < n_; ++i) {
            double acc = m_.shift[i];
            for (std::size_t k = 0; k < n_; ++k) acc += m_.flow[i * n_ + k] * in[k];
            out[i] = acc;
        }
    }

    double bs(double v, double g) const noexcept {
        const double vp = std::max(v, 0.0);
        return a_ * std::sqrt(vp * h_) * g - 0.5 * a_ * a_ * vp * h_;
    }

    void step(State& s, double& x, double& v, double u_order, double g, double u) const noexcept {
        const bool first = u_order < 0.5;
        if (first) x += bs(v, g);
        State y{}, s1{};
        drift(s, y);
        const double vm = variance(y);
        const double dy = (three_point(std::max(vm, 0.0), z_).draw(u) - vm) / cbar_;
        for (std::size_t i = 0; i < n_; ++i) y[i] += dy;
        drift(y, s1);
        const double v1 = variance(s1);
        const double iv = 0.5 * (v + v1) * h_;
        const double dm = s1[j_] - s[j_] + m_.x[j_] * 0.5 * (s[j_] + s1[j_]) * h_ +
                          m_.lam * (iv - m_.theta * h_);
        x += m_.rho / m_.nu * dm - 0.5 * m_.rho * m_.rho * iv;
        s = s1;
        v = v1;
        if (!first) x += bs(v, g);
    }

private:
    const LiftedHeston& m_;
    std::size_t n_;
    double h_, a_, cbar_ = 0.0, z_ = 0.0;
    std::size_t j_;
};

}

ThreePoint three_point(double x, double z) noexcept {
    const double A = (6.0 + std::sqrt(3.0)) / 4.0;
    const double r = std::sqrt((3.0 * x + A * A * z) * z);
    const double lo = r - 0.75 * z, hi = r + 0.75 * z;
    const std::array<double, 3> d{A * z - r, (A - 0.75) * z, A * z + r};
    const double g = 1.0 / (2.0 * r * lo * hi);
    const double xz = x * z;
    return {{x + d[0], x + d[1], x + d[2]},
            {(xz + d[1] * d[2]) * hi * g, -(xz + d[0] * d[2]) * 2.0 * r * g,
             (xz + d[0] * d[1]) * lo * g}};
}

void lifted_weak(const LiftedHeston& m, double T, int n_steps, int every, std::uint64_t seed,
                 unsigned threads, std::size_t n_paths, const Monitored& out) {
    check(m);
    if (!(T > 0.0) || n_steps < 1 || every < 1 || n_steps % every)
        throw std::invalid_argument("steps must split into whole monitoring blocks");
    if (out.x.size() != n_paths || out.lo.size() != n_paths || out.hi.size() != n_paths ||
        out.v.size() != n_paths)
        throw std::invalid_argument("output has the wrong size");

    const Stepper step(m, T / n_steps);
    const Ziggurat& normal = ziggurat();
    const std::size_t nc = (n_paths + kChunk - 1) / kChunk;
    const std::vector<Xoshiro256> seeds = streams(seed, nc);
    parallel_for(nc, threads, [&](std::size_t c) {
        Xoshiro256 g = seeds[c];
        const std::size_t first = c * kChunk, last = std::min(first + kChunk, n_paths);
        for (std::size_t p = first; p < last; ++p) {
            State s{};
            double x = 0.0, v = m.v0, lo = 0.0, hi = 0.0;
            for (int i = 1; i <= n_steps; ++i) {
                const double u_order = g.uniform();
                const double z = normal(g);
                step.step(s, x, v, u_order, z, g.uniform());
                if (i % every == 0) {
                    lo = std::min(lo, x);
                    hi = std::max(hi, x);
                }
            }
            out.x[p] = x;
            out.lo[p] = lo;
            out.hi[p] = hi;
            out.v[p] = v;
        }
    });
}

}
