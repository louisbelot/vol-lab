#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace vl {

struct ThreePoint {
    std::array<double, 3> y;
    std::array<double, 3> p;

    double draw(double u) const noexcept { return u < p[0] ? y[0] : u < p[0] + p[1] ? y[1] : y[2]; }
};

ThreePoint three_point(double x, double z) noexcept;

struct LiftedHeston {
    double v0, lam, theta, nu, rho;
    std::span<const double> c, x;
    std::span<const double> flow, shift;
};

struct Monitored {
    std::span<double> x, lo, hi, v;
};

inline constexpr std::size_t kMaxFactors = 16;

void lifted_weak(const LiftedHeston& m, double T, int n_steps, int every, std::uint64_t seed,
                 unsigned threads, std::size_t n_paths, const Monitored& out);

}
