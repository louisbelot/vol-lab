#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

#include "vl/mc.hpp"

namespace vl {

struct UniformGrid {
    double lo, hi;
    std::size_t n;

    double step() const noexcept { return n > 1 ? (hi - lo) / static_cast<double>(n - 1) : 0.0; }
    double at(std::size_t j) const noexcept {
        return j + 1 == n ? hi : lo + static_cast<double>(j) * step();
    }
    double interp(std::span<const double> f, double x) const noexcept;
};

void conditional_mean(std::span<const double> x, std::span<const double> y,
                      std::span<const double> s, double h, const UniformGrid& grid,
                      std::span<double> out, unsigned threads);

enum class Regression { kernel, conditional };

enum class Floor { silverman, width };

struct LocalVarTable {
    UniformGrid k;
    std::span<const double> values;
};

struct LsvSpec {
    std::span<const double> t;
    LocalVarTable lv;
    std::size_t n_grid = 81, n_lv = 401;
    double kappa = 1.5, tail = 1e-3, smooth = 0.0;
    Regression regression = Regression::kernel;
    Floor floor = Floor::silverman;
};

struct LeverageOut {
    std::span<double> lo, hi, values;
};

struct Watch {
    std::span<double> end, low, high;
    std::size_t every = 1;
    double carry = 0.0;
};

void lsv_calibrate(const Heston& h, const LsvSpec& spec, std::size_t n_paths,
                   std::uint64_t seed, unsigned threads, const LeverageOut& out,
                   const Watch& watch = {});

struct LeverageIn {
    std::span<const double> t, lo, hi, values;
    std::size_t n_lv;
};

void lsv_paths(const Heston& h, const LeverageIn& lev, int n_steps, int every,
               std::uint64_t seed, unsigned threads, std::size_t n_paths, std::span<double> out);

struct LiftedBergomi {
    std::span<const double> drift, c, decay, root;
    double eta, rho;
};

void rlsv_calibrate(const LiftedBergomi& m, const LsvSpec& spec, std::size_t n_paths,
                    std::uint64_t seed, unsigned threads, const LeverageOut& out,
                    const Watch& watch = {});

void rlsv_paths(const LiftedBergomi& m, const LeverageIn& lev, int n_steps, int every,
                std::uint64_t seed, unsigned threads, std::size_t n_paths, std::span<double> out);

}
