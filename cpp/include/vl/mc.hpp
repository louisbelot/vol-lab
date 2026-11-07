#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

#include "vl/paths.hpp"

namespace vl {

struct Heston {
    double v0, kappa, theta, xi, rho;
};

struct QEOptions {
    int n_steps = 32;
    bool martingale = true;
    double psi_c = 1.5;
    bool antithetic = false;
};

void heston_qe(const Heston& h, double F, double T, const QEOptions& opt, std::uint64_t seed,
               unsigned threads, std::span<double> S, std::span<double> v);

void gbm_averages(double S0, double T, double r, double q, double sigma, int n_fix, bool antithetic,
                  std::uint64_t seed, unsigned threads, std::span<double> arith,
                  std::span<double> geo);

struct BarrierPaths {
    std::span<double> ST, alive, hit;
};

void barrier_paths(double S0, double T, double r, double q, double sigma, double H, bool down,
                   int n_steps, bool bridge, bool antithetic, std::uint64_t seed, unsigned threads,
                   const BarrierPaths& out);

}
