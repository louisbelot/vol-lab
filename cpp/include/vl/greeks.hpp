#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

#include "vl/mc.hpp"

namespace vl {

struct HestonTerm {
    double v0, kappa, xi, rho;
    std::span<const double> theta;
};

enum class Sens { price, aad, forward, bump, preacc, lr };

struct GreeksSpec {
    Sens mode = Sens::aad;
    bool mixed = false;
    double bump = 1e-4;
    std::size_t row = 0;
    bool kink = false;
};

struct GreeksOut {
    std::span<double> price, price_se, grad, grad_se, hess = {}, hess_se = {};
};

struct V0Out {
    std::span<double> price, price_se, sens, sens_se;
};

constexpr std::size_t greek_inputs(std::size_t n_theta) noexcept { return 5 + n_theta; }

void heston_qe_greeks(const HestonTerm& h, double F, double T, const QEOptions& opt,
                      std::span<const double> K, const GreeksSpec& spec, std::uint64_t seed,
                      unsigned threads, std::size_t n_paths, const GreeksOut& out);

void heston_qe_v0(const HestonTerm& h, double F, double T, const QEOptions& opt,
                  std::span<const double> K, std::uint64_t seed, unsigned threads,
                  std::size_t n_paths, const V0Out& out);

}
