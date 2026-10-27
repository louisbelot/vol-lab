#pragma once

#include <cstdint>
#include <span>
#include <vector>

namespace vl {

struct RoughBergomi {
    double eta, H, rho;
};

struct RBPaths {
    std::span<double> log_s, log_s1, qv;
};

double bstar(int k, double alpha);
std::vector<double> hybrid_kernel(double H, double dt, int n);
std::vector<double> hybrid_variance(double H, double dt, int n);

void rbergomi(const RoughBergomi& m, double T, std::span<const double> xi, bool antithetic,
              std::uint64_t seed, unsigned threads, const RBPaths& out);

void mixed_otm(std::span<const double> log_s1, std::span<const double> qv, double rho,
               bool antithetic, std::span<const double> k, unsigned threads,
               std::span<double> price, std::span<double> se);

}
