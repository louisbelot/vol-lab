#include <chrono>
#include <cmath>
#include <cstdlib>
#include <format>
#include <iostream>
#include <string>
#include <vector>

#include "vl/lsv.hpp"
#include "vl/parallel.hpp"

int main(int argc, char** argv) {
    const std::size_t n = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 200'000;
    const int n_steps = argc > 2 ? std::atoi(argv[2]) : 1888;
    const vl::Heston h{0.06, 8.6, 0.05, 2.2, -0.76};
    const double T = 0.228;
    const std::size_t nk = 801;
    std::vector<double> t, lv;
    for (int i = 0; i <= n_steps; ++i) t.push_back(T * i / n_steps);
    for (int i = 0; i < n_steps; ++i)
        for (std::size_t j = 0; j < nk; ++j) {
            const double k = -0.5 + static_cast<double>(j) / static_cast<double>(nk - 1);
            lv.push_back(0.03 * (1.0 - 1.5 * k + 12.0 * k * k));
        }
    const auto ns = static_cast<std::size_t>(n_steps);
    auto report = [&](const char* label, unsigned threads, auto run) {
        std::vector<double> lo(ns), hi(ns), values(ns * 401);
        const auto start = std::chrono::steady_clock::now();
        run(threads, vl::LeverageOut{lo, hi, values});
        const std::chrono::duration<double> dt = std::chrono::steady_clock::now() - start;
        const double per = 1e9 * dt.count() / (static_cast<double>(n) * n_steps);
        std::cout << std::format("{:<24} threads {:>2}  {:6.2f} s  {:5.1f} ns per particle step\n",
                                 label, vl::resolve_threads(threads), dt.count(), per);
    };
    for (auto reg : {vl::Regression::kernel, vl::Regression::conditional}) {
        vl::LsvSpec spec{t, {{-0.5, 0.5, nk}, lv}};
        spec.regression = reg;
        spec.smooth = 0.1;
        const char* label = reg == vl::Regression::kernel ? "heston kernel" : "heston conditional";
        for (unsigned threads : {1u, 0u})
            report(label, threads, [&](unsigned w, const vl::LeverageOut& out) {
                vl::lsv_calibrate(h, spec, n, 1, w, out);
            });
    }
    const double dt = T / n_steps;
    for (std::size_t nf : {4u, 8u}) {
        std::vector<double> c(nf, 1.0 / static_cast<double>(nf)), decay(nf);
        std::vector<double> root((nf + 1) * (nf + 1), 0.0);
        root[0] = std::sqrt(dt);
        for (std::size_t j = 0; j < nf; ++j) {
            const double x = std::pow(8.0, static_cast<double>(j));
            decay[j] = std::exp(-x * dt);
            root[(j + 1) * (nf + 2)] = std::sqrt(-std::expm1(-2.0 * x * dt) / (2.0 * x));
        }
        const std::vector<double> drift(ns + 1, 0.05);
        const vl::LiftedBergomi m{drift, c, decay, root, 1.5, -0.8};
        vl::LsvSpec spec{t, {{-0.5, 0.5, nk}, lv}};
        spec.regression = vl::Regression::conditional;
        spec.smooth = 0.1;
        const std::string label = std::format("lifted, {} factors", nf);
        for (unsigned threads : {1u, 0u})
            report(label.c_str(), threads, [&](unsigned w, const vl::LeverageOut& out) {
                vl::rlsv_calibrate(m, spec, n, 1, w, out);
            });
    }
}
