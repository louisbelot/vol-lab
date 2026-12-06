#include <chrono>
#include <cmath>
#include <cstdlib>
#include <format>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

#include "vl/lsv.hpp"
#include "vl/parallel.hpp"

namespace {

std::vector<double> step_cov(const std::vector<double>& x, double dt) {
    const std::size_t n = x.size() + 1;
    std::vector<double> C(n * n);
    auto gram = [dt](double s) { return -std::expm1(-s * dt) / s; };
    C[0] = dt;
    for (std::size_t j = 1; j < n; ++j) {
        C[j] = C[j * n] = gram(x[j - 1]);
        for (std::size_t k = 1; k < n; ++k) C[j * n + k] = gram(x[j - 1] + x[k - 1]);
    }
    return C;
}

std::vector<double> pivoted_cholesky(const std::vector<double>& C, std::size_t n) {
    std::vector<double> R(n * n, 0.0), d(n);
    std::vector<bool> used(n, false);
    for (std::size_t i = 0; i < n; ++i) d[i] = C[i * n + i];
    for (std::size_t j = 0; j < n; ++j) {
        std::size_t p = n;
        double best = 1e-12;
        for (std::size_t i = 0; i < n; ++i)
            if (!used[i] && d[i] / C[i * n + i] > best) {
                best = d[i] / C[i * n + i];
                p = i;
            }
        if (p == n) break;
        used[p] = true;
        R[p * n + j] = std::sqrt(d[p]);
        for (std::size_t i = 0; i < n; ++i) {
            if (used[i]) continue;
            double s = C[i * n + p];
            for (std::size_t k = 0; k < j; ++k) s -= R[i * n + k] * R[p * n + k];
            R[i * n + j] = s / R[p * n + j];
            d[i] -= R[i * n + j] * R[i * n + j];
        }
    }
    return R;
}

std::vector<double> rotated(std::vector<double> R, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) {
        double s = 0.0;
        for (std::size_t j = 0; j < n; ++j) s += R[i * n + j];
        for (std::size_t j = 0; j < n; ++j) R[i * n + j] -= 2.0 * s / static_cast<double>(n);
    }
    return R;
}

}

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
        std::vector<double> c(nf, 1.0 / static_cast<double>(nf)), decay(nf), x(nf);
        for (std::size_t j = 0; j < nf; ++j) {
            x[j] = std::pow(8.0, static_cast<double>(j));
            decay[j] = std::exp(-x[j] * dt);
        }
        const std::vector<double> chol = pivoted_cholesky(step_cov(x, dt), nf + 1);
        const std::vector<double> drift(ns + 1, 0.05);
        vl::LsvSpec spec{t, {{-0.5, 0.5, nk}, lv}};
        spec.regression = vl::Regression::conditional;
        spec.smooth = 0.1;
        for (const auto& [kind, root] : {std::pair{"dense", rotated(chol, nf + 1)},
                                         std::pair{"pivoted", chol}}) {
            const vl::LiftedBergomi m{drift, c, decay, root, 1.5, -0.8};
            const std::string label = std::format("lifted {}f, {} root", nf, kind);
            for (unsigned threads : {1u, 0u})
                report(label.c_str(), threads, [&](unsigned w, const vl::LeverageOut& out) {
                    vl::rlsv_calibrate(m, spec, n, 1, w, out);
                });
        }
    }
}
