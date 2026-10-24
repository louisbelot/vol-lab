#include "vl/pde.hpp"

#include <algorithm>
#include <cmath>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace vl {
namespace {

double cell_average_payoff(double x, double h, double K, bool call) {
    const double k = std::log(K);
    const double a = x - 0.5 * h, b = x + 0.5 * h;
    const double m = std::clamp(k, a, b);
    const double integral = call ? std::exp(b) - std::exp(m) - K * (b - m)
                                 : K * (m - a) - (std::exp(m) - std::exp(a));
    return integral / h;
}

void thomas(double a, double b, double c, std::span<const double> d, std::span<double> x,
            std::span<double> cp) {
    const std::size_t m = d.size();
    cp[0] = c / b;
    x[0] = d[0] / b;
    for (std::size_t i = 1; i < m; ++i) {
        const double inv = 1.0 / (b - a * cp[i - 1]);
        cp[i] = c * inv;
        x[i] = (d[i] - a * x[i - 1]) * inv;
    }
    for (std::size_t i = m - 1; i-- > 0;) x[i] -= cp[i] * x[i + 1];
}

void brennan_schwartz(double a, double b, double c, std::span<const double> d,
                      std::span<const double> floor, std::span<double> x, std::span<double> bp,
                      std::span<double> dp) {
    const std::size_t m = d.size();
    bp[m - 1] = b;
    dp[m - 1] = d[m - 1];
    for (std::size_t i = m - 1; i-- > 0;) {
        const double f = c / bp[i + 1];
        bp[i] = b - f * a;
        dp[i] = d[i] - f * dp[i + 1];
    }
    x[0] = std::max(dp[0] / bp[0], floor[0]);
    for (std::size_t i = 1; i < m; ++i) x[i] = std::max((dp[i] - a * x[i - 1]) / bp[i], floor[i]);
}

}

PDEResult pde_price(double S, double K, double T, double r, double sigma, double q, bool call,
                    bool american, const PDEGrid& grid) {
    if (!(S > 0.0 && K > 0.0 && T > 0.0 && sigma > 0.0))
        throw std::invalid_argument("need S, K, T and sigma positive");
    if (grid.rannacher % 2 || grid.rannacher < 0)
        throw std::invalid_argument("rannacher must be an even number of half steps");
    if (grid.nx < 4 || grid.nt < grid.rannacher / 2 || !(grid.n_sd > 0.0))
        throw std::invalid_argument("grid too small");

    const double w = call ? 1.0 : -1.0;
    const int nx = grid.nx + grid.nx % 2;
    const int c = nx / 2;
    const double width = grid.n_sd * sigma * std::sqrt(T) + std::fabs(std::log(K / S));
    const double h = 2.0 * width / nx;

    std::vector<double> Sg(nx + 1), payoff(nx + 1), V(nx + 1);
    for (int j = 0; j <= nx; ++j) {
        const double x = std::log(S) + h * (j - c);
        Sg[j] = std::exp(x);
        payoff[j] = std::max(w * (Sg[j] - K), 0.0);
        V[j] = cell_average_payoff(x, h, K, call);
    }

    const double alpha = 0.5 * sigma * sigma / (h * h);
    const double beta = 0.5 * (r - q - 0.5 * sigma * sigma) / h;
    const double lo = alpha - beta, mid = -2.0 * alpha - r, up = alpha + beta;

    auto boundary = [&](double tau) -> std::pair<double, double> {
        if (call) {
            double hi = Sg[nx] * std::exp(-q * tau) - K * std::exp(-r * tau);
            if (american) hi = std::max(hi, Sg[nx] - K);
            return {0.0, hi};
        }
        double low = K * std::exp(-r * tau) - Sg[0] * std::exp(-q * tau);
        if (american) low = std::max(low, K - Sg[0]);
        return {low, 0.0};
    };

    const std::size_t m = nx - 1;
    std::vector<double> rhs(m), x(m), w1(m), w2(m);
    std::vector<double> floor_rev(payoff.rbegin() + 1, payoff.rend() - 1);
    const std::span<const double> floor(payoff.data() + 1, m);

    const double dt = T / grid.nt;
    const int steps = grid.rannacher + grid.nt - grid.rannacher / 2;
    double tau = 0.0;
    for (int s = 0; s < steps; ++s) {
        const bool damp = s < grid.rannacher;
        const double theta = damp ? 1.0 : 0.5;
        const double k = damp ? 0.5 * dt : dt;
        tau += k;
        const auto [v0, vn] = boundary(tau);
        const double expl = (1.0 - theta) * k, impl = theta * k;
        for (std::size_t i = 0; i < m; ++i)
            rhs[i] = V[i + 1] + expl * (lo * V[i] + mid * V[i + 1] + up * V[i + 2]);
        rhs[0] += impl * lo * v0;
        rhs[m - 1] += impl * up * vn;

        const double sub = -impl * lo, diag = 1.0 - impl * mid, sup = -impl * up;
        if (!american) {
            thomas(sub, diag, sup, rhs, x, w1);
        } else if (!call) {
            brennan_schwartz(sub, diag, sup, rhs, floor, x, w1, w2);
        } else {
            std::reverse(rhs.begin(), rhs.end());
            brennan_schwartz(sup, diag, sub, rhs, floor_rev, x, w1, w2);
            std::reverse(x.begin(), x.end());
        }
        V[0] = v0;
        std::copy(x.begin(), x.end(), V.begin() + 1);
        V[nx] = vn;
    }

    const double Vx = (V[c + 1] - V[c - 1]) / (2.0 * h);
    const double Vxx = (V[c + 1] - 2.0 * V[c] + V[c - 1]) / (h * h);
    return {V[c], Vx / S, (Vxx - Vx) / (S * S)};
}

}
