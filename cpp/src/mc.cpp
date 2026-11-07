#include "vl/mc.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "vl/normal.hpp"
#include "vl/paths.hpp"
#include "vl/ziggurat.hpp"

namespace vl {
namespace {

std::size_t base_paths(std::size_t n_out, bool antithetic) {
    if (antithetic && n_out % 2)
        throw std::invalid_argument("antithetic output needs an even number of paths");
    return antithetic ? n_out / 2 : n_out;
}

class QEStep {
public:
    QEStep(const Heston& h, double dt, double psi_c, bool martingale)
        : theta_(h.theta),
          e_(std::exp(-h.kappa * dt)),
          a_(-std::expm1(-h.kappa * dt)),
          s2_(h.xi * h.xi / h.kappa * a_),
          psi_c_(psi_c),
          martingale_(martingale) {
        const double c = 0.5 * dt * (h.kappa * h.rho / h.xi - 0.5);
        K1_ = c - h.rho / h.xi;
        K2_ = c + h.rho / h.xi;
        K3_ = 0.5 * dt * (1.0 - h.rho * h.rho);
        A_ = K2_ + 0.5 * K3_;
        K0_ = -h.rho * h.kappa * h.theta / h.xi * dt;
    }

    bool operator()(double& x, double& v, double u, double z) const noexcept {
        const double m = theta_ + (v - theta_) * e_;
        const double psi = s2_ * (v * e_ + 0.5 * theta_ * a_) / (m * m);
        double vn, log_mgf = 0.0;
        if (psi <= psi_c_) {
            const double t = 2.0 / psi;
            const double b2 = t - 1.0 + std::sqrt(t * (t - 1.0));
            const double a = m / (1.0 + b2);
            const double w = std::sqrt(b2) + ndtri(u);
            vn = a * w * w;
            if (martingale_) {
                const double q = 1.0 - 2.0 * A_ * a;
                if (!(q > 0.0)) return false;
                log_mgf = A_ * b2 * a / q - 0.5 * std::log(q);
            }
        } else {
            const double p = (psi - 1.0) / (psi + 1.0);
            const double beta = (1.0 - p) / m;
            vn = u <= p ? 0.0 : std::log((1.0 - p) / (1.0 - u)) / beta;
            if (martingale_) {
                if (!(beta > A_)) return false;
                log_mgf = std::log(p + beta * (1.0 - p) / (beta - A_));
            }
        }
        const double K0 = martingale_ ? -log_mgf - (K1_ + 0.5 * K3_) * v : K0_;
        x += K0 + K1_ * v + K2_ * vn + std::sqrt(K3_ * (v + vn)) * z;
        v = vn;
        return true;
    }

private:
    double theta_, e_, a_, s2_, psi_c_;
    bool martingale_;
    double K0_, K1_, K2_, K3_, A_;
};

}

void heston_qe(const Heston& h, double F, double T, const QEOptions& opt, std::uint64_t seed,
               unsigned threads, std::span<double> S, std::span<double> v) {
    if (!(h.kappa > 0.0 && h.theta > 0.0 && h.xi > 0.0 && h.v0 >= 0.0 && std::fabs(h.rho) <= 1.0))
        throw std::invalid_argument("heston parameters out of range");
    if (!(F > 0.0 && T > 0.0) || opt.n_steps < 1)
        throw std::invalid_argument("need F > 0, T > 0 and at least one step");
    if (!(opt.psi_c >= 1.0 && opt.psi_c <= 2.0))
        throw std::invalid_argument("psi_c must lie in [1, 2]");
    if (S.size() != v.size()) throw std::invalid_argument("S and v differ in length");

    const std::size_t n = base_paths(S.size(), opt.antithetic);
    const QEStep step(h, T / opt.n_steps, opt.psi_c, opt.martingale);
    const Ziggurat& normal = ziggurat();
    std::atomic<bool> ok{true};
    for_paths(n, seed, threads, [&](Xoshiro256& g, std::size_t i) {
        double x = 0.0, var = h.v0, xa = 0.0, va = h.v0;
        for (int k = 0; k < opt.n_steps; ++k) {
            const double u = g.uniform();
            const double z = normal(g);
            if (!step(x, var, u, z) || (opt.antithetic && !step(xa, va, 1.0 - u, -z))) {
                ok.store(false, std::memory_order_relaxed);
                return false;
            }
        }
        S[i] = F * std::exp(x);
        v[i] = var;
        if (opt.antithetic) {
            S[n + i] = F * std::exp(xa);
            v[n + i] = va;
        }
        return true;
    });
    if (!ok)
        throw std::domain_error(
            "martingale correction undefined at this step size, use a smaller dt");
}

void gbm_averages(double S0, double T, double r, double q, double sigma, int n_fix, bool antithetic,
                  std::uint64_t seed, unsigned threads, std::span<double> arith,
                  std::span<double> geo) {
    if (!(S0 > 0.0 && T > 0.0 && sigma >= 0.0) || n_fix < 1)
        throw std::invalid_argument("need S > 0, T > 0, sigma >= 0 and at least one fixing");
    if (arith.size() != geo.size()) throw std::invalid_argument("arith and geo differ in length");

    const std::size_t n = base_paths(arith.size(), antithetic);
    const double dt = T / n_fix;
    const double drift = (r - q - 0.5 * sigma * sigma) * dt;
    const double vol = sigma * std::sqrt(dt);
    const double x0 = std::log(S0);
    const Ziggurat& normal = ziggurat();
    for_paths(n, seed, threads, [&](Xoshiro256& g, std::size_t i) {
        double x = x0, xa = x0, sum = 0.0, suma = 0.0, lsum = 0.0, lsuma = 0.0;
        for (int k = 0; k < n_fix; ++k) {
            const double dz = vol * normal(g);
            x += drift + dz;
            sum += std::exp(x);
            lsum += x;
            if (antithetic) {
                xa += drift - dz;
                suma += std::exp(xa);
                lsuma += xa;
            }
        }
        arith[i] = sum / n_fix;
        geo[i] = std::exp(lsum / n_fix);
        if (antithetic) {
            arith[n + i] = suma / n_fix;
            geo[n + i] = std::exp(lsuma / n_fix);
        }
        return true;
    });
}

void barrier_paths(double S0, double T, double r, double q, double sigma, double H, bool down,
                   int n_steps, bool bridge, bool antithetic, std::uint64_t seed, unsigned threads,
                   const BarrierPaths& out) {
    if (!(S0 > 0.0 && H > 0.0 && T > 0.0 && sigma > 0.0) || n_steps < 1)
        throw std::invalid_argument("need S, H, T, sigma > 0 and at least one step");
    if (out.alive.size() != out.ST.size() || out.hit.size() != out.ST.size())
        throw std::invalid_argument("output spans differ in length");

    const std::size_t n = base_paths(out.ST.size(), antithetic);
    const double dt = T / n_steps;
    const double drift = (r - q - 0.5 * sigma * sigma) * dt;
    const double vol = sigma * std::sqrt(dt);
    const double inv = 2.0 / (vol * vol);
    const double e = down ? 1.0 : -1.0;
    const double h = std::log(H), x0 = std::log(S0);
    std::vector<double> disc(static_cast<std::size_t>(n_steps));
    for (int i = 0; i < n_steps; ++i) disc[i] = std::exp(-r * (i + 1) * dt);

    struct Leg {
        double x, alive, hit;
    };
    const auto step = [&](Leg& g, double xn, int i) {
        if (g.alive > 0.0) {
            const double d1 = e * (xn - h);
            double p = d1 > 0.0 ? 0.0 : 1.0;
            if (bridge && d1 > 0.0) {
                const double d0 = e * (g.x - h);
                const double a = d0 * d1 * inv;
                p = d0 <= 0.0 ? 1.0 : a < 40.0 ? std::exp(-a) : 0.0;
            }
            const double s = g.alive * (1.0 - p);
            g.hit += (g.alive - s) * disc[i];
            g.alive = s;
        }
        g.x = xn;
    };
    const Ziggurat& normal = ziggurat();
    for_paths(n, seed, threads, [&](Xoshiro256& g, std::size_t i) {
        Leg a{x0, 1.0, 0.0}, b{x0, 1.0, 0.0};
        for (int k = 0; k < n_steps; ++k) {
            const double dz = vol * normal(g);
            step(a, a.x + drift + dz, k);
            if (antithetic) step(b, b.x + drift - dz, k);
        }
        out.ST[i] = std::exp(a.x);
        out.alive[i] = a.alive;
        out.hit[i] = a.hit;
        if (antithetic) {
            out.ST[n + i] = std::exp(b.x);
            out.alive[n + i] = b.alive;
            out.hit[n + i] = b.hit;
        }
        return true;
    });
}

}
