#pragma once

#include <cmath>

#include "vl/normal.hpp"

namespace vl {

using std::exp, std::expm1, std::log, std::sqrt;

inline double value(double x) noexcept { return x; }

template <class R>
class QEStep {
public:
    QEStep(const R& kappa, const R& xi, const R& rho, double dt, double psi_c, bool martingale)
        : e_(exp(-kappa * dt)),
          a_(-expm1(-kappa * dt)),
          s2_(xi * xi / kappa * a_),
          nrk_(-rho * kappa),
          xi_(xi),
          dt_(dt),
          psi_c_(psi_c),
          martingale_(martingale) {
        const R c = 0.5 * dt * (kappa * rho / xi - 0.5);
        K1_ = c - rho / xi;
        K2_ = c + rho / xi;
        K3_ = 0.5 * dt * (1.0 - rho * rho);
        A_ = K2_ + 0.5 * K3_;
        A2_ = 2.0 * A_;
        B_ = K1_ + 0.5 * K3_;
    }

    bool variance(R& v, const R& theta, double u, R& dx, R& w) const {
        const R m = theta + (v - theta) * e_;
        const R psi = s2_ * (v * e_ + 0.5 * theta * a_) / (m * m);
        R vn = 0.0, log_mgf = 0.0;
        if (value(psi) <= psi_c_) {
            const R t = 2.0 / psi;
            const R b2 = t - 1.0 + sqrt(t * (t - 1.0));
            const R a = m / (1.0 + b2);
            const R y = sqrt(b2) + ndtri(u);
            vn = a * y * y;
            if (martingale_) {
                const R q = 1.0 - A2_ * a;
                if (!(value(q) > 0.0)) return false;
                log_mgf = A_ * b2 * a / q - 0.5 * log(q);
            }
        } else {
            const R p = (psi - 1.0) / (psi + 1.0);
            const R beta = (1.0 - p) / m;
            if (u > value(p)) vn = log((1.0 - p) / (1.0 - u)) / beta;
            if (martingale_) {
                if (!(value(beta) > value(A_))) return false;
                log_mgf = log(p + beta * (1.0 - p) / (beta - A_));
            }
        }
        const R K0 = martingale_ ? R(-log_mgf - B_ * v) : R(nrk_ * theta / xi_ * dt_);
        w = K3_ * (v + vn);
        dx = K0 + K1_ * v + K2_ * vn;
        v = vn;
        return true;
    }

    bool operator()(R& x, R& v, const R& theta, double u, double z) const {
        R dx = 0.0, w = 0.0;
        if (!variance(v, theta, u, dx, w)) return false;
        if (value(w) > 0.0) dx += sqrt(w) * z;
        x += dx;
        return true;
    }

private:
    R e_, a_, s2_, nrk_, xi_;
    double dt_, psi_c_;
    bool martingale_;
    R K1_, K2_, K3_, A_, A2_, B_;
};

}
