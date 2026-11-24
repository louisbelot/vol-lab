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

    struct Law {
        bool quadratic = true;
        R m{}, a{}, b2{}, p{}, beta{};
    };

    Law law(const R& v, const R& theta) const {
        Law l;
        l.m = theta + (v - theta) * e_;
        const R psi = s2_ * (v * e_ + 0.5 * theta * a_) / (l.m * l.m);
        l.quadratic = value(psi) <= psi_c_;
        if (l.quadratic) {
            const R t = 2.0 / psi;
            l.b2 = t - 1.0 + sqrt(t * (t - 1.0));
            l.a = l.m / (1.0 + l.b2);
        } else {
            l.p = (psi - 1.0) / (psi + 1.0);
            l.beta = (1.0 - l.p) / l.m;
        }
        return l;
    }

    R log_density(const R& v, const R& theta, double vn) const {
        return density(law(v, theta), vn);
    }

    bool scored(R& v, const R& theta, double vn, R& dx, R& w, R& lq) const {
        const Law l = law(v, theta);
        lq = density(l, vn);
        const R pin(vn);
        return advance(l, v, theta, 0.0, &pin, dx, w);
    }

    bool variance(R& v, const R& theta, double u, R& dx, R& w) const {
        return step(v, theta, u, nullptr, dx, w);
    }

    bool pinned(R& v, const R& theta, const R& vn, R& dx, R& w) const {
        return step(v, theta, 0.0, &vn, dx, w);
    }

    bool operator()(R& x, R& v, const R& theta, double u, double z) const {
        R dx = 0.0, w = 0.0;
        if (!variance(v, theta, u, dx, w)) return false;
        if (value(w) > 0.0) dx += sqrt(w) * z;
        x += dx;
        return true;
    }

private:
    static constexpr double kLogTwoSqrtTwoPi = 1.6120857137646178;

    R density(const Law& l, double vn) const {
        if (l.quadratic) {
            const R r = sqrt(vn / l.a), c = sqrt(l.b2);
            return log(1.0 + exp(-2.0 * r * c)) - 0.5 * (r - c) * (r - c) - 0.5 * log(l.a * vn) -
                   kLogTwoSqrtTwoPi;
        }
        if (vn == 0.0) return log(l.p);
        return log((1.0 - l.p) * l.beta) - l.beta * vn;
    }

    bool step(R& v, const R& theta, double u, const R* pin, R& dx, R& w) const {
        return advance(law(v, theta), v, theta, u, pin, dx, w);
    }

    bool advance(const Law& l, R& v, const R& theta, double u, const R* pin, R& dx,
                 R& w) const {
        R vn = 0.0, log_mgf = 0.0;
        if (l.quadratic) {
            if (pin) {
                vn = *pin;
            } else {
                const R y = sqrt(l.b2) + ndtri(u);
                vn = l.a * y * y;
            }
            if (martingale_) {
                const R q = 1.0 - A2_ * l.a;
                if (!(value(q) > 0.0)) return false;
                log_mgf = A_ * l.b2 * l.a / q - 0.5 * log(q);
            }
        } else {
            if (pin)
                vn = *pin;
            else if (u > value(l.p))
                vn = log((1.0 - l.p) / (1.0 - u)) / l.beta;
            if (martingale_) {
                if (!(value(l.beta) > value(A_))) return false;
                log_mgf = log(l.p + l.beta * (1.0 - l.p) / (l.beta - A_));
            }
        }
        const R K0 = martingale_ ? R(-log_mgf - B_ * v) : R(nrk_ * theta / xi_ * dt_);
        w = K3_ * (v + vn);
        dx = K0 + K1_ * v + K2_ * vn;
        v = vn;
        return true;
    }

    R e_, a_, s2_, nrk_, xi_;
    double dt_, psi_c_;
    bool martingale_;
    R K1_, K2_, K3_, A_, A2_, B_;
};

}
