#include "vl/divlattice.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <utility>

#include "vl/parallel.hpp"
#include "vl/spline.hpp"

namespace vl {
namespace {

constexpr int pad = 12;
constexpr int n_z = 161;

struct Quadrature {
    std::array<double, n_z> z, w;
    Quadrature() {
        double total = 0.0;
        for (int j = 0; j < n_z; ++j) {
            z[j] = -8.0 + j * (16.0 / (n_z - 1));
            w[j] = std::exp(-0.5 * z[j] * z[j]);
            total += w[j];
        }
        for (double& x : w) x /= total;
    }
};

const Quadrature& quadrature() {
    static const Quadrature q;
    return q;
}

double ncdf(double x) { return 0.5 * std::erfc(-x * std::numbers::sqrt2 * 0.5); }

double black_scholes(double S, double K, double T, double r, double q, double sigma, double w) {
    const double sd = sigma * std::sqrt(T);
    const double d1 = (std::log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / sd;
    return w * (S * std::exp(-q * T) * ncdf(w * d1) - K * std::exp(-r * T) * ncdf(w * (d1 - sd)));
}

std::size_t nearest(std::span<const double> t, double x) {
    std::size_t best = 0;
    for (std::size_t i = 1; i < t.size(); ++i)
        if (std::abs(t[i] - x) < std::abs(t[best] - x)) best = i;
    return best;
}

std::vector<double> time_grid(double T, std::vector<double> events, int n) {
    std::erase_if(events, [T](double x) { return !(x > 0.0 && x < T); });
    events.push_back(0.0);
    events.push_back(T);
    std::ranges::sort(events);
    events.erase(std::unique(events.begin(), events.end()), events.end());
    std::vector<double> t;
    for (std::size_t k = 0; k + 1 < events.size(); ++k) {
        const double a = events[k], b = events[k + 1];
        const int m = std::max(static_cast<int>(std::nearbyint((b - a) * n / T)), 1);
        const double step = (b - a) / m;
        for (int j = 0; j < m; ++j) t.push_back(a + j * step);
    }
    t.push_back(T);
    return t;
}

void check(double K, double sigma) {
    if (!(sigma > 0.0) || !(K > 0.0)) throw std::invalid_argument("lattice needs K, sigma > 0");
}

}

DividendLattice::DividendLattice(const DividendOption& o)
    : S_(o.S), T_(o.T), r_(o.r), q_(o.q), w_(o.call ? 1.0 : -1.0), style_(o.style), n_(o.n) {
    if (!(o.S > 0.0) || !(o.T > 0.0) || o.n < 1)
        throw std::invalid_argument("lattice needs S > 0, T > 0 and n >= 1");
    if (o.t_div.size() != o.D.size()) throw std::invalid_argument("t_div and D differ in length");
    const bool bermudan = style_ == Exercise::bermudan;

    std::vector<double> events;
    for (double x : o.t_div)
        if (x > 0.0 && x < T_) events.push_back(x);
    if (bermudan) events.insert(events.end(), o.exercise_times.begin(), o.exercise_times.end());
    t_ = time_grid(T_, std::move(events), n_);
    const std::size_t N = t_.size() - 1;
    dt_.resize(N);
    for (std::size_t i = 0; i < N; ++i) dt_[i] = t_[i + 1] - t_[i];

    cash_.assign(N + 1, 0.0);
    has_div_.assign(N + 1, 0);
    for (std::size_t k = 0; k < o.t_div.size(); ++k)
        if (o.t_div[k] > 0.0 && o.t_div[k] < T_) {
            const std::size_t i = nearest(t_, o.t_div[k]);
            cash_[i] += o.D[k];
            has_div_[i] = 1;
        }

    can_exercise_.assign(N + 1, style_ == Exercise::american);
    if (bermudan)
        for (double x : o.exercise_times)
            if (x > 0.0 && x <= T_) can_exercise_[nearest(t_, x)] = 1;
}

double DividendLattice::floor_at(std::size_t i, double K) const {
    if (w_ > 0.0) return 0.0;
    const std::size_t start = style_ == Exercise::bermudan ? i + 1 : i;
    double wait = T_ - t_[i];
    for (std::size_t j = start; j < can_exercise_.size(); ++j)
        if (can_exercise_[j]) {
            wait = t_[j] - t_[i];
            break;
        }
    return K * std::exp(-r_ * wait);
}

double DividendLattice::price(double K, double sigma) const {
    check(K, sigma);
    const auto& quad = quadrature();
    const std::size_t N = t_.size() - 1;
    const bool bermudan = style_ == Exercise::bermudan;
    const double h = sigma * std::sqrt(3.0 * T_ / n_);
    const double eh = std::exp(h), emh = std::exp(-h);
    const std::size_t width = N - 1 + pad, size = 2 * width + 1;

    std::vector<double> x(size), V(size), next(size), knots, values;
    for (std::size_t k = 0; k < size; ++k)
        x[k] = S_ * std::exp(h * (static_cast<double>(k) - static_cast<double>(width)));
    for (std::size_t k = 0; k < size; ++k)
        V[k] = black_scholes(x[k], K, dt_[N - 1], r_, q_, sigma, w_);

    NotAKnotSpline f;
    std::size_t div_step = 0;
    double div_cash = 0.0;
    std::array<double, n_z> move{};

    for (std::size_t i = N; i-- > 0;) {
        const std::size_t lo = N - 1 - i, hi = size - 1 - lo;
        if (i < N - 1) {
            const double dt = dt_[i];
            const double disc = std::exp(-r_ * dt);
            if (div_step) {
                const double cap = x[hi + 1];
                const double drift = (r_ - q_ - 0.5 * sigma * sigma) * dt;
                const double vol = sigma * std::sqrt(dt);
                for (int j = 0; j < n_z; ++j) move[j] = std::exp(drift + vol * quad.z[j]);
                const bool exercise = can_exercise_[div_step] != 0;
                const auto kn = f.knots();
                for (std::size_t k = lo; k <= hi; ++k) {
                    const double first = std::min(x[k] * move[0], cap) - div_cash;
                    std::size_t at = f.interval(std::max(first, 0.0));
                    double sum = 0.0;
                    for (int j = 0; j < n_z; ++j) {
                        const double cum = std::min(x[k] * move[j], cap);
                        const double y = std::max(cum - div_cash, 0.0);
                        while (at + 2 < kn.size() && y >= kn[at + 1]) ++at;
                        double g = f.eval(y, at);
                        if (exercise) g = std::max(g, w_ * (cum - K));
                        sum += g * quad.w[j];
                    }
                    next[k] = disc * sum;
                }
                div_step = 0;
            } else {
                const double G = std::exp((r_ - q_) * dt);
                const double mu = (r_ - q_ - 0.5 * sigma * sigma) * dt;
                const double s = (sigma * sigma * dt + mu * mu) / (h * h);
                const double up = (G - 1.0 + s * (1.0 - emh)) / (eh - emh);
                const double pu = disc * up, pm = disc * (1.0 - s), pd = disc * (s - up);
                for (std::size_t k = lo; k <= hi; ++k)
                    next[k] = pu * V[k + 1] + pm * V[k] + pd * V[k - 1];
            }
            std::swap(V, next);
        }
        if (can_exercise_[i] && !(bermudan && has_div_[i]))
            for (std::size_t k = lo; k <= hi; ++k) V[k] = std::max(V[k], w_ * (x[k] - K));
        if (has_div_[i] && i > 0) {
            knots.assign(1, 0.0);
            knots.insert(knots.end(), x.begin() + lo, x.begin() + hi + 1);
            values.assign(1, floor_at(i, K));
            values.insert(values.end(), V.begin() + lo, V.begin() + hi + 1);
            f.fit(knots, values);
            div_step = i;
            div_cash = cash_[i];
        }
    }
    return V[width];
}

void DividendLattice::price(std::span<const double> K, std::span<const double> sigma,
                            std::span<double> out, unsigned threads) const {
    if (K.size() != sigma.size() || out.size() != K.size())
        throw std::invalid_argument("K, sigma and out differ in length");
    for (std::size_t k = 0; k < K.size(); ++k) check(K[k], sigma[k]);
    parallel_for(K.size(), threads, [&](std::size_t k) { out[k] = price(K[k], sigma[k]); });
}

}
