#include "vl/capi.h"

#include <exception>
#include <span>
#include <stdexcept>
#include <string>

#include "vl/divlattice.hpp"
#include "vl/greeks.hpp"
#include "vl/lifted.hpp"
#include "vl/lsv.hpp"
#include "vl/mc.hpp"
#include "vl/normal.hpp"
#include "vl/parallel.hpp"
#include "vl/pde.hpp"
#include "vl/rbergomi.hpp"

namespace {

thread_local std::string last_error;

template <class F>
int guarded(F&& f) noexcept {
    try {
        f();
        return 0;
    } catch (const std::exception& e) {
        last_error = e.what();
    } catch (...) {
        last_error = "unknown error";
    }
    return 1;
}

unsigned threads_arg(int threads) { return threads > 0 ? static_cast<unsigned>(threads) : 0u; }

std::size_t count(int64_t n) {
    if (n < 0) throw std::invalid_argument("negative path count");
    return static_cast<std::size_t>(n);
}

vl::LsvSpec lsv_spec(const double* t, int n_steps, double k_lo, double k_hi, int n_k,
                     const double* lv, int n_grid, int n_lv, double bw, double tail,
                     int conditional, double smooth, int floor_rule) {
    if (n_steps < 1 || n_k < 2 || n_grid < 2 || n_lv < 2)
        throw std::invalid_argument("bad grid sizes");
    const auto ns = static_cast<std::size_t>(n_steps), nk = static_cast<std::size_t>(n_k);
    vl::LsvSpec spec{std::span(t, ns + 1), {{k_lo, k_hi, nk}, std::span(lv, ns * nk)}};
    spec.n_grid = static_cast<std::size_t>(n_grid);
    spec.n_lv = static_cast<std::size_t>(n_lv);
    spec.kappa = bw;
    spec.tail = tail;
    spec.smooth = smooth;
    spec.regression = conditional ? vl::Regression::conditional : vl::Regression::kernel;
    spec.floor = floor_rule ? vl::Floor::width : vl::Floor::silverman;
    return spec;
}

vl::Watch watch(int64_t n_paths, int every, double carry, double* end, double* low,
                double* high) {
    if (!end && !low && !high) return {};
    if (!end || !low || !high) throw std::invalid_argument("watch needs all three arrays");
    if (every < 1) throw std::invalid_argument("bad fixing interval");
    const auto n = count(n_paths);
    return {std::span(end, n), std::span(low, n), std::span(high, n),
            static_cast<std::size_t>(every), carry};
}

vl::LeverageOut leverage_out(const vl::LsvSpec& spec, double* lo, double* hi, double* values) {
    const std::size_t ns = spec.t.size() - 1;
    return {std::span(lo, ns), std::span(hi, ns), std::span(values, ns * spec.n_lv)};
}

vl::LeverageIn leverage_in(const double* t, int n_steps, const double* lo, const double* hi,
                           const double* values, int n_lv, int every) {
    if (n_steps < 1 || n_lv < 1 || every < 1) throw std::invalid_argument("bad grid sizes");
    const auto ns = static_cast<std::size_t>(n_steps), nl = static_cast<std::size_t>(n_lv);
    return {std::span(t, ns + 1), std::span(lo, ns), std::span(hi, ns),
            std::span(values, ns * nl), nl};
}

vl::LiftedBergomi lifted(const double* drift, int n_factors, const double* c, const double* decay,
                         const double* root, double eta, double rho, int n_steps) {
    if (n_factors < 1 || n_steps < 1) throw std::invalid_argument("bad lift sizes");
    const auto n = static_cast<std::size_t>(n_factors);
    return {std::span(drift, static_cast<std::size_t>(n_steps) + 1), std::span(c, n),
            std::span(decay, n), std::span(root, (n + 1) * (n + 1)), eta, rho};
}

}

extern "C" {

int vl_abi_version(void) { return 14; }

const char* vl_last_error(void) { return last_error.c_str(); }

int vl_hardware_threads(void) { return static_cast<int>(vl::resolve_threads(0)); }

void vl_ndtri(const double* p, double* z, int64_t n) {
    for (int64_t i = 0; i < n; ++i) z[i] = vl::ndtri(p[i]);
}

int vl_heston_qe(double v0, double kappa, double theta, double xi, double rho, double F, double T,
                 int n_steps, int martingale, double psi_c, int antithetic, uint64_t seed,
                 int threads, int64_t n_out, double* S, double* v) {
    return guarded([&] {
        const vl::QEOptions opt{n_steps, martingale != 0, psi_c, antithetic != 0};
        const auto n = count(n_out);
        vl::heston_qe({v0, kappa, theta, xi, rho}, F, T, opt, seed, threads_arg(threads),
                      std::span(S, n), std::span(v, n));
    });
}

int vl_heston_qe_greeks(double F, double v0, double kappa, double xi, double rho,
                        const double* theta, int n_theta, double T, int n_steps, int martingale,
                        double psi_c, const double* K, int64_t n_k, int mode, int mixed,
                        double bump, int row, int kink, uint64_t seed, int threads,
                        int64_t n_paths, double* price, double* price_se, double* grad,
                        double* grad_se, double* hess, double* hess_se) {
    return guarded([&] {
        if (n_theta < 1 || mode < 0 || mode > 5) throw std::invalid_argument("bad theta or mode");
        const auto m = static_cast<std::size_t>(n_theta), nk = count(n_k);
        const auto ng = nk * vl::greek_inputs(m), nh = hess && hess_se ? ng : 0;
        const vl::QEOptions opt{n_steps, martingale != 0, psi_c, false};
        if (row < 0) throw std::invalid_argument("hessian row must be non-negative");
        const vl::GreeksSpec spec{static_cast<vl::Sens>(mode), mixed != 0, bump,
                                  static_cast<std::size_t>(row), kink != 0};
        vl::heston_qe_greeks({v0, kappa, xi, rho, std::span(theta, m)}, F, T, opt,
                             std::span(K, nk), spec, seed, threads_arg(threads), count(n_paths),
                             {std::span(price, nk), std::span(price_se, nk), std::span(grad, ng),
                              std::span(grad_se, ng), std::span(hess, nh),
                              std::span(hess_se, nh)});
    });
}

int vl_heston_qe_v0(double F, double v0, double kappa, double xi, double rho,
                    const double* theta, int n_theta, double T, int n_steps, int martingale,
                    double psi_c, const double* K, int64_t n_k, uint64_t seed, int threads,
                    int64_t n_paths, double* price, double* price_se, double* sens,
                    double* sens_se) {
    return guarded([&] {
        if (n_theta < 1) throw std::invalid_argument("need at least one theta bucket");
        const auto m = static_cast<std::size_t>(n_theta), nk = count(n_k);
        const vl::QEOptions opt{n_steps, martingale != 0, psi_c, false};
        vl::heston_qe_v0({v0, kappa, xi, rho, std::span(theta, m)}, F, T, opt, std::span(K, nk),
                         seed, threads_arg(threads), count(n_paths),
                         {std::span(price, nk), std::span(price_se, nk),
                          std::span(sens, 3 * nk), std::span(sens_se, 3 * nk)});
    });
}

int vl_gbm_averages(double S, double T, double r, double q, double sigma, int n_fix,
                    int antithetic, uint64_t seed, int threads, int64_t n_out, double* arith,
                    double* geo) {
    return guarded([&] {
        const auto n = count(n_out);
        vl::gbm_averages(S, T, r, q, sigma, n_fix, antithetic != 0, seed, threads_arg(threads),
                         std::span(arith, n), std::span(geo, n));
    });
}

int vl_barrier_paths(double S, double T, double r, double q, double sigma, double H, int down,
                     int n_steps, int bridge, int antithetic, uint64_t seed, int threads,
                     int64_t n_out, double* ST, double* alive, double* hit) {
    return guarded([&] {
        const auto n = count(n_out);
        vl::barrier_paths(S, T, r, q, sigma, H, down != 0, n_steps, bridge != 0, antithetic != 0,
                          seed, threads_arg(threads),
                          {std::span(ST, n), std::span(alive, n), std::span(hit, n)});
    });
}

int vl_rbergomi(double eta, double H, double rho, double T, const double* xi, int n_steps,
                int antithetic, uint64_t seed, int threads, int64_t n_out, double* log_s,
                double* log_s1, double* qv) {
    return guarded([&] {
        if (n_steps < 1) throw std::invalid_argument("need at least one step");
        const auto n = count(n_out);
        vl::rbergomi({eta, H, rho}, T, std::span(xi, static_cast<std::size_t>(n_steps)),
                     antithetic != 0, seed, threads_arg(threads),
                     {std::span(log_s, n), std::span(log_s1, n), std::span(qv, n)});
    });
}

int vl_rbergomi_greeks(double eta, double H, double rho, double T, const double* xi,
                       int n_steps, const double* k, int64_t n_k, int antithetic, uint64_t seed,
                       int threads, int64_t n_paths, double* price, double* price_se,
                       double* grad, double* grad_se) {
    return guarded([&] {
        if (n_steps < 1) throw std::invalid_argument("need at least one step");
        const auto n = static_cast<std::size_t>(n_steps), nk = count(n_k), ng = nk * (3 + n);
        vl::rbergomi_greeks({eta, H, rho}, T, std::span(xi, n), std::span(k, nk), antithetic != 0,
                            seed, threads_arg(threads), count(n_paths),
                            {std::span(price, nk), std::span(price_se, nk), std::span(grad, ng),
                             std::span(grad_se, ng)});
    });
}

int vl_mixed_otm(const double* log_s1, const double* qv, int64_t n, double rho, int antithetic,
                 const double* k, int64_t n_k, int threads, double* price, double* se) {
    return guarded([&] {
        const auto m = count(n), mk = count(n_k);
        vl::mixed_otm(std::span(log_s1, m), std::span(qv, m), rho, antithetic != 0,
                      std::span(k, mk), threads_arg(threads), std::span(price, mk),
                      std::span(se, mk));
    });
}

int vl_pde_price(double S, double K, double T, double r, double sigma, double q, int call,
                 int american, int nx, int nt, double n_sd, int rannacher, double* out) {
    return guarded([&] {
        const auto res = vl::pde_price(S, K, T, r, sigma, q, call != 0, american != 0,
                                       {nx, nt, n_sd, rannacher});
        out[0] = res.price;
        out[1] = res.delta;
        out[2] = res.gamma;
    });
}

int vl_dividend_lattice(double S, double T, double r, double q, int call, const double* t_div,
                        const double* D, int64_t n_div, int style, const double* exercise,
                        int64_t n_ex, int n, const double* K, const double* sigma, int64_t n_k,
                        int threads, double* out) {
    return guarded([&] {
        if (style < 0 || style > 2) throw std::invalid_argument("style must be 0, 1 or 2");
        vl::DividendOption o{S, T, r, q, call != 0, {t_div, count(n_div)}, {D, count(n_div)}};
        o.style = static_cast<vl::Exercise>(style);
        o.exercise_times = {exercise, count(n_ex)};
        o.n = n;
        const std::size_t m = count(n_k);
        vl::DividendLattice(o).price({K, m}, {sigma, m}, {out, m}, threads_arg(threads));
    });
}
int vl_conditional_mean(const double* x, const double* y, const double* s, int64_t n, double h,
                        double lo, double hi, int64_t n_grid, int threads, double* out) {
    return guarded([&] {
        const auto m = count(n), g = count(n_grid);
        const std::span<const double> width = s ? std::span(s, m) : std::span<const double>();
        vl::conditional_mean(std::span(x, m), std::span(y, m), width, h, {lo, hi, g},
                             std::span(out, g), threads_arg(threads));
    });
}

int vl_lsv_calibrate(double v0, double kappa, double theta, double xi, double rho,
                     const double* t, int n_steps, double k_lo, double k_hi, int n_k,
                     const double* lv, int n_grid, int n_lv, double bw, double tail,
                     int conditional, double smooth, int floor_rule, uint64_t seed, int threads,
                     int64_t n_paths, double* lo, double* hi, double* values, int every,
                     double carry, double* x_end, double* x_low, double* x_high) {
    return guarded([&] {
        const vl::LsvSpec spec = lsv_spec(t, n_steps, k_lo, k_hi, n_k, lv, n_grid, n_lv, bw, tail,
                                          conditional, smooth, floor_rule);
        vl::lsv_calibrate({v0, kappa, theta, xi, rho}, spec, count(n_paths), seed,
                          threads_arg(threads), leverage_out(spec, lo, hi, values),
                          watch(n_paths, every, carry, x_end, x_low, x_high));
    });
}

int vl_lsv_paths(double v0, double kappa, double theta, double xi, double rho, const double* t,
                 int n_steps, const double* lo, const double* hi, const double* values, int n_lv,
                 int every, uint64_t seed, int threads, int64_t n_paths, double* out) {
    return guarded([&] {
        const vl::LeverageIn lev = leverage_in(t, n_steps, lo, hi, values, n_lv, every);
        const auto n = count(n_paths);
        const std::size_t rows = static_cast<std::size_t>(n_steps / every + 1);
        vl::lsv_paths({v0, kappa, theta, xi, rho}, lev, n_steps, every, seed, threads_arg(threads),
                      n, std::span(out, rows * n));
    });
}

int vl_rlsv_calibrate(const double* drift, int n_factors, const double* c,
                      const double* decay, const double* root, double eta, double rho,
                      const double* t, int n_steps, double k_lo, double k_hi, int n_k,
                      const double* lv, int n_grid, int n_lv, double bw, double tail,
                      int conditional, double smooth, int floor_rule, uint64_t seed,
                      int threads, int64_t n_paths, double* lo, double* hi, double* values,
                      int every, double carry, double* x_end, double* x_low, double* x_high) {
    return guarded([&] {
        const vl::LsvSpec spec = lsv_spec(t, n_steps, k_lo, k_hi, n_k, lv, n_grid, n_lv, bw, tail,
                                          conditional, smooth, floor_rule);
        vl::rlsv_calibrate(lifted(drift, n_factors, c, decay, root, eta, rho, n_steps), spec,
                           count(n_paths), seed, threads_arg(threads),
                           leverage_out(spec, lo, hi, values),
                           watch(n_paths, every, carry, x_end, x_low, x_high));
    });
}

int vl_rlsv_paths(const double* drift, int n_factors, const double* c, const double* decay,
                  const double* root, double eta, double rho, const double* t, int n_steps,
                  const double* lo, const double* hi, const double* values, int n_lv, int every,
                  uint64_t seed, int threads, int64_t n_paths, double* out) {
    return guarded([&] {
        const vl::LeverageIn lev = leverage_in(t, n_steps, lo, hi, values, n_lv, every);
        const auto n = count(n_paths);
        const std::size_t rows = static_cast<std::size_t>(n_steps / every + 1);
        vl::rlsv_paths(lifted(drift, n_factors, c, decay, root, eta, rho, n_steps), lev, n_steps,
                       every, seed, threads_arg(threads), n, std::span(out, rows * n));
    });
}

int vl_lifted_weak(double v0, double lam, double theta, double nu, double rho, const double* c,
                   const double* x, int n_factors, const double* flow, const double* shift,
                   double T, int n_steps, int every, uint64_t seed, int threads, int64_t n_paths,
                   double* out) {
    return guarded([&] {
        if (n_factors < 1) throw std::invalid_argument("bad lift sizes");
        const auto n = static_cast<std::size_t>(n_factors), np = count(n_paths);
        const vl::LiftedHeston m{v0,
                                 lam,
                                 theta,
                                 nu,
                                 rho,
                                 std::span(c, n),
                                 std::span(x, n),
                                 std::span(flow, n * n),
                                 std::span(shift, n)};
        const vl::Monitored o{std::span(out, np), std::span(out + np, np),
                              std::span(out + 2 * np, np), std::span(out + 3 * np, np)};
        vl::lifted_weak(m, T, n_steps, every, seed, threads_arg(threads), np, o);
    });
}

}
