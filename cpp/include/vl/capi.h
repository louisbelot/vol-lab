#ifndef VL_CAPI_H
#define VL_CAPI_H

#include <stdint.h>

#if defined(_WIN32)
#define VL_API __declspec(dllexport)
#else
#define VL_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

VL_API int vl_abi_version(void);
VL_API const char* vl_last_error(void);
VL_API int vl_hardware_threads(void);

VL_API void vl_ndtri(const double* p, double* z, int64_t n);

VL_API int vl_heston_qe(double v0, double kappa, double theta, double xi, double rho, double F,
                        double T, int n_steps, int martingale, double psi_c, int antithetic,
                        uint64_t seed, int threads, int64_t n_out, double* S, double* v);

VL_API int vl_heston_qe_greeks(double F, double v0, double kappa, double xi, double rho,
                               const double* theta, int n_theta, double T, int n_steps,
                               int martingale, double psi_c, const double* K, int64_t n_k,
                               int mode, int mixed, double bump, int row, int kink, uint64_t seed,
                               int threads, int64_t n_paths, double* price, double* price_se,
                               double* grad, double* grad_se, double* hess, double* hess_se);

VL_API int vl_heston_qe_v0(double F, double v0, double kappa, double xi, double rho,
                           const double* theta, int n_theta, double T, int n_steps,
                           int martingale, double psi_c, const double* K, int64_t n_k,
                           uint64_t seed, int threads, int64_t n_paths, double* price,
                           double* price_se, double* sens, double* sens_se);

VL_API int vl_gbm_averages(double S, double T, double r, double q, double sigma, int n_fix,
                           int antithetic, uint64_t seed, int threads, int64_t n_out,
                           double* arith, double* geo);

VL_API int vl_barrier_paths(double S, double T, double r, double q, double sigma, double H,
                            int down, int n_steps, int bridge, int antithetic, uint64_t seed,
                            int threads, int64_t n_out, double* ST, double* alive, double* hit);

VL_API int vl_rbergomi(double eta, double H, double rho, double T, const double* xi, int n_steps,
                       int antithetic, uint64_t seed, int threads, int64_t n_out, double* log_s,
                       double* log_s1, double* qv);

VL_API int vl_rbergomi_greeks(double eta, double H, double rho, double T, const double* xi,
                              int n_steps, const double* k, int64_t n_k, int antithetic,
                              uint64_t seed, int threads, int64_t n_paths, double* price,
                              double* price_se, double* grad, double* grad_se);

VL_API int vl_mixed_otm(const double* log_s1, const double* qv, int64_t n, double rho,
                        int antithetic, const double* k, int64_t n_k, int threads, double* price,
                        double* se);

VL_API int vl_pde_price(double S, double K, double T, double r, double sigma, double q, int call,
                        int american, int nx, int nt, double n_sd, int rannacher, double* out);

VL_API int vl_dividend_lattice(double S, double T, double r, double q, int call,
                               const double* t_div, const double* D, int64_t n_div, int style,
                               const double* exercise, int64_t n_ex, int n, const double* K,
                               const double* sigma, int64_t n_k, int threads, double* out);

VL_API int vl_conditional_mean(const double* x, const double* y, const double* s, int64_t n,
                               double h, double lo, double hi, int64_t n_grid, int threads,
                               double* out);

VL_API int vl_lsv_calibrate(double v0, double kappa, double theta, double xi, double rho,
                            const double* t, int n_steps, double k_lo, double k_hi, int n_k,
                            const double* lv, int n_grid, int n_lv, double bw, double tail,
                            int conditional, double smooth, int floor_rule, uint64_t seed,
                            int threads, int64_t n_paths, double* lo, double* hi,
                            double* values, int every, double carry, double* x_end,
                            double* x_low, double* x_high);

VL_API int vl_lsv_paths(double v0, double kappa, double theta, double xi, double rho,
                        const double* t, int n_steps, const double* lo, const double* hi,
                        const double* values, int n_lv, int every, uint64_t seed, int threads,
                        int64_t n_paths, double* out);

VL_API int vl_rlsv_calibrate(const double* drift, int n_factors, const double* c,
                             const double* decay, const double* root, double eta, double rho,
                             const double* t, int n_steps, double k_lo, double k_hi, int n_k,
                             const double* lv, int n_grid, int n_lv, double bw, double tail,
                             int conditional, double smooth, int floor_rule, uint64_t seed,
                             int threads, int64_t n_paths, double* lo, double* hi,
                             double* values, int every, double carry, double* x_end,
                             double* x_low, double* x_high);

VL_API int vl_rlsv_paths(const double* drift, int n_factors, const double* c,
                         const double* decay, const double* root, double eta, double rho,
                         const double* t, int n_steps, const double* lo, const double* hi,
                         const double* values, int n_lv, int every, uint64_t seed, int threads,
                         int64_t n_paths, double* out);
VL_API int vl_lifted_weak(double v0, double lam, double theta, double nu, double rho,
                          const double* c, const double* x, int n_factors, const double* flow,
                          const double* shift, double T, int n_steps, int every, uint64_t seed,
                          int threads, int64_t n_paths, double* out);

#ifdef __cplusplus
}
#endif

#endif
