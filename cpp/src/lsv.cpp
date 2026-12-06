#include "vl/lsv.hpp"

#include <algorithm>
#include <barrier>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

#include "vl/parallel.hpp"
#include "vl/rng.hpp"
#include "vl/ziggurat.hpp"

namespace vl {

namespace {

constexpr std::size_t kChunk = 4096;
constexpr double kCut = 9.0;
constexpr double kPsiC = 1.5;
constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

std::size_t chunks(std::size_t n) { return (n + kChunk - 1) / kChunk; }

void accumulate(std::span<const double> x, std::span<const double> y, std::span<const double> s,
                double h, const UniformGrid& g, double* num, double* den) {
    const bool gauss = !s.empty();
    const double d = g.step(), inv_d = d > 0.0 ? 1.0 / d : 0.0;
    const double last = static_cast<double>(g.n - 1), h2 = h * h;
    for (std::size_t i = 0; i < x.size(); ++i) {
        const double c = x[i];
        const double scale = gauss ? std::sqrt(s[i] * s[i] + h2) : h;
        if (!(scale > 0.0)) continue;
        const double half = gauss ? kCut * scale : h;
        std::size_t j0 = 0, j1 = 0;
        if (d > 0.0) {
            const double a = std::max(std::ceil((c - half - g.lo) * inv_d), 0.0);
            const double b = std::min(std::floor((c + half - g.lo) * inv_d), last);
            if (a > b) continue;
            j0 = static_cast<std::size_t>(a);
            j1 = static_cast<std::size_t>(b);
        } else if (std::fabs(c - g.lo) > half) {
            continue;
        }
        const double inv = 1.0 / scale;
        for (std::size_t j = j0; j <= j1; ++j) {
            const double u = (g.lo + static_cast<double>(j) * d - c) * inv;
            double w;
            if (gauss) {
                w = std::exp(-0.5 * u * u) * inv;
            } else {
                w = 1.0 - u * u;
                if (w <= 0.0) continue;
                w *= w;
            }
            num[j] += w * y[i];
            den[j] += w;
        }
    }
}

void finish(std::span<const double> num, std::span<const double> den, std::span<double> out) {
    for (std::size_t j = 0; j < out.size(); ++j) out[j] = den[j] > 0.0 ? num[j] / den[j] : kNaN;
}

double interp_sorted(std::span<const double> xp, std::span<const double> fp, double x,
                     std::size_t& j) {
    if (x <= xp.front()) return fp.front();
    if (x >= xp.back()) return fp.back();
    while (xp[j + 1] < x) ++j;
    return fp[j] + (fp[j + 1] - fp[j]) * (x - xp[j]) / (xp[j + 1] - xp[j]);
}

class Lookup {
public:
    Lookup(const UniformGrid& g, std::span<const double> f) noexcept
        : f_(f.data()),
          lo_(g.lo),
          inv_(g.n > 1 && g.hi > g.lo ? static_cast<double>(g.n - 1) / (g.hi - g.lo) : 0.0),
          last_(g.n - 1) {}

    double operator()(double x) const noexcept {
        const double pos = (x - lo_) * inv_;
        if (!(pos > 0.0)) return f_[0];
        if (pos >= static_cast<double>(last_)) return f_[last_];
        const auto j = static_cast<std::size_t>(pos);
        return f_[j] + (pos - static_cast<double>(j)) * (f_[j + 1] - f_[j]);
    }

private:
    const double* f_;
    double lo_, inv_;
    std::size_t last_;
};

struct Move {
    double x, v, mu, sd;
};

class Stepper {
public:
    Stepper(const Heston& h, double dt)
        : h_(h),
          dt_(dt),
          e_(std::exp(-h.kappa * dt)),
          a_(-std::expm1(-h.kappa * dt)),
          c_(h.xi * h.xi / h.kappa * a_),
          inv_xi_(h.xi > 0.0 ? 1.0 / h.xi : 0.0),
          rho_c_(std::sqrt(1.0 - h.rho * h.rho)) {}

    Move operator()(double x, double v, double*, double L, Xoshiro256& g) const noexcept {
        const double m = h_.theta + (v - h_.theta) * e_;
        if (h_.xi == 0.0) {
            const double vbar = 0.5 * (v + m);
            const double mu = x - 0.5 * L * L * vbar * dt_;
            const double sd = L * std::sqrt(vbar * dt_);
            return {mu + sd * normal_(g), m, mu, sd};
        }
        const double s2 = c_ * (v * e_ + 0.5 * h_.theta * a_), m2 = m * m;
        double vn = 0.0;
        if (s2 <= kPsiC * m2) {
            const double t = 2.0 * m2 / s2;
            const double b2 = t - 1.0 + std::sqrt(t * (t - 1.0));
            const double y = std::sqrt(b2) + normal_(g);
            vn = m / (1.0 + b2) * y * y;
        } else {
            const double p = (s2 - m2) / (s2 + m2);
            const double u = g.uniform();
            if (u > p) vn = std::log((1.0 - p) / (1.0 - u)) * m / (1.0 - p);
        }
        const double vbar = 0.5 * (v + vn);
        const double dw_v = (vn - v - h_.kappa * (h_.theta - vbar) * dt_) * inv_xi_;
        const double mu = x - 0.5 * L * L * vbar * dt_ + L * h_.rho * dw_v;
        const double sd = L * rho_c_ * std::sqrt(vbar * dt_);
        return {mu + sd * normal_(g), vn, mu, sd};
    }

private:
    Heston h_;
    double dt_, e_, a_, c_, inv_xi_, rho_c_;
    const Ziggurat& normal_ = ziggurat();
};

class HestonModel {
public:
    explicit HestonModel(const Heston& h) : h_(h) {
        if (!(h.kappa > 0.0 && h.theta > 0.0 && h.xi >= 0.0 && h.v0 >= 0.0 &&
              std::fabs(h.rho) <= 1.0))
            throw std::invalid_argument("heston parameters out of range");
    }

    std::size_t factors() const noexcept { return 0; }
    double v0() const noexcept { return h_.v0; }
    double rho() const noexcept { return h_.rho; }
    Stepper stepper(std::size_t, double dt) const { return Stepper(h_, dt); }

private:
    Heston h_;
};

constexpr std::size_t kMaxFactors = 32;

class LiftedStepper {
public:
    LiftedStepper(const LiftedBergomi& m, const std::size_t* len, std::size_t rank, std::size_t i,
                  double dt)
        : m_(m),
          len_(len),
          n_(m.c.size()),
          rank_(rank),
          next_(m.drift[i + 1]),
          dt_(dt),
          perp_(std::sqrt((1.0 - m.rho * m.rho) * dt)) {}

    Move operator()(double x, double v, double* z, double L, Xoshiro256& g) const noexcept {
        double e[kMaxFactors + 1];
        for (std::size_t j = 0; j < rank_; ++j) e[j] = normal_(g);
        const double* a = m_.root.data();
        double dw = 0.0;
        for (std::size_t j = 0; j < len_[0]; ++j) dw += a[j] * e[j];
        double y = 0.0;
        for (std::size_t k = 0; k < n_; ++k) {
            const double* row = a + (k + 1) * (n_ + 1);
            double s = 0.0;
            for (std::size_t j = 0; j < len_[k + 1]; ++j) s += row[j] * e[j];
            z[k] = m_.decay[k] * z[k] + s;
            y += m_.c[k] * z[k];
        }
        const double sv = L * std::sqrt(v);
        const double mu = x - 0.5 * sv * sv * dt_ + m_.rho * sv * dw;
        const double sd = perp_ * sv;
        return {mu + sd * normal_(g), next_ * std::exp(m_.eta * y), mu, sd};
    }

private:
    const LiftedBergomi& m_;
    const std::size_t* len_;
    std::size_t n_, rank_;
    double next_, dt_, perp_;
    const Ziggurat& normal_ = ziggurat();
};

class LiftedModel {
public:
    LiftedModel(const LiftedBergomi& m, std::span<const double> t) : m_(m) {
        const std::size_t n = m.c.size();
        if (n < 1 || n > kMaxFactors || m.decay.size() != n || m.root.size() != (n + 1) * (n + 1))
            throw std::invalid_argument("lift arrays do not match the factor count");
        if (!(m.eta >= 0.0 && std::fabs(m.rho) <= 1.0))
            throw std::invalid_argument("rough bergomi parameters out of range");
        if (m.drift.size() < t.size() ||
            !std::all_of(m.drift.begin(), m.drift.end(),
                         [](double d) { return d >= 0.0 && std::isfinite(d); }))
            throw std::invalid_argument("drift must cover the grid and be non-negative");
        const double dt = (t.back() - t.front()) / static_cast<double>(t.size() - 1);
        for (std::size_t i = 1; i < t.size(); ++i)
            if (std::fabs(t[i] - t[i - 1] - dt) > 1e-9 * dt)
                throw std::invalid_argument("the lift needs a uniform time grid");
        len_.assign(n + 1, 0);
        for (std::size_t r = 0; r <= n; ++r) {
            for (std::size_t j = n + 1; j > 0; --j)
                if (m.root[r * (n + 1) + j - 1] != 0.0) {
                    len_[r] = j;
                    break;
                }
            rank_ = std::max(rank_, len_[r]);
        }
    }

    std::size_t factors() const noexcept { return m_.c.size(); }
    std::size_t rank() const noexcept { return rank_; }
    double v0() const noexcept { return m_.drift[0]; }
    double rho() const noexcept { return m_.rho; }
    LiftedStepper stepper(std::size_t i, double dt) const {
        return {m_, len_.data(), rank_, i, dt};
    }

private:
    const LiftedBergomi& m_;
    std::vector<std::size_t> len_;
    std::size_t rank_ = 0;
};

void check_times(std::span<const double> t) {
    if (t.size() < 2 || t[0] != 0.0) throw std::invalid_argument("times must start at 0");
    for (std::size_t i = 1; i < t.size(); ++i)
        if (!(t[i] > t[i - 1])) throw std::invalid_argument("times must increase");
}

struct ChunkStats {
    double n = 0.0, mean = 0.0, m2 = 0.0, sum_v = 0.0, sum_s2 = 0.0;
};

ChunkStats chunk_stats(std::span<const double> x, std::span<const double> v,
                       std::span<const double> s) {
    ChunkStats st;
    st.n = static_cast<double>(x.size());
    for (double a : x) st.mean += a;
    st.mean /= st.n;
    for (double a : x) st.m2 += (a - st.mean) * (a - st.mean);
    for (double a : v) st.sum_v += a;
    for (double a : s) st.sum_s2 += a * a;
    return st;
}

void combine(ChunkStats& a, const ChunkStats& b) {
    const double n = a.n + b.n, d = b.mean - a.mean;
    a.mean += d * b.n / n;
    a.m2 += b.m2 + d * d * a.n * b.n / n;
    a.n = n;
    a.sum_v += b.sum_v;
    a.sum_s2 += b.sum_s2;
}

}

double UniformGrid::interp(std::span<const double> f, double x) const noexcept {
    return Lookup(*this, f)(x);
}

void conditional_mean(std::span<const double> x, std::span<const double> y,
                      std::span<const double> s, double h, const UniformGrid& grid,
                      std::span<double> out, unsigned threads) {
    if (x.size() != y.size() || (!s.empty() && s.size() != x.size()))
        throw std::invalid_argument("x, y and s differ in length");
    if (grid.n < 1 || out.size() != grid.n || !(grid.hi >= grid.lo))
        throw std::invalid_argument("bad regression grid");
    if (s.empty() ? !(h > 0.0) : !(h >= 0.0))
        throw std::invalid_argument("bandwidth must be positive");
    const std::size_t nc = chunks(x.size()), m = grid.n;
    std::vector<double> acc(2 * m * nc, 0.0);
    parallel_for(nc, threads, [&](std::size_t c) {
        const std::size_t a = c * kChunk, len = std::min(kChunk, x.size() - a);
        accumulate(x.subspan(a, len), y.subspan(a, len), s.empty() ? s : s.subspan(a, len), h,
                   grid, &acc[2 * m * c], &acc[2 * m * c + m]);
    });
    std::vector<double> num(m, 0.0), den(m, 0.0);
    for (std::size_t c = 0; c < nc; ++c)
        for (std::size_t j = 0; j < m; ++j) {
            num[j] += acc[2 * m * c + j];
            den[j] += acc[2 * m * c + m + j];
        }
    finish(num, den, out);
}

namespace {

template <class Model>
void calibrate(const Model& model, const LsvSpec& spec, std::size_t n_paths, std::uint64_t seed,
               unsigned threads, const LeverageOut& out, const Watch& watch) {
    const bool cond = spec.regression == Regression::conditional;
    if (cond && !(std::fabs(model.rho()) < 1.0))
        throw std::invalid_argument("the conditional estimator needs |rho| < 1");
    const std::size_t n_steps = spec.t.size() - 1, nk = spec.lv.k.n;
    if (nk < 2 || !(spec.lv.k.hi > spec.lv.k.lo) || spec.lv.values.size() != n_steps * nk)
        throw std::invalid_argument("local variance table does not match the time grid");
    for (double a : spec.lv.values)
        if (!(a >= 0.0 && std::isfinite(a)))
            throw std::invalid_argument("local variance must be finite and non-negative");
    if (spec.n_grid < 2 || spec.n_lv < 2 || !(spec.kappa > 0.0) ||
        !(spec.tail > 0.0 && spec.tail < 0.5) || !(spec.smooth >= 0.0))
        throw std::invalid_argument("bad regression settings");
    if (n_paths < 2) throw std::invalid_argument("need at least two particles");
    const bool watching = !watch.end.empty();
    if (watching && (watch.end.size() != n_paths || watch.low.size() != n_paths ||
                     watch.high.size() != n_paths))
        throw std::invalid_argument("watch arrays must hold one value per particle");
    if (watching && (watch.every < 1 || n_steps % watch.every))
        throw std::invalid_argument("steps must split into whole fixing blocks");
    if (out.lo.size() != n_steps || out.hi.size() != n_steps ||
        out.values.size() != n_steps * spec.n_lv)
        throw std::invalid_argument("output arrays do not match the time grid");

    const std::size_t N = n_paths, nc = chunks(N), m = spec.n_grid, nl = spec.n_lv;
    const auto W = static_cast<std::size_t>(std::min<std::size_t>(resolve_threads(threads), nc));
    const double Nd = static_cast<double>(N);
    const double pos = spec.tail * (Nd - 1.0);
    const auto i_q = static_cast<std::size_t>(pos);

    std::vector<double> x(N, 0.0), v(N, model.v0()), mu(cond ? N : 0), sd(cond ? N : 0);
    const std::size_t nz = model.factors();
    std::vector<double> z(N * nz, 0.0);
    std::vector<Xoshiro256> rng = streams(seed, nc);
    std::vector<ChunkStats> stats(nc);
    std::vector<double> low(N), high(N), merged;
    std::vector<std::size_t> n_low(nc), n_high(nc);
    merged.reserve(N);
    double thr_lo = std::numeric_limits<double>::infinity(), thr_hi = -thr_lo;
    std::vector<double> acc(2 * m * nc), num(m), den(m), ev(m), kept_k, kept_ev;
    kept_k.reserve(m);
    kept_ev.reserve(m);
    std::vector<double> lev(nl);
    UniformGrid coarse{0.0, 0.0, m}, fine{0.0, 0.0, nl};
    double bw = 0.0, width_floor = 0.0, mean_v = model.v0();
    if (watching) {
        std::fill(watch.low.begin(), watch.low.end(), std::numeric_limits<double>::infinity());
        std::fill(watch.high.begin(), watch.high.end(), -std::numeric_limits<double>::infinity());
    }
    std::size_t step = 0;
    bool degenerate = true, building = true, failed = false;

    auto span_of = [&](std::vector<double>& a, std::size_t c) {
        const std::size_t first = c * kChunk;
        return std::span<double>(a).subspan(first, std::min(kChunk, N - first));
    };

    auto chunk_pass = [&](std::size_t c) {
        const std::span<double> xs = span_of(x, c), vs = span_of(v, c);
        double* lo = &low[c * kChunk];
        double* hi = &high[c * kChunk];
        std::size_t a = 0, b = 0;
        for (double xv : xs) {
            if (xv < thr_lo) lo[a++] = xv;
            if (xv > thr_hi) hi[b++] = xv;
        }
        n_low[c] = a;
        n_high[c] = b;
        stats[c] = chunk_stats(xs, vs, cond ? span_of(sd, c) : std::span<double>());
    };

    auto gather = [&](const std::vector<double>& src, const std::vector<std::size_t>& count,
                      std::size_t need) {
        std::size_t total = 0;
        for (std::size_t c = 0; c < nc; ++c) total += count[c];
        if (total < need) {
            merged.assign(x.begin(), x.end());
            return;
        }
        merged.clear();
        for (std::size_t c = 0; c < nc; ++c) {
            const auto first = src.begin() + static_cast<std::ptrdiff_t>(c * kChunk);
            merged.insert(merged.end(), first, first + static_cast<std::ptrdiff_t>(count[c]));
        }
    };

    auto quantile = [&](double& thr, auto before) {
        const std::size_t i = i_q;
        auto at = [&](std::size_t k) { return merged.begin() + static_cast<std::ptrdiff_t>(k); };
        std::nth_element(merged.begin(), at(i), merged.end(), before);
        double q = merged[i];
        if (i + 1 < merged.size()) {
            const double next = *std::min_element(at(i + 1), merged.end(), before);
            q += (pos - static_cast<double>(i)) * (next - q);
            const std::size_t k = std::min(2 * i + 2, merged.size() - 1);
            std::nth_element(at(i + 1), at(k), merged.end(), before);
            thr = merged[k];
        } else {
            thr = merged[i];
        }
        return q;
    };

    auto reduce_stats = [&]() noexcept {
        ChunkStats all = stats[0];
        for (std::size_t c = 1; c < nc; ++c) combine(all, stats[c]);
        mean_v = all.sum_v / Nd;
        bw = spec.kappa * std::sqrt(all.m2 / Nd) * std::pow(Nd, -0.2);
        width_floor = spec.smooth *
                (spec.floor == Floor::width ? std::sqrt(all.sum_s2 / Nd) : bw);
        degenerate = !(bw > 0.0);
        if (degenerate) return;
        gather(low, n_low, i_q + 2);
        const double lo = quantile(thr_lo, std::less<>());
        gather(high, n_high, i_q + 2);
        const double hi = quantile(thr_hi, std::greater<>());
        coarse = {lo, hi, m};
        fine = {lo, hi, nl};
    };

    auto build = [&]() noexcept {
        const std::span<const double> row = spec.lv.values.subspan(step * nk, nk);
        auto lv = [&](double k) { return spec.lv.k.interp(row, k); };
        std::span<double> dst = out.values.subspan(step * nl, nl);
        if (degenerate) {
            const double x0 = x[0];
            fine = {x0, x0, nl};
            std::fill(lev.begin(), lev.end(), std::sqrt(lv(x0) / mean_v));
        } else {
            std::fill(num.begin(), num.end(), 0.0);
            std::fill(den.begin(), den.end(), 0.0);
            for (std::size_t c = 0; c < nc; ++c)
                for (std::size_t j = 0; j < m; ++j) {
                    num[j] += acc[2 * m * c + j];
                    den[j] += acc[2 * m * c + m + j];
                }
            finish(num, den, ev);
            kept_k.clear();
            kept_ev.clear();
            for (std::size_t j = 0; j < m; ++j)
                if (std::isfinite(ev[j]) && ev[j] > 0.0) {
                    kept_k.push_back(coarse.at(j));
                    kept_ev.push_back(ev[j]);
                }
            if (kept_k.empty()) {
                failed = true;
                std::fill(lev.begin(), lev.end(), kNaN);
            } else {
                std::size_t j = 0;
                for (std::size_t i = 0; i < nl; ++i) {
                    const double k = fine.at(i);
                    lev[i] = std::sqrt(lv(k) / interp_sorted(kept_k, kept_ev, k, j));
                }
            }
        }
        out.lo[step] = fine.lo;
        out.hi[step] = fine.hi;
        std::copy(lev.begin(), lev.end(), dst.begin());
    };

    for (std::size_t c = 0; c < nc; ++c) chunk_pass(c);
    reduce_stats();

    auto completion = [&]() noexcept {
        if (building) {
            build();
        } else {
            reduce_stats();
            ++step;
        }
        building = !building;
    };
    std::barrier sync(static_cast<std::ptrdiff_t>(W), completion);

    auto worker = [&](std::size_t w) {
        for (std::size_t i = 0; i < n_steps; ++i) {
            if (!degenerate) {
                for (std::size_t c = w; c < nc; c += W) {
                    double* a = &acc[2 * m * c];
                    std::fill(a, a + 2 * m, 0.0);
                    const std::size_t first = c * kChunk, len = std::min(kChunk, N - first);
                    const std::span<const double> centre =
                        std::span<const double>(cond ? mu : x).subspan(first, len);
                    const std::span<const double> width =
                        cond ? std::span<const double>(sd).subspan(first, len)
                             : std::span<const double>();
                    accumulate(centre, std::span<const double>(v).subspan(first, len), width,
                               cond ? width_floor : bw, coarse, a, a + m);
                }
            }
            sync.arrive_and_wait();
            if (failed) return;
            const auto move = model.stepper(i, spec.t[i + 1] - spec.t[i]);
            const bool fix = watching && (i + 1) % watch.every == 0;
            const double drift = watch.carry * spec.t[i + 1];
            for (std::size_t c = w; c < nc; c += W) {
                Xoshiro256& g = rng[c];
                const Lookup L(fine, lev);
                const std::size_t first = c * kChunk, last = std::min(N, first + kChunk);
                for (std::size_t p = first; p < last; ++p) {
                    const Move r = move(x[p], v[p], z.data() + p * nz, L(x[p]), g);
                    x[p] = r.x;
                    v[p] = r.v;
                    if (cond) {
                        mu[p] = r.mu;
                        sd[p] = r.sd;
                    }
                    if (fix) {
                        watch.low[p] = std::min(watch.low[p], r.x + drift);
                        watch.high[p] = std::max(watch.high[p], r.x + drift);
                    }
                }
                chunk_pass(c);
            }
            sync.arrive_and_wait();
        }
    };

    {
        std::vector<std::jthread> pool;
        pool.reserve(W - 1);
        for (std::size_t w = 1; w < W; ++w) pool.emplace_back(worker, w);
        worker(0);
    }
    if (failed) throw std::domain_error("no particle reached the regression grid");
    if (watching)
        for (std::size_t p = 0; p < N; ++p) watch.end[p] = x[p] + watch.carry * spec.t.back();
}

template <class Model>
void simulate(const Model& model, const LeverageIn& lev, int n_steps, int every,
              std::uint64_t seed, unsigned threads, std::size_t n_paths, std::span<double> out) {
    if (n_steps < 1 || every < 1 || n_steps % every)
        throw std::invalid_argument("steps must split into whole blocks");
    const auto ns = static_cast<std::size_t>(n_steps), nl = lev.n_lv;
    if (lev.t.size() < ns + 1 || lev.lo.size() < ns || lev.hi.size() < ns ||
        lev.values.size() < ns * nl || nl < 1)
        throw std::invalid_argument("leverage covers fewer steps than asked for");
    check_times(lev.t.first(ns + 1));
    const std::size_t rows = ns / static_cast<std::size_t>(every) + 1;
    if (out.size() != rows * n_paths) throw std::invalid_argument("output has the wrong size");

    const std::size_t nc = chunks(n_paths);
    const std::vector<Xoshiro256> seeds = streams(seed, nc);
    std::fill(out.begin(), out.begin() + static_cast<std::ptrdiff_t>(n_paths), 0.0);
    parallel_for(nc, threads, [&](std::size_t c) {
        Xoshiro256 g = seeds[c];
        const std::size_t first = c * kChunk, len = std::min(kChunk, n_paths - first);
        const std::size_t nz = model.factors();
        std::vector<double> x(len, 0.0), v(len, model.v0()), z(len * nz, 0.0);
        for (std::size_t i = 0; i < ns; ++i) {
            const auto move = model.stepper(i, lev.t[i + 1] - lev.t[i]);
            const Lookup L({lev.lo[i], lev.hi[i], nl}, lev.values.subspan(i * nl, nl));
            for (std::size_t p = 0; p < len; ++p) {
                const Move r = move(x[p], v[p], z.data() + p * nz, L(x[p]), g);
                x[p] = r.x;
                v[p] = r.v;
            }
            if ((i + 1) % static_cast<std::size_t>(every) == 0)
                std::copy(x.begin(), x.end(),
                          out.begin() + static_cast<std::ptrdiff_t>(
                                            ((i + 1) / static_cast<std::size_t>(every)) * n_paths +
                                            first));
        }
    });
}

}

void lsv_calibrate(const Heston& h, const LsvSpec& spec, std::size_t n_paths,
                   std::uint64_t seed, unsigned threads, const LeverageOut& out,
                   const Watch& watch) {
    check_times(spec.t);
    calibrate(HestonModel(h), spec, n_paths, seed, threads, out, watch);
}

void lsv_paths(const Heston& h, const LeverageIn& lev, int n_steps, int every,
               std::uint64_t seed, unsigned threads, std::size_t n_paths, std::span<double> out) {
    simulate(HestonModel(h), lev, n_steps, every, seed, threads, n_paths, out);
}

void rlsv_calibrate(const LiftedBergomi& m, const LsvSpec& spec, std::size_t n_paths,
                    std::uint64_t seed, unsigned threads, const LeverageOut& out,
                    const Watch& watch) {
    check_times(spec.t);
    calibrate(LiftedModel(m, spec.t), spec, n_paths, seed, threads, out, watch);
}

void rlsv_paths(const LiftedBergomi& m, const LeverageIn& lev, int n_steps, int every,
                std::uint64_t seed, unsigned threads, std::size_t n_paths, std::span<double> out) {
    if (n_steps < 1 || lev.t.size() < static_cast<std::size_t>(n_steps) + 1)
        throw std::invalid_argument("leverage covers fewer steps than asked for");
    check_times(lev.t.first(static_cast<std::size_t>(n_steps) + 1));
    simulate(LiftedModel(m, lev.t.first(static_cast<std::size_t>(n_steps) + 1)), lev, n_steps,
             every, seed, threads, n_paths, out);
}

}
