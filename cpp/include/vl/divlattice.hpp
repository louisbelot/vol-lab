#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace vl {

enum class Exercise { european, american, bermudan };

struct DividendOption {
    double S, T, r, q;
    bool call;
    std::span<const double> t_div, D;
    Exercise style = Exercise::american;
    std::span<const double> exercise_times = {};
    int n = 400;
};

class DividendLattice {
public:
    explicit DividendLattice(const DividendOption& o);

    double price(double K, double sigma) const;
    void price(std::span<const double> K, std::span<const double> sigma, std::span<double> out,
               unsigned threads = 1) const;

    std::span<const double> times() const noexcept { return t_; }

private:
    double floor_at(std::size_t i, double K) const;

    double S_, T_, r_, q_, w_;
    Exercise style_;
    int n_;
    std::vector<double> t_, dt_, cash_;
    std::vector<char> can_exercise_, has_div_;
};

}
