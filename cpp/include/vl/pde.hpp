#pragma once

namespace vl {

struct PDEGrid {
    int nx = 400;
    int nt = 200;
    double n_sd = 6.0;
    int rannacher = 4;
};

struct PDEResult {
    double price, delta, gamma;
};

PDEResult pde_price(double S, double K, double T, double r, double sigma, double q, bool call,
                    bool american, const PDEGrid& grid = {});

}
