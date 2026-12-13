from __future__ import annotations

import ctypes
import os
import sys
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NamedTuple

import numpy as np

if TYPE_CHECKING:
    from vollab.heston import Heston

Backend = Literal["numpy", "cpp"]

ABI = 14
_LIBS = {"win32": "libvollab_core.dll", "darwin": "libvollab_core.dylib"}
_F64 = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")


def library_path() -> Path:
    env = os.environ.get("VOLLAB_CORE")
    if env:
        return Path(env)
    return Path(__file__).with_name(_LIBS.get(sys.platform, "libvollab_core.so"))


@cache
def _lib() -> ctypes.CDLL | None:
    path = library_path()
    if not path.is_file():
        return None
    lib = ctypes.CDLL(str(path))
    if lib.vl_abi_version() != ABI:
        raise RuntimeError(f"{path} has ABI {lib.vl_abi_version()}, expected {ABI}; rebuild it")
    d, i, u64, i64 = ctypes.c_double, ctypes.c_int, ctypes.c_uint64, ctypes.c_int64
    lib.vl_last_error.restype = ctypes.c_char_p
    lib.vl_ndtri.argtypes = [_F64, _F64, i64]
    lib.vl_ndtri.restype = None
    lib.vl_heston_qe.argtypes = [d] * 7 + [i, i, d, i, u64, i, i64, _F64, _F64]
    lib.vl_heston_qe_greeks.argtypes = [d] * 5 + [
        _F64,
        i,
        d,
        i,
        i,
        d,
        _F64,
        i64,
        i,
        i,
        d,
        i,
        i,
        u64,
        i,
        i64,
    ]
    lib.vl_heston_qe_greeks.argtypes += [_F64] * 4 + [ctypes.c_void_p] * 2
    lib.vl_heston_qe_v0.argtypes = [d] * 5 + [_F64, i, d, i, i, d, _F64, i64, u64, i, i64]
    lib.vl_rbergomi_greeks.argtypes = [d] * 4 + [_F64, i, _F64, i64, i, u64, i, i64] + [_F64] * 4
    lib.vl_heston_qe_v0.argtypes += [_F64] * 4
    lib.vl_gbm_averages.argtypes = [d] * 5 + [i, i, u64, i, i64, _F64, _F64]
    lib.vl_barrier_paths.argtypes = [d] * 6 + [i, i, i, i, u64, i, i64, _F64, _F64, _F64]
    lib.vl_rbergomi.argtypes = [d] * 4 + [_F64, i, i, u64, i, i64, _F64, _F64, _F64]
    lib.vl_mixed_otm.argtypes = [_F64, _F64, i64, d, i, _F64, i64, i, _F64, _F64]
    lib.vl_pde_price.argtypes = [d] * 6 + [i, i, i, i, d, i, _F64]
    lib.vl_dividend_lattice.argtypes = [d] * 4 + [i, _F64, _F64, i64, i, _F64, i64, i]
    lib.vl_dividend_lattice.argtypes += [_F64, _F64, i64, i, _F64]
    lib.vl_conditional_mean.argtypes = [_F64, _F64, ctypes.c_void_p, i64, d, d, d, i64, i, _F64]
    watch = [i64, _F64, _F64, _F64, i, d] + [ctypes.c_void_p] * 3
    lib.vl_lsv_calibrate.argtypes = [d] * 5 + [_F64, i, d, d, i, _F64, i, i, d, d, i, d, i, u64, i]
    lib.vl_lsv_calibrate.argtypes += watch
    lib.vl_lsv_paths.argtypes = [d] * 5 + [_F64, i, _F64, _F64, _F64, i, i, u64, i, i64, _F64]
    lift = [_F64, i, _F64, _F64, _F64, d, d]
    lib.vl_rlsv_calibrate.argtypes = lift + [_F64, i, d, d, i, _F64, i, i, d, d, i, d, i, u64, i]
    lib.vl_rlsv_calibrate.argtypes += watch
    lib.vl_rlsv_paths.argtypes = lift + [_F64, i, _F64, _F64, _F64, i, i, u64, i, i64, _F64]
    lib.vl_lifted_weak.argtypes = [d] * 5 + [_F64, _F64, i, _F64, _F64, d, i, i, u64, i, i64, _F64]
    return lib


def available() -> bool:
    return _lib() is not None


def use_cpp(backend: Backend) -> bool:
    if backend not in ("numpy", "cpp"):
        raise ValueError(f"backend must be 'numpy' or 'cpp', got {backend!r}")
    return backend == "cpp"


def _require() -> ctypes.CDLL:
    lib = _lib()
    if lib is None:
        raise RuntimeError(
            f"C++ core not found at {library_path()}; build it with "
            "cmake -S . -B build -G Ninja && cmake --build build"
        )
    return lib


def _check(lib: ctypes.CDLL, code: int) -> None:
    if code:
        raise ValueError(lib.vl_last_error().decode())


def hardware_threads() -> int:
    return _require().vl_hardware_threads()


def seed64(seed: int | np.random.Generator | None) -> int:
    if isinstance(seed, np.random.Generator):
        return int(seed.integers(2**64, dtype=np.uint64))
    return int(np.random.SeedSequence(seed).generate_state(1, np.uint64)[0])


def ndtri(p) -> np.ndarray:
    p = np.array(p, dtype=np.float64, order="C")
    z = np.empty_like(p)
    _require().vl_ndtri(p.ravel(), z.ravel(), p.size)
    return z


def heston_qe(
    h: Heston,
    F: float,
    T: float,
    n_steps: int,
    n_paths: int,
    martingale: bool = True,
    psi_c: float = 1.5,
    antithetic: bool = False,
    seed: int | np.random.Generator | None = None,
    threads: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    lib = _require()
    n = 2 * (n_paths // 2) if antithetic else n_paths
    S, v = np.empty(n), np.empty(n)
    params = (h.v0, h.kappa, h.theta, h.xi, h.rho)
    code = lib.vl_heston_qe(
        *params, F, T, n_steps, martingale, psi_c, antithetic, seed64(seed), threads, n, S, v
    )
    _check(lib, code)
    return S, v


SENS = {"price": 0, "aad": 1, "forward": 2, "bump": 3, "preacc": 4, "lr": 5}


def heston_qe_greeks(
    params: tuple[float, float, float, float, float],
    theta: np.ndarray,
    T: float,
    K: np.ndarray,
    n_steps: int,
    n_paths: int,
    method: str = "aad",
    mixed: bool = False,
    martingale: bool = True,
    psi_c: float = 1.5,
    bump: float = 1e-4,
    seed: int | np.random.Generator | None = None,
    threads: int = 0,
    row: int | None = None,
    kink: bool = True,
) -> tuple[np.ndarray, ...]:
    if method not in SENS:
        raise ValueError(f"method must be one of {sorted(SENS)}, got {method!r}")
    lib = _require()
    theta = np.ascontiguousarray(theta, dtype=np.float64)
    K = np.ascontiguousarray(K, dtype=np.float64)
    n_in = 5 + theta.size
    out = np.empty(K.size), np.empty(K.size), np.empty(K.size * n_in), np.empty(K.size * n_in)
    grid = (theta, theta.size, T, n_steps, martingale, psi_c, K, K.size)
    run = (SENS[method], mixed, bump, row or 0, kink, seed64(seed), threads, n_paths)
    hess = () if row is None else (np.empty(K.size * n_in), np.empty(K.size * n_in))
    ptrs = [h.ctypes.data for h in hess] or [None, None]
    _check(lib, lib.vl_heston_qe_greeks(*params, *grid, *run, *out, *ptrs))
    price, price_se, *rest = (*out, *hess)
    return price, price_se, *(x.reshape(K.size, n_in) for x in rest)


def heston_qe_v0(
    params: tuple[float, float, float, float, float],
    theta: np.ndarray,
    T: float,
    K: np.ndarray,
    n_steps: int,
    n_paths: int,
    martingale: bool = True,
    psi_c: float = 1.5,
    seed: int | np.random.Generator | None = None,
    threads: int = 0,
) -> tuple[np.ndarray, ...]:
    lib = _require()
    theta = np.ascontiguousarray(theta, dtype=np.float64)
    K = np.ascontiguousarray(K, dtype=np.float64)
    price, price_se, sens, sens_se = (np.empty(K.size * k) for k in (1, 1, 3, 3))
    grid = (theta, theta.size, T, n_steps, martingale, psi_c, K, K.size)
    run = (seed64(seed), threads, n_paths)
    _check(lib, lib.vl_heston_qe_v0(*params, *grid, *run, price, price_se, sens, sens_se))
    return price, price_se, sens.reshape(K.size, 3), sens_se.reshape(K.size, 3)


def gbm_averages(
    S: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    n_fix: int,
    n_paths: int,
    antithetic: bool = False,
    seed: int | np.random.Generator | None = None,
    threads: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    lib = _require()
    k = 2 if antithetic else 1
    n = n_paths // k
    arith, geo = np.empty(k * n), np.empty(k * n)
    code = lib.vl_gbm_averages(
        S, T, r, q, sigma, n_fix, antithetic, seed64(seed), threads, k * n, arith, geo
    )
    _check(lib, code)
    return arith.reshape(k, n), geo.reshape(k, n)


def barrier_paths(
    S: float,
    T: float,
    r: float,
    q: float,
    sigma: float,
    H: float,
    down: bool,
    n_steps: int,
    n_paths: int,
    bridge: bool = False,
    antithetic: bool = False,
    seed: int | np.random.Generator | None = None,
    threads: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lib = _require()
    k = 2 if antithetic else 1
    n = n_paths // k
    ST, alive, hit = np.empty(k * n), np.empty(k * n), np.empty(k * n)
    path = (S, T, r, q, sigma, H, down, n_steps, bridge, antithetic, seed64(seed), threads)
    code = lib.vl_barrier_paths(*path, k * n, ST, alive, hit)
    _check(lib, code)
    return ST.reshape(k, n), alive.reshape(k, n), hit.reshape(k, n)


def rbergomi(
    eta: float,
    H: float,
    rho: float,
    T: float,
    xi: np.ndarray,
    n_paths: int,
    antithetic: bool = False,
    seed: int | np.random.Generator | None = None,
    threads: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lib = _require()
    xi = np.ascontiguousarray(xi, dtype=np.float64)
    n = 2 * (n_paths // 2) if antithetic else n_paths
    log_s, log_s1, qv = np.empty(n), np.empty(n), np.empty(n)
    code = lib.vl_rbergomi(
        eta, H, rho, T, xi, len(xi), antithetic, seed64(seed), threads, n, log_s, log_s1, qv
    )
    _check(lib, code)
    return log_s, log_s1, qv


def rbergomi_greeks(
    eta: float,
    H: float,
    rho: float,
    T: float,
    xi: np.ndarray,
    k: np.ndarray,
    n_paths: int,
    antithetic: bool = False,
    seed: int | np.random.Generator | None = None,
    threads: int = 0,
) -> tuple[np.ndarray, ...]:
    lib = _require()
    xi = np.ascontiguousarray(xi, dtype=np.float64)
    k = np.ascontiguousarray(k, dtype=np.float64)
    n_in = 3 + xi.size
    price, price_se, grad, grad_se = (np.empty(k.size * w) for w in (1, 1, n_in, n_in))
    grid = (xi, xi.size, k, k.size, antithetic, seed64(seed), threads, n_paths)
    _check(lib, lib.vl_rbergomi_greeks(eta, H, rho, T, *grid, price, price_se, grad, grad_se))
    return price, price_se, grad.reshape(k.size, n_in), grad_se.reshape(k.size, n_in)


def mixed_otm(
    log_s1: np.ndarray,
    qv: np.ndarray,
    rho: float,
    k: np.ndarray,
    antithetic: bool = False,
    threads: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    lib = _require()
    log_s1 = np.ascontiguousarray(log_s1, dtype=np.float64)
    qv = np.ascontiguousarray(qv, dtype=np.float64)
    k = np.ascontiguousarray(k, dtype=np.float64)
    price, se = np.empty(len(k)), np.empty(len(k))
    code = lib.vl_mixed_otm(log_s1, qv, len(qv), rho, antithetic, k, len(k), threads, price, se)
    _check(lib, code)
    return price, se


def pde_price(
    S: float,
    K: float,
    T: float,
    r: float,
    sigma: float,
    q: float,
    call: bool,
    american: bool,
    nx: int,
    nt: int,
    n_sd: float,
    rannacher: int,
) -> tuple[float, float, float]:
    lib = _require()
    out = np.empty(3)
    code = lib.vl_pde_price(S, K, T, r, sigma, q, call, american, nx, nt, n_sd, rannacher, out)
    _check(lib, code)
    return float(out[0]), float(out[1]), float(out[2])


def dividend_lattice(
    S: float,
    T: float,
    r: float,
    q: float,
    call: bool,
    t_div: np.ndarray,
    D: np.ndarray,
    style: int,
    exercise: np.ndarray,
    n: int,
    K: np.ndarray,
    sigma: np.ndarray,
    threads: int = 0,
) -> np.ndarray:
    lib = _require()
    t_div, D, exercise, K, sigma = (
        np.ascontiguousarray(a, dtype=np.float64) for a in (t_div, D, exercise, K, sigma)
    )
    out = np.empty(len(K))
    code = lib.vl_dividend_lattice(
        S,
        T,
        r,
        q,
        call,
        t_div,
        D,
        len(t_div),
        style,
        exercise,
        len(exercise),
        n,
        K,
        sigma,
        len(K),
        threads,
        out,
    )
    _check(lib, code)
    return out


def conditional_mean(
    x: np.ndarray,
    y: np.ndarray,
    grid: np.ndarray,
    h: float,
    s: np.ndarray | None = None,
    threads: int = 0,
) -> np.ndarray:
    lib = _require()
    x, y = np.ascontiguousarray(x, dtype=np.float64), np.ascontiguousarray(y, dtype=np.float64)
    ptr = None
    if s is not None:
        s = np.ascontiguousarray(s, dtype=np.float64)
        ptr = s.ctypes.data
    out = np.empty(len(grid))
    code = lib.vl_conditional_mean(x, y, ptr, len(x), h, grid[0], grid[-1], len(grid), threads, out)
    _check(lib, code)
    return out


Floor = Literal["silverman", "width"]
_FLOORS = {"silverman": 0, "width": 1}


class Calibrated(NamedTuple):
    lo: np.ndarray
    hi: np.ndarray
    values: np.ndarray
    watch: np.ndarray | None


def _watch(n_paths: int, monitor: int | None, carry: float) -> tuple[np.ndarray | None, tuple]:
    if monitor is None:
        return None, (0, 0.0, None, None, None)
    w = np.empty((3, n_paths))
    return w, (monitor, carry, *(row.ctypes.data for row in w))


def lsv_calibrate(
    h: Heston,
    t: np.ndarray,
    k: tuple[float, float],
    lv: np.ndarray,
    n_paths: int,
    n_grid: int = 81,
    n_lv: int = 401,
    kappa: float = 1.5,
    tail: float = 1e-3,
    conditional: bool = False,
    smooth: float = 0.0,
    seed: int | np.random.Generator | None = None,
    threads: int = 0,
    floor: Floor = "silverman",
    monitor: int | None = None,
    carry: float = 0.0,
) -> Calibrated:
    lib = _require()
    t = np.ascontiguousarray(t, dtype=np.float64)
    lv = np.ascontiguousarray(lv, dtype=np.float64)
    n = len(t) - 1
    lo, hi, values = np.empty(n), np.empty(n), np.empty((n, n_lv))
    params = (h.v0, h.kappa, h.theta, h.xi, h.rho)
    grid = (t, n, k[0], k[1], lv.shape[-1], lv.ravel(), n_grid, n_lv, kappa, tail)
    run = (conditional, smooth, _FLOORS[floor], seed64(seed), threads, n_paths)
    watch, ptrs = _watch(n_paths, monitor, carry)
    _check(lib, lib.vl_lsv_calibrate(*params, *grid, *run, lo, hi, values.ravel(), *ptrs))
    return Calibrated(lo, hi, values, watch)


def lsv_paths(
    h: Heston,
    t: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    values: np.ndarray,
    n_paths: int,
    every: int = 1,
    seed: int | np.random.Generator | None = None,
    threads: int = 0,
) -> np.ndarray:
    lib = _require()
    n = len(lo)
    t, lo, hi, values = (np.ascontiguousarray(a, dtype=np.float64) for a in (t, lo, hi, values))
    out = np.empty((n // every + 1, n_paths))
    params = (h.v0, h.kappa, h.theta, h.xi, h.rho)
    run = (values.shape[-1], every, seed64(seed), threads, n_paths)
    _check(lib, lib.vl_lsv_paths(*params, t, n, lo, hi, values.ravel(), *run, out.ravel()))
    return out


class LiftArrays(NamedTuple):
    drift: np.ndarray
    c: np.ndarray
    decay: np.ndarray
    root: np.ndarray
    eta: float
    rho: float


def _lift_args(m: LiftArrays) -> tuple:
    drift, c, decay, root = (
        np.ascontiguousarray(a, dtype=np.float64) for a in (m.drift, m.c, m.decay, m.root)
    )
    return drift, len(c), c, decay, root.ravel(), m.eta, m.rho


def rlsv_calibrate(
    m: LiftArrays,
    t: np.ndarray,
    k: tuple[float, float],
    lv: np.ndarray,
    n_paths: int,
    n_grid: int = 81,
    n_lv: int = 401,
    kappa: float = 1.5,
    tail: float = 1e-3,
    conditional: bool = False,
    smooth: float = 0.0,
    seed: int | np.random.Generator | None = None,
    threads: int = 0,
    floor: Floor = "silverman",
    monitor: int | None = None,
    carry: float = 0.0,
) -> Calibrated:
    lib = _require()
    t = np.ascontiguousarray(t, dtype=np.float64)
    lv = np.ascontiguousarray(lv, dtype=np.float64)
    n = len(t) - 1
    lo, hi, values = np.empty(n), np.empty(n), np.empty((n, n_lv))
    grid = (t, n, k[0], k[1], lv.shape[-1], lv.ravel(), n_grid, n_lv, kappa, tail)
    run = (conditional, smooth, _FLOORS[floor], seed64(seed), threads, n_paths)
    watch, ptrs = _watch(n_paths, monitor, carry)
    _check(lib, lib.vl_rlsv_calibrate(*_lift_args(m), *grid, *run, lo, hi, values.ravel(), *ptrs))
    return Calibrated(lo, hi, values, watch)


def rlsv_paths(
    m: LiftArrays,
    t: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    values: np.ndarray,
    n_paths: int,
    every: int = 1,
    seed: int | np.random.Generator | None = None,
    threads: int = 0,
) -> np.ndarray:
    lib = _require()
    n = len(lo)
    t, lo, hi, values = (np.ascontiguousarray(a, dtype=np.float64) for a in (t, lo, hi, values))
    out = np.empty((n // every + 1, n_paths))
    run = (values.shape[-1], every, seed64(seed), threads, n_paths)
    _check(lib, lib.vl_rlsv_paths(*_lift_args(m), t, n, lo, hi, values.ravel(), *run, out.ravel()))
    return out


def lifted_weak(
    params: tuple[float, float, float, float, float],
    c: np.ndarray,
    x: np.ndarray,
    flow: np.ndarray,
    shift: np.ndarray,
    T: float,
    n_steps: int,
    n_paths: int,
    every: int = 1,
    seed: int | np.random.Generator | None = None,
    threads: int = 0,
) -> np.ndarray:
    lib = _require()
    c, x, flow, shift = (np.ascontiguousarray(a, dtype=np.float64) for a in (c, x, flow, shift))
    out = np.empty((4, n_paths))
    run = (T, n_steps, every, seed64(seed), threads, n_paths, out.ravel())
    _check(lib, lib.vl_lifted_weak(*params, c, x, len(c), flow.ravel(), shift, *run))
    return out
