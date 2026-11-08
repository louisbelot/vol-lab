import numpy as np
import pytest

from vollab import asian, mc, qmc

ASIAN = dict(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.3, n_fix=64)


@pytest.mark.parametrize("bridge", [True, False])
@pytest.mark.parametrize(
    "t", [np.arange(1, 9) / 8, np.arange(1, 14) / 13, np.array([0.1, 0.15, 0.5, 2.0])]
)
def test_construction_has_brownian_covariance(t, bridge):
    A = qmc.brownian(np.eye(len(t)), t, bridge)
    np.testing.assert_allclose(A.T @ A, np.minimum.outer(t, t), atol=1e-14)


@pytest.mark.parametrize("d", [1, 2, 7, 64, 100])
def test_plan_fills_every_fixing_once(d):
    filled = [m for m, _, _ in qmc.bridge_plan(d)] + [d - 1]
    assert sorted(filled) == list(range(d))


def test_first_coordinate_sets_the_endpoint():
    t = np.arange(1, 17) / 16
    z = np.zeros((1, 16))
    z[0, 0] = 1.0
    np.testing.assert_allclose(qmc.brownian(z, t)[0], t)


def test_rejects_unbalanced_sobol_size():
    with pytest.raises(ValueError, match="power of two"):
        qmc.sobol_normals(1000, 4, np.random.default_rng(0))


@pytest.fixture(scope="module")
def vecer():
    return asian.vecer(**ASIAN, nz=1600, nt=1280).price


@pytest.mark.parametrize("control", [False, True])
def test_rqmc_asian_matches_vecer(vecer, control):
    res = qmc.asian(**ASIAN, n_paths=4096, n_rep=16, control=control, seed=3)
    assert res.price == pytest.approx(vecer, abs=4 * res.stderr + 2e-4)


def test_bridge_beats_standard_construction():
    std = qmc.asian(**ASIAN, n_paths=4096, n_rep=16, bridge=False, seed=4)
    br = qmc.asian(**ASIAN, n_paths=4096, n_rep=16, seed=4)
    plain = mc.arithmetic_asian(**ASIAN, n_paths=65_536, seed=4)
    assert br.stderr < 0.4 * std.stderr
    assert br.stderr < 0.1 * plain.stderr


def test_reported_stderr_matches_spread():
    kw = dict(ASIAN, n_fix=16)
    runs = [qmc.asian(**kw, n_paths=256, n_rep=8, seed=s) for s in range(60)]
    spread = np.std([r.price for r in runs], ddof=1)
    reported = np.sqrt(np.mean([r.stderr**2 for r in runs]))
    assert 0.7 < spread / reported < 1.4
