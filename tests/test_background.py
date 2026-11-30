"""The constant background term of the per-window reduction.

With ``Instrument(background="constant")`` a window is ``K`` non-negative
point sources plus one flat level ``b`` of free sign,

    d_n = sum_k f_k L(grid_n - eta_k) + b + noise,

and every fit of the ladder solves ``b`` with the fluxes. THE DEFAULT: the
term is off and nothing changes. THE FIT: at fixed positions the fluxes and
the level are the least-squares solution with a column of ones; one source
on a level is recovered within the Fisher errors, which now count the
level; without the term the same windows promote falsely. THE INVARIANCE:
a constant added to a window moves the fitted level by that constant and
nothing else, at any level, for a scalar and for a per-sample sigma (the
starting positions are found on the window minus a first estimate of the
level). THE LADDER: a flat window has order zero and delivers its level;
the level counts as one parameter. THE MARGINS: they are calibrated with
the term on, the null needs no level, and the ladder refuses the margins
of the other model. THE CAMPAIGN: the detection set carries one level per
window. THE FREEZE (slow): the frozen margins of the toy instrument with
the term on.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from scipy.stats import binom

from scanlib import instrument as INS
from scanlib import reduction as R
from scanlib import simulation as SIM
from scanlib.instrument import TOY_MARGINS, TOY_MARGINS_SEED, Instrument, render_window
from scanlib.simulation import PRIMARY_FLUX, simulate_window, snr_from_peak_snr

SIGMA = 10.0                                   # the noise per sample, flux per sample (S/N 100)
OFF = Instrument.gaussian(fwhm_mas=100.0, pitch_mas=59.0, n_samples=18, margins=TOY_MARGINS)
N = OFF.sample_grid_mas.size
#: Margins for the tests of the rules: near the calibrated ones, not the frozen values.
TEST_MARGINS = (11.4, 11.0)


def _on(margins=TEST_MARGINS):
    """The toy instrument with the background term on."""
    return Instrument.gaussian(fwhm_mas=100.0, pitch_mas=59.0, n_samples=18, margins=margins,
                               background="constant")


def _per_sample_sigma(rng):
    """One sigma per sample, between 7 and 14 flux per sample."""
    return rng.uniform(7.0, 14.0, N)


# ------------------------------------------------------------------ the default

def test_the_term_is_off_by_default_and_the_setting_is_checked():
    assert Instrument.gaussian().background == "none"
    assert OFF.background == "none"
    assert _on().background == "constant"
    assert dataclasses.replace(OFF, background="constant", margins=None).background == "constant"
    with pytest.raises(ValueError, match="background"):
        Instrument.gaussian(background="slope")
    # another window of the same instrument keeps the model (and drops the margins)
    window_inst = _on().for_window(OFF.sample_grid_mas[:12])
    assert window_inst.background == "constant" and window_inst.margins is None


def test_with_the_term_off_the_ladder_reports_a_zero_level():
    samples = simulate_window([0.0], [PRIMARY_FLUX], OFF, np.random.default_rng(1), SIGMA)
    diag = R.ladder_window(samples, OFF, SIGMA)[3]
    assert diag["background"] == 0.0
    assert R.background_level([0.0], [PRIMARY_FLUX], samples, OFF) == 0.0


# ------------------------------------------------------------------ the fit

@pytest.mark.parametrize("per_sample", [False, True])
def test_at_fixed_positions_the_fluxes_and_the_level_are_least_squares_with_a_ones_column(per_sample):
    rng = np.random.default_rng(2)
    inst = _on()
    eta = np.array([-40.0, 130.0])
    sigma = _per_sample_sigma(rng) if per_sample else SIGMA
    for level in (20.0, -15.0):                                   # the sign of the level is free
        samples = render_window(eta, [PRIMARY_FLUX, 300.0], inst) + level + rng.normal(0.0, sigma, N)
        design = np.hstack([inst.design_columns(eta), np.ones((N, 1))])
        weight = 1.0 / sigma if per_sample else 1.0
        coef = np.linalg.lstsq(design * np.reshape(weight, (-1, 1)) if per_sample else design,
                               samples * weight, rcond=None)[0]
        resid = (samples - design @ coef) * weight
        assert coef[0] > 0.0 and coef[1] > 0.0                    # the fluxes are inside their bound
        assert R.profiled_chi2(eta, samples, inst, sigma) == pytest.approx(float(resid @ resid),
                                                                           rel=1e-9)
        fit_eta, fit_flux = R.fit_positions(samples, eta, inst, sigma)
        got = R.background_level(fit_eta, fit_flux, samples, inst, sigma)
        assert abs(got - level) < 5.0 * 4.0                       # 5 sigma of a level known to ~4
        # at the least-squares positions the level is the weighted mean of what the sources leave
        left = samples - inst.design_columns(fit_eta) @ fit_flux
        mean = np.sum(left * weight ** 2) / np.sum(np.broadcast_to(weight ** 2, (N,))) \
            if per_sample else left.mean()
        assert got == pytest.approx(float(mean), rel=1e-12, abs=1e-12)


def test_a_noise_free_source_on_a_level_is_recovered_exactly():
    inst = _on()
    samples = render_window([30.0], [PRIMARY_FLUX], inst) + 20.0
    eta, flux, chi2 = R.fit_k(samples, 1, inst)
    assert eta[0] == pytest.approx(30.0, abs=1e-3)
    assert flux[0] == pytest.approx(PRIMARY_FLUX, rel=1e-6)
    assert chi2 == pytest.approx(0.0, abs=1e-6)
    assert R.background_level(eta, flux, samples, inst) == pytest.approx(20.0, abs=1e-4)


def test_the_fisher_errors_count_the_level():
    rng = np.random.default_rng(3)
    inst = _on()
    eta, flux = np.array([-60.0, 90.0]), np.array([PRIMARY_FLUX, 400.0])
    for sigma in (SIGMA, _per_sample_sigma(rng)):
        s = np.broadcast_to(np.asarray(sigma, dtype=float), (N,))
        jac = np.hstack([inst.design_jacobian(eta) * flux[None, :], inst.design_columns(eta),
                         np.ones((N, 1))])
        cov = np.linalg.inv(jac.T @ (jac / s[:, None] ** 2))
        assert np.allclose(R.sigma_eta(eta, flux, inst, sigma), np.sqrt(np.diag(cov)[:2]), rtol=1e-9)
        assert R.sigma_background(eta, flux, inst, sigma) == pytest.approx(np.sqrt(cov[-1, -1]),
                                                                          rel=1e-9)
        # with the term off the position errors are the present ones, and there is no level error
        jac_off = jac[:, :-1]
        cov_off = np.linalg.inv(jac_off.T @ (jac_off / s[:, None] ** 2))
        assert np.allclose(R.sigma_eta(eta, flux, OFF, sigma), np.sqrt(np.diag(cov_off)[:2]),
                           rtol=1e-9)
        with pytest.raises(ValueError, match="background"):
            R.sigma_background(eta, flux, OFF, sigma)


def test_one_source_on_a_level_is_recovered_within_its_errors():
    """200 windows of one star on a level of 20: the pulls of the position
    and of the level have zero mean and unit scatter, and the flux is not
    biased (its Fisher error with the level is 17.3 at S/N 100)."""
    rng = np.random.default_rng([2026, 11, 30, 1])
    inst = _on()
    n, level = 200, 20.0
    pull_eta, pull_level, flux_err = np.zeros(n), np.zeros(n), np.zeros(n)
    for i in range(n):
        eta_true = rng.uniform(-300.0, 300.0)
        samples = simulate_window([eta_true], [PRIMARY_FLUX], inst, rng, SIGMA) + level
        eta, flux, k, diag = R.ladder_window(samples, inst, SIGMA, k_max=1)
        assert k == 1
        pull_eta[i] = (eta[0] - eta_true) / R.sigma_eta(eta, flux, inst, SIGMA)[0]
        pull_level[i] = (diag["background"] - level) / R.sigma_background(eta, flux, inst, SIGMA)
        flux_err[i] = flux[0] - PRIMARY_FLUX
    for pull in (pull_eta, pull_level):
        assert abs(pull.mean()) < 4.0 / np.sqrt(n)
        assert 0.8 < pull.std() < 1.2
    assert abs(flux_err.mean()) < 4.0 * 17.3 / np.sqrt(n)
    assert 0.8 * 17.3 < flux_err.std() < 1.2 * 17.3


def test_without_the_term_a_level_is_taken_for_a_second_source():
    """Single stars on a level of 20 (twice the noise): the reduction with no
    background term promotes nearly every window; with the term, at most the
    designed few."""
    rng = np.random.default_rng([2026, 11, 30, 2])
    inst = _on()
    n = 40
    promoted_off = promoted_on = 0
    for _ in range(n):
        samples = simulate_window([rng.uniform(-400.0, 400.0)], [PRIMARY_FLUX], OFF, rng, SIGMA) + 20.0
        promoted_off += int(R.ladder_window(samples, OFF, SIGMA, k_max=2)[2] == 2)
        promoted_on += int(R.ladder_window(samples, inst, SIGMA, k_max=2)[2] == 2)
    assert promoted_off >= 0.8 * n
    assert promoted_on <= 3                                       # 1 % of 40, plus 4 binomial sigmas


# ------------------------------------------------------------------ the invariance

@pytest.mark.parametrize("per_sample", [False, True])
def test_a_constant_added_to_the_window_moves_the_level_and_nothing_else(per_sample):
    """The same windows on a level of 0, 20, 2000 and -30: the order, the
    positions, the fluxes and the rung statistics agree to the precision of
    the optimizer, and the fitted level moves by the constant. A level of
    2000 is twice the star's flux in EVERY sample."""
    rng = np.random.default_rng([2026, 11, 30, 3, int(per_sample)])
    inst = _on()
    scenes = [([rng.uniform(-400.0, 400.0)], [PRIMARY_FLUX]) for _ in range(8)]
    scenes += [([c - 20.0, c + 20.0], [PRIMARY_FLUX, 200.0]) for c in rng.uniform(-200.0, 200.0, 3)]
    scenes += [([c - 100.0, c + 100.0], [PRIMARY_FLUX, 200.0]) for c in rng.uniform(-200.0, 200.0, 3)]
    for eta_true, fluxes in scenes:
        sigma = _per_sample_sigma(rng) if per_sample else SIGMA
        samples = render_window(eta_true, fluxes, inst) + rng.normal(0.0, sigma, N)
        eta0, flux0, k0, diag0 = R.ladder_window(samples, inst, sigma)
        for constant in (20.0, 2000.0, -30.0):
            eta, flux, k, diag = R.ladder_window(samples + constant, inst, sigma)
            assert k == k0
            assert np.allclose(eta, eta0, rtol=0.0, atol=1e-5)
            assert np.allclose(flux, flux0, rtol=1e-6, atol=1e-6)
            assert np.allclose(diag["delta_chi2"], diag0["delta_chi2"], rtol=1e-6, atol=1e-6)
            assert np.array_equal(diag["active_eta"], diag0["active_eta"])
            assert diag["background"] - diag0["background"] == pytest.approx(constant, abs=1e-5)


# ------------------------------------------------------------------ the ladder

def test_a_flat_window_has_order_zero_and_delivers_its_level():
    inst = _on()
    for level in (0.0, 20.0, -5.0):
        eta, flux, k, diag = R.ladder_window(np.full(N, level), inst, SIGMA)
        assert k == 0 and eta.size == flux.size == 0
        assert diag["chi2"].size == 0 and diag["active_eta"].size == 0
        assert diag["background"] == pytest.approx(level, abs=1e-9)


def test_the_level_counts_as_one_parameter_of_the_fit():
    """Five samples: with the term off the ladder may fit two sources (4
    parameters < 5); with the term on a two-source fit has 5 parameters and
    is not made."""
    off = OFF.for_window(OFF.sample_grid_mas[:5])
    on = _on().for_window(OFF.sample_grid_mas[:5])
    samples = render_window([0.0], [PRIMARY_FLUX], off) + 20.0
    forced = np.full(2, -np.inf)
    assert R._ladder(samples, off, SIGMA, forced, 3)[2] == 2
    _eta, _flux, k, diag = R._ladder(samples, on, SIGMA, forced, 3)
    assert k == 1 and diag["chi2"].size == 1


def test_the_rung_statistic_is_the_drop_between_two_fits_that_both_hold_the_level():
    rng = np.random.default_rng(5)
    inst = _on()
    samples = simulate_window([0.0, 120.0], [PRIMARY_FLUX, 300.0], inst, rng, SIGMA) + 20.0
    eta, flux, k, diag = R.ladder_window(samples, inst, SIGMA, k_max=2)
    assert k == 2
    for i, order in enumerate((1, 2)):
        fit_eta, fit_flux, chi2 = R.fit_k(samples, order, inst)
        level = R.background_level(fit_eta, fit_flux, samples, inst)
        resid = samples - render_window(fit_eta, fit_flux, inst) - level
        assert chi2 == pytest.approx(float(resid @ resid), rel=1e-9)
        assert diag["chi2"][i] == pytest.approx(chi2, rel=1e-6)
    assert diag["delta_chi2"][0] == pytest.approx((diag["chi2"][0] - diag["chi2"][1]) / SIGMA ** 2)
    assert diag["background"] == pytest.approx(R.background_level(eta, flux, samples, inst))


# ------------------------------------------------------------------ the margins

def test_the_ladder_refuses_the_margins_of_the_other_model():
    samples = render_window([0.0], [PRIMARY_FLUX], OFF) + 20.0
    wrong = dataclasses.replace(OFF, background="constant")       # TOY_MARGINS: calibrated with no level
    with pytest.raises(ValueError, match="background"):
        R.ladder_window(samples, wrong, SIGMA)
    with pytest.raises(ValueError, match="background"):
        R.reduce_campaign(np.zeros(1), samples[None, :], wrong, SIGMA, k_max=2)
    wrong = dataclasses.replace(OFF, margins=INS.TOY_MARGINS_BACKGROUND)
    with pytest.raises(ValueError, match="background"):
        R.ladder_window(samples, wrong, SIGMA)


def test_the_toy_margins_with_the_term_are_frozen_beside_the_others():
    margins = INS.TOY_MARGINS_BACKGROUND
    assert margins.shape == (2,) and np.all(margins > 0.0)
    assert not np.array_equal(margins, TOY_MARGINS)
    samples = render_window([0.0], [PRIMARY_FLUX], OFF) + 20.0
    assert R.ladder_window(samples, _on(margins), SIGMA)[2] == 1


def test_the_null_of_the_margins_is_reduced_with_the_term_and_needs_no_level():
    """``rung_null_statistic`` on an instrument with the term is the ladder
    with the term on the null windows; the same windows on a level of 500
    give the same statistic, so one margin holds at every level."""
    n, snr = 15, 50.0
    bare = _on(None)
    got = SIM.rung_null_statistic(np.random.default_rng(6), 1, n, bare, snr)
    rng = np.random.default_rng(6)
    expected, on_a_level = np.zeros(n), np.zeros(n)
    for i in range(n):
        samples, sigma = SIM._null_window(rng, 1, bare, snr)
        expected[i] = R._ladder(samples, bare, sigma, [np.inf], 2)[3]["delta_chi2"][0]
        on_a_level[i] = R._ladder(samples + 500.0, bare, sigma, [np.inf], 2)[3]["delta_chi2"][0]
    assert np.array_equal(got, expected)
    assert np.allclose(on_a_level, expected, rtol=1e-6, atol=1e-6)
    without = SIM.rung_null_statistic(np.random.default_rng(6), 1, n, dataclasses.replace(
        bare, background="none"), snr)
    assert not np.allclose(got, without)
    margins = SIM.calibrate_margins(np.random.default_rng(6), bare, snr, n=n, k_max=2)
    assert margins[0] == np.percentile(
        SIM.rung_null_statistic(np.random.default_rng(6).spawn(1)[0], 1, n, bare, snr),
        SIM.MARGIN_PERCENTILE)


# ------------------------------------------------------------------ the campaign

def test_the_detection_set_carries_one_level_per_window():
    rng = np.random.default_rng([2026, 11, 30, 4])
    inst = _on()
    scene = SIM.Scene.pair(200.0, 110.0, 0.2)
    psi = np.linspace(0.0, np.pi, 12, endpoint=False)
    windows = SIM.simulate_campaign(scene, psi, rng, inst, SIGMA)[0]
    levels = rng.uniform(0.0, 40.0, psi.size)
    reference = R.reduce_campaign(psi, windows, inst, SIGMA, k_max=2)
    got = R.reduce_campaign(psi, windows + levels[:, None], inst, SIGMA, k_max=2)
    assert got.background.shape == (psi.size,)
    assert np.allclose(got.background - reference.background, levels, rtol=0.0, atol=1e-5)
    assert np.all(np.abs(reference.background) < 5.0 * 4.0)       # no level in these windows
    assert got.eta.size > 0 and np.array_equal(got.psi, reference.psi)
    assert np.allclose(got.eta, reference.eta, rtol=0.0, atol=1e-5)
    assert np.allclose(got.flux, reference.flux, rtol=1e-6, atol=1e-6)
    assert np.allclose(got.sigma, reference.sigma, rtol=1e-6)
    # the caller's first stage: the windows minus their levels, for the joint fit
    assert np.allclose(windows + levels[:, None] - got.background[:, None],
                       windows - reference.background[:, None], rtol=0.0, atol=1e-5)
    # with the term off the detection set has no levels
    assert R.reduce_campaign(psi, windows, OFF, SIGMA, k_max=2).background is None


# ------------------------------------------------------------------ the freeze (slow)

@pytest.mark.slow
@pytest.mark.parametrize("rung, n, cap", [(1, 300, 10), (2, 200, 7)])
def test_held_out_false_promotion_on_a_level_at_the_frozen_margins(rung, n, cap):
    """Fresh null windows on a level of 200 cross the frozen margin at about
    the designed 1 %: the cap is 1 % plus 4 binomial sigmas."""
    inst = _on(INS.TOY_MARGINS_BACKGROUND)
    rng = np.random.default_rng([2026, 11, 30, rung])
    snr = snr_from_peak_snr(50.0, inst)
    forced = np.full(rung, np.inf)
    forced[:rung - 1] = -np.inf                                   # the rungs below are climbed
    crossed = 0
    for _ in range(n):
        samples, sigma = SIM._null_window(rng, rung, inst, snr)
        diag = R._ladder(samples + 200.0, inst, sigma, forced, rung + 1)[3]
        if diag["delta_chi2"].size == rung:
            crossed += int(diag["delta_chi2"][-1] > INS.TOY_MARGINS_BACKGROUND[rung - 1])
    assert cap >= n * (0.01 + 4.0 * np.sqrt(0.0099 / n)) - 1
    assert crossed <= cap


@pytest.mark.slow
def test_the_frozen_margins_with_the_term_lie_in_the_binomial_interval_at_2000_windows():
    """The first 2000 null windows of each rung, from the streams of the
    freeze (the seed and the S/N of ``TOY_MARGINS``): the frozen margin lies
    between the order statistics the binomial distribution of the rank
    allows at 99.9 %."""
    inst = _on(None)
    snr = snr_from_peak_snr(50.0, inst)
    streams = np.random.default_rng(TOY_MARGINS_SEED).spawn(2)
    n = 2000
    lo, hi = (int(v) for v in binom.interval(0.999, n, SIM.MARGIN_PERCENTILE / 100.0))
    for rung in (1, 2):
        stat = np.sort(SIM.rung_null_statistic(streams[rung - 1], rung, n, inst, snr))
        assert stat[lo - 1] <= INS.TOY_MARGINS_BACKGROUND[rung - 1] <= stat[hi - 1], rung
