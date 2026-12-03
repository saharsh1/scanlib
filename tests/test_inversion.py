"""The Radon inversion by fit under constraints (``scanlib.inversion``).

One function, two targets: ``sharp`` (the equations hold the LSF, the image is the sky with
the blur removed) and ``blurred`` (the equations hold the geometry only, the image is the
sky as the instrument blurs it, the target of ``filtered_backprojection``). The checks:

(a) noise-free windows of point sources on grid points: the target ``sharp`` returns the
    scene to rounding;
(b) 36 even directions: the target ``blurred`` agrees with ``filtered_backprojection``;
(c) the Pleiades pair: the contrast of the fit is far above the formula's;
(d) the total flux of the image is the flux in the windows, within the noise;
(e) windows of noise alone: the largest pixel stays below a stated level;
(f) the matrices, the validation, and the loud failure of the iteration.
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy import sparse

from scanlib import inversion, radon, scanlaw
from scanlib.instrument import Instrument, project_al, render_window
from scanlib.simulation import random_zero_points, simulate_window

INST = Instrument.gaussian(fwhm_mas=100.0, pitch_mas=59.0, n_samples=18)
FWHM_MAS = 100.0
STEP_MAS = 10.0
HALF_MAS = 300.0
SIGMA_PSF_MAS = FWHM_MAS / (2.0 * np.sqrt(2.0 * np.log(2.0)))


def _windows(psi, positions, fluxes, eta0, sigma=None, seed=0):
    """The windows of point sources at ``positions`` (K, 2) [mas]; noise-free when ``sigma`` is None."""
    rng_noise = np.random.default_rng([seed, 2])
    rows = []
    for psi_j, eta0_j in zip(psi, eta0):
        eta = project_al(positions[:, 0], positions[:, 1], psi_j) - eta0_j
        if sigma is None:
            rows.append(render_window(eta, fluxes, INST))
        else:
            rows.append(simulate_window(eta, fluxes, INST, rng_noise, sigma))
    return np.array(rows)


def _blurred_scene(positions, fluxes):
    """The scene under the 2-D Gaussian PSF, flux per mas^2, on the grid of the inversion."""
    axis = np.arange(-HALF_MAS, HALF_MAS + 1e-9, STEP_MAS)
    x, y = np.meshgrid(axis, axis)
    image = np.zeros_like(x)
    for (x_k, y_k), flux_k in zip(positions, fluxes):
        squared = (x - x_k) ** 2 + (y - y_k) ** 2
        image += flux_k * np.exp(-squared / (2.0 * SIGMA_PSF_MAS ** 2)) / (2.0 * np.pi * SIGMA_PSF_MAS ** 2)
    return image


def _pair(separation, position_angle_deg, flux_ratio, offset=(0.0, 0.0)):
    angle = np.deg2rad(position_angle_deg)
    primary = np.array(offset)
    companion = primary + separation * np.array([np.sin(angle), np.cos(angle)])
    return np.array([primary, companion]), np.array([1.0, flux_ratio])


def _contrast(image, positions):
    """The image at the pixel nearest the companion over the largest |value| farther than 1.5 FWHM
    from both stars (Appendix C.2)."""
    axis = np.arange(-HALF_MAS, HALF_MAS + 1e-9, STEP_MAS)
    x, y = np.meshgrid(axis, axis)
    from_primary = np.hypot(x - positions[0, 0], y - positions[0, 1])
    from_companion = np.hypot(x - positions[1, 0], y - positions[1, 1])
    far = (from_primary > 1.5 * FWHM_MAS) & (from_companion > 1.5 * FWHM_MAS)
    at_companion = image[np.unravel_index(np.argmin(from_companion), x.shape)]
    return at_companion / np.abs(image[far]).max()


PLEIADES_PSI = scanlaw.load_scan_law(scanlaw.PLEIADES)[0]


# ---------------------------------------------------------------- (a)
def test_a_noise_free_point_sources_on_grid_points_are_returned_to_rounding():
    positions = np.array([[0.0, 0.0], [120.0, -70.0]])         # both on grid points of the 10 mas grid
    fluxes = np.array([1.0, 0.3])
    eta0 = random_zero_points(np.random.default_rng(1), PLEIADES_PSI.size, INST)
    windows = _windows(PLEIADES_PSI, positions, fluxes, eta0)
    image, axis = inversion.constrained_inversion(PLEIADES_PSI, windows, INST, 1e-3, target="sharp", eta0=eta0)
    expected = np.zeros_like(image)
    for (x_k, y_k), flux_k in zip(positions, fluxes):
        column = int(np.argmin(np.abs(axis - x_k)))
        row = int(np.argmin(np.abs(axis - y_k)))
        expected[row, column] = flux_k / STEP_MAS ** 2
    assert np.abs(image - expected).max() < 1e-6 * expected.max()


# ---------------------------------------------------------------- (b)
def test_b_blurred_target_agrees_with_the_formula_on_36_even_directions():
    psi = np.arange(36) * np.pi / 36
    positions, fluxes = _pair(200.0, 110.0, 0.2)
    eta0 = random_zero_points(np.random.default_rng(5), psi.size, INST)
    windows = _windows(psi, positions, fluxes, eta0)
    formula, _ = radon.filtered_backprojection(psi, windows, INST, half=HALF_MAS, step=STEP_MAS, eta0=eta0)
    fit, _ = inversion.constrained_inversion(psi, windows, INST, 3e-3, target="blurred", eta0=eta0)
    peak = _blurred_scene(positions, fluxes).max()
    assert np.sqrt(np.mean((fit - formula) ** 2)) < 0.03 * peak
    assert np.sqrt(np.mean((fit - _blurred_scene(positions, fluxes)) ** 2)) < 0.03 * peak


# ---------------------------------------------------------------- (c), (d), (e)
@pytest.fixture(scope="module")
def pleiades_pair():
    positions, fluxes = _pair(200.0, 110.0, 0.2, offset=(3.0, -4.0))     # off the grid points
    eta0 = random_zero_points(np.random.default_rng([100, 1]), PLEIADES_PSI.size, INST)
    sigma = 1.0 / 100.0                                                  # S/N 100, total flux over sigma
    windows = _windows(PLEIADES_PSI, positions, fluxes, eta0, sigma=sigma, seed=100)
    return dict(positions=positions, fluxes=fluxes, eta0=eta0, sigma=sigma, windows=windows)


def test_c_pleiades_pair_contrast_is_far_above_the_formula(pleiades_pair):
    p = pleiades_pair
    formula, _ = radon.filtered_backprojection(PLEIADES_PSI, p["windows"], INST, half=HALF_MAS,
                                               step=STEP_MAS, eta0=p["eta0"])
    sharp, _ = inversion.constrained_inversion(PLEIADES_PSI, p["windows"], INST, p["sigma"],
                                               target="sharp", eta0=p["eta0"])
    assert _contrast(formula, p["positions"]) < 3.0                      # the formula: about 1
    assert _contrast(sharp, p["positions"]) > 10.0                       # the fit: 20 on this draw (median 53 of 100 draws)


@pytest.mark.parametrize("target", ["sharp", "blurred"])
def test_d_total_flux_of_the_image_is_the_flux_in_the_windows(pleiades_pair, target):
    p = pleiades_pair
    image, _ = inversion.constrained_inversion(PLEIADES_PSI, p["windows"], INST, p["sigma"],
                                               target=target, eta0=p["eta0"])
    total = image.sum() * STEP_MAS ** 2
    assert total == pytest.approx(p["fluxes"].sum(), rel=0.03)


def test_e_windows_of_noise_alone_leave_no_large_pixel():
    sigma = 1.0 / 100.0
    rng_noise = np.random.default_rng([7, 2])
    windows = rng_noise.normal(0.0, sigma, size=(PLEIADES_PSI.size, INST.sample_grid_mas.size))
    eta0 = random_zero_points(np.random.default_rng([7, 1]), PLEIADES_PSI.size, INST)
    image, _ = inversion.constrained_inversion(PLEIADES_PSI, windows, INST, sigma, target="sharp", eta0=eta0)
    # measured 0.003; a real companion of q = 0.01 has flux 0.01
    assert image.max() * STEP_MAS ** 2 < 0.01


# ---------------------------------------------------------------- (f) matrices
def test_f_sharp_operator_reproduces_the_noise_free_window():
    eta0 = random_zero_points(np.random.default_rng(2), PLEIADES_PSI.size, INST)
    operator, axis = inversion.sky_operator(PLEIADES_PSI, INST, target="sharp", eta0=eta0)
    assert operator.shape == (PLEIADES_PSI.size * 18, axis.size ** 2)
    flux = np.zeros(axis.size ** 2)
    index = int(np.argmin(np.abs(np.add.outer(axis, 1j * axis).ravel() - (50.0 + 20.0j))))
    flux[index] = 1.0
    x_k, y_k = axis[index % axis.size], axis[index // axis.size]
    expected = _windows(PLEIADES_PSI, np.array([[x_k, y_k]]), np.array([1.0]), eta0)
    assert np.allclose((operator @ flux).reshape(expected.shape), expected, atol=1e-12)


def test_f_blurred_operator_is_sparse_and_matches_the_blurred_scene():
    eta0 = random_zero_points(np.random.default_rng(2), PLEIADES_PSI.size, INST)
    operator, axis = inversion.sky_operator(PLEIADES_PSI, INST, target="blurred", eta0=eta0)
    assert sparse.issparse(operator)
    positions, fluxes = _pair(200.0, 110.0, 0.2)
    scene = _blurred_scene(positions, fluxes)
    windows = _windows(PLEIADES_PSI, positions, fluxes, eta0)
    model = (operator @ (scene.ravel() * STEP_MAS ** 2)).reshape(windows.shape)
    assert np.abs(model - windows).max() < 0.05 * windows.max()      # the pixelation of the 10 mas grid


def test_f_per_sample_noise_is_read_like_the_other_modules(pleiades_pair):
    p = pleiades_pair
    per_sample = np.full(p["windows"].shape, p["sigma"])
    one, _ = inversion.constrained_inversion(PLEIADES_PSI, p["windows"], INST, p["sigma"], eta0=p["eta0"])
    many, _ = inversion.constrained_inversion(PLEIADES_PSI, p["windows"], INST, per_sample, eta0=p["eta0"])
    assert np.allclose(one, many)


# ---------------------------------------------------------------- (f) validation, loud failure
def test_f_defaults_total_variation_for_blurred_and_nonnegative_for_sharp(pleiades_pair):
    p = pleiades_pair
    explicit, _ = inversion.constrained_inversion(PLEIADES_PSI, p["windows"], INST, p["sigma"],
                                                  target="sharp", prior="nonnegative", eta0=p["eta0"])
    default, _ = inversion.constrained_inversion(PLEIADES_PSI, p["windows"], INST, p["sigma"], eta0=p["eta0"])
    assert np.array_equal(explicit, default)


def test_f_bad_arguments_name_themselves(pleiades_pair):
    p = pleiades_pair
    args = (PLEIADES_PSI, p["windows"], INST, p["sigma"])
    with pytest.raises(ValueError, match="target"):
        inversion.constrained_inversion(*args, target="sharpest")
    with pytest.raises(ValueError, match="prior"):
        inversion.constrained_inversion(*args, prior="smooth")
    with pytest.raises(ValueError, match="sharp"):                      # total variation of the sharp target
        inversion.constrained_inversion(*args, target="sharp", prior="tv")
    with pytest.raises(ValueError, match="one window"):
        inversion.constrained_inversion(PLEIADES_PSI[:-1], p["windows"], INST, p["sigma"])
    with pytest.raises(ValueError, match="sigma"):
        inversion.constrained_inversion(PLEIADES_PSI, p["windows"], INST, -1.0)


def test_f_total_variation_fails_loudly_when_the_rule_is_not_met(pleiades_pair, monkeypatch):
    p = pleiades_pair
    monkeypatch.setattr(inversion, "TV_MAX_STEPS", 100)
    with pytest.raises(inversion.InversionNotConverged, match="100"):
        inversion.constrained_inversion(PLEIADES_PSI, p["windows"], INST, p["sigma"],
                                        target="blurred", prior="tv", eta0=p["eta0"])
