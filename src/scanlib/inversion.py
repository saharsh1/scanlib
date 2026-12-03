"""The inverse Radon transform by a fit on a sky grid, under a constraint on the image.

:func:`scanlib.radon.filtered_backprojection` applies a formula that is exact
only when the scan directions cover the half-turn evenly; a gap leaves arms.
This module writes one linear equation per window sample and searches for the
image that reproduces all windows:

    d = A x + eps,        eps ~ N(0, diag(s^2)),        x >= 0,

``d`` the J N samples stacked window-major, ``s`` the known noise sigma of each
sample, ``x`` the flux of each pixel of a square sky grid, ``A`` the
(J N, M^2) matrix of :func:`sky_operator`. There are fewer equations than
pixels, so a rule on the image picks one of the solutions that fit:

- ``prior="nonnegative"``: no negative light. The least-squares solution
  ``argmin_{x >= 0} |(A x - d) / s|^2`` (one non-negative least squares).
- ``prior="tv"``: the flattest image that fits. The constrained form of
  Sidky and Pan (2008, Phys. Med. Biol. 53, 4777),

      argmin_x  TV(x)    subject to   x >= 0   and   |(A x - d) / s|^2 <= N,

  ``TV(x) = sum_pixels |grad x|`` the isotropic total variation of the image
  and ``N = J N_samples`` the number of samples. The noise is known, so the
  data tolerance is fixed by the discrepancy principle (chi^2 = N) and the
  rule has no weight to tune. Solved by the primal-dual iteration of Chambolle
  and Pock (2011, J. Math. Imaging Vis. 40, 120) with the data operator rescaled
  to the norm of the gradient. The iteration stops when the image changes by
  less than ``TV_TOL_IMAGE`` (relative) over ``TV_CHECK_STEPS`` steps and
  ``|chi^2 / N - 1| < TV_TOL_CHI2``; when ``TV_MAX_STEPS`` steps do not meet
  that, :class:`InversionNotConverged` is raised, never a half-converged image.

TWO TARGETS, one function. The target is the thing the equations describe.

- ``target="sharp"``: window j's sample n holds ``sum_m lsf(grid_n - eta_mj) x_m``,
  the instrument's own LSF (:meth:`scanlib.instrument.Instrument.design_columns`),
  with ``eta_mj = dra*_m sin(psi_j) + ddec_m cos(psi_j) - eta0_j``. The fit
  removes the blur: the image is the sky itself, a few bright pixels for point
  sources. Only ``prior="nonnegative"`` is offered for it: the total-variation
  iteration does not converge in seconds on the dense matrix.
- ``target="blurred"``: the equations hold the geometry only, no LSF. The image
  is the sky as the instrument blurs it, the target of
  ``filtered_backprojection``. Pixel m is a square of side ``step``; its
  projection on the scan direction has the density ``rho_mj`` of the sum of
  two uniforms of widths ``step |sin psi_j|`` and ``step |cos psi_j|``, centred
  at ``eta_mj``, and entry ``(j, n; m)`` is ``p rho_mj(grid_n)``, ``p`` the
  sample pitch. This is the instrument's own sample rule: the LSF of
  :meth:`~scanlib.instrument.Instrument.gaussian` is ``p`` times the Gaussian
  density at the sample centre, so a window is ``p`` times the projected
  density of the blurred sky at the sample centres. The matrix is sparse.
  Under "no negative light" alone this target gives scattered spikes, not the
  blurred scene; ``prior="tv"`` is its default.

Both images are pictures: nothing is measured on them. The measurement is the
joint fit of :mod:`scanlib.joint`.

Symbols. ``psi_j`` scan angle [rad]; ``eta0_j`` zero point of window j [mas];
``grid_n`` sample centre [mas]; ``p`` pitch [mas]; ``step`` pixel side [mas];
``x_m`` flux of pixel m (flux per sample, the windows' unit); the returned image
is ``x / step^2``, flux per mas^2, so ``image.sum() * step^2`` is the total flux.

Conventions of :mod:`scanlib.radon`: angles in rad, counter-clockwise from
north; ``eta = dra* sin(psi) + ddec cos(psi)`` in mas; images on the square grid
``axis = arange(-half, half + 1e-9, step)``, rows ``ddec``, columns ``dra*``.
"""
from __future__ import annotations

import numpy as np
from scipy import optimize, sparse

from .instrument import _pitch, project_al
from .noise import sample_sigma
from .radon import _axis, _windows, _zero_points

TARGETS = ("sharp", "blurred")
PRIORS = ("nonnegative", "tv")

TV_MAX_STEPS = 30000      # iteration steps before InversionNotConverged
TV_CHECK_STEPS = 50       # steps between two convergence checks
TV_TOL_IMAGE = 1e-4       # largest relative change of the image over TV_CHECK_STEPS steps
TV_TOL_CHI2 = 0.01        # largest |chi^2 / N - 1| of a converged image
TV_OPERATOR_NORM = 2.5    # norm of the rescaled data operator; the gradient's is at most sqrt(8)
SPARSE_FLOOR = 1e-12      # an entry of the blurred matrix below this is a rounding residue, set to 0


class InversionNotConverged(RuntimeError):
    """The iteration did not meet its stopping rule; the message gives the steps and the state."""


def _ramp_square(u):
    """Half the square of the positive part: the second integral of the ramp."""
    return 0.5 * np.maximum(u, 0.0) ** 2


def _projected_density(t, width_a, width_b):
    """Density at ``t`` of the sum of two centred uniforms of widths ``width_a`` and ``width_b``."""
    half_sum = 0.5 * (width_a + width_b)
    half_difference = 0.5 * (width_a - width_b)
    ramp = lambda u: np.maximum(u, 0.0)
    numerator = (ramp(t + half_sum) - ramp(t + half_difference)
                 - ramp(t - half_difference) + ramp(t - half_sum))
    return numerator / (width_a * width_b)


def _sharp_operator(psi, inst, eta0, axis):
    x, y = np.meshgrid(axis, axis)
    eta = np.array([project_al(x.ravel(), y.ravel(), psi_j) - eta0_j
                    for psi_j, eta0_j in zip(psi, eta0)])                  # (J, M^2), the window's frame
    return inst.design_columns(eta)


def _blurred_operator(psi, inst, eta0, axis, step):
    grid = inst.sample_grid_mas
    pitch = _pitch(grid)
    x, y = np.meshgrid(axis, axis)
    blocks = []
    for psi_j, eta0_j in zip(psi, eta0):
        # widths of the pixel's two uniform projections; a floor keeps psi = 0 exactly finite
        width_a = max(step * abs(np.sin(psi_j)), 1e-6 * step)
        width_b = max(step * abs(np.cos(psi_j)), 1e-6 * step)
        pixel_eta = project_al(x.ravel(), y.ravel(), psi_j) - eta0_j       # pixel centres, (M^2,)
        offset = grid[:, None] - pixel_eta[None, :]                        # (N, M^2): sample centre minus pixel
        block = pitch * _projected_density(offset, width_a, width_b)
        block[np.abs(block) < SPARSE_FLOOR] = 0.0
        blocks.append(sparse.csr_matrix(block))
    return sparse.vstack(blocks, format="csr")


def sky_operator(psi, inst, target="sharp", half=300.0, step=10.0, eta0=None):
    """The matrix ``A`` from the sky grid to the stacked window samples.

    Entry ``(j N + n, m)`` is the share of pixel m's flux that falls in sample n
    of window j. ``A @ x`` is the noise-free stacked windows of the pixel fluxes
    ``x`` (flux per pixel, raveled with ``ddec`` the slow index). The two targets
    and their entries are in the module docstring.

    Parameters
    ----------
    psi : array, shape (J,)
        The scan angles, in rad.
    inst : Instrument
        The instrument; its sample grid and, for ``target="sharp"``, its LSF.
    target : {"sharp", "blurred"}, default "sharp"
        What the equations describe.
    half : float, default 300.0
        Half the side of the square sky grid, in mas.
    step : float, default 10.0
        The pixel side, in mas.
    eta0 : array, shape (J,), optional
        The windows' zero points, in mas; ``None`` means every zero point 0.

    Returns
    -------
    operator : array, shape (J N, M^2) for "sharp"; scipy sparse matrix, same shape, for "blurred"
        Dimensionless: window flux per pixel flux.
    axis : array, shape (M,)
        The grid ``arange(-half, half + 1e-9, step)``, in mas.

    Raises
    ------
    ValueError
        When ``target`` is not one of the two, or ``eta0`` is not one value per window.
    """
    if target not in TARGETS:
        raise ValueError(f"target must be one of {TARGETS}, not {target!r}")
    psi = np.atleast_1d(np.asarray(psi, dtype=float))
    eta0 = _zero_points(eta0, psi.size)
    if eta0 is None:
        eta0 = np.zeros(psi.size)
    axis = _axis(half, step)
    if target == "sharp":
        return _sharp_operator(psi, inst, eta0, axis), axis
    return _blurred_operator(psi, inst, eta0, axis, step), axis


def _nonnegative_fit(operator, data):
    """``argmin_{x >= 0} |operator x - data|^2`` (whitened inputs)."""
    dense = operator.toarray() if sparse.issparse(operator) else operator
    try:
        flux, _ = optimize.nnls(dense, data, maxiter=20 * dense.shape[1])
    except RuntimeError as error:
        raise InversionNotConverged(f"non-negative least squares did not converge: {error}") from error
    return flux


def _gradient(u):
    """Forward differences of an image: (d/dcolumn, d/drow), zero on the last column and row."""
    gradient_x = np.zeros_like(u)
    gradient_y = np.zeros_like(u)
    gradient_x[:, :-1] = u[:, 1:] - u[:, :-1]
    gradient_y[:-1, :] = u[1:, :] - u[:-1, :]
    return gradient_x, gradient_y


def _divergence(field_x, field_y):
    """Minus the adjoint of :func:`_gradient`."""
    divergence = np.zeros_like(field_x)
    divergence[:, 0] = field_x[:, 0]
    divergence[:, 1:-1] = field_x[:, 1:-1] - field_x[:, :-2]
    divergence[:, -1] = -field_x[:, -2]
    divergence[0, :] += field_y[0, :]
    divergence[1:-1, :] += field_y[1:-1, :] - field_y[:-2, :]
    divergence[-1, :] += -field_y[-2, :]
    return divergence


def _operator_norm(operator, n_power=60):
    """The largest singular value, by the power method (fixed start: deterministic)."""
    vector = np.random.default_rng(0).standard_normal(operator.shape[1])
    for _ in range(n_power):
        vector = operator.T @ (operator @ vector)
        vector = vector / np.linalg.norm(vector)
    return float(np.sqrt(np.linalg.norm(operator.T @ (operator @ vector))))


def _total_variation_fit(operator, data, side):
    """The flattest non-negative image with chi^2 = N (whitened inputs); see the module docstring.

    Chambolle-Pock on ``K = [S A; grad]`` with ``x = S u`` and ``S`` chosen so that the data
    operator ``S A`` has the norm ``TV_OPERATOR_NORM``, comparable to the gradient's.
    """
    n_samples = data.size
    tolerance = np.sqrt(n_samples)                     # the data ball: |A x - d| <= sqrt(N)
    scale = TV_OPERATOR_NORM / _operator_norm(operator)
    scaled = operator * scale
    scaled_transpose = scaled.T
    step_size = 0.99 / np.sqrt(TV_OPERATOR_NORM ** 2 + 8.0)                # tau = sigma, 1 / ||K||
    u = np.zeros((side, side))
    u_bar = u.copy()
    u_checked = u.copy()
    dual_data = np.zeros(n_samples)
    dual_x = np.zeros_like(u)
    dual_y = np.zeros_like(u)
    chi2_over_n = np.nan
    change = np.nan
    for step_number in range(1, TV_MAX_STEPS + 1):
        # step 1, dual of the data ball: q <- z - sigma P_ball(z / sigma), z = q + sigma A u_bar
        z = dual_data + step_size * (scaled @ u_bar.ravel())
        residual = z / step_size - data
        norm_residual = np.linalg.norm(residual)
        shrink = min(1.0, tolerance / norm_residual) if norm_residual > 0.0 else 1.0
        dual_data = z - step_size * (data + residual * shrink)
        # step 2, dual of the total variation: project each pixel's pair on the unit disk
        gradient_x, gradient_y = _gradient(u_bar)
        dual_x = dual_x + step_size * gradient_x
        dual_y = dual_y + step_size * gradient_y
        length = np.maximum(1.0, np.hypot(dual_x, dual_y))
        dual_x = dual_x / length
        dual_y = dual_y / length
        # step 3, primal step, non-negativity, over-relaxation
        u_new = np.maximum(
            u - step_size * ((scaled_transpose @ dual_data).reshape(side, side)
                             - _divergence(dual_x, dual_y)), 0.0)
        u_bar = 2.0 * u_new - u
        u = u_new
        if step_number % TV_CHECK_STEPS == 0:
            chi2_over_n = np.sum((scaled @ u.ravel() - data) ** 2) / n_samples
            change = np.linalg.norm(u - u_checked) / max(np.linalg.norm(u), 1e-300)
            u_checked = u.copy()
            if change < TV_TOL_IMAGE and abs(chi2_over_n - 1.0) < TV_TOL_CHI2:
                return scale * u
    raise InversionNotConverged(
        f"total variation not converged after {TV_MAX_STEPS} steps: chi^2/N = {chi2_over_n:.4f}, "
        f"relative change per {TV_CHECK_STEPS} steps = {change:.1e} "
        f"(limits: |chi^2/N - 1| < {TV_TOL_CHI2}, change < {TV_TOL_IMAGE})")


def constrained_inversion(psi, windows, inst, sigma_noise, target="sharp", prior=None,
                          half=300.0, step=10.0, eta0=None):
    """The image of the windows by a fit on a sky grid under a constraint.

    Solves ``d = A x + eps`` for the pixel fluxes ``x >= 0`` (``A`` from
    :func:`sky_operator`), by non-negative least squares or by the flattest image
    that fits at chi^2 = N; the equations, the two targets and the stopping rule
    are in the module docstring. A picture: nothing is measured on it, and for
    ``target="sharp"`` the image is a few bright pixels, not a map of flux.

    Parameters
    ----------
    psi : array, shape (J,)
        The scan angles, in rad.
    windows : array, shape (J, N)
        The windows, flux per sample, on the instrument's sample grid.
    inst : Instrument
        The instrument (:class:`scanlib.instrument.Instrument`).
    sigma_noise : float or array
        The noise sigma of the samples, flux per sample, as read by
        :func:`scanlib.noise.sample_sigma`: a scalar, one value per window, or one per sample.
    target : {"sharp", "blurred"}, default "sharp"
        ``"sharp"``: the sky with the blur removed. ``"blurred"``: the sky as the instrument
        blurs it, the target of :func:`scanlib.radon.filtered_backprojection`.
    prior : {"nonnegative", "tv"} or None, default None
        The rule that picks the image. ``None``: ``"nonnegative"`` for the target ``"sharp"``,
        ``"tv"`` for ``"blurred"``. ``"tv"`` is offered for ``"blurred"`` only.
    half : float, default 300.0
        Half the side of the square sky grid, in mas.
    step : float, default 10.0
        The pixel side, in mas (a 4 mas grid has 22 801 columns).
    eta0 : array, shape (J,), optional
        The windows' zero points, in mas; ``None`` means every zero point 0.

    Returns
    -------
    image : array, shape (M, M)
        The image, in flux per mas^2; rows are ``ddec``, columns ``dra*``;
        ``image.sum() * step**2`` is its total flux.
    axis : array, shape (M,)
        The grid ``arange(-half, half + 1e-9, step)``, in mas.

    Raises
    ------
    ValueError
        When ``target`` or ``prior`` is not one of its values, ``prior="tv"`` is asked of
        ``target="sharp"``, the windows do not match ``psi`` and ``inst``, or a noise sigma
        is not positive and finite.
    InversionNotConverged
        When the iteration does not meet its stopping rule.
    """
    if target not in TARGETS:
        raise ValueError(f"target must be one of {TARGETS}, not {target!r}")
    if prior is None:
        prior = "nonnegative" if target == "sharp" else "tv"
    if prior not in PRIORS:
        raise ValueError(f"prior must be one of {PRIORS}, not {prior!r}")
    if prior == "tv" and target == "sharp":
        raise ValueError("prior='tv' is not offered for target='sharp': its iteration does not "
                         "converge in seconds on the dense matrix; use prior='nonnegative'")
    psi, windows = _windows(psi, windows, inst)
    sigma_rows, _ = sample_sigma(sigma_noise, windows)
    sigma_samples = np.asarray(sigma_rows, dtype=float).ravel()                 # (J N,)
    # step 1, the equations, whitened by the known noise
    operator, axis = sky_operator(psi, inst, target, half, step, eta0)
    if sparse.issparse(operator):
        whitened = sparse.diags(1.0 / sigma_samples) @ operator
    else:
        whitened = operator / sigma_samples[:, None]
    data = windows.ravel() / sigma_samples
    # step 2, the fit under the rule
    if prior == "nonnegative":
        flux = _nonnegative_fit(whitened, data)
    else:
        flux = _total_variation_fit(whitened, data, axis.size).ravel()
    # step 3, flux per pixel to flux per mas^2, on the grid
    return flux.reshape(axis.size, axis.size) / step ** 2, axis
