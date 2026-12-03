# Changelog

scanlib follows semantic versioning. While the version is 0.x, a change to
the public surface (a name added, moved or removed, a convention changed) is
a MINOR bump; fixes and additions behind the same surface are PATCH bumps.
A change that moves a computed number re-blesses the baseline in its own
commit and says what moved.

## 0.3.0 — 2026-12-03

A second inverse Radon transform, by a fit on a sky grid. Nothing that
existed changes: the reference cases and the baseline are unchanged.

- **`scanlib.inversion`** (atom): `constrained_inversion(psi, windows, inst,
  sigma_noise, target="sharp", prior=None, half=300.0, step=10.0, eta0=None)`
  returns `(image, axis)` in the conventions of `radon.py`. One equation per
  window sample, `d = A x + eps`, `x >= 0`.
- **Two targets.** `"sharp"`: the equations hold the instrument's LSF and the
  fit removes the blur (a few bright pixels for point sources). `"blurred"`:
  the equations hold the geometry only, the image is the sky as the
  instrument blurs it, the target of `filtered_backprojection`; the sparse
  matrix uses the instrument's own sample rule (`p` times the projected
  density at the sample centre).
- **Two rules.** `prior="nonnegative"` (default for `"sharp"`), and
  `prior="tv"` (default for `"blurred"`): the flattest image with chi^2 = N,
  the constrained form of Sidky and Pan (2008), no weight to tune. Not offered
  for `"sharp"`, whose iteration does not converge in seconds. The iteration
  raises `InversionNotConverged` when its stopping rule is not met.
- **`sky_operator(psi, inst, target, half, step, eta0)`**, the matrix, public.
- **Notebook.** `notebooks/scene/04_inversion_by_fit.ipynb`.
- **Measured** (private prototype, 100 noise realizations, Pleiades law, pair
  200 mas, flux ratio 0.2, S/N 100): contrast of the companion 53 for
  `"sharp"` against 1.1 for `filtered_backprojection`.

## 0.2.0 — 2026-11-30

An optional constant background in the per-window reduction. The default is
off, and with the default no computed number moves: the reference cases and
the baseline are unchanged.

- **`Instrument(background="none" | "constant")`**, also in
  `Instrument.gaussian`; `for_window` keeps it. With `"constant"` a window
  is its point sources plus one flat level of free sign, one per window,
  fitted with the fluxes in every fit of the ladder (`profiled_chi2`,
  `fit_positions`, `fit_k`, `ladder_window`, `reduce_campaign`).
- **The level and its error.** `reduction.background_level` and
  `reduction.sigma_background`; `diag["background"]` of `ladder_window`;
  `DetectionSet.background`, one level per window. With the term on,
  `sigma_eta` counts the level as a fitted parameter.
- **The ladder.** The solve on the trial positions sees the window minus a
  first estimate of the level, so a constant added to a window moves the
  fitted level by that constant and nothing else. The level counts as one
  parameter. A window of no light has order 0 and still delivers its level.
- **The margins.** `instrument.TOY_MARGINS_BACKGROUND`, the toy margins
  calibrated with the term on (11.389, 10.942; the seed, the S/N and the
  20 000 windows per rung of `TOY_MARGINS`). The ladder refuses the shipped
  margins of the other setting. Margins that the caller calibrated must be
  calibrated with the same setting.
- **Not in this version.** The joint fit, the search and the thresholds
  have no level: give the joint fit the windows minus
  `DetectionSet.background`.
- **Notebook.** Quickstart 1 has a block on the option (block 13).

## 0.1.0 — 2026-11-16

The first public release.

The method of one-dimensional scanning astrometry, as a package of flat
modules with two runtime dependencies, numpy and scipy.

- **The atoms.** `instrument` (the along-scan projection, the `Instrument`
  with its line-spread function and its one operator, one window rendered),
  `noise` (the noise sigma of each sample; the Gaia-like setting of a
  magnitude), `backprojection` (the map of the detections and its peak),
  `radon` (the inverse Radon transform and faststack) and `joint` (the
  window-level log-likelihood with profiled fluxes, the Fisher matrix, the
  joint fit of a static or a moving scene, with the primary pinned or free).
- **The paper's pipeline.** `reduction` (the per-window reduction by the
  nested ladder, and a campaign reduced to its detection set), `dynamics`
  (the fits to the detections and their cleaning), `thresholds` (the
  search's threshold in closed form) and `search` (the map ladder).
- **Data and simulation.** `scanlaw` (two public scan-law forecasts, shipped
  with the package) and `simulation` (everything that knows the truth or
  draws random numbers; no method module imports it).
- **Notebooks.** `notebooks/quickstart/` (three, in order), `notebooks/scene/`
  (the three images step by step, and six limitation notebooks) and
  `notebooks/paper/` (Figures 1 to 4, C.1 and C.2 of the paper, the
  Gaia-like kernel, and the simulations behind the paper's numbers).
- **Tests.** The reference cases (`tests/reference/`), a byte-for-byte baseline of the package's own
  outputs, the conventions, the import closure, and the paper notebooks.
