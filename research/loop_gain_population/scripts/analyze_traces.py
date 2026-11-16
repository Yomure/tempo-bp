#!/usr/bin/env python3
"""Analyze E2 diagnostic traces, without sampling or invoking a decoder.

Input: raw/CODE/ARM/metadata.json and trace*.npz.  Column j is iteration
j + 1; unrecorded trace values must be NaN.  See validation/stat_methods.md.

The 5% curve-distance screen describes population mixtures; it is not an
acceptance test for the quadratic growth model.  curve_residuals.csv instead
reports pointwise bootstrap residual intervals after refitting b in every
replicate.  Those intervals are not corrected for multiple comparisons.
Negative homogeneous rates use a 0.001 stability tolerance for the driven
amplitude.  Rare stable growing departures have a separate >=2-shot, >=1%-mass
screen.  All these finite-window screens remain diagnostic, not certificates.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import brentq
from scipy.signal import find_peaks
from scipy.stats import gaussian_kde


BASE_B = {"bb144": 1.0, "gross": 1.0, "bb72": 1.0, "lp20": 1.0355,
          "kasai96": 1.0, "kasai_96": 1.0, "kasai": 1.0, "mitten540": 1.0387,
          "mitten_540": 1.0387, "coset128": 1.0, "coset_128": 1.0}
QUANTILES = {"p01": .01, "p25": .25, "median": .5, "p75": .75, "p99": .99}
CONTEXT = {
    "code": "code identifier", "arm": "uniform-gamma arm or tempo",
    "gamma": "uniform memory strength; empty for TEMPO",
    "metric": "max=max over free variables of abs(R); median=median over free variables of abs(R)",
    "cohort_n": "number of shots in original common-syndrome cohort",
    "sample_n": "number of actually recorded diagnostic shots in this arm",
    "cap": "target iteration cap, not the safety-stop iteration",
    "seed": "Stim common-syndrome sample seed", "decoder_seed": "decoder initialization seed",
    "profile": "published decoder profile", "selection": "diagnostic shot-selection rule",
    "source": "input provenance recorded by runner", "n_available": "source E1 cap3000 nonconverged stratum size; for prefix observed local nonconverged count",
    "weighting": "population weighting rule; E1-stratified inverse selection probabilities or equal weights for prefix",
}
HELP = {
    **CONTEXT,
    "n": "number of target-cap nonconverged shots with an estimable rate or complete stationary tail, depending on table",
    "n_target_nonconverged": "traced shots marked nonconverged at target cap by cohort_valid_at3000 or complete trace",
    "n_cap_nonconverged_observed": "target nonconverged shots whose trace itself reached target cap",
    "n_diagnostic_stopped": "local target-nonconverged shots safety-stopped in trace; cap label verified by separate complete local followup",
    "n_unknown_cap_status": "safety-stopped shots without an independent target-cap convergence label; excluded from primary population",
    "n_nonfinite": "traced target nonconverged shots with nonfinite flag",
    "n_target_nonfinite": "local target-nonconverged shots flagged nonfinite by complete cap run, including arithmetic after diagnostic safety stop",
    "n_target_nonfinite_unknown": "local target-nonconverged shots without a saved complete-cap nonfinite flag",
    "effective_n": "Kish effective sample size (sum weights)^2/sum(weights^2) of estimable-rate or finite-tail shots",
    "estimated_population_n": "sum of inverse-selection-probability weights over estimable-rate or finite-tail shots",
    "population_weight": "inverse diagnostic selection probability; 1 for unstratified prefix",
    "e1_valid": "source E1 stratum convergence label at cap3000; -1 if no E1 source",
    "n_e1_nonconverged_local_converged": "raw selected shots nonconverged in E1 but converged in complete local run",
    "n_e1_converged_local_nonconverged": "raw selected shots converged in E1 but nonconverged in complete local run",
    "n_target_nonconverged_trace_converged": "complete local target-nonconverged labels inconsistent with diagnostic convergence; expected zero",
    "n_target_converged_trace_nonconverged": "complete local target-converged labels inconsistent with a complete uncensored diagnostic trace; expected zero",
    "n_rate_missing": "target nonconverged shots without two sufficiently separated finite endpoint windows",
    "b_hypothesis": "prespecified b: 1 except LP20=1.0355 and Mitten540=1.0387",
    "predicted": "log of positive larger real root under b_hypothesis; empty if root is complex/nonpositive",
    "comparison_applicable": "1 only at/above hypothesis gamma_c with real positive larger root; below-critical forced amplitude need not decay at homogeneous eigenvalue rate",
    "expected_amplitude_rate": "max(0,predicted), distinguishing forced stationary amplitude from homogeneous decay; empty when predicted is not real",
    "predicted_fitted": "log larger root under joint all-nonconverged median b fit",
    "gamma_c_hypothesis": "(1-b_hypothesis)/2",
    "iqr": "75th percentile minus 25th percentile of per-shot rates",
    "fraction_growing": "fraction of estimable target-nonconverged rates greater than 0.001 per iteration",
    "fraction_stable_growing": "IPW fraction with rate greater than 0.001 and two windows stable; finite-window candidate, not proof of sustained exponential growth",
    "n_stable_growing": "raw count with rate greater than 0.001 and two windows stable",
    "subcritical_stable_growth_flag": "1 below hypothesis gamma_c if at least 2 raw stable-growing shots carry at least 1% IPW mass; diagnostic challenge to zero growth, not proof of asymptotic instability",
    "fraction_stable": "fraction with two endpoint rate estimates differing by at most max(0.001,0.05*max(predicted,0))",
    "fraction_off_curve": "fraction whose late endpoint rate differs from predicted by more than max(0.001,0.05*max(predicted,0)); population-mixture heuristic, not model acceptance test",
    "n_stable_off_curve": "raw count of stable estimable local-nonconverged shots outside hypothesis curve tolerance where comparison applies",
    "fraction_stable_off_curve": "IPW fraction of estimable rates stable and outside hypothesis curve tolerance where comparison applies",
    "n_stable_growing_off_curve": "raw count stable, rate>0.001, outside curve tolerance where comparison applies",
    "fraction_stable_growing_off_curve": "IPW fraction stable, rate>0.001, outside curve tolerance where comparison applies",
    "rare_growing_off_curve": "1 if comparison applies and at least 2 raw stable-growing off-curve shots represent at least 1% IPW mass; descriptive rare-channel screen",
    "fraction_regression_disagrees": "fraction whose late endpoint and late-half OLS rates differ beyond same tolerance",
    "rate_window1_median": "median log secant rate from nearest recorded half-time checkpoint to final finite checkpoint",
    "rate_regression_median": "median OLS log-amplitude slope over recorded final-half checkpoints",
    "window1_start_median": "median actual first-window starting iteration",
    "window2_start_median": "median actual second-window starting iteration",
    "end_iteration_median": "median actual final finite trace iteration",
    "bimodal_heuristic": "1 if two separated KDE peaks meet prominence, valley and >=10% split-mass requirements; not a significance test",
    "bimodal_peak_low": "lower of selected heuristic KDE peak rates",
    "bimodal_peak_high": "upper of selected heuristic KDE peak rates",
    "bimodal_low_mass": "empirical fraction below valley separating selected KDE peaks",
    "off_curve_flag": "1 if >10% of estimable shots fall outside curve tolerance; descriptive flag",
    "n_converged": "traced shots independently known converged by target cap",
    "n_converged_trace_stopped": "target-converged shots whose diagnostic trace safety-stopped before recording their convergence",
    "n_converged_growth_eligible": "converged shots with positive predicted growth >0.001, recorded convergence, and both windows >=20 iterations",
    "n_converged_growth_ineligible": "target-converged shots not meeting growth-curve eligibility, including early convergence",
    "n_converged_nonfinite": "converged shots with diagnostic or complete-cap nonfinite flag; ineligible for preconvergence growth assessment",
    "n_converged_on_curve": "raw count of eligible converged shots with stable rate on predicted growth curve",
    "converged_curve_applicable": "1 if hypothesis predicted growth rate exceeds 0.001 per iteration",
    "converged_eligibility_fraction": "IPW eligible converged count divided by all converged count; empty when no positive growth curve applies",
    "fraction_converged_on_curve_lower_bound": "IPW observed-on-curve count/all-converged count; ineligible shots not classified",
    "fraction_converged_on_curve_upper_bound": "IPW (observed-on-curve plus all ineligible converged)/all-converged count",
    "fraction_converged_on_growth_curve": "fraction of eligible converged shots with stable endpoint rates within curve tolerance",
    "fit_population": "all_nonconverged is primary; stable_growing is exploratory selection on observed rates",
    "b": "least-squares b fit to equally weighted per-gamma median rates at gamma>=0",
    "b_ci_low": "2.5th percentile shared-shot Poisson-bootstrap b",
    "b_ci_high": "97.5th percentile shared-shot Poisson-bootstrap b",
    "n_arms": "number of gamma>=0 arms used in fit", "n_shots": "sum of eligible rates over arms (same shot may occur at multiple gamma)",
    "n_unique_shots": "number of unique common-cohort shot IDs represented in fit",
    "bootstrap_replicates": "requested shared-shot Poisson bootstrap replicates",
    "bootstrap_valid": "bootstrap replicates with enough nonempty gamma arms for fit",
    "bootstrap_seed": "random seed used only for statistical resampling",
    "rmse": "root mean squared residual over fitted gamma medians, equal weight per gamma",
    "max_abs_residual": "maximum absolute residual over fitted gamma medians",
    "b1_rmse": "root mean squared residual against b=1 over same gamma medians",
    "b1_mean_residual": "equal-gamma mean of observed median rate minus b=1 predicted rate",
    "b1_mean_residual_ci_low": "2.5th percentile of shared-shot bootstrap mean residual against b=1",
    "b1_mean_residual_ci_high": "97.5th percentile of shared-shot bootstrap mean residual against b=1",
    "b1_excluded_by_b_ci": "1 only if fitted-b 95% interval lies outside 1 plus/minus b1_numeric_tolerance; not proof of model adequacy",
    "b1_numeric_tolerance": "absolute b equivalence floor 1e-6 for b=1 rejection, preventing optimizer/roundoff-scale claims",
    "model_misfit_flag": "1 if heuristic misfit OR at least one pointwise residual CI excludes zero beyond numerical tolerance; not a multiplicity-corrected global test",
    "model_misfit_heuristic": "1 if any fitted gamma median misses curve by max(0.001,0.05*max(predicted_fit,0)); descriptive only",
    "any_pointwise_residual_ci_excludes_zero": "1 if any per-gamma residual bootstrap 95% CI excludes zero beyond residual_numeric_tolerance; no multiple-testing adjustment",
    "residual": "IPW observed median rate minus rate predicted by the jointly fitted b",
    "residual_ci_low": "2.5th percentile of paired bootstrap median-rate minus prediction using b refitted in that same replicate",
    "residual_ci_high": "97.5th percentile of paired bootstrap median-rate minus prediction using b refitted in that same replicate",
    "pointwise_residual_ci_excludes_zero": "1 if pointwise residual CI lies wholly above +1e-6 or below -1e-6; not a simultaneous/global hypothesis test",
    "residual_numeric_tolerance": "absolute log-rate numerical equivalence floor of 1e-6 for residual CI exclusion",
    "n_tail_missing": "target nonconverged shots lacking complete finite final 200-iteration tail",
    "tail_iterations": "number of final iterations required for stationarity measurement (200)",
    "fraction_stationary": "fraction with last-200 coefficient of variation <=0.01, absent strong trend",
    "fraction_periodic": "fraction with detrended ACF local peak >=0.6 at lag 2..100, absent strong trend; heuristic",
    "fraction_drifting": "fraction with absolute OLS change over tail/median >0.1 and linear R-squared >0.2",
    "fraction_bounded_irregular": "fraction with complete finite tails not meeting stationary/periodic/drifting rules",
    "relative_tail_slope_median": "median OLS slope times 199 divided by tail median",
    "tail_lograte_median": "median last-200 log-amplitude OLS slope per iteration",
    "acf_peak_median": "median largest detrended normalized ACF local peak at lags 2..100",
    "acf_lag_median": "median lag of selected detrended ACF peak",
    "model": "ceiling predictor: pole=1/(1-b-2gamma), inverse_gamma=1/abs(gamma)",
    "b_source": "hypothesis or fitted_all_nonconverged; defines a common subcritical fit domain for both predictors, even though inverse_gamma shape does not depend on b",
    "fit_domain": "both predictors fitted on exactly the same gamma<(1-b)/2 domain for the named b_source; no stationarity-based shot filtering",
    "gamma_set": "pipe-separated gamma values used in ceiling fit, to verify identical comparison domains",
    "equivalent_to_inverse_gamma": "1 when the fitted predictor is inverse_gamma or the pole model has exactly b=1, hence differs only by free coefficient factor 2",
    "coefficient": "positive multiplicative coefficient minimizing squared log residuals across gamma medians",
    "log_rmse": "RMS log(observed median/predicted median) across eligible gamma arms",
    "relative_rmse": "RMS fractional residual (observed-predicted)/observed across eligible gamma arms",
    "n_gamma": "number of negative-gamma positions included; pole requires positive denominator",
    "gamma_min": "smallest gamma used", "gamma_max": "largest gamma used",
    "shot_id": "zero-based shot identifier within common cohort",
    "target_valid": "complete local target-cap result: 1=converged, 0=nonconverged, -1=unknown",
    "trace_valid": "actual diagnostic trace returned syndrome-valid convergence",
    "diagnostic_stopped": "diagnostic safety stop before target cap",
    "nonfinite": "decoder reported nonfinite arithmetic",
    "target_nonfinite": "complete local target-cap nonfinite flag, including arithmetic beyond safety stop; -1 if unavailable",
    "iterations": "diagnostic trace iteration count",
    "rate": "late quarter endpoint log-amplitude secant rate",
    "rate_window1": "late half endpoint log-amplitude secant rate",
    "rate_regression": "OLS log-amplitude slope over final-half recorded checkpoints",
    "stable": "1 if rate-window difference within curve-dependent tolerance",
    "window1_start": "actual recorded iteration at or immediately before half-time target",
    "window2_start": "actual recorded iteration at or immediately before three-quarter-time target",
    "end_iteration": "last finite positive recorded amplitude iteration",
    "amp_window1": "selected amplitude at the first late-window checkpoint (actual recorded iteration window1_start)",
    "amp_window2": "selected amplitude at the second late-window checkpoint (actual recorded iteration window2_start)",
    "amp_end": "selected amplitude at the final finite positive recorded iteration",
    "tail_amplitude": "median over complete last 200 iterations of selected amplitude metric",
    "tail_class": "stationary/periodic/drifting/bounded_irregular/missing; finite-window heuristic",
    "relative_tail_slope": "last-200 OLS slope times 199 divided by tail median",
    "tail_lograte": "last-200 log-amplitude OLS slope per iteration",
    "acf_peak": "largest detrended overlap-energy-normalized correlation local peak at lags 2..100",
    "acf_lag": "lag of selected ACF peak; 0 when none",
    "gamma_fraction_min": "fraction of all recorded free-variable endpoint gamma values exactly at profile gamma_min",
    "gamma_fraction_max": "fraction of all recorded free-variable endpoint gamma values exactly at profile gamma_max",
    "gamma_fraction_inside": "fraction of all recorded free-variable endpoint gamma values strictly inside endpoint bounds",
    "gamma_fraction_near_min": "fraction of endpoint gamma values within absolute 1e-8 of profile gamma_min",
    "gamma_fraction_near_max": "fraction of endpoint gamma values within absolute 1e-8 of profile gamma_max",
    "gamma_fraction_far_from_bounds": "fraction of endpoint gamma values more than 1e-8 from both bounds",
    "gamma_n_variables": "IPW sum of free-variable endpoint counts; estimated full population count when stratified",
    "gamma_population": "all/converged/nonconverged by verified complete local cap result",
    "n_gamma_shots": "number of selected diagnostic shots included in endpoint gamma aggregation",
    "n_gamma_endpoint_missing": "shots in this local convergence class excluded from endpoint gamma aggregation because diagnostic trace safety-stopped",
    "gamma_q0_shot_median": "median over shots of within-shot minimum endpoint gamma",
    "gamma_q25_shot_median": "median over shots of within-shot 25th percentile endpoint gamma",
    "gamma_q50_shot_median": "median over shots of within-shot median endpoint gamma",
    "gamma_q75_shot_median": "median over shots of within-shot 75th percentile endpoint gamma",
    "gamma_q100_shot_median": "median over shots of within-shot maximum endpoint gamma",
    "flags": "semicolon-separated descriptive anomaly flags",
}
for _name, _q in QUANTILES.items():
    HELP[_name] = f"{100*_q:g}th percentile of per-shot rate (growth) or stationary-tail amplitude (ceilings)"


def finite(x):
    a = np.asarray(x, float)
    return a[np.isfinite(a)]


def median(x):
    a = finite(x)
    return float(np.median(a)) if len(a) else math.nan


def fraction(x):
    return float(np.mean(x)) if len(x) else math.nan


def weighted_quantile(values, weights, q):
    values, weights = np.asarray(values, float), np.asarray(weights, float)
    take = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    values, weights = values[take], weights[take]
    if not len(values):
        return math.nan
    order = np.argsort(values)
    values, weights = values[order], weights[order]
    cumulative = np.cumsum(weights) / np.sum(weights)
    index = min(int(np.searchsorted(cumulative, q, side="left")), len(values) - 1)
    if index + 1 < len(values) and abs(cumulative[index] - q) < 1e-12:
        return float((values[index] + values[index + 1]) / 2)
    return float(values[index])


def quantiles(x, weights=None):
    if weights is None:
        weights = np.ones(len(x))
    return {name: weighted_quantile(x, weights, q) for name, q in QUANTILES.items()}


def wmean(values, rows):
    weights = np.array([r["population_weight"] for r in rows], float)
    return float(np.average(values, weights=weights)) if len(weights) else math.nan


def wmedian(values, rows):
    return weighted_quantile(values, [r["population_weight"] for r in rows], .5)


def size_info(rows):
    weights = np.array([r["population_weight"] for r in rows], float)
    return dict(effective_n=float(np.sum(weights) ** 2 / np.sum(weights ** 2)) if len(weights) else 0.,
                estimated_population_n=float(np.sum(weights)))


def predicted_rate(gamma, b):
    if gamma is None:
        return math.nan
    disc = (b + gamma) ** 2 + 4 * gamma
    if disc < 0:
        return math.nan
    root = (b + gamma + math.sqrt(disc)) / 2
    return math.log(root) if root > 0 else math.nan


def tolerance(predicted):
    return max(.001, .05 * max(predicted, 0.)) if np.isfinite(predicted) else .001


def write_csv(path, rows):
    if not rows:
        path.write_text("# No eligible observations; no data rows.\n", encoding="utf-8")
        return
    keys = list(rows[0])
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    missing = [key for key in keys if key not in HELP]
    if missing:
        raise ValueError(f"Missing CSV column definitions: {missing}")
    with path.open("w", newline="", encoding="utf-8") as f:
        f.write("# E2 mechanism diagnostics only; no benchmark-table changes.\n")
        f.write("# Empty numeric fields denote unavailable/not applicable, never zero.\n")
        f.write("# Distribution quantiles and fractions use population_weight; n counts actual observed shots.\n")
        f.write("# Weighted quantiles invert the weighted empirical CDF, averaging exact boundary ties; bootstrap preserves source stratum totals.\n")
        for key in keys:
            f.write(f"# {key}: {HELP[key]}\n")
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: "" if v is None or isinstance(v, (float, np.floating)) and not np.isfinite(v) else v
                             for k, v in row.items()})


def json_clean(value):
    if isinstance(value, dict):
        return {key: json_clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_clean(item) for item in value]
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return None
    if isinstance(value, np.integer):
        return int(value)
    return value


def estimate_rate(trace, predicted):
    """Use actual recorded checkpoints only, including for sparse median traces."""
    result = {"rate": math.nan, "rate_window1": math.nan, "rate_regression": math.nan,
              "stable": 0, "window1_start": math.nan, "window2_start": math.nan,
              "end_iteration": math.nan, "amp_window1": math.nan, "amp_window2": math.nan,
              "amp_end": math.nan}
    idx = np.flatnonzero(np.isfinite(trace) & (trace > 0))
    if not len(idx):
        return result
    times = idx + 1
    end = int(times[-1])
    result["end_iteration"] = end
    start1 = times[times <= end * .5]
    start2 = times[times <= end * .75]
    if not len(start1) or not len(start2):
        return result
    t1, t2 = int(start1[-1]), int(start2[-1])
    if t1 == t2 or end - t2 < 20:
        return result
    y_end = math.log(float(trace[end - 1]))
    r1 = (y_end - math.log(float(trace[t1 - 1]))) / (end - t1)
    r2 = (y_end - math.log(float(trace[t2 - 1]))) / (end - t2)
    take = times >= t1
    x = times[take].astype(float)
    y = np.log(trace[idx[take]])
    xc = x - np.mean(x)
    regression = float(np.dot(xc, y - np.mean(y)) / np.dot(xc, xc))
    result.update(rate=r2, rate_window1=r1, rate_regression=regression,
                  stable=int(abs(r1 - r2) <= tolerance(predicted)),
                  window1_start=t1, window2_start=t2,
                  amp_window1=float(trace[t1 - 1]), amp_window2=float(trace[t2 - 1]),
                  amp_end=float(trace[end - 1]))
    return result


def tail_statistics(trace, cap, eligible):
    result = {"tail_amplitude": math.nan, "tail_class": "missing",
              "relative_tail_slope": math.nan, "tail_lograte": math.nan,
              "acf_peak": math.nan, "acf_lag": 0}
    if not eligible or cap < 200 or len(trace) < cap:
        return result
    y = np.asarray(trace[cap - 200:cap], float)
    if not np.all(np.isfinite(y) & (y > 0)):
        return result
    m = float(np.median(y))
    # Scale before squaring: finite amplitudes can still overflow variance.
    scaled = y / m
    x = np.arange(200, dtype=float)
    x -= np.mean(x)
    centered = scaled - np.mean(scaled)
    slope = float(np.dot(x, centered) / np.dot(x, x))
    ss = float(np.dot(centered, centered))
    r2 = slope * slope * float(np.dot(x, x)) / ss if ss else 0.
    relative = slope * 199
    ly = np.log(y)
    lograte = float(np.dot(x, ly - np.mean(ly)) / np.dot(x, x))
    detrended = centered - slope * x
    acf = []
    # Compute lag101 only as the right neighbor needed to test a lag100 peak.
    for lag in range(1, 102):
        left, right = detrended[:-lag], detrended[lag:]
        denom = float(np.sqrt(np.dot(left, left) * np.dot(right, right)))
        acf.append(float(np.dot(left, right) / denom) if denom > 1e-24 else 0.)
    acf = np.asarray(acf)
    peaks, _ = find_peaks(acf)
    peaks = peaks[(peaks >= 1) & (peaks <= 99)]
    best = int(peaks[np.argmax(acf[peaks])]) if len(peaks) else -1
    peak, lag = (float(acf[best]), best + 1) if best >= 0 else (0., 0)
    cv = float(np.std(scaled) / np.mean(scaled))
    if abs(relative) > .1 and r2 > .2:
        label = "drifting"
    elif cv <= .01:
        label = "stationary"
    elif peak >= .6:
        label = "periodic"
    else:
        label = "bounded_irregular"
    result.update(tail_amplitude=m, tail_class=label, relative_tail_slope=relative,
                  tail_lograte=lograte, acf_peak=peak, acf_lag=lag)
    return result


def bimodality(rates, predicted, weights=None):
    """A conservative descriptive KDE screen, deliberately not a mixture test."""
    vals = finite(rates)
    weights = np.ones(len(vals)) if weights is None else np.asarray(weights, float)[np.isfinite(rates)]
    blank = dict(bimodal_heuristic=0, bimodal_peak_low=math.nan,
                 bimodal_peak_high=math.nan, bimodal_low_mass=math.nan)
    if len(vals) < 40 or np.std(vals) < 1e-7:
        return blank
    low, high = [weighted_quantile(vals, weights, q) for q in (.005, .995)]
    if high - low < max(.005, 4 * tolerance(predicted)):
        return blank
    width = high - low
    grid = np.linspace(low - .2 * width, high + .2 * width, 512)
    try:
        density = gaussian_kde(vals, weights=weights, bw_method="scott")(grid)
    except np.linalg.LinAlgError:
        return blank
    peaks, _ = find_peaks(density, prominence=.08 * np.max(density))
    candidates = []
    for a in peaks:
        for b in peaks:
            if b <= a or grid[b] - grid[a] < max(.005, 4 * tolerance(predicted)):
                continue
            valley = int(a + np.argmin(density[a:b + 1]))
            mass = float(np.average(vals <= grid[valley], weights=weights))
            if .1 <= mass <= .9 and density[valley] <= .7 * min(density[a], density[b]):
                candidates.append((min(mass, 1 - mass), a, b, mass))
    if not candidates:
        return blank
    _, a, b, mass = max(candidates)
    return dict(bimodal_heuristic=1, bimodal_peak_low=float(grid[a]),
                bimodal_peak_high=float(grid[b]), bimodal_low_mass=mass)


def _field(arrays, key, n, default):
    value = arrays[key] if key in arrays else np.full(n, default)
    if np.ndim(value) == 0:
        value = np.full(n, value)
    if len(value) != n:
        raise ValueError(f"Field {key} length {len(value)} != {n}")
    return value


def analyze_arm(directory):
    meta = json.loads((directory / "metadata.json").read_text())
    code = meta.get("code", directory.parent.name)
    arm = meta.get("arm", directory.name)
    gamma = meta.get("gamma")
    if gamma is None and arm != "tempo":
        raise ValueError(f"Uniform arm has no numeric gamma: {directory}")
    gamma = float(gamma) if gamma is not None else None
    b = BASE_B.get(code)
    if b is None:
        raise ValueError(f"Unknown code {code}; explicitly set its hypothesis b")
    pred = predicted_rate(gamma, b)
    paths = sorted(directory.glob("trace*.npz"))
    if not paths:
        return None
    context = {k: meta.get(k, "") for k in CONTEXT if k not in ("metric",)}
    context.update(code=code, arm=arm, gamma=gamma, cap=int(meta["cap"]),
                   seed=meta.get("seed", meta.get("sample_seed", 20261113)),
                   decoder_seed=meta.get("decoder_seed", 0), weighting=meta.get("weighting", "equal_prefix"))
    rows, endpoint = [], []
    seen = set()
    for path in paths:
        with np.load(path, allow_pickle=False) as arrays:
            ids = arrays["shot_id"]
            n = len(ids)
            valid = arrays["valid"].astype(bool)
            stopped = _field(arrays, "diagnostic_stopped", n, False).astype(bool)
            nonfinite = _field(arrays, "nonfinite", n, False).astype(bool)
            target_nonfinite = _field(arrays, "target_nonfinite", n, -1).astype(int)
            iterations = arrays["iterations"]
            if "target_valid" in arrays:
                target = arrays["target_valid"].astype(int)
            elif "cohort_valid_at3000" in arrays:
                target = arrays["cohort_valid_at3000"].astype(int)
            else:
                target = valid.astype(int)
                target[stopped & ~valid] = -1
            if not np.all(np.isin(target, [-1, 0, 1])):
                raise ValueError(f"Invalid target convergence labels in {path}")
            e1_valid = _field(arrays, "e1_valid_at3000", n, -1).astype(int)
            population_weight = _field(arrays, "population_weight", n, 1.).astype(float)
            if str(meta.get("selection", "")).startswith("stratified") and "population_weight" not in arrays:
                raise ValueError(f"Stratified input lacks inverse-probability weights: {path}")
            if not np.all(np.isfinite(population_weight) & (population_weight > 0)):
                raise ValueError(f"Invalid population weights in {path}")
            traces = {metric: arrays["trace_" + metric] for metric in ("max", "median")}
            gamma_near = arrays["gamma_counts"] if "gamma_counts" in arrays else None
            gamma_exact = arrays["gamma_exact_counts"] if "gamma_exact_counts" in arrays else None
            gamma_quant = arrays["gamma_quantiles"] if "gamma_quantiles" in arrays else None
            for i, shot_id in enumerate(ids):
                shot_id = int(shot_id)
                if shot_id in seen:
                    raise ValueError(f"Duplicate shot_id={shot_id} in {directory}")
                seen.add(shot_id)
                base = dict(shot_id=shot_id, target_valid=int(target[i]), trace_valid=int(valid[i]),
                            diagnostic_stopped=int(stopped[i]), nonfinite=int(nonfinite[i]),
                            target_nonfinite=int(target_nonfinite[i]),
                            iterations=int(iterations[i]), e1_valid=int(e1_valid[i]),
                            population_weight=float(population_weight[i]))
                for metric in ("max", "median"):
                    trace = traces[metric][i]
                    if trace.ndim != 1:
                        raise ValueError(f"Wrong trace shape in {path}")
                    row = dict(base, metric=metric)
                    row.update(estimate_rate(trace, pred))
                    row.update(tail_statistics(trace, context["cap"],
                                               target[i] == 0 and not stopped[i] and not valid[i]))
                    rows.append(row)
                if gamma_near is not None:
                    near_counts = np.asarray(gamma_near[i], float)
                    counts = np.asarray(gamma_exact[i], float) if gamma_exact is not None else np.full(3, np.nan)
                    quant = np.asarray(gamma_quant[i], float) if gamma_quant is not None else np.full(5, np.nan)
                    if counts.shape != (3,) or quant.shape != (5,):
                        raise ValueError(f"Wrong endpoint gamma shape in {path}")
                    endpoint.append(dict(shot_id=shot_id, target_valid=int(target[i]), counts=counts,
                                         near_counts=near_counts, quant=quant, population_weight=float(population_weight[i]),
                                         diagnostic_stopped=int(stopped[i])))
    context["sample_n"] = len(seen)
    if meta.get("sample_n") is not None and int(meta["sample_n"]) != len(seen):
        raise ValueError(f"Incomplete arm {directory}: {len(seen)} != metadata sample_n {meta['sample_n']}")
    if not isinstance(context["n_available"], (float, int)):
        context["n_available"] = sum(r["target_valid"] == 0 for r in rows if r["metric"] == "max")
    return dict(context=context, rows=rows, endpoint=endpoint, b=b, predicted=pred, metadata=meta)


def summarize_growth(arm, metric):
    context = dict(arm["context"], metric=metric)
    rows = [r for r in arm["rows"] if r["metric"] == metric]
    nonconv = [r for r in rows if r["target_valid"] == 0]
    available = [r for r in nonconv if not r["trace_valid"] and np.isfinite(r["rate"])]
    rates = np.array([r["rate"] for r in available])
    pred, tol = arm["predicted"], tolerance(arm["predicted"])
    applicable = arm["context"]["gamma"] is not None and arm["context"]["gamma"] >= (1 - arm["b"]) / 2 and np.isfinite(pred)
    conv = [r for r in rows if r["target_valid"] == 1]
    curve_applicable = bool(np.isfinite(pred) and pred > .001)
    eligible = [r for r in conv if r["trace_valid"] and not r["diagnostic_stopped"]
                and not r["nonfinite"] and r["target_nonfinite"] != 1
                and np.isfinite(r["rate"]) and np.isfinite(pred) and pred > .001]
    on_curve = [r for r in eligible if r["stable"] and abs(r["rate"] - pred) <= tol]
    conv_weight = sum(r["population_weight"] for r in conv)
    eligible_weight = sum(r["population_weight"] for r in eligible)
    on_weight = sum(r["population_weight"] for r in on_curve)
    can_bound = curve_applicable and conv_weight > 0
    weights = [r["population_weight"] for r in available]
    stable = np.array([r["stable"] for r in available], bool)
    off_curve = np.abs(rates - pred) > tol if applicable else np.zeros(len(rates), bool)
    stable_off = stable & off_curve
    stable_growing_off = stable_off & (rates > .001)
    stable_growing = stable & (rates > .001)
    stable_growing_fraction = wmean(stable_growing, available)
    subcritical = context["gamma"] is not None and context["gamma"] < (1 - arm["b"]) / 2
    stable_growing_off_fraction = wmean(stable_growing_off, available) if applicable else math.nan
    q = quantiles(rates, weights)
    result = dict(context, n=len(available), **size_info(available), n_target_nonconverged=len(nonconv),
                  n_cap_nonconverged_observed=sum(r["iterations"] >= context["cap"] and not r["diagnostic_stopped"] for r in nonconv),
                  n_diagnostic_stopped=sum(r["diagnostic_stopped"] for r in nonconv),
                  n_unknown_cap_status=sum(r["target_valid"] == -1 for r in rows),
                  n_nonfinite=sum(r["nonfinite"] for r in nonconv), n_rate_missing=len(nonconv) - len(available),
                  n_target_nonfinite=sum(r["target_nonfinite"] == 1 for r in nonconv),
                  n_target_nonfinite_unknown=sum(r["target_nonfinite"] < 0 for r in nonconv),
                  n_target_nonconverged_trace_converged=sum(r["trace_valid"] for r in nonconv),
                  n_target_converged_trace_nonconverged=sum(not r["trace_valid"] and not r["diagnostic_stopped"] for r in conv),
                  n_e1_nonconverged_local_converged=sum(r["e1_valid"] == 0 and r["target_valid"] == 1 for r in rows),
                  n_e1_converged_local_nonconverged=sum(r["e1_valid"] == 1 and r["target_valid"] == 0 for r in rows),
                  b_hypothesis=arm["b"], predicted=pred, predicted_fitted=math.nan,
                  comparison_applicable=int(applicable), expected_amplitude_rate=max(0., pred) if np.isfinite(pred) else math.nan,
                  gamma_c_hypothesis=(1 - arm["b"]) / 2, **q,
                  iqr=q["p75"] - q["p25"], fraction_growing=wmean(rates > .001, available),
                  fraction_stable_growing=stable_growing_fraction,
                  n_stable_growing=int(np.sum(stable_growing)),
                  subcritical_stable_growth_flag=int(subcritical and np.sum(stable_growing) >= 2 and stable_growing_fraction >= .01 - 1e-12),
                  fraction_stable=wmean([r["stable"] for r in available], available),
                  fraction_off_curve=wmean(np.abs(rates - pred) > tol, available) if applicable else math.nan,
                  n_stable_off_curve=int(np.sum(stable_off)),
                  fraction_stable_off_curve=wmean(stable_off, available) if applicable else math.nan,
                  n_stable_growing_off_curve=int(np.sum(stable_growing_off)),
                  fraction_stable_growing_off_curve=stable_growing_off_fraction,
                  rare_growing_off_curve=int(applicable and np.sum(stable_growing_off) >= 2 and stable_growing_off_fraction >= .01 - 1e-12),
                  fraction_regression_disagrees=wmean([abs(r["rate"] - r["rate_regression"]) > tol for r in available], available),
                  rate_window1_median=wmedian([r["rate_window1"] for r in available], available),
                  rate_regression_median=wmedian([r["rate_regression"] for r in available], available),
                  window1_start_median=wmedian([r["window1_start"] for r in available], available),
                  window2_start_median=wmedian([r["window2_start"] for r in available], available),
                  end_iteration_median=wmedian([r["end_iteration"] for r in available], available),
                  **bimodality(rates, pred, weights),
                  off_curve_flag=int(applicable and len(rates) > 0 and np.average(np.abs(rates - pred) > tol, weights=weights) > .1),
                  n_converged=len(conv), n_converged_trace_stopped=sum(r["diagnostic_stopped"] for r in conv),
                  n_converged_nonfinite=sum(r["nonfinite"] or r["target_nonfinite"] == 1 for r in conv),
                  n_converged_growth_eligible=len(eligible), n_converged_growth_ineligible=len(conv) - len(eligible),
                  n_converged_on_curve=len(on_curve), converged_curve_applicable=int(curve_applicable),
                  converged_eligibility_fraction=eligible_weight / conv_weight if can_bound else math.nan,
                  fraction_converged_on_curve_lower_bound=on_weight / conv_weight if can_bound else math.nan,
                  fraction_converged_on_curve_upper_bound=(on_weight + conv_weight - eligible_weight) / conv_weight if can_bound else math.nan,
                  fraction_converged_on_growth_curve=wmean([r["stable"] and abs(r["rate"] - pred) <= tol for r in eligible], eligible))
    return result


def summarize_ceiling(arm, metric):
    context = dict(arm["context"], metric=metric)
    nonconv = [r for r in arm["rows"] if r["metric"] == metric and r["target_valid"] == 0]
    available = [r for r in nonconv if np.isfinite(r["tail_amplitude"])]
    result = dict(context, n=len(available), **size_info(available), n_target_nonconverged=len(nonconv),
                  n_tail_missing=len(nonconv) - len(available), tail_iterations=200,
                  b_hypothesis=arm["b"], gamma_c_hypothesis=(1 - arm["b"]) / 2,
                  **quantiles([r["tail_amplitude"] for r in available], [r["population_weight"] for r in available]))
    for label in ("stationary", "periodic", "drifting", "bounded_irregular"):
        result["fraction_" + label] = wmean([r["tail_class"] == label for r in available], available)
    result.update(relative_tail_slope_median=wmedian([r["relative_tail_slope"] for r in available], available),
                  tail_lograte_median=wmedian([r["tail_lograte"] for r in available], available),
                  acf_peak_median=wmedian([r["acf_peak"] for r in available], available),
                  acf_lag_median=wmedian([r["acf_lag"] for r in available], available))
    return result


def fit_b(gammas, medians):
    gammas, medians = np.asarray(gammas, float), np.asarray(medians, float)
    def derivative(b):
        predicted = np.array([predicted_rate(g, b) for g in gammas])
        dr_db = 1 / np.sqrt((b + gammas) ** 2 + 4 * gammas)
        return float(np.mean((predicted - medians) * dr_db))
    lower, upper = .2, 2.
    if derivative(lower) >= 0:
        return lower
    if derivative(upper) <= 0:
        return upper
    return float(brentq(derivative, lower, upper, xtol=1e-14, rtol=1e-14))


def excludes_b1(ci, numeric_tolerance=1e-6):
    return int(ci[0] > 1 + numeric_tolerance or ci[1] < 1 - numeric_tolerance)


def weighted_median(values, weights):
    return weighted_quantile(values, weights, .5)


def joint_fits(arms, bootstrap_replicates, bootstrap_seed):
    results, curve_residuals = [], []
    codes = sorted({a["context"]["code"] for a in arms})
    for code_index, code in enumerate(codes):
        candidates = [a for a in arms if a["context"]["code"] == code and a["context"]["gamma"] is not None and a["context"]["gamma"] >= 0]
        for metric_index, metric in enumerate(("max", "median")):
            for branch_index, branch in enumerate(("all_nonconverged", "stable_growing")):
                groups = []
                for arm in sorted(candidates, key=lambda a: a["context"]["gamma"]):
                    selected = [r for r in arm["rows"] if r["metric"] == metric and r["target_valid"] == 0
                                and not r["trace_valid"] and np.isfinite(r["rate"])]
                    if branch == "stable_growing":
                        selected = [r for r in selected if r["stable"] and r["rate"] > .001]
                    if selected:
                        groups.append((arm, selected))
                if len(groups) < 2:
                    continue
                # Include all selected shots, including converged ones, so source
                # stratum Poisson weights can be normalized before selecting rates.
                ids = sorted({r["shot_id"] for a, _ in groups for r in a["rows"] if r["metric"] == metric})
                id_index = {sid: i for i, sid in enumerate(ids)}
                gammas = [a["context"]["gamma"] for a, _ in groups]
                rates = [np.array([r["rate"] for r in rows]) for _, rows in groups]
                population_weights = [np.array([r["population_weight"] for r in rows]) for _, rows in groups]
                indices = [np.array([id_index[r["shot_id"]] for r in rows], int) for _, rows in groups]
                strata = []
                row_strata = []
                for a, rows in groups:
                    all_rows = [r for r in a["rows"] if r["metric"] == metric]
                    strata.append({s: np.array([id_index[r["shot_id"]] for r in all_rows if r["e1_valid"] == s], int)
                                   for s in {r["e1_valid"] for r in all_rows}})
                    row_strata.append(np.array([r["e1_valid"] for r in rows], int))
                med = np.array([weighted_median(x, w) for x, w in zip(rates, population_weights)])
                fitted = fit_b(gammas, med)
                pred = np.array([predicted_rate(g, fitted) for g in gammas])
                pred1 = np.array([predicted_rate(g, 1.) for g in gammas])
                rng_seed = bootstrap_seed + code_index * 100 + metric_index * 10 + branch_index
                rng = np.random.default_rng(rng_seed)
                draws, residuals, curve_draws = [], [], []
                for _ in range(bootstrap_replicates):
                    weight = rng.poisson(1., len(ids))
                    bootmed = []
                    for x, i, pw, st, rs in zip(rates, indices, population_weights, strata, row_strata):
                        bw = weight[i].astype(float) * pw
                        for label, members in st.items():
                            total = np.sum(weight[members])
                            bw[rs == label] *= len(members) / total if total else 0.
                        bootmed.append(weighted_median(x, bw))
                    bootmed = np.array(bootmed)
                    if np.all(np.isfinite(bootmed)):
                        boot_b = fit_b(gammas, bootmed)
                        draws.append(boot_b)
                        residuals.append(float(np.mean(bootmed - pred1)))
                        curve_draws.append(bootmed - np.array([predicted_rate(g, boot_b) for g in gammas]))
                ci = np.quantile(draws, [.025, .975]) if draws else [math.nan, math.nan]
                residual_ci = np.quantile(residuals, [.025, .975]) if residuals else [math.nan, math.nan]
                curve_ci = np.quantile(curve_draws, [.025, .975], axis=0) if curve_draws else np.full((2, len(groups)), np.nan)
                pointwise_exclusions = []
                for j, (arm, rows) in enumerate(groups):
                    excluded = int(curve_ci[0, j] > 1e-6 or curve_ci[1, j] < -1e-6) if curve_draws else math.nan
                    pointwise_exclusions.append(excluded)
                    curve_residuals.append(dict(arm["context"], metric=metric, fit_population=branch,
                                                n=len(rows), **size_info(rows), b=fitted,
                                                median=float(med[j]), predicted_fitted=float(pred[j]),
                                                residual=float(med[j] - pred[j]),
                                                residual_ci_low=float(curve_ci[0, j]), residual_ci_high=float(curve_ci[1, j]),
                                                pointwise_residual_ci_excludes_zero=excluded, residual_numeric_tolerance=1e-6,
                                                bootstrap_replicates=bootstrap_replicates, bootstrap_valid=len(curve_draws),
                                                bootstrap_seed=rng_seed))
                any_pointwise = int(any(x == 1 for x in pointwise_exclusions)) if curve_draws else math.nan
                heuristic_misfit = int(any(abs(y - p) > tolerance(p) for y, p in zip(med, pred)))
                context = aggregate_context([a["context"] for a, _ in groups])
                results.append(dict(context, metric=metric, fit_population=branch, b=fitted,
                                    b_ci_low=float(ci[0]), b_ci_high=float(ci[1]), n_arms=len(groups),
                                    n_shots=sum(map(len, rates)), n_unique_shots=len({r["shot_id"] for _, rows in groups for r in rows}),
                                    bootstrap_replicates=bootstrap_replicates, bootstrap_valid=len(draws), bootstrap_seed=rng_seed,
                                    rmse=float(np.sqrt(np.mean((med - pred) ** 2))), max_abs_residual=float(np.max(np.abs(med - pred))),
                                    b1_rmse=float(np.sqrt(np.mean((med - pred1) ** 2))), b1_mean_residual=float(np.mean(med - pred1)),
                                    b1_mean_residual_ci_low=float(residual_ci[0]), b1_mean_residual_ci_high=float(residual_ci[1]),
                                    b1_excluded_by_b_ci=excludes_b1(ci) if draws else math.nan,
                                    b1_numeric_tolerance=1e-6,
                                    model_misfit_heuristic=heuristic_misfit,
                                    any_pointwise_residual_ci_excludes_zero=any_pointwise,
                                    residual_numeric_tolerance=1e-6,
                                    model_misfit_flag=int(heuristic_misfit or any_pointwise == 1)))
    return results, curve_residuals


def aggregate_context(contexts):
    # Preserve the actual collection rather than silently borrowing a single arm's N.
    result = {}
    for key in ("code", "cohort_n", "sample_n", "cap", "seed", "decoder_seed", "profile", "selection", "source", "weighting"):
        vals = sorted({str(c[key]) for c in contexts})
        result[key] = vals[0] if len(vals) == 1 else "|".join(vals)
    return result


def ceiling_fits(ceilings, bfits):
    results = []
    for code in sorted({r["code"] for r in ceilings}):
        for metric in ("max", "median"):
            points = [r for r in ceilings if r["code"] == code and r["metric"] == metric and r["n"] > 0 and r["median"] > 0]
            if not points:
                continue
            fit = next((r for r in bfits if r["code"] == code and r["metric"] == metric and r["fit_population"] == "all_nonconverged"), None)
            b_sources = [("hypothesis", points[0]["b_hypothesis"])]
            if fit:
                b_sources.append(("fitted_all_nonconverged", fit["b"]))
            models = [(model, source, b) for source, b in b_sources for model in ("pole", "inverse_gamma")]
            for model, b_source, b in models:
                usable = [r for r in points if 1 - b - 2 * r["gamma"] > 0]
                if len(usable) < 2:
                    continue
                x = np.array([1 / abs(r["gamma"]) if model == "inverse_gamma" else 1 / (1 - b - 2 * r["gamma"]) for r in usable])
                y = np.array([r["median"] for r in usable])
                coefficient = float(np.exp(np.mean(np.log(y / x))))
                predicted = coefficient * x
                results.append(dict(aggregate_context(usable), metric=metric, model=model, b_source=b_source, b=b,
                                    fit_domain="gamma_below_gamma_c_for_same_b_source",
                                    gamma_set="|".join(str(r["gamma"]) for r in sorted(usable, key=lambda row: row["gamma"])),
                                    equivalent_to_inverse_gamma=int(model == "inverse_gamma" or b == 1.),
                                    coefficient=coefficient, n_gamma=len(usable), n_shots=sum(r["n"] for r in usable),
                                    gamma_min=min(r["gamma"] for r in usable), gamma_max=max(r["gamma"] for r in usable),
                                    log_rmse=float(np.sqrt(np.mean(np.log(y / predicted) ** 2))),
                                    relative_rmse=float(np.sqrt(np.mean(((y - predicted) / y) ** 2)))))
    return results


def tempo_rows(arm):
    result = []
    for metric in ("max", "median"):
        growth = summarize_growth(arm, metric)
        for population in ("all", "converged", "nonconverged"):
            all_endpoint = [r for r in arm["endpoint"] if population == "all" or r["target_valid"] == (1 if population == "converged" else 0)]
            endpoint = [r for r in all_endpoint if not r["diagnostic_stopped"]]
            count = np.sum([r["counts"] * r["population_weight"] for r in endpoint], axis=0) if endpoint else np.zeros(3)
            near = np.sum([r["near_counts"] * r["population_weight"] for r in endpoint], axis=0) if endpoint else np.zeros(3)
            total = float(np.sum(count))
            near_total = float(np.sum(near))
            row = dict(growth, gamma_population=population, n_gamma_shots=len(endpoint),
                       n_gamma_endpoint_missing=len(all_endpoint) - len(endpoint), gamma_n_variables=total,
                       gamma_fraction_min=float(count[0] / total) if total else math.nan,
                       gamma_fraction_max=float(count[1] / total) if total else math.nan,
                       gamma_fraction_inside=float(count[2] / total) if total else math.nan,
                       gamma_fraction_near_min=float(near[0] / near_total) if near_total else math.nan,
                       gamma_fraction_near_max=float(near[1] / near_total) if near_total else math.nan,
                       gamma_fraction_far_from_bounds=float(near[2] / near_total) if near_total else math.nan)
            for j, label in enumerate(("q0", "q25", "q50", "q75", "q100")):
                row["gamma_" + label + "_shot_median"] = wmedian([r["quant"][j] for r in endpoint], endpoint)
            result.append(row)
    return result


def analyze(raw, out, bootstrap_replicates=400, bootstrap_seed=20261123, codes=None):
    out.mkdir(parents=True, exist_ok=True)
    arms, skipped, unverified = [], [], []
    for meta in sorted(raw.glob("*/*/metadata.json")):
        metadata = json.loads(meta.read_text())
        if codes and metadata.get("code", meta.parent.parent.name) not in codes:
            continue
        if not metadata.get("complete", False):
            skipped.append(str(meta.parent))
            continue
        if str(metadata.get("selection", "")).startswith("stratified") and not metadata.get("local_target_verified", False):
            unverified.append(str(meta.parent))
            continue
        arm = analyze_arm(meta.parent)
        if arm:
            arms.append(arm)
    if not arms:
        raise ValueError(f"No complete trace arms found under {raw}")
    growth, ceilings, tempo, shot_rows = [], [], [], []
    for arm in arms:
        for row in arm["rows"]:
            shot_rows.append(dict(arm["context"], **row))
        if arm["context"]["gamma"] is None:
            tempo.extend(tempo_rows(arm))
        else:
            for metric in ("max", "median"):
                growth.append(summarize_growth(arm, metric))
                if arm["context"]["gamma"] < 0:
                    ceilings.append(summarize_ceiling(arm, metric))
    bfits, curve_residuals = joint_fits(arms, bootstrap_replicates, bootstrap_seed)
    for row in growth:
        fit = next((r for r in bfits if r["code"] == row["code"] and r["metric"] == row["metric"] and r["fit_population"] == "all_nonconverged"), None)
        if fit:
            row["predicted_fitted"] = predicted_rate(row["gamma"], fit["b"])
    anomalies = []
    for row in growth:
        flags = []
        if row["off_curve_flag"]:
            flags.append("off_curve_gt10pct")
        if row["bimodal_heuristic"]:
            flags.append("bimodal_KDE_heuristic")
        if row["rare_growing_off_curve"]:
            flags.append("rare_stable_growing_off_curve")
        if row["subcritical_stable_growth_flag"]:
            flags.append("subcritical_stable_growth_candidate")
        if np.isfinite(row["fraction_stable"]) and row["fraction_stable"] < .9:
            flags.append("window_unstable_gt10pct")
        if row["n"] < min(200, row["n_available"]):
            flags.append("less_than_200_available_traces")
        if flags:
            anomalies.append(dict(row, flags=";".join(flags)))
    write_csv(out / "growth_rates.csv", growth)
    write_csv(out / "b_fit.csv", bfits)
    write_csv(out / "curve_residuals.csv", curve_residuals)
    write_csv(out / "ceilings.csv", ceilings)
    write_csv(out / "ceiling_fits.csv", ceiling_fits(ceilings, bfits))
    write_csv(out / "tempo_axis.csv", tempo)
    write_csv(out / "growth_anomalies.csv", anomalies)
    write_csv(out / "per_shot_trace_diagnostics.csv", shot_rows)
    summary = {"arms": len(arms), "growth_rows": len(growth), "ceiling_rows": len(ceilings),
               "b_fit_rows": len(bfits), "tempo_rows": len(tempo), "anomaly_rows": len(anomalies),
               "curve_residual_rows": len(curve_residuals),
               "bootstrap_replicates": bootstrap_replicates, "bootstrap_seed": bootstrap_seed,
               "requested_codes": codes,
               "skipped_incomplete_directories": skipped,
               "skipped_unverified_local_targets": unverified,
               "input_directories": [str(raw / a["context"]["code"] / a["context"]["arm"]) for a in arms]}
    (out / "trace_analysis.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "aggregate.json").write_text(json.dumps(json_clean(dict(summary=summary, growth=growth, b_fit=bfits,
                                                                   curve_residuals=curve_residuals,
                                                                   ceilings=ceilings, ceiling_fits=ceiling_fits(ceilings, bfits),
                                                                   tempo_axis=tempo, anomalies=anomalies)), indent=2, allow_nan=False) + "\n")
    return summary


def self_test():
    """Numerical validation only: no decoder calls and no experiment data writes."""
    x = np.arange(1, 1001)
    exact = np.exp(.03 * x)
    rate = estimate_rate(exact, .03)
    assert abs(rate["rate"] - .03) < 1e-12 and rate["stable"] == 1
    sparse = np.full(1000, np.nan)
    sparse[49::50] = exact[49::50]
    sparse[-200:] = exact[-200:]
    rs = estimate_rate(sparse, .03)
    assert abs(rs["rate"] - .03) < 1e-12 and rs["window2_start"] == 750
    assert not np.isfinite(estimate_rate(np.exp(.03 * np.arange(1, 41)), .03)["rate"])
    assert tail_statistics(np.ones(1000) * 7, 1000, True)["tail_class"] == "stationary"
    periodic = 7 + np.sin(2 * np.pi * x / 10)
    assert tail_statistics(periodic, 1000, True)["tail_class"] == "periodic"
    for period in (2, 80, 100):
        long_periodic = 7 + np.cos(2 * np.pi * x / period)
        assert tail_statistics(long_periodic, 1000, True)["tail_class"] == "periodic"
    irregular = 7 + np.random.default_rng(112).normal(0, .3, 1000)
    assert tail_statistics(irregular, 1000, True)["tail_class"] == "bounded_irregular"
    assert tail_statistics(np.exp(.01 * x), 1000, True)["tail_class"] == "drifting"
    assert tail_statistics(sparse, 1000, False)["tail_class"] == "missing"
    assert weighted_median(np.array([2., 4., 9.]), np.array([1, 2, 1])) == 4
    assert weighted_median(np.array([2., 4.]), np.array([1, 1])) == 3
    assert weighted_quantile(np.array([0., 10.]), np.array([9., 1.]), .5) == 0.
    gammas = [0, .025, .1, .3]
    assert abs(fit_b(gammas, [predicted_rate(g, 1.0355) for g in gammas]) - 1.0355) < 1e-7
    exact_b1 = fit_b(gammas, [predicted_rate(g, 1.) for g in gammas])
    assert abs(exact_b1 - 1.) < 1e-12 and excludes_b1([exact_b1, exact_b1]) == 0
    assert excludes_b1([1. - 2e-9, 1. - 1e-9]) == 0
    assert excludes_b1([1.001, 1.002]) == 1
    assert math.isnan(predicted_rate(-.3, 1))
    rng = np.random.default_rng(7)
    mixed = np.r_[rng.normal(0, .0002, 200), rng.normal(.1, .0002, 200)]
    assert bimodality(mixed, .1)["bimodal_heuristic"] == 1
    assert tolerance(-.3) == .001
    # A 0.004 rate-model discrepancy can be below the 5% population heuristic.
    # Per-gamma bootstrap residuals must nevertheless identify it after refitting b.
    base_context = dict(code="lp20", arm="synthetic", cohort_n=40, sample_n=40,
                        cap=3000, seed=20261113, decoder_seed=0, profile="bb144",
                        selection="prefix", source="synthetic_validation", weighting="unit", n_available=40)
    synthetic = []
    for gamma in gammas:
        rows = [dict(metric=metric, target_valid=0, trace_valid=0,
                     rate=predicted_rate(gamma, 1.0355), stable=1, shot_id=sid,
                     population_weight=1., e1_valid=-1)
                for metric in ("max", "median") for sid in range(40)]
        synthetic.append(dict(context=dict(base_context, gamma=gamma), rows=rows))
    exact_fits, exact_residuals = joint_fits(synthetic, 20, 123)
    assert all(r["any_pointwise_residual_ci_excludes_zero"] == 0 for r in exact_fits)
    assert all(r["pointwise_residual_ci_excludes_zero"] == 0 for r in exact_residuals)
    for arm in synthetic:
        if arm["context"]["gamma"] == .1:
            for row in arm["rows"]:
                row["rate"] += .004
    perturbed_fits, perturbed_residuals = joint_fits(synthetic, 20, 123)
    assert all(r["model_misfit_heuristic"] == 0 for r in perturbed_fits)
    assert all(r["any_pointwise_residual_ci_excludes_zero"] == 1 for r in perturbed_fits)
    assert any(r["gamma"] == .1 and r["pointwise_residual_ci_excludes_zero"] == 1 for r in perturbed_residuals)
    rare_rows = []
    for sid in range(100):
        r = .03 if sid < 2 else 0.
        rare_rows.append(dict(metric="max", shot_id=sid, target_valid=0, trace_valid=0,
                              diagnostic_stopped=0, nonfinite=0, target_nonfinite=0, iterations=3000,
                              e1_valid=-1, population_weight=1., rate=r, rate_window1=r,
                              rate_regression=r, stable=1, window1_start=1500,
                              window2_start=2250, end_iteration=3000))
    rare_arm = dict(context=dict(base_context, code="bb144", gamma=0., sample_n=100, cohort_n=100),
                    rows=rare_rows, b=1., predicted=0.)
    rare = summarize_growth(rare_arm, "max")
    assert rare["off_curve_flag"] == 0 and rare["rare_growing_off_curve"] == 1
    assert rare["n_stable_growing_off_curve"] == 2 and rare["fraction_stable_growing"] == .02
    rare_arm["context"]["gamma"] = -.01
    rare_arm["predicted"] = predicted_rate(-.01, 1.)
    below = summarize_growth(rare_arm, "max")
    assert below["comparison_applicable"] == 0 and below["subcritical_stable_growth_flag"] == 1
    print("PASS: exponential/sparse rates; tail classes; weighted medians; b numerical floor; refitted-bootstrap residual sensitivity below 5%; rare growing off-curve screen")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=Path(__file__).resolve().parents[1] / "raw")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    parser.add_argument("--bootstrap", type=int, default=400)
    parser.add_argument("--bootstrap-seed", type=int, default=20261123)
    parser.add_argument("--codes", nargs="+", help="optional code subset; omitted means all available codes")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        print(json.dumps(analyze(args.raw, args.out, args.bootstrap, args.bootstrap_seed, args.codes), indent=2))
