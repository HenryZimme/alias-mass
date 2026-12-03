"""Fits and evaluates the Fourier truth models of the light curves.

phase_fold and rotation_phase give phases; fit_fourier is the weighted fit with
per-night zero points; fourier_mags gives the magnitudes a fitted model predicts.
"""

import numpy as np
from scipy.linalg import lstsq
from dataclasses import dataclass
from typing import Optional


def phase_fold(jd: np.ndarray, period_hr: float) -> np.ndarray:
    """fold times jd (days) onto phase [0, 1) for period_hr (h), epoch at jd[0]."""
    period_days = period_hr / 24.0
    return ((jd - jd[0]) / period_days) % 1.0


def rotation_phase(jd, period_hr, phase0=None):
    """rotation phase in [0, 1) of synthetic observations at times jd (days).

    phase0 is the phase at jd = 0: None gives phase = (jd mod P) / P; an (n, 1)
    array gives one row per offset.
    """
    pd_ = period_hr / 24.0
    phi = (jd % pd_) / pd_
    return phi if phase0 is None else (phi + phase0) % 1.0


@dataclass
class FourierFit:
    """result of fit_fourier; magnitudes, amplitude and rms in mag."""
    coeffs:        np.ndarray          # [a0, a1, b1, ...] length 1 + 2*n_terms (Fourier only)
    n_terms:       int
    amplitude:     float               # peak-to-peak of the Fourier model (offset-free), mag
    rms:           float               # rms residual after the Fourier model and night offsets, mag
    phase:         np.ndarray          # phases used for the fit
    mag_fit:       np.ndarray          # full model prediction (Fourier + per-night offset), mag
    night_offsets: Optional[np.ndarray] = None  # shape (n_nights,); zero point of night i relative
                                                 # to the reference night (most points), mag
    night_ids:     Optional[np.ndarray] = None  # shape (n_points,); integer night index


def fit_sigma(magerr):
    """per-point errors (mag) to weight a truth fit by, or None (unweighted fit).

    None when magerr is None or any error is missing, zero or negative."""
    if magerr is None:
        return None
    e = np.asarray(magerr, float)
    return e if np.all(np.isfinite(e)) and np.all(e > 0) else None


def fourier_design(phase: np.ndarray, n_terms: int) -> np.ndarray:
    """Fourier design matrix [1, cos(2 pi k phase), sin(2 pi k phase)] for k = 1..n_terms."""
    cols = [np.ones(len(phase))]
    for k in range(1, n_terms + 1):
        cols.append(np.cos(2 * np.pi * k * phase))
        cols.append(np.sin(2 * np.pi * k * phase))
    return np.column_stack(cols)


def fourier_mags(phase, coeffs, n_terms):
    """truth-model magnitudes (mag) for a phase array of any shape (..., N)."""
    phase = np.asarray(phase, dtype=float)
    return (fourier_design(phase.ravel(), n_terms) @ np.asarray(coeffs)).reshape(phase.shape)


def fit_fourier(
    phase: np.ndarray,
    mag:   np.ndarray,
    n_terms: Optional[int] = None,       # default cfg.fourier_n_terms
    sigma: Optional[np.ndarray] = None,
    jd:    Optional[np.ndarray] = None,
    night_gap_days: Optional[float] = None,   # default cfg.night_gap_days
) -> FourierFit:
    """weighted least-squares Fourier series fit to a phased lightcurve (mag).

    sigma: per-point errors (mag); uniform weights if None or if any error is
    missing or non-positive (fit_sigma).

    jd (days): if given, a floating zero point is fitted for each night (nights
    are split at gaps > night_gap_days in jd). The night with the most points is
    the reference (offset 0); the other offsets are solved together with the
    Fourier coefficients, absorbing per-night magnitude zero-point offsets.

    coeffs holds only the Fourier terms [a0, a1, b1, ...], length 1 + 2*n_terms;
    night offsets are in night_offsets. amplitude is the peak-to-peak range of
    the Fourier model alone, sampled at 1000 phases; rms is against the full
    model (Fourier + per-night offset).
    """
    from config import cfg
    n_terms        = cfg.fourier_n_terms if n_terms is None else n_terms
    night_gap_days = cfg.night_gap_days if night_gap_days is None else night_gap_days
    A_fourier = fourier_design(phase, n_terms)
    n_fourier = A_fourier.shape[1]           # 1 + 2*n_terms

    # per-night zero-point columns
    night_ids     = None
    night_offsets = None

    if jd is not None and len(jd) > 0:
        order      = np.argsort(jd)
        jd_sorted  = jd[order]
        gaps       = np.diff(jd_sorted)
        boundaries = np.where(gaps > night_gap_days)[0] + 1
        night_map  = np.zeros(len(jd), dtype=int)
        for night_idx, start in enumerate(boundaries):
            night_map[order[start:]] = night_idx + 1
        night_ids = night_map

        n_nights  = int(night_ids.max()) + 1
        ref_night = int(np.bincount(night_ids).argmax())

        non_ref = [n for n in range(n_nights) if n != ref_night]
        if non_ref:
            indicators = np.zeros((len(phase), len(non_ref)), dtype=float)
            for col_idx, night_idx in enumerate(non_ref):
                indicators[:, col_idx] = (night_ids == night_idx).astype(float)
            A = np.hstack([A_fourier, indicators])
        else:
            A = A_fourier
    else:
        A = A_fourier

    sigma = fit_sigma(sigma)
    if sigma is not None:
        # rows scale by 1/sigma so the squared residuals carry 1/sigma^2
        w = 1.0 / sigma
        all_coeffs, _, _, _ = lstsq(A * w[:, None], mag * w)
    else:
        all_coeffs, _, _, _ = lstsq(A, mag)

    fourier_coeffs = all_coeffs[:n_fourier]

    if night_ids is not None and A.shape[1] > n_fourier:
        zp_solved     = all_coeffs[n_fourier:]
        night_offsets = np.zeros(n_nights)
        for col_idx, night_idx in enumerate(non_ref):
            night_offsets[night_idx] = float(zp_solved[col_idx])
        zp_per_point = night_offsets[night_ids]
    else:
        zp_per_point = np.zeros(len(mag))

    mag_fit = A_fourier @ fourier_coeffs + zp_per_point
    rms     = float(np.sqrt(np.mean((mag - mag_fit) ** 2)))

    phi_dense  = np.linspace(0, 1, 1000)
    A_dense    = fourier_design(phi_dense, n_terms)
    model_vals = A_dense @ fourier_coeffs
    amplitude  = float(np.ptp(model_vals))

    return FourierFit(
        coeffs=fourier_coeffs, n_terms=n_terms, amplitude=amplitude,
        rms=rms, phase=phase, mag_fit=mag_fit,
        night_offsets=night_offsets, night_ids=night_ids,
    )
