"""Меры отличия распределений: PSI и KS."""

from __future__ import annotations

import numpy as np
from scipy.stats import ks_2samp

EPS = 1e-6


def psi(reference, sample, bins: int = 10) -> float:
    """PSI по корзинам; для дискретных столбцов границы — середины между значениями."""
    ref = np.asarray(reference, dtype=np.float64)
    smp = np.asarray(sample, dtype=np.float64)
    unique = np.unique(ref)
    if len(unique) < 2:
        return 0.0
    if len(unique) <= 2 * bins:
        middle = (unique[:-1] + unique[1:]) / 2.0
        edges = np.concatenate([[-np.inf], middle, [np.inf]])
    else:
        quantiles = np.unique(np.quantile(ref, np.linspace(0.0, 1.0, bins + 1)))
        edges = np.concatenate([[-np.inf], quantiles, [np.inf]])
    ref_share = np.histogram(ref, bins=edges)[0] / len(ref)
    smp_share = np.histogram(smp, bins=edges)[0] / len(smp)
    ref_share = np.clip(ref_share, EPS, None)
    smp_share = np.clip(smp_share, EPS, None)
    return float(np.sum((smp_share - ref_share) * np.log(smp_share / ref_share)))


def ks(reference, sample) -> float:
    return float(ks_2samp(reference, sample).statistic)
