"""Relative Hoffman-Lauritzen growth-barrier terms between samples.

    G = V0 exp[-U* / (R (T - Tg + 50 K))] exp[-Kg / (T dT)]

Taking logs and assuming a common V0 for all samples,

    Kg/(T dT)_i - Kg/(T dT)_j = -[U*/(R(T - Tg,i + 50)) - U*/(R(T - Tg,j + 50))] - ln(G_i / G_j)

so ln V0 cancels and only *relative* barrier terms can be reported. These describe the
growth-related secondary-nucleation barrier, not the primary nucleation barrier.
"""
from __future__ import annotations

import math

R = 8.314  # J/(mol K)


def segmental_term(Tg_C: float, T_K: float = 303.15, U_star: float = 6000.0) -> float:
    """U* / (R (T - Tg + 50 K)), dimensionless."""
    denom = T_K - (Tg_C + 273.15) + 50.0
    if denom <= 0:
        raise ValueError("T - Tg + 50 K must be positive")
    return U_star / (R * denom)


def relative_barriers(G: dict[str, float], Tg_C: dict[str, float], reference: str,
                      T_K: float = 303.15, U_star: float = 6000.0) -> dict[str, float]:
    """Kg/(T dT) of each sample minus that of the reference sample.

    G     growth rates in any common unit (only ratios enter)
    Tg_C  glass transition temperatures in °C
    """
    if reference not in G:
        raise KeyError(f"reference sample {reference!r} has no growth rate")
    B = {k: -segmental_term(Tg_C[k], T_K, U_star) - math.log(G[k]) for k in G}
    return {k: B[k] - B[reference] for k in G}


def undercooling(Tm_C: float, T_C: float) -> float:
    """dT = Tm - T in kelvin."""
    return Tm_C - T_C
