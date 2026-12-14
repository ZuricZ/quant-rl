"""Closed-form ICs of the economic market's mechanisms.

Everything is in standardised units: each asset's return has variance 1
before factors, and a "share" is a variance divided by the return variance.
The functions are pure, work on floats, and are inverted by the parameter
setter, so each validates its domain and raises ValueError.
"""

import math


def _require(ok: bool, message: str) -> None:
    """Raises ValueError with `message` unless `ok`."""
    if not ok:
        raise ValueError(message)


def _check_kappa(kappa: float) -> None:
    _require(0 < kappa < 1, f"kappa must be in (0, 1), got {kappa}")


def _check_phi(phi: float) -> None:
    _require(0 <= phi < 1, f"phi must be in [0, 1), got {phi}")


def _check_share(name: str, share: float) -> None:
    _require(0 <= share <= 1, f"{name} must be in [0, 1], got {share}")


def gap_variance(kappa: float, u: float, shock_var: float) -> float:
    """Stationary variance of a gap that closes at rate kappa.

    Args:
        kappa: Closing rate per period, in (0, 1).
        u: Under-reaction: the share of each shock that enters the gap.
        shock_var: Variance of the gap's shock.

    Returns:
        (1 - kappa)^2 u^2 shock_var / (kappa (2 - kappa)).

    Raises:
        ValueError: If kappa is outside (0, 1) or shock_var is negative.
    """
    _check_kappa(kappa)
    _require(shock_var >= 0, f"shock_var must be >= 0, got {shock_var}")
    return (1 - kappa) ** 2 * u**2 * shock_var / (kappa * (2 - kappa))


def gap_ic2(kappa: float, u: float, shock_share: float) -> float:
    """Squared IC of the predictable part kappa * g of a gap.

    Args:
        kappa: Closing rate per period, in (0, 1).
        u: Under-reaction.
        shock_share: The gap's shock variance over the return variance.

    Returns:
        kappa (1 - kappa)^2 u^2 shock_share / (2 - kappa).

    Raises:
        ValueError: If kappa is outside (0, 1) or shock_share outside [0, 1].
    """
    _check_kappa(kappa)
    _check_share("shock_share", shock_share)
    return kappa * (1 - kappa) ** 2 / (2 - kappa) * u**2 * shock_share


def solve_underreaction(ic: float, kappa: float, shock_share: float) -> float:
    """Inverts `gap_ic2`: the u whose squared IC is ic^2.

    Args:
        ic: Target IC; its sign is the sign of the result.
        kappa: Closing rate per period, in (0, 1).
        shock_share: The gap's shock variance over the return variance.

    Returns:
        The under-reaction u, with the sign of ic (0 for ic = 0).

    Raises:
        ValueError: If kappa is outside (0, 1) or shock_share outside (0, 1].
    """
    _check_kappa(kappa)
    _require(0 < shock_share <= 1, f"shock_share must be in (0, 1], got {shock_share}")
    per_u2 = kappa * (1 - kappa) ** 2 / (2 - kappa) * shock_share
    return ic / math.sqrt(per_u2)


def pressure_ic2(phi: float, shock_var: float, return_var: float) -> float:
    """Squared IC of the predictable part of a flow-pressure reversal.

    Args:
        phi: Persistence of the pressure, in [0, 1).
        shock_var: Variance of the pressure's shock.
        return_var: Total return variance, including the pressure's part.

    Returns:
        (1 - phi) shock_var / ((1 + phi) return_var).

    Raises:
        ValueError: If phi is outside [0, 1), shock_var is negative or
            return_var is not positive.
    """
    _check_phi(phi)
    _require(shock_var >= 0, f"shock_var must be >= 0, got {shock_var}")
    _require(return_var > 0, f"return_var must be > 0, got {return_var}")
    return (1 - phi) * shock_var / ((1 + phi) * return_var)


def solve_pressure(ic: float, phi: float, other_var: float) -> float:
    """Inverts `pressure_ic2` for the pressure's shock variance.

    The pressure also sits in the return variance,
    return_var = other_var + 2 x / (1 + phi), so with x the shock variance
    the equation is linear: x = ic^2 (1 + phi) other_var / ((1 - phi) - 2 ic^2).
    Only ic^2 matters; the caller handles the sign.

    Args:
        ic: Target IC.
        phi: Persistence of the pressure, in [0, 1).
        other_var: Return variance from everything but the pressure.

    Returns:
        The shock variance whose squared IC is ic^2.

    Raises:
        ValueError: If other_var is not positive, or the IC is too high for
            any positive shock variance (the denominator is not positive).
    """
    _check_phi(phi)
    _require(other_var > 0, f"other_var must be > 0, got {other_var}")
    denominator = (1 - phi) - 2 * ic**2
    _require(
        denominator > 0,
        f"ic {ic} is unreachable at phi {phi}: denominator {denominator:.4g} is not positive",
    )
    return ic**2 * (1 + phi) * other_var / denominator


def mixture_ic2(
    kappas: tuple[float, ...],
    weights: tuple[float, ...],
    u: float,
    shock_share: float,
) -> float:
    """Squared IC of a gap whose closing rate varies over attention levels.

    This is E_i[kappa_i^2 Var g_i] / E_i[Var r_i]; in standardised units
    E_i[Var r_i] = 1, so it is the weighted sum of `gap_ic2`.

    Args:
        kappas: Closing rate of each attention level.
        weights: Share of assets at each level; sums to 1.
        u: Under-reaction.
        shock_share: The gap's shock variance over the return variance.

    Returns:
        sum_j weights_j gap_ic2(kappas_j, u, shock_share).

    Raises:
        ValueError: If the lengths differ, the weights do not sum to 1
            (within 1e-9) or are negative, or a `gap_ic2` argument is invalid.
    """
    _require(len(kappas) == len(weights), "kappas and weights must have the same length")
    _require(
        all(w >= 0 for w in weights) and abs(sum(weights) - 1) <= 1e-9,
        f"weights must be non-negative and sum to 1, got sum {sum(weights)}",
    )
    return sum(w * gap_ic2(k, u, shock_share) for k, w in zip(kappas, weights))


def horizon_decay(kappa: float, h: int) -> float:
    """Factor by which the IC shrinks when the target is h periods later.

    Args:
        kappa: Closing rate per period, in (0, 1).
        h: Horizon in periods, at least 0.

    Returns:
        (1 - kappa)^h.

    Raises:
        ValueError: If kappa is outside (0, 1) or h is negative.
    """
    _check_kappa(kappa)
    _require(h >= 0, f"h must be >= 0, got {h}")
    return (1 - kappa) ** h


def pearson_to_spearman(rho: float) -> float:
    """Maps a Pearson IC to the rank IC for Gaussian variables.

    Args:
        rho: Pearson correlation.

    Returns:
        6 / pi * asin(rho / 2).

    Raises:
        ValueError: If rho is outside [-1, 1].
    """
    _require(-1 <= rho <= 1, f"rho must be in [-1, 1], got {rho}")
    return 6 / math.pi * math.asin(rho / 2)


def proxy_ic(state_ic: float, reliabilities: tuple[float, ...]) -> float:
    """IC of the optimally weighted average of noisy proxies of one state.

    The proxies have independent noises. With S = sum R_j / (1 - R_j), the
    combination has reliability R = S / (1 + S).

    Args:
        state_ic: IC of the state itself.
        reliabilities: Reliability of each proxy, each in (0, 1).

    Returns:
        state_ic * sqrt(R).

    Raises:
        ValueError: If a reliability is outside (0, 1).
    """
    _require(
        all(0 < r < 1 for r in reliabilities),
        f"reliabilities must be in (0, 1), got {reliabilities}",
    )
    s = sum(r / (1 - r) for r in reliabilities)
    return state_ic * math.sqrt(s / (1 + s))


def factor_ic2(
    psis: tuple[float, ...],
    drift_vars: tuple[float, ...],
    loading_vars: tuple[float, ...],
    return_var: float,
) -> float:
    """Expected squared IC of factor momentum.

    This is tr(Sigma_mu Sigma_b) / return_var, with Sigma_b diagonal and
    Sigma_mu = diag(drift_var_k / (1 - psi_k^2)) the stationary covariance
    of the factor drifts.

    Args:
        psis: Persistence of each factor's drift, each in [0, 1).
        drift_vars: Shock variance of each factor's drift.
        loading_vars: Cross-sectional variance of each factor's loadings.
        return_var: Total return variance.

    Returns:
        The ratio above.

    Raises:
        ValueError: If the lengths differ, a psi is outside [0, 1), a
            variance is negative or return_var is not positive.
    """
    _require(
        len(psis) == len(drift_vars) == len(loading_vars),
        "psis, drift_vars and loading_vars must have the same length",
    )
    for psi in psis:
        _check_phi(psi)
    _require(
        all(v >= 0 for v in (*drift_vars, *loading_vars)),
        "drift_vars and loading_vars must be >= 0",
    )
    _require(return_var > 0, f"return_var must be > 0, got {return_var}")
    trace = sum(d / (1 - p**2) * b for p, d, b in zip(psis, drift_vars, loading_vars))
    return trace / return_var


def check_room(name: str, used: float) -> float:
    """Returns the share left for noise after the shares in `used`.

    Args:
        name: The parameter being set, named in the error.
        used: Sum of the shares already taken.

    Returns:
        1 - used.

    Raises:
        ValueError: If used >= 1, so no room is left for noise.
    """
    if used >= 1:
        raise ValueError(f"{name}: shares sum to {used:.4f}, leaving no room for noise")
    return 1 - used
