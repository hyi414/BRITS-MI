"""Mask source-measured laboratory values with correlated enzyme ordering."""

from pathlib import Path
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

GRID = np.array([0.0, 0.07, 0.22, 0.46, 0.73, 1.0])
VISIT = np.array([-0.30, -0.06, -0.16, -0.50, 0.12, 0.62])
MARKER = np.array([0.05, -0.02, 0.14])
DIRECTION = np.array([1.0, 1.0, -1.0])
SLOPE = np.array([0.30, 0.22, -0.28])


def transfer(history, times, n, ref):
    assert np.allclose(times, times[0]) and np.all(np.diff(times[0]) > 0)
    tt = (times[0] - times[0, 0]) / (times[0, -1] - times[0, 0])
    mean, sd = np.nanmean(history[:n], axis=0), np.nanstd(history[:n], axis=0, ddof=1)
    assert np.isfinite(sd).all() and sd.min() > 0
    center, scale = (
        np.stack([np.interp(tt, GRID, q[:, j]) for j in range(3)], axis=-1) for q in ref
    )
    return (history - mean) / sd * scale + center, tt


def component(x, tt, diabetes, ht, stage_flag, error, latent=0.0):
    slopes = (x[:, -1] - x[:, -3]) / (tt[-1] - tt[-3])
    pressure = np.nansum(slopes * SLOPE, axis=1)
    return (
        1.05 * stage_flag[:, None, None]
        + 0.28 * diabetes[:, None, None]
        + 0.16 * ht[:, None, None]
        + np.interp(tt, GRID, VISIT)[None, :, None]
        + MARKER
        + 0.18 * 1.40 * x * DIRECTION
        + 0.26 * 1.50 * pressure[:, None, None] * (tt > 0.5)[None, :, None]
        + 0.08 * np.asarray(latent).reshape(-1, 1, 1)
        + error
    )


def intercept(score, n, rate):
    eligible = score[:n, -3:]
    s = eligible[np.isfinite(eligible)]
    return brentq(lambda a: expit(a + s).mean() - rate / 100.0, -30, 30, xtol=1e-13)


def generate(x, tt, S, stage, n, seed, rate, use_stage):
    rng = np.random.default_rng(seed)
    noise = rng.normal(scale=0.24, size=x.shape)
    u = rng.random(x.shape)
    flag = (stage == 2) if use_stage else np.zeros(len(S))
    g = component(x, tt, S[:, 3], S[:, 4], flag, noise)
    a = intercept(g, n, rate)
    pr = expit(a + g)
    hidden = np.isfinite(x) & (u < pr)
    assert abs(np.nanmean(pr[:n, -3:]) - rate / 100.0) < 1e-10 and not np.any(
        hidden & ~np.isfinite(x)
    )
    return hidden, a, pr


def suffix(log_odds, k):
    n = len(log_odds)
    z = np.full((n + 1, k + 1), -np.inf)
    z[:, 0] = 0.0
    for i in range(n - 1, -1, -1):
        end = min(n - i, k)
        z[i, 1 : end + 1] = np.logaddexp(
            z[i + 1, 1 : end + 1], log_odds[i] + z[i + 1, :end]
        )
    return z


def conditional(p, k, u):
    p = np.asarray(p, dtype=float)
    u = np.asarray(u, dtype=float)
    assert (
        p.shape == u.shape
        and p.ndim == 1
        and np.all((p >= 0) & (p <= 1))
        and np.all((u >= 0) & (u <= 1))
    )
    fixed = p == 1
    free = (p > 0) & (p < 1)
    out = fixed.copy()
    k = int(k) - int(fixed.sum())
    pp = p[free]
    uu = u[free]
    n = len(pp)
    assert 0 <= k <= n
    invert = k > n / 2
    if invert:
        pp = 1.0 - pp
        uu = 1.0 - uu
        k = n - k
    a = np.zeros(n, bool)
    if k:
        log_odds = np.log(pp) - np.log1p(-pp)
        z = suffix(log_odds, k)
        r = k
        for i in range(n):
            if not r:
                break
            if r == n - i:
                a[i:] = True
                break
            prob = min(1.0, np.exp(log_odds[i] + z[i + 1, r - 1] - z[i, r]))
            if uu[i] < prob:
                a[i] = True
                r -= 1
    assert a.sum() == k
    out[free] = ~a if invert else a
    return out


def panel_masks(x, tt, s, n, seed, rate):
    original, intercept, p = generate(x, tt, s, np.zeros(len(s)), n, seed, rate, False)
    rng = np.random.default_rng(seed)
    rng.normal(scale=0.24, size=x.shape)
    u = rng.random(x.shape)
    support = np.isfinite(x)
    assert np.array_equal(original, support & (u < p))
    full = original.copy()
    for part, (a, b) in enumerate(((0, n), (n, len(x)))):
        for v in range(x.shape[1]):
            ids = a + np.flatnonzero(support[a:b, v, :2].all(1))
            if not len(ids):
                continue
            gen = np.random.default_rng(np.random.SeedSequence([seed, 44107, part, v]))
            ids = gen.permutation(ids)
            full[ids, v, 1] = conditional(
                p[ids, v, 1], original[ids, v, 1].sum(), u[ids, v, 0]
            )
        assert np.array_equal(original[a:b].sum(0), full[a:b].sum(0))
    assert np.array_equal(full[:, :, [0, 2]], original[:, :, [0, 2]])
    assert not np.any(full & ~support) and np.array_equal(
        full[:, :, 1][~support[:, :, 0]], original[:, :, 1][~support[:, :, 0]]
    )
    return {"original": original, "coordered": full}, intercept, p


def strata_ids(mask, static):
    flags = static[:, [3, 4]]
    assert np.isin(flags, [0, 1]).all()
    return (flags @ [4, 2]).astype(int) + mask[:, -1, 2]


def pattern_counts(mask, strata):
    patterns = mask[:, -1].astype(int) @ [1, 2, 4]
    return np.bincount(strata * 8 + patterns, minlength=64).reshape(8, 8)


def allocate(original, static, n, seed):
    scheduled = original.copy()
    group = strata_ids(original, static)
    selected = np.zeros(len(static), bool)
    for part, (start, end) in enumerate(((0, n), (n, len(static)))):
        for g in range(8):
            ix = start + np.flatnonzero(group[start:end] == g)
            rng = np.random.default_rng(np.random.SeedSequence([seed, 790919, part, g]))
            k = (len(ix) + int(rng.integers(2))) // 2
            roster = rng.permutation(ix)[:k]
            selected[roster] = True
            scheduled[roster, -1, :2] = original[rng.permutation(roster), -1, :2]
        sl = slice(start, end)
        assert np.array_equal(
            pattern_counts(original[sl], group[sl]),
            pattern_counts(scheduled[sl], group[sl]),
        )
    assert np.array_equal(scheduled[:, :-1], original[:, :-1])
    assert np.array_equal(scheduled[:, :, 2], original[:, :, 2])
    assert np.array_equal(original[~selected], scheduled[~selected])
    return scheduled, selected


def mask_laboratories(history, times, static, n_train, seed, percentage):
    """Return the artificial mask; inputs contain training subjects followed by test subjects."""
    ref = np.loadtxt(
        Path(__file__).with_name("reference_schedule.csv"), delimiter=",", skiprows=1
    )
    if not np.isfinite(history[:, -1]).all():
        raise ValueError("The study requires a measured index laboratory panel.")
    x, tt = transfer(history, times, n_train, (ref[:, 1:4], ref[:, 4:7]))
    mm, _, _ = panel_masks(x, tt, static, n_train, seed, percentage)
    return allocate(mm["coordered"], static, n_train, seed)[0]
