"""Joint conditional laboratory distribution and observed-data stage likelihood."""

from brits_mi import RecurrentBRITSMI, RecurrentConfig
import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtri, gammaincinv
from scipy.stats import qmc
import torch


def history(v, t):
    h = v[:, :-1]
    m = np.isfinite(h)
    idx = np.arange(h.shape[1])[None, :, None]
    last = np.where(m, idx, -1).max(axis=1)
    rows = np.arange(len(v))[:, None]
    cols = np.arange(3)[None, :]
    hs = h[rows, np.maximum(last, 0), cols]
    gap = t[:, -1, None] - t[rows, np.maximum(last, 0)]
    return (
        np.where(last >= 0, hs, np.nan),
        np.where(last >= 0, gap, 0.0),
        m.mean(axis=1),
        np.isfinite(v[:, -1]).astype(float),
    )


def index_features(x, times, static, lengths=None):
    return torch.cat([x[:, -1, :], static], dim=1)


DF = 7
RIDGE = 2.0


def patterns(v):
    mask = np.isfinite(v)
    code = mask.astype(int) @ np.array([1, 2, 4])
    return [
        (
            np.flatnonzero(code == k),
            np.flatnonzero((k >> np.arange(3)) & 1),
            np.flatnonzero(~((k >> np.arange(3)) & 1).astype(bool)),
        )
        for k in range(8)
        if (code == k).any()
    ]


def cond(v, mu, cov, rows, obs, missing):
    if not len(obs):
        return (
            mu[rows][:, missing].copy(),
            cov[np.ix_(missing, missing)],
            np.zeros(len(rows)),
        )
    delta = v[np.ix_(rows, obs)] - mu[np.ix_(rows, obs)]
    inv_delta = np.linalg.solve(cov[np.ix_(obs, obs)], delta.T).T
    cm = mu[np.ix_(rows, missing)] + inv_delta @ cov[np.ix_(obs, missing)]
    cc = cov[np.ix_(missing, missing)] - cov[np.ix_(missing, obs)] @ np.linalg.solve(
        cov[np.ix_(obs, obs)], cov[np.ix_(obs, missing)]
    )
    return cm, (cc + cc.T) / 2, (delta * inv_delta).sum(axis=1)


def fit_labs(x, W, weight):
    use = np.isfinite(x).any(1)
    v = x[use]
    w = W[use]
    wt = weight[use]
    n, p = w.shape
    assert n > p and (np.isfinite(v).sum(0) > 10).all()
    b = np.zeros((p, 3))
    for j in range(3):
        take = np.isfinite(v[:, j])
        b[0, j] = np.average(v[take, j], weights=wt[take])
    cov = np.eye(3)
    groups = patterns(v)
    keep = np.ones((p, 3), bool)
    keep[-3:, :] = ~np.eye(3, dtype=bool)
    ii = np.flatnonzero(keep.ravel())
    penalty = np.repeat(np.r_[0.0, np.full(p - 1, RIDGE)], 3)
    for step in range(1, 2401):
        mu = w @ b
        z = v.copy()
        u = np.empty(n)
        offset = np.zeros((3, 3))
        for rows, obs, miss in groups:
            cm, cc, md = cond(v, mu, cov, rows, obs, miss)
            z[np.ix_(rows, miss)] = cm
            u[rows] = (DF + len(obs)) / (DF + md)
            if len(miss):
                offset[np.ix_(miss, miss)] += wt[rows].sum() * cc
        h = w.T * (wt * u)
        gram = h @ w
        prec = np.linalg.inv(cov)
        lhs = np.kron(gram, prec) + np.diag(penalty)
        rhs = (h @ z @ prec).ravel()
        newb = np.zeros_like(b)
        newb.ravel()[ii] = np.linalg.solve(lhs[np.ix_(ii, ii)], rhs[ii])
        err = z - w @ newb
        nc = (err.T @ ((wt * u)[:, None] * err) + offset + np.eye(3)) / (wt.sum() + 1)
        nc = (nc + nc.T) / 2
        diff = max(
            abs(newb - b).max() / (1 + abs(b).max()),
            abs(nc - cov).max() / (1 + abs(cov).max()),
        )
        b, cov = newb, nc
        if diff < 0.0003:
            break
    if diff >= 0.0003:
        raise ArithmeticError(f"laboratory EM tolerance not met: {diff:.6g}")
    eig = np.linalg.eigvalsh(cov)
    assert eig[0] > 0 and np.isfinite(b).all()
    return (
        b,
        cov,
        dict(iterations=step, last_change=float(diff), min_eigenvalue=float(eig.min())),
    )


def recurrent_context(v, vis, t, s, n, seed):
    cfg = RecurrentConfig(
        epochs=40,
        patience=15,
        bootstrap_members=3,
        residual_mode="correlated",
        downstream_weight=0.0,
        seed=seed,
    )
    placeholder = np.arange(n) % 3
    fit = RecurrentBRITSMI(cfg, task="prediction", feature_function=index_features).fit(
        v[:n], vis[:n], t[:n], s[:n], placeholder
    )
    vv = v.copy()
    mm = vis.copy()
    vv[:, -1] = np.nan
    mm[:, -1] = False
    ts, lens = fit._padded_times(t, v.shape, None)
    ar = fit._prepare(vv, mm, ts, s, np.zeros((len(s), 0)), None, lens)
    with torch.no_grad():
        h = [m(*ar)[0][:, -1].numpy() * fit.sd_ + fit.mean_ for m in fit.models_]
    last, gap, count, index_mask = history(v, t)
    both = np.isfinite(v[:, :-1, :2]).all(-1)
    where = np.where(both, np.arange(both.shape[1]), -1).max(1)
    r = np.arange(len(v))
    pair = v[r, np.maximum(where, 0), :2]
    pair = np.where(
        (where >= 0)[:, None], np.c_[pair.mean(1), pair[:, 0] - pair[:, 1]], np.nan
    )
    common = np.c_[s, last, gap, count, pair, (where >= 0).astype(float)]

    def prep(mi):
        raw = np.c_[common, mi, index_mask]
        mu = np.nanmean(raw[:n], 0)
        sd = np.nanstd(raw[:n], 0).clip(0.1)
        assert np.isfinite(mu).all()
        return np.c_[np.ones(len(v)), np.nan_to_num((raw - mu) / sd)]

    return [prep(hi) for hi in h]


def propose(v, W, b, cov, nq, seed):
    assert nq > 1 and not (nq & (nq - 1))
    n = len(v)
    mu = W @ b
    rng = np.random.default_rng(seed)
    ans = np.broadcast_to(v[:, None, :], (n, nq, 3)).copy()
    for rows, obs, miss in patterns(v):
        k = len(miss)
        if not k:
            continue
        cm, cc, md = cond(v, mu, cov, rows, obs, miss)
        df = DF + len(obs)
        L = np.linalg.cholesky(cc)
        scale = np.sqrt((DF + md) / df)
        unif = qmc.Sobol(
            k + 1, scramble=True, seed=int(rng.integers(2**31 - 1))
        ).random_base2(int(np.log2(nq)))
        for ix in range(0, len(rows), 300):
            rr = rows[ix : ix + 300]
            u = (unif[None] + rng.random((len(rr), 1, k + 1))) % 1
            u = np.clip(u, 1e-10, 1 - 1e-10)
            normal = ndtri(u[:, :, :k])
            chi = 2 * gammaincinv(df / 2, u[:, :, k])
            st = (normal @ L.T) * (scale[ix : ix + len(rr), None] * np.sqrt(df / chi))[
                :, :, None
            ]
            ans[
                rr[:, None, None], np.arange(nq)[None, :, None], miss[None, None, :]
            ] = cm[ix : ix + len(rr), None, :] + st
    assert np.isfinite(ans).all()
    return np.ascontiguousarray(ans)


def probs(theta, lab, s):
    coeff = theta.reshape(10, 2)
    a = lab @ coeff[:3] + (s @ coeff[3:])[..., None, :]
    mx = np.maximum(a.max(axis=-1, keepdims=True), 0.0)
    ex = np.exp(a - mx)
    zero = np.exp(-mx)
    return np.concatenate((zero, ex), axis=2) / (zero + ex.sum(axis=2, keepdims=True))


def likelihood(theta, lab, s, y, wt):
    pr = probs(theta, lab, s)
    r = np.arange(len(y))
    lik = pr[r, :, y]
    mass = np.maximum(lik.sum(1), 1e-290)
    u = lik / mass[:, None]
    pw = wt[:, None] * u
    resid = pr[:, :, 1:].copy()
    resid -= (y[:, None] == np.array([1, 2]))[:, None, :]
    resid *= pw[:, :, None]
    grad = np.r_[
        lab.reshape(-1, 3).T @ resid.reshape(-1, 2), s.T @ resid.sum(1)
    ].ravel()
    precision = np.repeat([*[1 / 16.0] * 3, 0.01, *[1 / 16.0] * 6], 2)
    val = -wt @ np.log(mass / lab.shape[1]) + 0.5 * (precision * theta) @ theta
    return val / wt.sum(), (grad + precision * theta) / wt.sum()


def stage(lab, s, y, wt, start):
    fit = minimize(
        likelihood,
        start,
        args=(lab, s, y, wt),
        method="L-BFGS-B",
        jac=True,
        options=dict(maxiter=180, ftol=1e-11, gtol=1e-5, maxcor=12),
    )
    g = float(abs(fit.jac).max())
    if not fit.success or g > 1e-4:
        raise ArithmeticError(f"stage optimizer {fit.message}, gradient {g:.7g}")
    return fit.x, g


def predict_stage(v, t, s, n, y, seed):
    """Impute training and test laboratories and predict the three test stage probabilities."""
    assert len(y) == n and np.array_equal(np.unique(y), np.arange(3))
    obs = np.isfinite(v)
    index = v[:, -1]
    mu = np.nanmean(index[:n], axis=0)
    sd = np.nanstd(index[:n], axis=0).clip(0.01)
    x = (index - mu) / sd
    st = np.c_[np.ones(len(s)), (s - s[:n].mean(0)) / s[:n].std(0).clip(0.01)]
    ctx = recurrent_context(v, obs, t, s, n, seed)
    rng = np.random.default_rng(seed + 149515)
    ds = []
    qs = []
    direct = []
    diag = []
    start = np.zeros(20)
    for j in range(10):
        member = int(rng.integers(len(ctx)))
        W = ctx[member]
        wt = rng.exponential(size=n)
        wt /= wt.mean()
        b, cov, em = fit_labs(x[:n], W[:n], wt)
        bank = propose(x[:n], W[:n], b, cov, 64, seed + 7015 + 313 * j)
        th, g = stage(bank, st[:n], y, wt, start)
        start = th
        original = probs(th, bank, st[:n]).mean(1)
        del bank
        a = propose(x[:n], W[:n], b, cov, 256, seed + 8091 + 313 * j)
        p = probs(th, a, st[:n])
        lik = p[np.arange(n), :, y]
        post = lik / lik.sum(1, keepdims=True)
        ess = 1 / (post**2).sum(1)
        ix = (rng.random(n)[:, None] > post.cumsum(1)).sum(1).clip(0, 255)
        d = a[np.arange(n), ix] * sd + mu
        d = np.where(obs[:n, -1], index[:n], d)
        ds.append(d)
        discrepancy = float(np.mean(abs(p.mean(1) - original)))
        del a, p, post
        q = propose(x[n:], W[n:], b, cov, 256, seed + 8258 + 313 * j)
        p = probs(th, q, st[n:]).mean(1)
        direct.append(p)
        qd = q[np.arange(len(p)), rng.integers(256, size=len(p))] * sd + mu
        qs.append(np.where(obs[n:, -1], index[n:], qd))
        diag.append(
            dict(
                **em,
                member=member,
                score_gradient=g,
                min_ess=float(ess.min()),
                p05_ess=float(np.quantile(ess, 0.05)),
                fraction_ess_below_10=float((ess < 10).mean()),
                integration_mae=discrepancy,
            )
        )
    for a, sl in [(ds, slice(None, n)), (qs, slice(n, None))]:
        known = obs[sl, -1]
        assert all(np.array_equal(z[known], index[sl][known]) for z in a)
    return ds, qs, np.mean(direct, axis=0), diag


def stage_terms(v, y):
    assert len(v) == len(y) and set(y) == {0, 1, 2}
    past = v[:, :-1, :2]
    pair = np.isfinite(past).all(axis=2)
    last = np.where(pair, np.arange(pair.shape[1]), -1).max(axis=1)
    ok = last >= 0
    z = np.zeros(len(y))
    delta = (
        past[np.flatnonzero(ok), last[ok], 0] - past[np.flatnonzero(ok), last[ok], 1]
    )
    assert len(delta) > 1
    z[ok] = (delta - delta.mean()) / max(delta.std(), 0.1)
    ind = (y[:, None] == np.array([1, 2])).astype(float)
    a = np.c_[ind, ind * z[:, None]]
    return (a - a.mean(0)) / a.std(0).clip(0.1)


def association_draws(contexts, v, y, seed, test_size=500):
    """Draw the three index laboratories conditional on observed stages for association analysis."""
    index = v[:, -1]
    seen = np.isfinite(index)
    mu, sd = np.nanmean(index, axis=0), np.nanstd(index, axis=0).clip(0.01)
    x = (index - mu) / sd
    new = stage_terms(v, y)
    designs = [np.c_[a[:, :-3], new, a[:, -3:]] for a in contexts]
    assert all(np.array_equal(a[:, -3:], b[:, -3:]) for a, b in zip(contexts, designs))
    rng = np.random.default_rng(seed + 149515)
    draws, iterations = [], []
    for j in range(10):
        W = designs[int(rng.integers(len(designs)))]
        weights = rng.exponential(size=len(y))
        b, cov, em = fit_labs(x, W, weights / weights.mean())
        a = propose(x, W, b, cov, 256, seed + 8091 + 313 * j)
        # Consume the test-cohort draws to preserve the matched random stream.
        ix = np.minimum((rng.random(len(y)) * 256).astype(int), 255)
        rng.integers(256, size=test_size)
        d = np.where(seen, index, a[np.arange(len(y)), ix] * sd + mu)
        assert np.array_equal(d[seen], index[seen]) and np.isfinite(d).all()
        draws.append(d)
        iterations.append(em["iterations"])
    assert np.any(np.var(draws, axis=0)[~seen] > 0)
    return draws, iterations
