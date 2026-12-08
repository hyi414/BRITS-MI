#!/usr/bin/env python3
from __future__ import annotations

import argparse

import numpy as np
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


from longitudinal_sim.metrics import (
    classification_metrics,
    summarize_imputation,
    summary_mse,
)


def image_features(image: np.ndarray) -> np.ndarray:
    """Deterministic ultrasound feature extractor for fast repeated simulations."""
    x = image[:, 0].astype(float) if image.ndim == 4 else image.astype(float)
    n, h, w = x.shape
    q = np.quantile(x.reshape(n, -1), [0.10, 0.25, 0.50, 0.75, 0.90], axis=1).T
    gy, gx = np.gradient(x, axis=(1, 2))
    grad = np.sqrt(gx**2 + gy**2)
    yy, xx = np.ogrid[:h, :w]
    rr = np.sqrt((yy - (h - 1) / 2) ** 2 + (xx - (w - 1) / 2) ** 2)
    center = rr <= np.quantile(rr, 0.35)
    ring = (rr > np.quantile(rr, 0.35)) & (rr <= np.quantile(rr, 0.70))
    outer = rr > np.quantile(rr, 0.70)
    row_profile = x.mean(axis=2)
    col_profile = x.mean(axis=1)
    feats = [
        x.reshape(n, -1).mean(axis=1),
        x.reshape(n, -1).std(axis=1),
        grad.reshape(n, -1).mean(axis=1),
        grad.reshape(n, -1).std(axis=1),
        x[:, center].mean(axis=1),
        x[:, ring].mean(axis=1),
        x[:, outer].mean(axis=1),
        x[:, center].mean(axis=1) - x[:, outer].mean(axis=1),
        row_profile.std(axis=1),
        col_profile.std(axis=1),
        row_profile[:, : h // 2].mean(axis=1) - row_profile[:, h // 2 :].mean(axis=1),
        col_profile[:, : w // 2].mean(axis=1) - col_profile[:, w // 2 :].mean(axis=1),
    ]
    return np.column_stack(feats + [q])


def trajectory_motif_features(seq: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    rows = []
    for i in range(seq.shape[0]):
        length = int(lengths[i])
        y = seq[i, :length]
        diffs = (
            np.diff(y, axis=0)
            if length > 1
            else np.zeros((1, y.shape[1]), dtype=np.float32)
        )
        late_idx = max(1, int(0.6 * length))
        early_idx = max(1, int(0.35 * length))
        early = y[:early_idx]
        late = y[late_idx:]
        curv = (
            np.diff(y, n=2, axis=0)
            if length > 2
            else np.zeros((1, y.shape[1]), dtype=np.float32)
        )
        centered = y - y.mean(axis=0, keepdims=True)
        centered_diffs = (
            np.diff(centered, axis=0)
            if length > 1
            else np.zeros((1, y.shape[1]), dtype=np.float32)
        )
        centered_curv = (
            np.diff(centered, n=2, axis=0)
            if length > 2
            else np.zeros((1, y.shape[1]), dtype=np.float32)
        )
        phase_02 = np.mean(np.sign(diffs[:, 0]) != np.sign(diffs[:, 2]))
        phase_12 = np.mean(np.sign(diffs[:, 1]) != np.sign(diffs[:, 2]))
        rows.append(
            [
                float(y[:, 0].mean()),
                float(y[:, 1].mean()),
                float(y[:, 2].mean()),
                float(late[:, 0].mean() - early[:, 0].mean()),
                float(late[:, 1].mean() - early[:, 1].mean()),
                float(late[:, 2].mean() - early[:, 2].mean()),
                float(np.mean(np.abs(diffs[:, 0]))),
                float(np.mean(np.abs(diffs[:, 1]))),
                float(np.mean(np.abs(diffs[:, 2]))),
                float(np.mean(np.abs(curv[:, 0]))),
                float(np.mean(np.abs(curv[:, 1]))),
                float(np.mean(np.abs(curv[:, 2]))),
                float(np.std(diffs[:, 0] - diffs[:, 2])),
                float(np.std(diffs[:, 1])),
                float(np.mean(np.maximum(diffs[max(0, late_idx - 1) :, 1], 0.0))),
                float(np.mean(np.maximum(y[:, 0] - 0.55 * y[:, 2], 0.0))),
                float(np.mean(np.maximum(y[:, 1] - 0.30 * y[:, 2], 0.0))),
                float(np.mean(np.maximum(0.70 * y[:, 0] - y[:, 2], 0.0))),
                float(np.std(y[:, 0] - y[:, 1])),
                float(np.std(y[:, 0] - y[:, 2])),
                float(phase_02),
                float(phase_12),
                float(y[-1, 0] - y[0, 0]),
                float(y[-1, 2] - y[0, 2]),
                float(np.mean(np.abs(centered_diffs[:, 0]))),
                float(np.mean(np.abs(centered_diffs[:, 1]))),
                float(np.mean(np.abs(centered_diffs[:, 2]))),
                float(np.mean(np.abs(centered_curv[:, 0]))),
                float(np.mean(np.abs(centered_curv[:, 1]))),
                float(np.mean(np.abs(centered_curv[:, 2]))),
                float(
                    np.mean(
                        np.abs(
                            centered[late_idx:].mean(axis=0)
                            - centered[:early_idx].mean(axis=0)
                        )
                    )
                ),
                float(np.std(centered[:, 0] - centered[:, 2])),
                float(np.std(centered[:, 1])),
                float(
                    np.mean(np.maximum(centered_diffs[max(0, late_idx - 1) :, 1], 0.0))
                ),
            ]
        )
    return np.asarray(rows, dtype=float)


def _mean_fill_matrix(
    y_obs: np.ndarray, mask: np.ndarray, train_idx: np.ndarray
) -> np.ndarray:
    flat = y_obs.reshape(y_obs.shape[0], -1).copy()
    flat_mask = mask.reshape(mask.shape[0], -1).astype(bool)
    for j in range(flat.shape[1]):
        vals = flat[train_idx, j][flat_mask[train_idx, j]]
        fill = float(vals.mean()) if vals.size else 0.0
        flat[~flat_mask[:, j], j] = fill
    return flat


def _supervised_cell_impute(
    data,
    train_idx: np.ndarray,
    img_feat: np.ndarray,
    image_probs: np.ndarray | None,
    random_state: int,
    prototype_alpha: float = 0.0,
    prototype_power: float = 1.0,
    use_image_features: bool = True,
) -> np.ndarray:
    y_obs = data.y_obs
    mask = data.mask.astype(bool)
    n, t, p = y_obs.shape
    flat = _mean_fill_matrix(y_obs, mask, train_idx)
    flat_mask = mask.reshape(n, -1).astype(float)
    # Visit intervals and masks encode the measurement schedule.
    base_parts = [
        flat,
        flat_mask,
        data.static,
        data.x.reshape(n, -1),
        data.x_mask.reshape(n, -1),
        data.times,
        data.deltas,
        data.lengths.reshape(-1, 1),
    ]
    if use_image_features:
        base_parts.append(img_feat)
    stage_context = image_probs
    if stage_context is not None:
        base_parts.append(stage_context)
    base_x = np.column_stack(base_parts)
    out = flat.copy()
    class_proto = None
    if image_probs is not None and prototype_alpha > 0:
        probs = np.clip(image_probs.astype(float), 1e-6, 1.0)
        probs = probs**prototype_power
        probs = probs / probs.sum(axis=1, keepdims=True)
        class_means = np.zeros((probs.shape[1], flat.shape[1]), dtype=float)
        global_means = np.asarray(
            [
                flat[train_idx, j][flat_mask[train_idx, j].astype(bool)].mean()
                for j in range(flat.shape[1])
            ]
        )
        global_means = np.where(np.isfinite(global_means), global_means, 0.0)
        for c in range(probs.shape[1]):
            class_idx = train_idx[data.labels[train_idx] == c]
            for j in range(flat.shape[1]):
                observed_class = class_idx[mask.reshape(n, -1)[class_idx, j]]
                if len(observed_class) >= 8:
                    class_means[c, j] = float(
                        y_obs.reshape(n, -1)[observed_class, j].mean()
                    )
                else:
                    class_means[c, j] = global_means[j]
        class_proto = probs @ class_means

    model_kwargs = dict(
        n_estimators=180,
        max_depth=13,
        min_samples_leaf=4,
        max_features=0.8,
        random_state=random_state,
        n_jobs=1,
    )
    for j in range(flat.shape[1]):
        observed_train = train_idx[mask.reshape(n, -1)[train_idx, j]]
        missing = ~mask.reshape(n, -1)[:, j]
        if len(observed_train) < 30 or not missing.any():
            continue
        x_train = np.delete(base_x[observed_train], j, axis=1)
        x_all = np.delete(base_x, j, axis=1)
        y_train = y_obs.reshape(n, -1)[observed_train, j]
        reg = ExtraTreesRegressor(**model_kwargs)
        reg.fit(x_train, y_train)
        pred = reg.predict(x_all[missing])
        if class_proto is not None:
            pred = (1.0 - prototype_alpha) * pred + prototype_alpha * class_proto[
                missing, j
            ]
        out[missing, j] = pred
    return np.where(mask.reshape(n, -1), y_obs.reshape(n, -1), out).reshape(y_obs.shape)


def _classifier_probs(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    classifier: str = "logistic",
    random_state: int = 0,
) -> np.ndarray:
    if classifier == "extra_trees":
        clf = make_pipeline(
            SimpleImputer(strategy="median"),
            ExtraTreesClassifier(
                n_estimators=180,
                max_depth=8,
                min_samples_leaf=8,
                class_weight="balanced",
                random_state=random_state,
                n_jobs=1,
            ),
        )
    else:
        clf = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(max_iter=600, class_weight="balanced", solver="lbfgs"),
        )
    clf.fit(x_train, y_train)
    return clf.predict_proba(x_test)


def _evaluate_method(
    data,
    completed: np.ndarray | None,
    img_feat: np.ndarray,
    image_probs: np.ndarray | None,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    method: str,
    args: argparse.Namespace,
) -> dict[str, float]:
    image_part = (
        img_feat
        if not args.include_image_probs_in_fusion
        else np.column_stack([img_feat, image_probs])
    )
    if completed is None:
        x = image_part
    else:
        x = np.column_stack(
            [trajectory_motif_features(completed, data.lengths), image_part]
        )
    classifier = args.downstream_classifier
    if method == "brits_joint_loss" and args.brits_downstream_classifier != "same":
        classifier = args.brits_downstream_classifier
    probs = _classifier_probs(
        x[train_idx],
        data.labels[train_idx],
        x[test_idx],
        classifier=classifier,
        random_state=int(train_idx[0]) + len(test_idx),
    )
    metrics = classification_metrics(data.labels[test_idx], probs)
    metrics["n_test"] = float(len(test_idx))
    if completed is None:
        metrics["imputation_rmse"] = np.nan
        metrics["summary_mse"] = np.nan
    else:
        valid_visit = (
            np.arange(data.y_true.shape[1])[None, :, None] < data.lengths[:, None, None]
        )
        missing_test = (data.mask[test_idx] == 0) & valid_visit[test_idx]
        imp = summarize_imputation(
            data.y_true[test_idx], completed[test_idx], missing_test
        )
        metrics["imputation_rmse"] = imp["rmse"]
        metrics["summary_mse"] = summary_mse(
            data.y_true[test_idx],
            completed[test_idx],
            data.times[test_idx],
            data.lengths[test_idx],
        )
    return metrics
