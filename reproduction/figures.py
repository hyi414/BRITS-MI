"""Redraw the three BRITS-MI result figures from the archived estimates and predictions."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, NullLocator
from scipy.stats import t
from sklearn.metrics import (
    roc_curve,
    precision_recall_curve,
    roc_auc_score,
    average_precision_score,
)

D = Path(__file__).resolve().parent
FIG = D / "output"
DATA = D / "data"
RATES = np.array([20, 40, 60])
mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.1,
        "axes.linewidth": 0.54,
        "axes.labelsize": 9.3,
        "xtick.labelsize": 8.6,
        "ytick.labelsize": 8.6,
        "pdf.fonttype": 42,
        "axes.unicode_minus": False,
        "savefig.facecolor": "white",
    }
)
ST = {
    "BRITS-MI": ("#0072B2", "^", "-"),
    "MICE": ("#00865D", "D", (0, (6, 3))),
    "missForest": ("#C65300", "*", (0, (4, 2))),
    "Mean imputation": ("#77519C", "+", (0, (4, 2, 1, 2))),
    "Complete case": ("#666666", "s", (0, (2.5, 2.6))),
    "Full-data fusion": ("#303B49", "o", (0, (8, 2, 1, 2))),
    "Image only": ("#AA5285", "x", (0, (1, 2))),
}
ST["MICE-PMM"] = ST["MICE"]


def display_number(value):
    return f"{value:.3f}".rstrip("0").rstrip(".")


def line(m):
    c, mk, ls = ST[m]
    return dict(
        color=c,
        marker=mk,
        ls=ls,
        lw=1.5 if m == "BRITS-MI" else 1.15,
        ms={"*": 7.8, "+": 6.8}.get(mk, 4.8),
        mew=0.85,
    )


def legend(fig, ms, y=0.015, eligible=False):
    hs = [Line2D([], [], color="none", label="Methods:")] + [
        Line2D(
            [],
            [],
            **line(m),
            label="Complete case (C–E)" if eligible and m == "Complete case" else m,
        )
        for m in ms
    ]
    fig.legend(
        handles=hs,
        ncol=len(hs),
        loc="lower center",
        bbox_to_anchor=(0.51, y),
        frameon=False,
        handlelength=2,
        handletextpad=0.37,
        columnspacing=0.86,
        fontsize=8.8,
        borderaxespad=0,
    )


def panel(ax, letter, title):
    ax.add_patch(
        Rectangle(
            (0, 1),
            1,
            0.148,
            transform=ax.transAxes,
            facecolor="#f1f1f1",
            edgecolor="#a5a5a5",
            linewidth=0.5,
            clip_on=False,
            zorder=6,
        )
    )
    ax.text(
        0.028,
        1.072,
        letter,
        transform=ax.transAxes,
        weight="bold",
        ha="left",
        va="center",
        fontsize=10,
        zorder=7,
    )
    ax.text(
        0.53,
        1.072,
        title,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=9.7,
        zorder=7,
    )
    ax.grid(axis="y", color="#dddddd", lw=0.55)
    ax.set_axisbelow(True)
    ax.tick_params(length=3, pad=2.3)
    for s in ax.spines.values():
        s.set_color("#717171")


def table(ax, labels, rows, locs=None):
    ax.set_axis_off()
    xs = locs or np.linspace(0.03, 0.96, len(labels))
    n = len(rows) + 1
    for i, row in enumerate([labels] + rows):
        yy = 0.93 - (i + 0.58) * 0.89 / n
        for j, (x, s) in enumerate(zip(xs, row)):
            ax.text(
                x,
                yy,
                s,
                transform=ax.transAxes,
                fontsize=8.2,
                ha="left" if j == 0 else "right",
                va="center",
                weight="semibold" if i == 0 else "regular",
            )
    ax.hlines(
        [0.94, 0.94 - 0.89 / n, 0.03],
        0.02,
        0.98,
        transform=ax.transAxes,
        color="#454545",
        lw=[0.72, 0.42, 0.72],
    )


def save(fig, name):
    fig.savefig(
        FIG
        / (
            {
                "clinical_mnar": "figure2",
                "clinical_image_fusion": "figure3",
                "te_masking": "figure4",
            }[name]
            + ".pdf"
        )
    )
    plt.close(fig)


def trends(te=False, data=None):
    if te:
        ms = ["BRITS-MI", "MICE-PMM", "missForest", "Complete case"]
        panels = [
            ("auroc", "Stage discrimination", "Macro AUROC"),
            (
                "empirical_consistency",
                "Empirical consistency",
                "Empirical SD / average SE",
            ),
            ("relative_bias", "Mean absolute relative bias", "Relative bias (%)"),
            ("coefficient_mse", "Coefficient MSE", "Coefficient MSE"),
            ("coverage_probability", "Coverage probability", "Coverage probability"),
            ("nrmse", "Cell imputation accuracy", "Index-cell NRMSE"),
        ]
    else:
        ms = ["BRITS-MI", "MICE", "missForest", "Mean imputation", "Complete case"]
        panels = [
            ("relative_bias", "Mean absolute relative bias", "Relative bias (%)"),
            ("mse", "Coefficient MSE", "Coefficient MSE"),
            ("coverage", "Coverage probability", "Coverage probability"),
            (
                "bias_eliminated_coverage",
                "Bias-eliminated coverage probability",
                "Coverage probability",
            ),
            ("cell_error", "Cell imputation accuracy", "Missing-cell RMSE"),
            (
                "trajectory_error",
                "Trajectory-summary imputation accuracy",
                "Trajectory-summary RMSE",
            ),
            (
                "empirical_consistency",
                "Empirical consistency",
                "Empirical SD / average SE",
            ),
        ]
    dat = pd.read_csv(DATA / "te.csv", float_precision="round_trip") if te else data
    fig, axes = plt.subplots(3 if te else 4, 2, figsize=(8, 6.48 if te else 8.1))
    fig.subplots_adjust(
        left=0.085,
        right=0.987,
        top=0.95,
        bottom=0.151 if te else 0.118,
        wspace=0.30,
        hspace=0.59,
    )
    for k, (key, title, ylab) in enumerate(panels):
        ax = axes.flat[k]
        shown = [
            m for m in ms if not (te and m == "Complete case" and k not in (2, 3, 4))
        ]
        if key in ("coefficient_mse", "mse") or te and key == "relative_bias":
            ax.set_yscale("log")
            ticks = (
                ([0.1, 0.3, 1, 3, 10, 30, 100] if te else [0.06, 0.1, 0.3, 1, 3, 10])
                if key != "relative_bias"
                else [5, 10, 30, 100, 300]
            )
            ax.yaxis.set_minor_locator(NullLocator())
            ax.set_yticks(ticks)
            ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
            ylab += " (log scale)"
        if "coverage" in key or key == "empirical_consistency":
            ax.axhline(
                1 if key == "empirical_consistency" else 0.95,
                linewidth=0.85,
                ls=(0, (4, 3)),
                color="#252525",
                zorder=1.6,
            )
        for j, m in enumerate(shown):
            q = (
                dat[(dat.method == m) & (dat.metric == key)]
                .set_index("pct")
                .reindex(RATES)
            )
            if q["mean"].isna().all():
                continue
            x = RATES + (j - (len(shown) - 1) / 2) * 1.32
            ax.plot(x, q["mean"], **line(m), zorder=4)
            ax.vlines(x, q.low, q.high, color=ST[m][0], lw=0.85, zorder=3)
            ax.plot(x, q.low, "_", c=ST[m][0], ms=4, zorder=3)
            ax.plot(x, q.high, "_", c=ST[m][0], ms=4, zorder=3)
            for row in q.dropna(subset=["mean"]).itertuples():
                assert (
                    np.isfinite([row.mean, row.low, row.high]).all()
                    and row.low <= row.high
                )
        if "coverage" in key:
            ticks = (
                [0.65, 0.75, 0.85, 0.95, 1.0] if te else [0.80, 0.85, 0.90, 0.95, 1.0]
            )
            ax.set_yticks(ticks)
            ax.set_ylim((0.61 if te else 0.783), 1.012)
        if te and key == "relative_bias":
            ax.set_ylim(3.8, 345)
        if te and key == "coefficient_mse":
            ax.set_ylim(0.12, 151)
        if key == "empirical_consistency" and not te:
            ax.set_yticks([0.4, 0.7, 1.0, 1.3])
        ax.yaxis.set_major_formatter(
            FuncFormatter(lambda value, _: display_number(value))
        )
        ax.set(
            xlim=(15, 65), xticks=RATES, xticklabels=["20%", "40%", "60%"], ylabel=ylab
        )
        panel(ax, chr(65 + k), title)
    if not te:
        axes.flat[-1].remove()
        a = axes.flat[6]
        p = a.get_position()
        a.set_position([(0.085 + 0.987 - p.width) / 2, p.y0, p.width, p.height])
    fig.text(
        0.53,
        0.079 if te else 0.073,
        "Target missing percentage",
        ha="center",
        fontsize=9.6,
    )
    legend(fig, ms, 0.021 if te else 0.039, eligible=te)
    if not te:
        fig.text(
            0.51,
            0.016,
            "Complete case at 40% and 60%: Not converged (0/200 estimable fits at each).",
            ha="center",
            va="center",
            color="#484848",
            fontsize=8.6,
        )
    save(fig, "te_masking" if te else "clinical_mnar")


def fusion_data():
    cols = ["prob_f0_f1", "prob_f2", "prob_f3_f4"]
    data = pd.read_csv(DATA / "fusion_metrics.csv", float_precision="round_trip")
    pred = pd.read_csv(DATA / "fusion_predictions.csv", float_precision="round_trip")
    ms = ["BRITS-MI", "missForest", "Mean imputation", "Full-data fusion", "Image only"]
    curvegrid = np.linspace(0, 1, 301)
    payload = {}
    for j, m in enumerate(ms):
        p = pred[pred.method == m]
        yy = np.eye(3)[p.truth.astype(int)]
        pp = p[cols].to_numpy()
        q = data[data.method == m].sort_values("seed")
        assert np.array_equal(q.seed, range(975000, 975500))
        np.testing.assert_allclose(
            [
                roc_auc_score(p.truth, pp, multi_class="ovr"),
                average_precision_score(yy, pp),
            ],
            q[q.seed == 975102][["auroc", "auprc"]].values[0],
            atol=1e-6,
        )
        a = []
        b = []
        for i in range(3):
            f, s, _ = roc_curve(yy[:, i], pp[:, i])
            a.append(np.interp(curvegrid, f, s))
            prec, rec, _ = precision_recall_curve(yy[:, i], pp[:, i])
            b.append(np.interp(curvegrid, rec[::-1], prec[::-1]))
        payload[m] = {
            "curves": [np.mean(y, axis=0).tolist() for y in (a, b)],
            "intervals": [],
            "mean_auc": [float(q.auroc.mean()), float(q.auprc.mean())],
            "auroc_ci": list(
                t.interval(0.95, len(q) - 1, loc=q.auroc.mean(), scale=q.auroc.sem())
            ),
        }
        if j < 3:
            for metric in ["log_loss", "summary_mse"]:
                v = q[metric] if metric == "log_loss" else np.sqrt(q[metric])
                err = t.ppf(0.975, 499) * v.std() / np.sqrt(500)
                payload[m]["intervals"].append([float(v.mean()), float(err)])
    return payload


def fusion():
    payload = fusion_data()
    ms = list(payload)
    fig = plt.figure(figsize=(8, 7.5))
    gs = fig.add_gridspec(
        3,
        2,
        left=0.085,
        right=0.987,
        top=0.953,
        bottom=0.105,
        wspace=0.30,
        hspace=0.55,
        height_ratios=[1, 1, 0.83],
    )
    axes = [fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2)]
    rows = []
    for j, (m, r) in enumerate(payload.items()):
        for ax, y in zip(axes[:2], r["curves"]):
            ax.plot(np.linspace(0, 1, len(y)), y, markevery=(j * 11 + 5, 81), **line(m))
        for ax, (mean, err) in zip(axes[2:], r["intervals"]):
            ax.errorbar(
                j,
                mean,
                yerr=err,
                fmt=ST[m][1],
                color=ST[m][0],
                ms=line(m)["ms"],
                lw=1,
                capsize=3,
            )
        lo, hi = r["auroc_ci"]
        auc, ap = r["mean_auc"]
        rows.append(
            [
                m,
                f"{display_number(auc)} ({display_number(lo)}–{display_number(hi)})",
                display_number(ap),
            ]
        )
    for i, ax in enumerate(axes):
        panel(
            ax,
            chr(65 + i),
            [
                "Stage discrimination",
                "Precision–recall performance",
                "Stage-probability error",
                "Trajectory-summary imputation accuracy",
            ][i],
        )
        ax.set_ylabel(
            [
                "Sensitivity",
                "Precision",
                "Multiclass log loss",
                "Trajectory-summary RMSE",
            ][i]
        )
        if i < 2:
            ax.set(
                xlim=(0, 1),
                ylim=(0, 1.025),
                xlabel=("False-positive rate", "Recall")[i],
            )
        else:
            ax.set(
                xlim=(-0.38, 2.38),
                xticks=range(3),
                xticklabels=["BRITS-MI", "missForest", "Mean"],
            )
        ax.yaxis.set_major_formatter(
            FuncFormatter(lambda value, _: display_number(value))
        )
        if i < 2:
            ax.xaxis.set_major_formatter(
                FuncFormatter(lambda value, _: display_number(value))
            )
    axes[0].plot([0, 1], [0, 1], color="#696969", ls=(0, (4, 3)), lw=0.75, zorder=0)
    ax = fig.add_subplot(gs[2, :])
    table(
        ax, ["Method", "Macro AUROC (95% CI)", "Macro AUPRC"], rows, [0.09, 0.65, 0.90]
    )
    ax.set_title("Mean discrimination across 500 datasets", fontsize=9.5, pad=2)
    legend(fig, ms, 0.025)
    save(fig, "clinical_image_fusion")
