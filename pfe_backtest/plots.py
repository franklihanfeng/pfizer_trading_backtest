"""Charts. Each function saves one PNG and returns its path."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from .metrics import drawdown  # noqa: E402

BLUE, ORANGE, GRAY, RED, GREEN = "#2a6fdb", "#e8833a", "#8a8f98", "#d64545", "#2e9e5b"


def _split_line(ax, split):
    ax.axvline(pd.Timestamp(split), color=GRAY, ls="--", lw=1)
    ax.text(pd.Timestamp(split), ax.get_ylim()[1], "  out-of-sample →", va="top", fontsize=8, color=GRAY)


def equity_chart(curves: dict[str, pd.Series], split, path, title):
    fig, ax = plt.subplots(figsize=(11, 4.5))
    colors = [BLUE, ORANGE, GREEN, RED, GRAY]
    for (label, r), c in zip(curves.items(), colors):
        ax.plot((1 + r).cumprod(), label=label, lw=1.4, color=c)
    ax.set_title(title)
    ax.set_ylabel("Growth of $1")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=9)
    _split_line(ax, split)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def drawdown_chart(returns: pd.Series, split, path, title):
    dd = drawdown(returns)
    fig, ax = plt.subplots(figsize=(11, 3))
    ax.fill_between(dd.index, dd.values, 0, color=RED, alpha=0.35)
    ax.set_title(title)
    ax.set_ylabel("Drawdown")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.grid(alpha=0.3)
    _split_line(ax, split)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def zscore_chart(diag: pd.DataFrame, entry_z, exit_z, split, path, title):
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(11, 8), sharex=True,
                                        gridspec_kw={"height_ratios": [2, 1, 1]})
    ax1.plot(diag["zscore"], lw=0.8, color=BLUE)
    for lvl, ls in [(entry_z, "--"), (-entry_z, "--"), (exit_z, ":"), (-exit_z, ":")]:
        ax1.axhline(lvl, color=GRAY, ls=ls, lw=0.8)
    hv = diag["high_vol_regime"].astype(bool)
    ax1.fill_between(diag.index, -6, 6, where=hv, color=ORANGE, alpha=0.12,
                     label="high-vol regime (no new entries)")
    ax1.set_ylim(-5, 5)
    ax1.set_ylabel("Spread z-score")
    ax1.set_title(title)
    ax1.legend(frameon=False, fontsize=8, loc="upper left")
    ax2.step(diag.index, diag["spread_position"] * diag["size"], color=GREEN, lw=0.9, where="post")
    ax2.set_ylabel("Position\n(gross, signed)")
    ax3.plot(diag["spread_vol"], color=RED, lw=0.9, label="spread vol (EWMA)")
    ax3.plot(diag["lead_vol"], color=GRAY, lw=0.8, label="PFE 20d vol")
    ax3.set_ylabel("Ann. vol")
    ax3.legend(frameon=False, fontsize=8, loc="upper left")
    for ax in (ax1, ax2, ax3):
        ax.grid(alpha=0.3)
        ax.axvline(pd.Timestamp(split), color=GRAY, ls="--", lw=1)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def heatmap(table: pd.DataFrame, path, title, fmt="{:.2f}"):
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    vmax = max(abs(table.min().min()), abs(table.max().max()), 1e-9)
    im = ax.imshow(table.values, cmap="RdYlGn", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(table.shape[1]), [str(c) for c in table.columns])
    ax.set_yticks(range(table.shape[0]), [str(i) for i in table.index])
    ax.set_xlabel(table.columns.name)
    ax.set_ylabel(table.index.name)
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            ax.text(j, i, fmt.format(table.values[i, j]), ha="center", va="center", fontsize=9)
    ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path
