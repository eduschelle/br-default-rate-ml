"""
STEP 8 — LinkedIn carousel (DARK theme matching the EngSchelle landing page).

Design system lifted from landpage-classificator.schelle-eng.workers.dev:
  page #0d0d0d · surface #1a1a19 · surface-2 #232321 · border #ffffff1a
  ink #fff · ink-2 #c3c2b7 · muted #898781 · grid #2c2c2a · accent #3987e5
  soft blue radial glow behind the hero · rounded-2xl cards · pill badges ·
  uppercase tracked eyebrow · semibold tight headings · tabular numerals · Segoe UI.

Model colours were re-validated for this dark surface with the dataviz validator
(blue/orange/teal pass lightness+chroma+contrast; the teal↔orange CVD WARN is
legal because every series is directly labelled). Naive = neutral gray (the
reference series); Actual = white.

6 portrait slides (1080x1350) -> reports/figures/slides/slide_N.png
Run:  python scripts/08_slides.py
"""

from __future__ import annotations

import pathlib
import sys
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates                       # noqa: E402
import matplotlib.pyplot as plt                         # noqa: E402
from matplotlib.lines import Line2D                     # noqa: E402
from matplotlib.patches import FancyBboxPatch           # noqa: E402
import numpy as np                                      # noqa: E402
import pandas as pd                                     # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from mlbacen import config as C                          # noqa: E402
from mlbacen.db import connect                           # noqa: E402

# ---- design tokens (from the site) ----------------------------------------
PAGE = "#0d0d0d"; SURFACE = "#1a1a19"; SURFACE2 = "#232321"
INK = "#ffffff"; INK2 = "#c3c2b7"; MUTED = "#898781"
BORDER = "#ffffff26"; GRIDC = "#2c2c2a"; BASELINE = "#383835"
ACCENT = "#3987e5"; NEG = "#e66767"
MODEL_COLORS = {"xgboost": ACCENT, "mlp": "#e07f3c",
                "linear": "#27a07a", "naive_seasonal": MUTED}
DIM = "#565551"   # de-emphasised bars on dark

W, H, DPI = 1080, 1350, 135
FIG = (W / DPI, H / DPI)
SLIDES = C.FIGURES / "slides"
SLIDES.mkdir(parents=True, exist_ok=True)

LABELS = {"xgboost": "XGBoost", "mlp": "Neural net (PyTorch)",
          "linear": "Linear", "naive_seasonal": "Naive (last year)"}


def base_rc():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "DejaVu Sans"],
        "figure.facecolor": PAGE, "axes.facecolor": "none",
        "savefig.facecolor": PAGE, "font.size": 13,
        "axes.edgecolor": BORDER, "axes.labelcolor": INK2,
        "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
        "axes.spines.top": False, "axes.spines.right": False,
    })


def add_glow(fig, center=(0.5, 0.9), peak=0.22, sx=0.55, sy=0.28):
    """Soft blue radial glow behind the header, like the site hero."""
    gx = fig.add_axes([0, 0, 1, 1]); gx.set_axis_off(); gx.set_zorder(0)
    n = 500
    X, Y = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n))
    d = np.sqrt(((X - center[0]) / sx) ** 2 + ((Y - center[1]) / sy) ** 2)
    a = np.clip(peak * (1 - d), 0, peak)
    img = np.zeros((n, n, 4))
    img[..., 0], img[..., 1], img[..., 2] = 0x39 / 255, 0x87 / 255, 0xe5 / 255
    img[..., 3] = a
    gx.imshow(img, origin="lower", extent=[0, 1, 0, 1], aspect="auto",
              interpolation="bilinear", zorder=0)


def add_card(fig, x, y, w, h):
    fig.patches.append(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0,rounding_size=0.02",
        transform=fig.transFigure, facecolor=SURFACE, edgecolor=BORDER,
        lw=1.2, zorder=0.5, mutation_aspect=W / H))


def scaffold(fig, kicker, title, subtitle=None):
    add_glow(fig)
    fig.text(0.07, 0.95, kicker.upper(), fontsize=12, color=ACCENT,
             fontweight="bold")
    fig.text(0.07, 0.905, title, fontsize=26, color=INK, fontweight="bold",
             va="top", linespacing=1.12)
    if subtitle:
        fig.text(0.07, 0.80, textwrap.fill(subtitle, 60), fontsize=13.5,
                 color=INK2, va="top", linespacing=1.3)
    fig.add_artist(Line2D([0.07, 0.93], [0.075, 0.075], color=BORDER, lw=1,
                          transform=fig.transFigure))
    fig.text(0.5, 0.047, "Source: Banco Central do Brasil (SGS) & IBGE  ·  "
             "expanding-window backtest, 2017–2026", fontsize=9.5,
             color=MUTED, ha="center")
    fig.text(0.5, 0.025, "Built with PyTorch · XGBoost · scikit-learn · SHAP",
             fontsize=9.5, color=MUTED, ha="center")


def style_axes(ax, which="y"):
    (ax.yaxis if which == "y" else ax.xaxis).grid(True, color=GRIDC, lw=0.9)
    ax.set_axisbelow(True); ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_color(BORDER)


def pill(fig, x, y, text, color):
    fig.text(x, y, text, fontsize=12, color=INK, va="center", ha="left",
             bbox=dict(boxstyle="round,pad=0.55", fc=SURFACE2, ec=BORDER, lw=1))


def load():
    con = connect(read_only=True)
    try:
        bt = con.execute("SELECT * FROM backtest_preds").df()
    finally:
        con.close()
    bt["date"] = pd.to_datetime(bt["date"])
    bt["ae"] = (bt["y"] - bt["y_pred"]).abs()
    return bt


# ===========================================================================
def slide1(bt):
    base_rc()
    mae = bt.groupby("model")["ae"].mean()
    mase = mae / mae["naive_seasonal"]
    fig = plt.figure(figsize=FIG, dpi=DPI)
    scaffold(fig, "Model showdown",
             "Two models pull ahead — and all\nthree beat the naive baseline",
             "Accuracy vs a naive 'same month last year' forecast (MASE). "
             "Shorter = better, across nine years of monthly data.")
    add_card(fig, 0.05, 0.115, 0.90, 0.60)
    ax = fig.add_axes([0.32, 0.17, 0.52, 0.50]); ax.set_facecolor("none"); ax.set_zorder(10)
    order = list(mase.sort_values().index)
    yp = np.arange(len(order))[::-1]
    ax.barh(yp, [mase[m] for m in order],
            color=[MODEL_COLORS[m] for m in order], height=0.6, zorder=3)
    for y, m in zip(yp, order):
        ax.text(mase[m] + 0.025, y, f"{mase[m]:.2f}", va="center", fontsize=13,
                color=INK, fontweight="bold")
    ax.set_yticks(yp); ax.set_yticklabels([LABELS[m] for m in order],
                                          fontsize=13, color=INK)
    ax.set_xlim(0, 1.25); ax.set_xticks([0, 0.5, 1.0])
    style_axes(ax, "x"); ax.spines["left"].set_visible(False)
    # big brand stat in the empty upper-right of the card
    ax.text(0.90, 0.80, "≈4×", transform=ax.transAxes, ha="right", va="center",
            fontsize=52, color=ACCENT, fontweight="bold")
    ax.text(0.90, 0.56, "fewer errors than\nthe naive baseline",
            transform=ax.transAxes, ha="right", va="center", fontsize=12,
            color=INK2, linespacing=1.3)
    fig.text(0.07, 0.095, "Across nine years, XGBoost and the neural net finish "
             "in a statistical tie.", fontsize=12, color=INK2)
    fig.savefig(SLIDES / "slide_1.png"); plt.close(fig)


def slide2(bt):
    base_rc()
    g = bt[bt.modality == "total"].sort_values("date")
    fig = plt.figure(figsize=FIG, dpi=DPI)
    scaffold(fig, "How they predict",
             "Month to month, the models track\nreality almost perfectly",
             "Total credit default rate — actual vs each model's one-month-ahead "
             "forecast; the naive guess visibly drifts.")
    add_card(fig, 0.05, 0.115, 0.90, 0.60)
    ax = fig.add_axes([0.12, 0.175, 0.80, 0.49]); ax.set_facecolor("none"); ax.set_zorder(10)
    ga = g[g.model == "xgboost"]
    ax.plot(ga.date, ga.y, color=INK, lw=2.6, zorder=6, label="Actual")
    for m in ["xgboost", "mlp", "linear", "naive_seasonal"]:
        gm = g[g.model == m]
        naive = m == "naive_seasonal"
        ax.plot(gm.date, gm.y_pred, color=MODEL_COLORS[m],
                lw=1.4 if naive else 2.2, zorder=3, label=LABELS[m])
    ax.annotate("naive lags\nthe trend", xy=(pd.Timestamp("2026-04-01"), 3.9),
                xytext=(pd.Timestamp("2023-09-01"), 4.6), fontsize=11,
                color=MUTED, ha="center",
                arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.3))
    ax.xaxis.set_major_locator(mdates.YearLocator(2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    style_axes(ax, "y"); ax.set_ylabel("default rate (%)", color=INK2)
    leg = ax.legend(loc="upper center", frameon=False, fontsize=10.5, ncol=3,
                    columnspacing=1.2, labelcolor=INK)
    fig.savefig(SLIDES / "slide_2.png"); plt.close(fig)


def slide3():
    base_rc()
    imp = pd.read_csv(C.REPORTS / "shap_global_importance.csv",
                      index_col=0)["mean_abs_shap"]
    pretty = {"y_lag1": "Last month's rate", "y_roll3_mean": "3-month average",
              "y_lag3": "Rate 3 months ago", "y_lag2": "Rate 2 months ago",
              "y_lag12": "Rate 1 year ago", "selic_meta_lag1": "Selic rate (macro)",
              "month_cos": "Season", "y_roll3_std": "Recent volatility"}
    sel = imp[list(pretty)].sort_values()
    fig = plt.figure(figsize=FIG, dpi=DPI)
    scaffold(fig, "What drives the forecast",
             "The models run on momentum: last\nmonth explains almost everything",
             "SHAP importance for XGBoost (percentage points of impact). "
             "Economic variables barely move the one-month forecast — which is "
             "why a full year ahead is far harder.")
    add_card(fig, 0.05, 0.115, 0.90, 0.60)
    ax = fig.add_axes([0.33, 0.155, 0.57, 0.52]); ax.set_facecolor("none"); ax.set_zorder(10)
    yp = np.arange(len(sel))
    colors = [ACCENT if k in ("y_lag1", "y_roll3_mean") else DIM
              for k in sel.index]
    ax.barh(yp, sel.values, color=colors, height=0.62, zorder=3)
    for y, v in zip(yp, sel.values):
        ax.text(v + 0.04, y, f"{v:.2f}", va="center", fontsize=11.5, color=INK2)
    ax.set_yticks(yp)
    ax.set_yticklabels([pretty[k] for k in sel.index], fontsize=12.5, color=INK)
    ax.set_xlim(0, 2.5)
    style_axes(ax, "x"); ax.spines["left"].set_visible(False)
    fig.savefig(SLIDES / "slide_3.png"); plt.close(fig)


def slide4(bt):
    base_rc()
    g = bt[(bt.modality == "pj_cheque_esp") & (bt.date >= "2022-06-01")].sort_values("date")
    fig = plt.figure(figsize=FIG, dpi=DPI)
    scaffold(fig, "The limitation",
             "When default hits record highs,\nthe tree model stalls",
             "Business overdraft (pj_cheque_esp), recent months. XGBoost can "
             "never predict above its training range — so it under-shoots new "
             "record highs.")
    add_card(fig, 0.05, 0.115, 0.90, 0.60)
    ax = fig.add_axes([0.12, 0.175, 0.80, 0.49]); ax.set_facecolor("none"); ax.set_zorder(10)
    ga = g[g.model == "xgboost"]
    ax.plot(ga.date, ga.y, color=INK, lw=2.6, zorder=6, label="Actual")
    for m in ["linear", "mlp", "xgboost"]:
        gm = g[g.model == m]
        ax.plot(gm.date, gm.y_pred, color=MODEL_COLORS[m],
                lw=2.6 if m == "xgboost" else 1.8,
                zorder=4 if m == "xgboost" else 3, label=LABELS[m])
    ymax = g["y"].max(); ax.set_ylim(top=ymax + 1.8)
    last = g[g.date == g.date.max()]
    yact = last[last.model == "xgboost"]["y"].iloc[0]
    yxgb = last[last.model == "xgboost"]["y_pred"].iloc[0]
    ax.annotate(f"XGBoost under-shoots the\nrecord high by ~{yact - yxgb:.1f} p.p.",
                xy=(g.date.max(), yxgb + 0.1),
                xytext=(pd.Timestamp("2023-09-01"), ymax + 1.25),
                fontsize=11.5, color=NEG, fontweight="bold", ha="left",
                va="center", linespacing=1.3,
                arrowprops=dict(arrowstyle="->", color=NEG, lw=1.6,
                                connectionstyle="arc3,rad=-0.2"))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    style_axes(ax, "y"); ax.set_ylabel("default rate (%)", color=INK2)
    ax.legend(loc="upper left", frameon=False, fontsize=10.5, labelcolor=INK)
    fig.savefig(SLIDES / "slide_4.png"); plt.close(fig)


def slide5(bt):
    base_rc()
    mae = bt[bt.date == "2026-10-01"].groupby("model")["ae"].mean()
    fig = plt.figure(figsize=FIG, dpi=DPI)
    scaffold(fig, "The fresh test",
             "On fresh data (Oct 2026), the two\nsimplest models won",
             "Mean error on the newest month — data none of the models had seen, "
             "forecast one step ahead.")
    add_card(fig, 0.05, 0.115, 0.90, 0.60)
    ax = fig.add_axes([0.32, 0.20, 0.52, 0.45]); ax.set_facecolor("none"); ax.set_zorder(10)
    order = list(mae.sort_values().index)
    yp = np.arange(len(order))[::-1]
    ax.barh(yp, [mae[m] for m in order],
            color=[MODEL_COLORS[m] for m in order], height=0.6, zorder=3)
    for y, m in zip(yp, order):
        ax.text(mae[m] + 0.015, y, f"{mae[m]:.3f}", va="center", fontsize=13,
                color=INK, fontweight="bold")
    ax.set_yticks(yp); ax.set_yticklabels([LABELS[m] for m in order],
                                          fontsize=13, color=INK)
    ax.set_xlim(0, mae.max() * 1.22)
    ax.set_xlabel("mean absolute error (percentage points)", color=INK2)
    style_axes(ax, "x"); ax.spines["left"].set_visible(False)
    ax.text(0.95, 0.78, "This month's winners", transform=ax.transAxes,
            ha="right", va="center", fontsize=12, color=INK2)
    ax.text(0.95, 0.63, "Linear + Neural net\nedged XGBoost",
            transform=ax.transAxes, ha="right", va="center", fontsize=14.5,
            color=INK, fontweight="bold", linespacing=1.3)
    fig.savefig(SLIDES / "slide_5.png"); plt.close(fig)


def slide6():
    base_rc()
    fig = plt.figure(figsize=FIG, dpi=DPI)
    scaffold(fig, "What I learned",
             "Five lessons from forecasting\ncredit default with three models")
    points = [
        ("Always beat a dumb baseline first.",
         "A naive 'last year' forecast is the bar every model must clear — "
         "here, by about 4×."),
        ("Momentum is king at short horizons.",
         "Last month's rate explained most of the signal; macro variables "
         "barely mattered one month out."),
        ("Trees interpolate, they don't extrapolate.",
         "XGBoost under-shot record highs — a structural limit, not a bug."),
        ("Architecture can encode domain knowledge.",
         "A residual connection (predict the change) made the neural net "
         "competitive overnight."),
        ("No model wins every regime.",
         "XGBoost led over nine years; simpler models won the latest, "
         "trending month."),
    ]
    y = 0.775
    for i, (head, body) in enumerate(points, 1):
        add_card(fig, 0.05, y - 0.095, 0.90, 0.10)
        fig.text(0.09, y - 0.045, f"{i:02d}", fontsize=24, color=ACCENT,
                 fontweight="bold", va="center", family="monospace")
        fig.text(0.17, y - 0.022, head, fontsize=15, color=INK,
                 fontweight="bold", va="center")
        fig.text(0.17, y - 0.062, textwrap.fill(body, 62), fontsize=11.5,
                 color=INK2, va="center", linespacing=1.25)
        y -= 0.123
    fig.savefig(SLIDES / "slide_6.png"); plt.close(fig)


def main():
    bt = load()
    slide1(bt); slide2(bt); slide3(); slide4(bt); slide5(bt); slide6()
    print(f"Saved 6 slides to {SLIDES}")


if __name__ == "__main__":
    main()
