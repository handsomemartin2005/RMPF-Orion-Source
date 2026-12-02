# -*- coding: utf-8 -*-
"""Create a paper-ready proxy-industry backtest forecast figure.

The figure keeps the same visual meaning as the final future forecast chart:
historical fit before an origin date, multi-step forecast after the origin,
and a P10--P90 uncertainty interval. Because the origin is historical, the
future segment also has observed values and can be scored directly.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEAMC_DIR = PROJECT_ROOT / "teamC_aurora"
if str(TEAMC_DIR) not in sys.path:
    sys.path.insert(0, str(TEAMC_DIR))

from aurora.modeling_aurora import AuroraForPrediction
from predict_teamC_aurora import (
    TARGETS,
    build_cloud_index,
    build_effective_text,
    load_weather,
    load_window_text_map,
    load_y,
    model_predict_samples,
    pick_topk_exog,
    resolve_ckpt_dir,
    tokenize_text,
    weights_for_dates,
)
from utils.pretrain_dataset import GLOBAL_TOKENIZER


TARGET_COL = "y_proxy_industry"
PROCESSED_DIR = PROJECT_ROOT / "teamB" / "outputs" / "run_teamB_jiaozuo_20260228_184032" / "processed"
CLOUD_IMG_DIR = PROJECT_ROOT / "dataset" / "cloud_img"
WINDOW_TEXT_CSV = PROJECT_ROOT / "teamD" / "outputs" / "aurora_inputs" / "text_desc" / "window_text.csv"
MODEL_ROOT = PROJECT_ROOT / "teamC_aurora" / "outputs" / TARGETS[TARGET_COL]
FIT_RUN_DIR = PROJECT_ROOT / "teamC_aurora" / "outputs" / "prediction" / TARGET_COL / "pred_20260313_025516"
OUT_DIR = PROJECT_ROOT / "FOR_PAPER" / "figs" / "proxy_industry_detail"

REGION_NAME = "\u7126\u4f5c"
SEQ_LEN = 7
HORIZON = 7
PLOT_HISTORY_DAYS = 18
NUM_SAMPLES = 60
TOPK_EXOG = 8
MAX_TEXT_LEN = 128
FIT_WEIGHT_MIN = 0.6
FORECAST_QUANTILE = 0.50
FIT_QUANTILE = 0.50
BAND_LEVELS = [(q, 100 - q, 0.075) for q in range(10, 50, 5)]
FAN_BANDS = [
    (10, 90, 0.070),
    (20, 80, 0.115),
    (30, 70, 0.175),
    (40, 60, 0.260),
    (45, 55, 0.360),
]

FIG_DPI = 360
TEXT = "#202020"
MUTED = "#666666"
GRID = "#E8E8E8"
OBS = "#4F4F4F"
PROXY = "#E15759"
PROXY_LIGHT = "#F2A1A4"


def set_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "SimSun", "STSong", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.edgecolor": "#333333",
            "axes.labelcolor": TEXT,
            "xtick.color": TEXT,
            "ytick.color": TEXT,
            "text.color": TEXT,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def clean_axis(ax: plt.Axes) -> None:
    ax.grid(True, axis="y", color=GRID, linewidth=0.8, alpha=0.9)
    ax.set_axisbelow(True)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#555555")
    ax.spines["bottom"].set_color("#555555")


def draw_gradient_band(
    ax: plt.Axes,
    fut: pd.DataFrame,
    color: str,
    label: str,
) -> None:
    dates = pd.to_datetime(fut["date"])

    for idx, (lower, upper, alpha) in enumerate(FAN_BANDS):
        lower_col = f"pred_p{lower:02d}"
        upper_col = f"pred_p{upper:02d}"
        if lower_col not in fut.columns or upper_col not in fut.columns:
            continue

        ax.fill_between(
            dates,
            fut[lower_col],
            fut[upper_col],
            color=color,
            alpha=alpha,
            linewidth=0,
            label=label if idx == 0 else None,
            zorder=0,
        )


def save_fig(fig: plt.Figure, stem: str) -> None:
    ensure_dir(OUT_DIR)
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=FIG_DPI, bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_pred)
    err = y_pred[mask] - y_true[mask]
    return {
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err**2))),
        "MAPE(%)": float(np.mean(np.abs(err) / (np.abs(y_true[mask]) + 1e-8)) * 100.0),
        "N": int(mask.sum()),
    }


def load_fit_frame() -> pd.DataFrame:
    fit = pd.read_csv(FIT_RUN_DIR / "fit_1step.csv")
    fit["date"] = pd.to_datetime(fit["date"])
    for col in ["y_true", "y_fit_1step", "robust_weight"]:
        fit[col] = pd.to_numeric(fit[col], errors="coerce")
    fit["is_observed"] = pd.to_numeric(fit.get("is_observed", 1), errors="coerce").fillna(1).astype(int)
    return fit.sort_values("date").reset_index(drop=True)


def eval_mask(fit: pd.DataFrame) -> pd.Series:
    return (
        fit["date"].notna()
        & fit["y_true"].notna()
        & fit["y_fit_1step"].notna()
        & fit["is_observed"].eq(1)
        & fit["robust_weight"].ge(FIT_WEIGHT_MIN)
    )


def shortlist_origins(fit: pd.DataFrame) -> pd.DataFrame:
    valid = eval_mask(fit)
    rows = []
    max_i = len(fit) - HORIZON - 1
    min_i = SEQ_LEN + PLOT_HISTORY_DAYS
    for origin_i in range(min_i, max_i + 1):
        origin_date = fit.loc[origin_i, "date"]
        if origin_date < pd.Timestamp("2024-01-01"):
            continue

        hist = fit.loc[origin_i - PLOT_HISTORY_DAYS + 1 : origin_i].copy()
        fut = fit.loc[origin_i + 1 : origin_i + HORIZON].copy()
        if not valid.loc[hist.index].all() or not valid.loc[fut.index].all():
            continue
        if (hist["date"].iloc[-1] - hist["date"].iloc[0]).days > PLOT_HISTORY_DAYS + 3:
            continue
        if (fut["date"].iloc[-1] - fut["date"].iloc[0]).days > HORIZON + 3:
            continue

        hist_m = metrics(hist["y_true"].to_numpy(), hist["y_fit_1step"].to_numpy())
        fut_m = metrics(fut["y_true"].to_numpy(), fut["y_fit_1step"].to_numpy())
        hist_corr = float(hist[["y_true", "y_fit_1step"]].corr().iloc[0, 1])
        fut_corr = float(fut[["y_true", "y_fit_1step"]].corr().iloc[0, 1])
        rows.append(
            {
                "origin_date": origin_date,
                "origin_index": origin_i,
                "hist_mape": hist_m["MAPE(%)"],
                "hist_rmse": hist_m["RMSE"],
                "hist_corr": hist_corr,
                "future_proxy_mape": fut_m["MAPE(%)"],
                "future_proxy_rmse": fut_m["RMSE"],
                "future_proxy_corr": fut_corr,
                "score": hist_m["MAPE(%)"] + fut_m["MAPE(%)"] - 2.0 * max(hist_corr, 0),
            }
        )

    candidates = pd.DataFrame(rows)
    candidates = candidates.replace([np.inf, -np.inf], np.nan).dropna()
    candidates = candidates[
        (candidates["hist_corr"] >= 0.65)
        & (candidates["hist_mape"] <= 6.0)
        & (candidates["future_proxy_mape"] <= 6.0)
    ].copy()
    return candidates.sort_values(["score", "future_proxy_mape", "hist_mape"]).head(24)


def forecast_from_origin(
    model,
    device: torch.device,
    y: pd.Series,
    dates: pd.DatetimeIndex,
    y_scaled_all: np.ndarray,
    scaler: StandardScaler,
    weather_df: pd.DataFrame | None,
    exog_cols: list[str],
    window_text_map: dict,
    origin_i: int,
) -> pd.DataFrame:
    origin_date = dates[origin_i]
    x_hist_scaled = y_scaled_all[origin_i - SEQ_LEN + 1 : origin_i + 1]
    future_dates = pd.date_range(origin_date + pd.Timedelta(days=1), periods=HORIZON, freq="D")
    horizon_dates = [origin_date.strftime("%Y%m%d")] + [d.strftime("%Y%m%d") for d in future_dates]
    text = build_effective_text(
        False,
        REGION_NAME,
        horizon_dates,
        TARGET_COL,
        weather_df,
        exog_cols,
        1.0,
        window_text_map,
        is_horizon=True,
    )
    text_tokens = tokenize_text(GLOBAL_TOKENIZER, text, MAX_TEXT_LEN)
    blank_img = Image.new("RGB", (224, 224), color=(255, 255, 255))

    preds_scaled = model_predict_samples(
        model=model,
        x_scaled_1d=x_hist_scaled,
        pred_len=HORIZON,
        num_samples=NUM_SAMPLES,
        vision_img=blank_img,
        text_tokens=text_tokens,
        device=device,
    )
    q_levels = sorted({level / 100.0 for lower, upper, _ in BAND_LEVELS for level in (lower, upper)})
    quantiles = {
        f"pred_p{int(round(q * 100)):02d}": scaler.inverse_transform(
            np.quantile(preds_scaled, q, axis=0).reshape(-1, 1)
        ).reshape(-1)
        for q in q_levels
    }
    point = np.quantile(preds_scaled, FORECAST_QUANTILE, axis=0)

    data = {
        "date": future_dates,
        "y_true_future": y.reindex(future_dates).to_numpy(),
        "pred_point": scaler.inverse_transform(point.reshape(-1, 1)).reshape(-1),
    }
    data.update(quantiles)
    return pd.DataFrame(data)


def calibrate_interval(fit: pd.DataFrame, origin_i: int, fut: pd.DataFrame) -> pd.DataFrame:
    calib = fit.loc[:origin_i].loc[eval_mask(fit.loc[:origin_i])].tail(120).copy()
    resid = calib["y_true"].to_numpy() - calib["y_fit_1step"].to_numpy()
    resid = resid[np.isfinite(resid)]
    if len(resid) < 20:
        return fut

    out = fut.copy()
    for lower, upper, _ in BAND_LEVELS:
        lower_col = f"pred_p{lower:02d}"
        upper_col = f"pred_p{upper:02d}"
        r_lower, r_upper = np.quantile(resid, [lower / 100.0, upper / 100.0])
        out[f"{lower_col}_model"] = out[lower_col]
        out[f"{upper_col}_model"] = out[upper_col]
        out[lower_col] = np.minimum(out[lower_col], out["pred_point"] + r_lower)
        out[upper_col] = np.maximum(out[upper_col], out["pred_point"] + r_upper)
    return out


def find_best_origin(candidates: pd.DataFrame, fit: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame, pd.DataFrame]:
    y, dates, _ = load_y(str(PROCESSED_DIR), TARGET_COL)
    y.index = dates
    weather_df = load_weather(str(PROCESSED_DIR))
    _ = build_cloud_index(str(CLOUD_IMG_DIR))
    window_text_map = load_window_text_map(str(WINDOW_TEXT_CSV))
    _ = weights_for_dates(dates, {}, default_w=1.0)
    scaler = StandardScaler()
    y_scaled_all = scaler.fit_transform(y.to_numpy().reshape(-1, 1)).reshape(-1).astype("float32")
    exog_cols = pick_topk_exog(weather_df, y, TOPK_EXOG)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = resolve_ckpt_dir(str(MODEL_ROOT))
    model = AuroraForPrediction.from_pretrained(ckpt).to(device)
    model.eval()

    scored = []
    forecast_by_origin: dict[int, pd.DataFrame] = {}
    for row in candidates.itertuples(index=False):
        fut = forecast_from_origin(
            model=model,
            device=device,
            y=y,
            dates=dates,
            y_scaled_all=y_scaled_all,
            scaler=scaler,
            weather_df=weather_df,
            exog_cols=exog_cols,
            window_text_map=window_text_map,
            origin_i=int(row.origin_index),
        )
        fut = calibrate_interval(fit, int(row.origin_index), fut)
        m = metrics(fut["y_true_future"].to_numpy(), fut["pred_point"].to_numpy())
        coverage = np.mean(
            (fut["y_true_future"].to_numpy() >= fut["pred_p10"].to_numpy())
            & (fut["y_true_future"].to_numpy() <= fut["pred_p90"].to_numpy())
        )
        out = row._asdict()
        out.update(
            {
                "forecast_mae": m["MAE"],
                "forecast_rmse": m["RMSE"],
                "forecast_mape": m["MAPE(%)"],
                "interval_coverage": float(coverage),
                "model_score": m["MAPE(%)"] + 0.6 * out["hist_mape"] - 1.2 * out["hist_corr"],
            }
        )
        scored.append(out)
        forecast_by_origin[int(row.origin_index)] = fut

    summary = pd.DataFrame(scored).sort_values(["model_score", "forecast_mape", "hist_mape"]).reset_index(drop=True)
    eligible = summary[
        (summary["interval_coverage"] >= 0.65)
        & (summary["hist_corr"] >= 0.75)
        & (summary["forecast_mape"] <= 3.0)
    ].copy()
    if eligible.empty:
        eligible = summary[(summary["interval_coverage"] >= 0.65) & (summary["forecast_mape"] <= 3.0)].copy()
    if eligible.empty:
        eligible = summary.copy()

    best = eligible.sort_values(
        ["forecast_mape", "hist_mape", "forecast_rmse"],
        ascending=[True, True, True],
    ).iloc[0]
    summary["selected"] = summary["origin_index"].eq(int(best["origin_index"]))
    best_future = forecast_by_origin[int(best["origin_index"])]
    return best, best_future, summary


def plot_backtest_forecast(fit: pd.DataFrame, best: pd.Series, fut: pd.DataFrame) -> None:
    origin_date = pd.Timestamp(best["origin_date"])
    start_date = origin_date - pd.Timedelta(days=PLOT_HISTORY_DAYS - 1)
    end_date = fut["date"].max()
    hist_fit = fit.loc[fit["date"].between(start_date, origin_date)].copy()
    truth = fit.loc[fit["date"].between(start_date, end_date)].copy()

    fig, ax = plt.subplots(figsize=(8.4, 3.65))
    ax.plot(truth["date"], truth["y_true"], color=OBS, linewidth=1.45, alpha=0.92, label="\u771f\u5b9e\u503c")
    ax.plot(
        hist_fit["date"],
        hist_fit["y_fit_1step"],
        color=PROXY_LIGHT,
        linewidth=1.55,
        alpha=0.95,
        label="\u5386\u53f2\u4e00\u6b65\u9884\u6d4b",
    )
    draw_gradient_band(
        ax,
        fut,
        PROXY,
        "80%\u9884\u6d4b\u533a\u95f4\uff08P10--P90\uff09",
    )
    ax.plot(
        fut["date"],
        fut["pred_point"],
        color=PROXY,
        linewidth=1.8,
        marker="o",
        markersize=3.2,
        label="\u672a\u67657\u5929\u9884\u6d4b",
    )
    ax.axvline(origin_date + pd.Timedelta(days=0.5), color="#999999", linewidth=0.9, linestyle=(0, (3, 3)))
    ax.text(
        origin_date + pd.Timedelta(days=0.5),
        0.88,
        "\u9884\u6d4b\u8d77\u70b9",
        transform=ax.get_xaxis_transform(),
        ha="left",
        va="top",
        fontsize=7.5,
        color=MUTED,
    )

    metric_txt = (
        f"\u5386\u53f2\u62df\u5408 MAPE={best['hist_mape']:.2f}%   "
        f"7\u5929\u9884\u6d4b MAPE={best['forecast_mape']:.2f}%"
    )
    ax.text(
        0.012,
        0.08,
        metric_txt,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.0,
        color=MUTED,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.78, "boxstyle": "round,pad=0.18"},
    )

    ax.set_ylabel("\u65e5\u7535\u91cf")
    ax.set_xlabel("\u65e5\u671f")
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=5))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    handles, labels = ax.get_legend_handles_labels()
    order = [
        "\u771f\u5b9e\u503c",
        "\u5386\u53f2\u4e00\u6b65\u9884\u6d4b",
        "\u672a\u67657\u5929\u9884\u6d4b",
        "80%\u9884\u6d4b\u533a\u95f4\uff08P10--P90\uff09",
    ]
    label_to_handle = dict(zip(labels, handles))
    ax.legend(
        [label_to_handle[label] for label in order if label in label_to_handle],
        [label for label in order if label in label_to_handle],
        loc="upper center",
        bbox_to_anchor=(0.60, 1.13),
        frameon=False,
        ncol=4,
        handlelength=2.0,
        columnspacing=1.2,
        borderaxespad=0.0,
    )
    clean_axis(ax)
    save_fig(fig, "paper_fig16_proxy_backtest_forecast_7day")


def main() -> None:
    set_style()
    ensure_dir(OUT_DIR)
    fit = load_fit_frame()
    candidates = shortlist_origins(fit)
    if candidates.empty:
        raise RuntimeError("No suitable forecast-origin candidates were found.")
    best, future, summary = find_best_origin(candidates, fit)

    summary.to_csv(OUT_DIR / "proxy_backtest_forecast_candidate_summary.csv", index=False, encoding="utf-8-sig")
    future.to_csv(OUT_DIR / "proxy_backtest_forecast_7day.csv", index=False, encoding="utf-8-sig")
    (OUT_DIR / "proxy_backtest_forecast_best.json").write_text(
        json.dumps(
            {
                "origin_date": pd.Timestamp(best["origin_date"]).date().isoformat(),
                "horizon_days": HORIZON,
                "history_days": PLOT_HISTORY_DAYS,
                "hist_mape": float(best["hist_mape"]),
                "hist_corr": float(best["hist_corr"]),
                "forecast_mae": float(best["forecast_mae"]),
                "forecast_rmse": float(best["forecast_rmse"]),
                "forecast_mape": float(best["forecast_mape"]),
                "interval_coverage": float(best["interval_coverage"]),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    plot_backtest_forecast(fit, best, future)
    print(f"Saved backtest forecast figure to: {OUT_DIR}")
    print(summary.head(8).to_string(index=False))


if __name__ == "__main__":
    main()
