# -*- coding: utf-8 -*-
r"""
agri 全局 SHAP 脚本（路径已写死）

这版解释的是：
- Aurora 对 y_agri 的一步拟合输出：fit_1step.csv 里的 y_fit_1step
- 用结构化特征（天气 + 日历 + y_agri 历史滞后）训练一个代理模型
- 对代理模型做 Tree SHAP，得到全局 summary / bar / waterfall / dependence 图

优点：
- 先能稳定跑起来，图容易解释，适合论文和答辩
- 不需要直接包 Aurora 多模态前向

输出目录：
E:\pycharm\Agno_prediction\prediction\y_agri\pred_20260307_132033\shap_agri

如缺包：
pip install shap pyarrow scikit-learn matplotlib pandas numpy
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error

from shap_plot_utils import (
    plot_dependence,
    plot_dependence_grid,
    plot_importance_bar,
    plot_shap_beeswarm,
    plot_shap_heatmap_by_date,
    plot_shap_waterfall,
    plot_surrogate_fit,
    pretty_feature_names,
    safe_stem,
)

try:
    import shap
except ImportError as e:
    raise SystemExit(
        "未安装 shap，请先执行：pip install shap"
    ) from e

warnings.filterwarnings("ignore")


PROJECT_ROOT = Path(__file__).resolve().parents[1]

# =========================================================
# 1) 路径配置：默认自动使用最新 TeamB / TeamC 输出
# =========================================================
TEAM_B_RUN = "latest"
PRED_RUN = "latest"

TEAM_B_BASE = PROJECT_ROOT / "teamB" / "outputs"
PRED_BASE = PROJECT_ROOT / "teamC_aurora" / "outputs" / "prediction" / "y_agri"

MASTER_PATH = TEAM_B_BASE / TEAM_B_RUN / "processed" / "master_daily_filled.parquet"
Y_WIDE_PATH = TEAM_B_BASE / TEAM_B_RUN / "processed" / "y_wide_filled.parquet"
FIT_PATH = PRED_BASE / PRED_RUN / "fit_1step.csv"
OUT_DIR = PROJECT_ROOT / "FOR_PAPER" / "figs" / "SHAP"

TARGET_COL = "y_agri"
AURORA_OUTPUT_COL = "y_fit_1step"

# 样本筛选
WEIGHT_MIN = 0.60     # 和你前面鲁棒筛样逻辑保持一致一点
DROP_MISSING_RATIO = 0.35
MAX_DISPLAY = 25

# 代理模型参数
RANDOM_STATE = 42
N_ESTIMATORS = 600
MIN_SAMPLES_LEAF = 2

# =========================================================
# 2) 工具函数
# =========================================================
def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def resolve_run_dir(base_dir: Path, configured: str, prefix: str) -> Path:
    auto_values = {"", "latest", "auto", "none"}
    configured_text = str(configured or "").strip()
    if configured_text.lower() not in auto_values and "YYYY" not in configured_text:
        run_dir = base_dir / configured_text
        if not run_dir.exists():
            raise FileNotFoundError(f"指定运行目录不存在：{run_dir}")
        return run_dir

    candidates = [
        p for p in base_dir.iterdir()
        if p.is_dir() and p.name.startswith(prefix)
    ]
    if not candidates:
        raise FileNotFoundError(f"{base_dir} 下没有找到 {prefix}* 运行目录")
    return max(candidates, key=lambda p: p.stat().st_mtime)


def configure_input_paths() -> dict[str, Path]:
    team_b_dir = resolve_run_dir(TEAM_B_BASE, TEAM_B_RUN, "run_teamB")
    pred_dir = resolve_run_dir(PRED_BASE, PRED_RUN, "pred_")
    return {
        "team_b_dir": team_b_dir,
        "pred_dir": pred_dir,
        "master_path": team_b_dir / "processed" / "master_daily_filled.parquet",
        "y_wide_path": team_b_dir / "processed" / "y_wide_filled.parquet",
        "fit_path": pred_dir / "fit_1step.csv",
    }


def find_date_col(df: pd.DataFrame, table_name: str) -> str:
    candidates = ["date", "ds", "day", "datetime", "time", "日期"]
    for c in candidates:
        if c in df.columns:
            return c

    # 兜底：找 datetime 类型列
    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            return c

    raise ValueError(f"{table_name} 未找到日期列，请检查字段名。")


def normalize_date(df: pd.DataFrame, table_name: str) -> pd.DataFrame:
    df = df.copy()
    date_col = find_date_col(df, table_name)
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.rename(columns={date_col: "date"})
    df["date"] = df["date"].dt.tz_localize(None)
    df["date"] = df["date"].dt.floor("D")
    df = df.dropna(subset=["date"]).copy()

    # 若同一天重复，取最后一条
    df = df.sort_values("date").drop_duplicates(subset=["date"], keep="last")
    return df


def build_calendar_features(date_series: pd.Series) -> pd.DataFrame:
    out = pd.DataFrame({"date": pd.to_datetime(date_series)})
    out["month"] = out["date"].dt.month
    out["day"] = out["date"].dt.day
    out["dayofweek"] = out["date"].dt.dayofweek
    out["dayofyear"] = out["date"].dt.dayofyear
    out["weekofyear"] = out["date"].dt.isocalendar().week.astype(int)
    out["quarter"] = out["date"].dt.quarter
    out["is_weekend"] = (out["dayofweek"] >= 5).astype(int)

    # 周期编码
    out["month_sin"] = np.sin(2 * np.pi * out["month"] / 12)
    out["month_cos"] = np.cos(2 * np.pi * out["month"] / 12)
    out["dow_sin"] = np.sin(2 * np.pi * out["dayofweek"] / 7)
    out["dow_cos"] = np.cos(2 * np.pi * out["dayofweek"] / 7)
    out["doy_sin"] = np.sin(2 * np.pi * out["dayofyear"] / 366)
    out["doy_cos"] = np.cos(2 * np.pi * out["dayofyear"] / 366)
    return out


def build_lag_features(y_df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    df = y_df[["date", target_col]].copy().sort_values("date").reset_index(drop=True)
    s = df[target_col]

    feat = pd.DataFrame({"date": df["date"]})
    feat[f"{target_col}_lag1"] = s.shift(1)
    feat[f"{target_col}_lag2"] = s.shift(2)
    feat[f"{target_col}_lag3"] = s.shift(3)
    feat[f"{target_col}_lag7"] = s.shift(7)
    feat[f"{target_col}_lag14"] = s.shift(14)
    feat[f"{target_col}_lag21"] = s.shift(21)
    feat[f"{target_col}_lag28"] = s.shift(28)

    feat[f"{target_col}_roll_mean_3"] = s.shift(1).rolling(3).mean()
    feat[f"{target_col}_roll_mean_7"] = s.shift(1).rolling(7).mean()
    feat[f"{target_col}_roll_mean_14"] = s.shift(1).rolling(14).mean()
    feat[f"{target_col}_roll_std_7"] = s.shift(1).rolling(7).std()
    feat[f"{target_col}_roll_std_14"] = s.shift(1).rolling(14).std()

    feat[f"{target_col}_diff_1"] = s.shift(1) - s.shift(2)
    feat[f"{target_col}_diff_7"] = s.shift(1) - s.shift(8)

    return feat


def read_table(path: Path, name: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{name} 不存在：{path}")

    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    elif path.suffix.lower() == ".parquet":
        df = pd.read_parquet(path)
    else:
        raise ValueError(f"{name} 暂不支持的文件类型：{path.suffix}")

    return normalize_date(df, name)


def drop_bad_columns(df: pd.DataFrame, feature_cols: list[str]) -> list[str]:
    keep = []
    for c in feature_cols:
        s = df[c]
        miss_ratio = s.isna().mean()
        nunique = s.nunique(dropna=True)
        if miss_ratio > DROP_MISSING_RATIO:
            continue
        if nunique <= 1:
            continue
        keep.append(c)
    return keep


def save_json(obj: dict, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


# =========================================================
# 3) 读取并构造 SHAP 数据集
# =========================================================
def prepare_dataset(paths: dict[str, Path]) -> tuple[pd.DataFrame, list[str]]:
    master = read_table(paths["master_path"], "master_daily_filled")
    y_wide = read_table(paths["y_wide_path"], "y_wide_filled")
    fit_df = read_table(paths["fit_path"], "fit_1step")

    if TARGET_COL not in y_wide.columns:
        raise ValueError(f"y_wide_filled.parquet 中没有找到目标列 {TARGET_COL}")

    if AURORA_OUTPUT_COL not in fit_df.columns:
        raise ValueError(f"fit_1step.csv 中没有找到 {AURORA_OUTPUT_COL}")

    # 1) 基础日期框架：以 y_wide 的日期为主
    base = y_wide[["date", TARGET_COL]].copy().sort_values("date")
    base = base.rename(columns={TARGET_COL: f"{TARGET_COL}_true_from_ywide"})

    # 2) 日历特征
    cal_feat = build_calendar_features(base["date"])

    # 3) y_agri 历史滞后特征
    lag_feat = build_lag_features(
        y_wide[["date", TARGET_COL]].copy().sort_values("date"),
        TARGET_COL
    )

    # 4) master 中的数值外生变量
    master_num_cols = []
    for c in master.columns:
        if c == "date":
            continue
        if pd.api.types.is_numeric_dtype(master[c]):
            # 避免把 y_xxx 这类目标直接喂进去造成泄漏
            if str(c).startswith("y_"):
                continue
            master_num_cols.append(c)

    master_feat = master[["date"] + master_num_cols].copy()

    # 5) fit_1step 中的有效输出和辅助列
    extra_cols = ["date", AURORA_OUTPUT_COL]
    for c in ["y_true", "is_observed", "robust_weight"]:
        if c in fit_df.columns:
            extra_cols.append(c)
    fit_use = fit_df[extra_cols].copy()

    # 6) 合并
    df = base.merge(cal_feat, on="date", how="left")
    df = df.merge(lag_feat, on="date", how="left")
    df = df.merge(master_feat, on="date", how="left")
    df = df.merge(fit_use, on="date", how="inner")

    # 7) 样本筛选：解释 Aurora 的拟合输出
    mask = np.isfinite(df[AURORA_OUTPUT_COL].to_numpy())
    if "is_observed" in df.columns:
        mask &= (df["is_observed"].fillna(0).astype(int).to_numpy() == 1)
    if "robust_weight" in df.columns:
        mask &= (df["robust_weight"].fillna(0).to_numpy() >= WEIGHT_MIN)

    df = df.loc[mask].copy().sort_values("date").reset_index(drop=True)

    # 8) 选数值特征
    exclude_cols = {
        "date",
        AURORA_OUTPUT_COL,
        "y_true",
        "is_observed",
        "robust_weight",
        f"{TARGET_COL}_true_from_ywide",
    }
    feature_cols = [
        c for c in df.columns
        if c not in exclude_cols and pd.api.types.is_numeric_dtype(df[c])
    ]

    feature_cols = drop_bad_columns(df, feature_cols)

    if len(feature_cols) == 0:
        raise ValueError("筛选后没有可用特征，请检查数据。")

    return df, feature_cols


# =========================================================
# 4) 训练代理模型并计算 SHAP
# =========================================================
def fit_surrogate_and_shap(df: pd.DataFrame, feature_cols: list[str]) -> None:
    ensure_dir(OUT_DIR)

    X = df[feature_cols].copy()
    y = df[AURORA_OUTPUT_COL].copy()

    # 先保存样本清单
    keep_cols = ["date", AURORA_OUTPUT_COL]
    for c in ["y_true", "robust_weight", f"{TARGET_COL}_true_from_ywide"]:
        if c in df.columns:
            keep_cols.append(c)
    df[keep_cols].to_csv(
        OUT_DIR / "samples_used_for_shap.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # 时间顺序切分，做个 sanity check
    split_idx = max(int(len(df) * 0.8), 1)
    split_idx = min(split_idx, len(df) - 1) if len(df) > 1 else 1

    X_train = X.iloc[:split_idx].copy()
    y_train = y.iloc[:split_idx].copy()
    X_test = X.iloc[split_idx:].copy()
    y_test = y.iloc[split_idx:].copy()

    imputer = SimpleImputer(strategy="median")
    X_train_imp = pd.DataFrame(
        imputer.fit_transform(X_train),
        columns=feature_cols,
        index=X_train.index,
    )
    X_test_imp = pd.DataFrame(
        imputer.transform(X_test),
        columns=feature_cols,
        index=X_test.index,
    )
    X_all_imp = pd.DataFrame(
        imputer.transform(X),
        columns=feature_cols,
        index=X.index,
    )

    # 先训练一个测试版，看代理效果
    probe_model = RandomForestRegressor(
        n_estimators=N_ESTIMATORS,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        min_samples_leaf=MIN_SAMPLES_LEAF,
    )
    probe_model.fit(X_train_imp, y_train)
    y_pred_test = probe_model.predict(X_test_imp) if len(X_test_imp) > 0 else np.array([])

    metrics = {
        "target": TARGET_COL,
        "explained_output": AURORA_OUTPUT_COL,
        "n_samples": int(len(df)),
        "n_features": int(len(feature_cols)),
        "weight_min": WEIGHT_MIN,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
    }

    if len(X_test_imp) > 0:
        metrics["test_r2"] = float(r2_score(y_test, y_pred_test))
        metrics["test_mae"] = float(mean_absolute_error(y_test, y_pred_test))
        metrics["test_rmse"] = float(np.sqrt(np.mean((y_test - y_pred_test) ** 2)))
    else:
        metrics["test_r2"] = None
        metrics["test_mae"] = None
        metrics["test_rmse"] = None

    # 再在全量样本上重训最终代理模型
    model = RandomForestRegressor(
        n_estimators=N_ESTIMATORS,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        min_samples_leaf=MIN_SAMPLES_LEAF,
    )
    model.fit(X_all_imp, y)
    y_pred_all = model.predict(X_all_imp)

    metrics["all_r2"] = float(r2_score(y, y_pred_all))
    metrics["all_mae"] = float(mean_absolute_error(y, y_pred_all))
    metrics["all_rmse"] = float(np.sqrt(np.mean((y - y_pred_all) ** 2)))

    save_json(metrics, OUT_DIR / "surrogate_metrics.json")

    # 代理预测结果导出
    pred_df = pd.DataFrame({
        "date": df["date"],
        "aurora_output": y,
        "surrogate_pred": y_pred_all,
        "abs_error": np.abs(y - y_pred_all),
    })
    pred_df.to_csv(
        OUT_DIR / "surrogate_fit_vs_aurora.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # =========================
    # 计算 SHAP
    # =========================
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_all_imp)
    if isinstance(shap_values, list):
        if len(shap_values) != 1:
            raise ValueError(f"SHAP 返回 list，长度为 {len(shap_values)}，当前脚本只支持单输出回归。")
        shap_values = shap_values[0]
    shap_values = np.asarray(shap_values, dtype=np.float64)

    # 兼容 expected_value 可能是 array
    base_value = float(np.array(explainer.expected_value).reshape(-1)[0])

    # 特征重要性
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    imp_df = pd.DataFrame({
        "feature": feature_cols,
        "mean_abs_shap": mean_abs_shap,
        "model_feature_importance": model.feature_importances_,
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    imp_df.to_csv(
        OUT_DIR / "shap_feature_importance.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # 保存 top20 文本摘要
    top_lines = []
    top_lines.append("SHAP 运行摘要")
    top_lines.append("=" * 60)
    top_lines.append(f"解释目标：{TARGET_COL}")
    top_lines.append(f"被解释输出：Aurora 的 {AURORA_OUTPUT_COL}")
    top_lines.append("解释方式：结构化特征 -> 代理模型 -> Tree SHAP")
    top_lines.append(f"样本数：{len(df)}")
    top_lines.append(f"特征数：{len(feature_cols)}")
    top_lines.append(f"代理模型全样本 R2：{metrics['all_r2']:.6f}")
    if metrics["test_r2"] is not None:
        top_lines.append(f"代理模型测试集 R2：{metrics['test_r2']:.6f}")
    top_lines.append("")
    top_lines.append("Top20 重要特征（按 mean_abs_shap 排序）:")
    for i, row in imp_df.head(20).iterrows():
        top_lines.append(f"{i+1:02d}. {row['feature']}    mean_abs_shap={row['mean_abs_shap']:.6f}")

    with open(OUT_DIR / "shap_summary.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(top_lines))

    # 保存 top10 特征各样本 SHAP 值
    top10 = imp_df["feature"].head(10).tolist()
    top10_idx = [feature_cols.index(c) for c in top10]
    shap_top10_df = pd.DataFrame({
        "date": df["date"]
    })
    for c, idx in zip(top10, top10_idx):
        shap_top10_df[c] = shap_values[:, idx]
    shap_top10_df.to_csv(
        OUT_DIR / "shap_values_top10_by_date.csv",
        index=False,
        encoding="utf-8-sig"
    )

    np.save(OUT_DIR / "shap_values.npy", shap_values)
    X_all_imp.to_csv(OUT_DIR / "shap_feature_matrix_used.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame({
        "feature": feature_cols,
        "pretty_feature": pretty_feature_names(feature_cols),
    }).to_csv(OUT_DIR / "shap_feature_name_map.csv", index=False, encoding="utf-8-sig")

    # =========================
    # 5) 画图
    # =========================
    # 5.1 beeswarm：保留 SHAP 经典风格，但压缩字体和留白
    plot_shap_beeswarm(
        shap_values=shap_values,
        X_df=X_all_imp,
        out_path=OUT_DIR / "shap_summary_beeswarm",
        title="Global SHAP summary for y_agri",
        max_display=MAX_DISPLAY,
    )

    # 5.2 bar：自定义条形图，补充百分比；另存 symlog 版本看长尾特征
    plot_importance_bar(
        imp_df=imp_df,
        out_path=OUT_DIR / "shap_summary_bar",
        title="Global SHAP feature importance",
        topk=MAX_DISPLAY,
    )
    plot_importance_bar(
        imp_df=imp_df,
        out_path=OUT_DIR / "shap_summary_bar_symlog",
        title="Global SHAP feature importance (long-tail view)",
        topk=MAX_DISPLAY,
        log_scale=True,
    )

    # 5.3 waterfall：用最后一个样本
    waterfall_idx = len(df) - 1
    waterfall_date = pd.to_datetime(df.iloc[waterfall_idx]["date"]).strftime("%Y-%m-%d")
    plot_shap_waterfall(
        shap_values_row=shap_values[waterfall_idx],
        base_value=base_value,
        data_row=X_all_imp.iloc[waterfall_idx],
        out_path=OUT_DIR / "shap_waterfall_latest",
        title=f"Local SHAP waterfall for y_agri ({waterfall_date})",
        max_display=18,
    )

    # 5.4 dependence：画前4个最重要特征，单图 + 拼图
    top_dep_features = imp_df["feature"].head(4).tolist()
    for f_name in top_dep_features:
        plot_dependence(
            feature=f_name,
            shap_values=shap_values,
            X_df=X_all_imp,
            feature_names=feature_cols,
            out_path=OUT_DIR / f"shap_dependence_{safe_stem(f_name)}",
            title_prefix="SHAP dependence",
        )

    plot_dependence_grid(
        features=top_dep_features,
        shap_values=shap_values,
        X_df=X_all_imp,
        feature_names=feature_cols,
        out_path=OUT_DIR / "shap_dependence_grid_top4",
        title="Top-feature SHAP dependence",
    )

    # 5.5 时间热力图 + 代理拟合诊断
    plot_shap_heatmap_by_date(
        shap_by_date_df=shap_top10_df,
        out_path=OUT_DIR / "shap_top10_over_time",
        title="Top-10 SHAP values over time",
    )
    plot_surrogate_fit(
        pred_df=pred_df,
        out_path=OUT_DIR / "shap_surrogate_fit",
        title="Surrogate model fit used for SHAP",
    )

    print("=" * 68)
    print("SHAP 已完成")
    print(f"输出目录：{OUT_DIR}")
    print(f"样本数：{len(df)}")
    print(f"特征数：{len(feature_cols)}")
    print(f"代理模型全样本 R2：{metrics['all_r2']:.6f}")
    if metrics["test_r2"] is not None:
        print(f"代理模型测试集 R2：{metrics['test_r2']:.6f}")
    print("=" * 68)


# =========================================================
# 6) 主函数
# =========================================================
def main() -> None:
    ensure_dir(OUT_DIR)
    paths = configure_input_paths()
    print(f"[paths] TeamB: {paths['team_b_dir']}")
    print(f"[paths] TeamC prediction: {paths['pred_dir']}")
    df, feature_cols = prepare_dataset(paths)
    fit_surrogate_and_shap(df, feature_cols)


if __name__ == "__main__":
    main()
