# -*- coding: utf-8 -*-
r"""
从 Aurora 导出的 multimodal embeddings 做 SHAP
输入固定：
E:\pycharm\Agno_prediction\FOR_PAPER\multimodal_embeddings

输出固定：
E:\pycharm\Agno_prediction\FOR_PAPER\figs\MULTIMODAL_SHAP
"""

from __future__ import annotations

import json
import traceback
from pathlib import Path
import time

from tqdm import tqdm

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error

from shap_plot_utils import (
    plot_dependence_grid,
    plot_group_donut,
    plot_group_importance_bar,
    plot_importance_bar,
    plot_shap_beeswarm,
    plot_shap_waterfall,
    pretty_feature_names,
)

try:
    import shap
except ImportError as e:
    raise SystemExit("未安装 shap，请先执行：pip install shap") from e


# =========================================================
# 1) 固定路径
# =========================================================
PROJECT_ROOT = Path(__file__).resolve().parents[1]
PRED_RUN = "latest"

EMB_DIR = PROJECT_ROOT / "FOR_PAPER" / "multimodal_embeddings"
OUT_DIR = PROJECT_ROOT / "FOR_PAPER" / "figs" / "MULTIMODAL_SHAP"

PRED_BASE = PROJECT_ROOT / "teamC_aurora" / "outputs" / "prediction" / "y_agri"
FIT_PATH = PRED_BASE / PRED_RUN / "fit_1step.csv"

TARGET_OUTPUT_COL = "y_fit_1step"

# 显示 Top 特征数
MAX_DISPLAY = 25

# 随机种子
RANDOM_STATE = 42

# 随机森林树数
N_ESTIMATORS = 300

# 随机森林每批追加多少棵树（越小进度越细，越大越快）
RF_BATCH_SIZE = 10

# SHAP 每批样本数（越小进度越细，越稳；越大可能更快）
SHAP_BATCH_SIZE = 128


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def save_json(obj: dict, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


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


def configure_input_paths() -> Path:
    global FIT_PATH
    pred_dir = resolve_run_dir(PRED_BASE, PRED_RUN, "pred_")
    FIT_PATH = pred_dir / "fit_1step.csv"
    return pred_dir


def load_embeddings():
    time_path = EMB_DIR / "time_feat.npy"
    vision_path = EMB_DIR / "vision_feat.npy"
    text_path = EMB_DIR / "text_feat.npy"

    if not time_path.exists():
        raise FileNotFoundError(f"未找到 {time_path}")
    if not vision_path.exists():
        raise FileNotFoundError(f"未找到 {vision_path}")

    time_feat = np.load(time_path)
    vision_feat = np.load(vision_path)

    if text_path.exists():
        text_feat = np.load(text_path)
        has_text = True
    else:
        text_feat = None
        has_text = False

    return time_feat, vision_feat, text_feat, has_text


def build_feature_matrix(time_feat, vision_feat, text_feat, has_text):
    time_names = [f"time_{i}" for i in range(time_feat.shape[1])]
    vision_names = [f"vision_{i}" for i in range(vision_feat.shape[1])]

    if has_text:
        text_names = [f"text_{i}" for i in range(text_feat.shape[1])]
        X = np.concatenate([time_feat, vision_feat, text_feat], axis=1)
        feature_names = time_names + vision_names + text_names
    else:
        X = np.concatenate([time_feat, vision_feat], axis=1)
        feature_names = time_names + vision_names

    return X, feature_names


def get_modality_slices(time_feat, vision_feat, text_feat, has_text):
    tdim = time_feat.shape[1]
    vdim = vision_feat.shape[1]

    slices = {
        "time": slice(0, tdim),
        "vision": slice(tdim, tdim + vdim),
    }

    if has_text:
        xdim = text_feat.shape[1]
        slices["text"] = slice(tdim + vdim, tdim + vdim + xdim)

    return slices


def load_target(n_samples: int):
    fit_df = pd.read_csv(FIT_PATH)
    if TARGET_OUTPUT_COL not in fit_df.columns:
        raise ValueError(f"{FIT_PATH} 中没有列 {TARGET_OUTPUT_COL}")

    y = fit_df[TARGET_OUTPUT_COL].to_numpy()
    y = y[np.isfinite(y)]

    usable_n = min(n_samples, len(y))
    if usable_n <= 1:
        raise ValueError(
            f"可用样本数过少：embedding={n_samples}, fit_1step有效行={len(y)}"
        )

    if usable_n < n_samples:
        print(f"[warn] embedding样本数({n_samples}) > fit_1step有效行数({len(y)}), 将自动截断到 {usable_n}")
    elif usable_n < len(y):
        print(f"[warn] fit_1step有效行数({len(y)}) > embedding样本数({n_samples}), 将自动截断到 {usable_n}")

    return y[:usable_n], usable_n


def plot_group_importance(group_df: pd.DataFrame):
    plot_group_importance_bar(
        group_df=group_df,
        out_path=OUT_DIR / "multimodal_shap_group_importance",
        title="Multimodal SHAP importance by modality",
        value_col="mean_abs_shap_sum",
    )
    plot_group_importance_bar(
        group_df=group_df,
        out_path=OUT_DIR / "multimodal_shap_group_importance_mean",
        title="Mean SHAP importance per embedding dimension",
        value_col="mean_abs_shap_mean",
    )
    plot_group_donut(
        group_df=group_df,
        out_path=OUT_DIR / "multimodal_shap_group_share",
        title="Modality contribution share",
        value_col="mean_abs_shap_sum",
    )


def plot_top_feature_bar(imp_df: pd.DataFrame, topk: int = 20):
    plot_importance_bar(
        imp_df=imp_df,
        out_path=OUT_DIR / "multimodal_shap_top_features",
        title="Top multimodal embedding features by SHAP",
        topk=topk,
        group_col="group",
    )
    plot_importance_bar(
        imp_df=imp_df,
        out_path=OUT_DIR / "multimodal_shap_top_features_symlog",
        title="Top multimodal embedding features by SHAP (long-tail view)",
        topk=topk,
        group_col="group",
        log_scale=True,
    )


def fit_random_forest_with_progress(
    X_df: pd.DataFrame,
    y: np.ndarray,
    n_estimators: int = 300,
    batch_size: int = 10,
    random_state: int = 42,
):
    """
    用 warm_start 分批训练随机森林，并显示真实训练进度条。
    """
    model = RandomForestRegressor(
        n_estimators=0,
        warm_start=True,
        random_state=random_state,
        n_jobs=-1,
        min_samples_leaf=2,
    )

    current_trees = 0
    with tqdm(total=n_estimators, desc="RF训练", ncols=100, leave=True) as rf_pbar:
        while current_trees < n_estimators:
            current_trees = min(current_trees + batch_size, n_estimators)
            model.set_params(n_estimators=current_trees)
            model.fit(X_df, y)
            rf_pbar.n = current_trees
            rf_pbar.set_postfix_str(f"trees={current_trees}/{n_estimators}")
            rf_pbar.refresh()

    return model


def compute_shap_values_in_batches(
    explainer,
    X_df: pd.DataFrame,
    batch_size: int = 128,
):
    """
    分批计算 SHAP 值，显示真实进度条。
    对高维 embedding + RF 的场景，关闭 additivity check，避免数值校验误报。
    """
    parts = []
    n = len(X_df)

    with tqdm(total=n, desc="SHAP计算", ncols=100, leave=True) as shap_pbar:
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            x_batch = X_df.iloc[start:end]

            sv = explainer.shap_values(
                x_batch,
                check_additivity=False,
            )

            # 某些 shap 版本 / 模型输出格式下，可能返回 list
            if isinstance(sv, list):
                if len(sv) != 1:
                    raise ValueError(f"SHAP 返回 list，长度为 {len(sv)}，当前脚本只支持单输出回归。")
                sv = sv[0]

            sv = np.asarray(sv, dtype=np.float64)

            # 防御性检查
            if sv.ndim != 2:
                raise ValueError(f"SHAP 返回维度异常: sv.shape={sv.shape}, 期望二维 (batch, features)")
            if sv.shape[0] != len(x_batch):
                raise ValueError(
                    f"SHAP 行数异常: sv.shape={sv.shape}, x_batch.shape={x_batch.shape}"
                )

            parts.append(sv)
            shap_pbar.update(end - start)
            shap_pbar.set_postfix_str(f"rows={end}/{n}")

    shap_values = np.vstack(parts)
    return shap_values


def main():
    ensure_dir(OUT_DIR)
    pred_dir = configure_input_paths()
    print(f"[paths] TeamC prediction: {pred_dir}")

    total_steps = 12
    pbar = tqdm(total=total_steps, desc="multimodal_shap", ncols=100)

    t0 = time.time()

    def step(msg: str):
        pbar.update(1)
        pbar.set_postfix_str(msg)

    print("[1/12] 读取 embeddings...")
    time_feat, vision_feat, text_feat, has_text = load_embeddings()
    step("embeddings loaded")

    print("[2/12] 构建特征矩阵...")
    X, feature_names = build_feature_matrix(time_feat, vision_feat, text_feat, has_text)
    modality_slices = get_modality_slices(time_feat, vision_feat, text_feat, has_text)
    step(f"X={X.shape}")

    print("[3/12] 读取目标列...")
    n_samples = X.shape[0]
    y, usable_n = load_target(n_samples)
    step(f"usable_n={usable_n}")

    print("[4/12] 样本截断并转 DataFrame...")
    X = X[:usable_n]
    y = y[:usable_n]
    X_df = pd.DataFrame(X, columns=feature_names)
    step(f"X_df={X_df.shape}")

    print("[5/12] 训练随机森林代理模型...")
    rf_t0 = time.time()
    model = fit_random_forest_with_progress(
        X_df=X_df,
        y=y,
        n_estimators=N_ESTIMATORS,
        batch_size=RF_BATCH_SIZE,
        random_state=RANDOM_STATE,
    )
    print(f"[info] 随机森林训练完成，耗时 {time.time() - rf_t0:.2f} 秒")
    step("rf fitted")

    print("[6/12] 代理模型预测并保存指标...")
    y_pred = model.predict(X_df)
    metrics = {
        "n_samples": int(usable_n),
        "n_features": int(X_df.shape[1]),
        "has_text": bool(has_text),
        "prediction_dir": str(pred_dir),
        "time_dim": int(time_feat.shape[1]),
        "vision_dim": int(vision_feat.shape[1]),
        "text_dim": int(text_feat.shape[1]) if has_text else 0,
        "all_r2": float(r2_score(y, y_pred)),
        "all_mae": float(mean_absolute_error(y, y_pred)),
        "all_rmse": float(np.sqrt(np.mean((y - y_pred) ** 2))),
    }
    save_json(metrics, OUT_DIR / "multimodal_shap_metrics.json")
    step(f"r2={metrics['all_r2']:.4f}")

    print("[7/12] 创建 SHAP explainer...")
    bg_n = min(200, len(X_df))
    background = X_df.sample(n=bg_n, random_state=RANDOM_STATE)

    explainer = shap.TreeExplainer(
        model,
        data=background,
        feature_perturbation="interventional",
    )
    step(f"explainer ready bg={bg_n}")

    print("[8/12] 计算 SHAP 值（这里最慢，请耐心等）...")
    shap_t0 = time.time()
    shap_values = compute_shap_values_in_batches(
        explainer=explainer,
        X_df=X_df,
        batch_size=SHAP_BATCH_SIZE,
    )
    base_value = float(np.array(explainer.expected_value).reshape(-1)[0])
    print(f"[info] SHAP 计算完成，耗时 {time.time() - shap_t0:.2f} 秒")
    step("shap done")

    print("[9/12] 统计特征重要性并导出 csv...")
    mean_abs_shap = np.abs(shap_values).mean(axis=0)

    groups = []
    for name in feature_names:
        if name.startswith("time_"):
            groups.append("time")
        elif name.startswith("vision_"):
            groups.append("vision")
        else:
            groups.append("text")

    imp_df = pd.DataFrame({
        "feature": feature_names,
        "group": groups,
        "mean_abs_shap": mean_abs_shap,
        "model_feature_importance": model.feature_importances_,
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)

    imp_df.to_csv(
        OUT_DIR / "multimodal_shap_feature_importance.csv",
        index=False,
        encoding="utf-8-sig"
    )
    pd.DataFrame({
        "feature": feature_names,
        "pretty_feature": pretty_feature_names(feature_names),
        "group": groups,
    }).to_csv(
        OUT_DIR / "multimodal_shap_feature_name_map.csv",
        index=False,
        encoding="utf-8-sig"
    )
    np.save(OUT_DIR / "multimodal_shap_values.npy", shap_values)

    group_rows = []
    for g, s in modality_slices.items():
        group_rows.append({
            "group": g,
            "mean_abs_shap_sum": float(np.abs(shap_values[:, s]).mean(axis=0).sum()),
            "mean_abs_shap_mean": float(np.abs(shap_values[:, s]).mean()),
            "n_dim": int(s.stop - s.start),
        })
    group_df = (
        pd.DataFrame(group_rows)
        .sort_values("mean_abs_shap_sum", ascending=False)
        .reset_index(drop=True)
    )
    group_df.to_csv(
        OUT_DIR / "multimodal_shap_group_importance.csv",
        index=False,
        encoding="utf-8-sig"
    )

    pred_df = pd.DataFrame({
        "aurora_output": y,
        "surrogate_pred": y_pred,
        "abs_error": np.abs(y - y_pred),
    })
    pred_df.to_csv(
        OUT_DIR / "multimodal_shap_surrogate_fit.csv",
        index=False,
        encoding="utf-8-sig"
    )
    step("csv saved")

    print("[10/12] 画图1-2：模态级重要性、Top特征...")
    plot_group_importance(group_df)
    plot_top_feature_bar(imp_df, topk=20)
    step("fig1-2 saved")

    print("[11/12] 画图3-5：beeswarm / bar / waterfall...")
    plot_shap_beeswarm(
        shap_values=shap_values,
        X_df=X_df,
        out_path=OUT_DIR / "multimodal_shap_summary_beeswarm",
        title="Multimodal SHAP summary for y_agri",
        max_display=MAX_DISPLAY,
    )

    plot_importance_bar(
        imp_df=imp_df,
        out_path=OUT_DIR / "multimodal_shap_summary_bar",
        title="Multimodal SHAP feature importance",
        topk=MAX_DISPLAY,
        group_col="group",
    )

    idx = len(X_df) - 1
    plot_shap_waterfall(
        shap_values_row=shap_values[idx],
        base_value=base_value,
        data_row=X_df.iloc[idx],
        out_path=OUT_DIR / "multimodal_shap_waterfall_latest",
        title="Local multimodal SHAP waterfall for y_agri",
        max_display=18,
    )

    plot_dependence_grid(
        features=imp_df["feature"].head(4).tolist(),
        shap_values=shap_values,
        X_df=X_df,
        feature_names=feature_names,
        out_path=OUT_DIR / "multimodal_shap_dependence_grid_top4",
        title="Top embedding-feature SHAP dependence",
    )
    step("fig3-5 saved")

    print("[12/12] 写摘要文本...")
    lines = []
    lines.append("y_agri 多模态 SHAP 摘要")
    lines.append("=" * 68)
    lines.append(f"embedding输入目录: {EMB_DIR}")
    lines.append(f"图输出目录: {OUT_DIR}")
    lines.append(f"样本数: {usable_n}")
    lines.append(f"总特征维度: {X_df.shape[1]}")
    lines.append(f"代理模型 R2: {metrics['all_r2']:.6f}")
    lines.append("")
    lines.append("模态级重要性:")
    for _, row in group_df.iterrows():
        lines.append(
            f"- {row['group']}: sum={row['mean_abs_shap_sum']:.6f}, "
            f"mean={row['mean_abs_shap_mean']:.6f}, dim={row['n_dim']}"
        )
    lines.append("")
    lines.append("Top20 特征:")
    for i, row in imp_df.head(20).iterrows():
        lines.append(
            f"{i+1:02d}. [{row['group']}] {row['feature']}  mean_abs_shap={row['mean_abs_shap']:.6f}"
        )

    with open(OUT_DIR / "multimodal_shap_summary.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    step("summary saved")

    pbar.close()

    print("=" * 68)
    print("多模态 SHAP 完成")
    print(f"输入目录: {EMB_DIR}")
    print(f"输出目录: {OUT_DIR}")
    print(f"样本数: {usable_n}")
    print(f"R2: {metrics['all_r2']:.6f}")
    print(f"总耗时: {time.time() - t0:.2f} 秒")
    print(group_df.to_string(index=False))
    print("=" * 68)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("\n" + "=" * 80)
        print("[ERROR] 脚本运行失败")
        print(f"[ERROR] 类型: {type(e).__name__}")
        print(f"[ERROR] 信息: {e}")
        print("[ERROR] 详细堆栈如下：")
        traceback.print_exc()
        print("=" * 80)
        raise
