#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Cu-Ni-Si 合金正向预测：XGBoost、SVR、BPNN，10组参数×重复10折CV。

from __future__ import annotations

import argparse
import json
import logging
import math
import time
import warnings
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.font_manager import FontProperties
from sklearn.compose import TransformedTargetRegressor
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.svm import SVR
from xgboost import XGBRegressor


SEED = 42
TEST_SIZE = 0.20
N_REPEATS = 10
N_SPLITS = 10

NUMERIC_FEATURES = [
    "Cu（wt%）", "Ni（wt%）", "Si（wt%）", "Cr（wt%）", "Zr（wt%）",
    "Mg（wt%）", "P（wt%）", "Co（wt%）", "Ti（wt%）", "Zn（wt%）",
    "固溶温度_℃", "固溶时间_h", "冷变形量_%",
    "是否时效（时效过为1，未时效为0）", "时效温度_℃", "时效时间_h",
]
CATEGORICAL_FEATURES = ["加工路径"]
TARGETS = {"UTS": "抗拉强度_MPa", "EC": "电导率_%IACS"}
MODELS = ["XGBoost", "SVM", "BPNN"]
TARGET_ORDER = ["UTS", "EC"]


def parameter_sets() -> dict[str, list[dict[str, Any]]]:
    """各算法10组候选组合。范围围绕小样本回归的复杂度与正则化设置。"""
    return {
        "XGBoost": [
            {"max_depth": 2, "learning_rate": 0.03, "n_estimators": 150, "min_child_weight": 1, "subsample": 0.80, "colsample_bytree": 0.80, "reg_lambda": 1.0},
            {"max_depth": 2, "learning_rate": 0.05, "n_estimators": 250, "min_child_weight": 1, "subsample": 0.90, "colsample_bytree": 0.90, "reg_lambda": 1.0},
            {"max_depth": 2, "learning_rate": 0.08, "n_estimators": 350, "min_child_weight": 1, "subsample": 1.00, "colsample_bytree": 0.90, "reg_lambda": 2.0},
            {"max_depth": 3, "learning_rate": 0.03, "n_estimators": 200, "min_child_weight": 1, "subsample": 0.80, "colsample_bytree": 0.90, "reg_lambda": 1.0},
            {"max_depth": 3, "learning_rate": 0.05, "n_estimators": 300, "min_child_weight": 1, "subsample": 0.90, "colsample_bytree": 0.90, "reg_lambda": 1.0},
            {"max_depth": 3, "learning_rate": 0.08, "n_estimators": 400, "min_child_weight": 2, "subsample": 1.00, "colsample_bytree": 0.90, "reg_lambda": 2.0},
            {"max_depth": 4, "learning_rate": 0.03, "n_estimators": 250, "min_child_weight": 1, "subsample": 0.80, "colsample_bytree": 0.80, "reg_lambda": 2.0},
            {"max_depth": 4, "learning_rate": 0.05, "n_estimators": 400, "min_child_weight": 2, "subsample": 0.90, "colsample_bytree": 0.90, "reg_lambda": 3.0},
            {"max_depth": 5, "learning_rate": 0.03, "n_estimators": 300, "min_child_weight": 2, "subsample": 0.80, "colsample_bytree": 0.80, "reg_lambda": 3.0},
            {"max_depth": 5, "learning_rate": 0.05, "n_estimators": 400, "min_child_weight": 3, "subsample": 0.90, "colsample_bytree": 0.90, "reg_lambda": 5.0},
        ],
        "SVM": [
            {"kernel": "rbf", "C": 0.1, "gamma": "scale", "epsilon": 0.01},
            {"kernel": "rbf", "C": 1.0, "gamma": "scale", "epsilon": 0.01},
            {"kernel": "rbf", "C": 10.0, "gamma": "scale", "epsilon": 0.01},
            {"kernel": "rbf", "C": 100.0, "gamma": "scale", "epsilon": 0.01},
            {"kernel": "rbf", "C": 1.0, "gamma": 0.01, "epsilon": 0.01},
            {"kernel": "rbf", "C": 10.0, "gamma": 0.01, "epsilon": 0.01},
            {"kernel": "rbf", "C": 10.0, "gamma": 0.05, "epsilon": 0.01},
            {"kernel": "rbf", "C": 10.0, "gamma": 0.20, "epsilon": 0.01},
            {"kernel": "linear", "C": 1.0, "gamma": "scale", "epsilon": 0.01},
            {"kernel": "linear", "C": 10.0, "gamma": "scale", "epsilon": 0.05},
        ],
        "BPNN": [
            {"hidden_layer_sizes": (8,), "learning_rate_init": 0.001, "alpha": 0.0001},
            {"hidden_layer_sizes": (16,), "learning_rate_init": 0.001, "alpha": 0.001},
            {"hidden_layer_sizes": (32,), "learning_rate_init": 0.001, "alpha": 0.01},
            {"hidden_layer_sizes": (8, 8), "learning_rate_init": 0.001, "alpha": 0.001},
            {"hidden_layer_sizes": (16, 8), "learning_rate_init": 0.001, "alpha": 0.01},
            {"hidden_layer_sizes": (16, 16), "learning_rate_init": 0.001, "alpha": 0.001},
            {"hidden_layer_sizes": (32, 16), "learning_rate_init": 0.0005, "alpha": 0.01},
            {"hidden_layer_sizes": (32, 32), "learning_rate_init": 0.0005, "alpha": 0.1},
            {"hidden_layer_sizes": (16, 16, 8), "learning_rate_init": 0.0005, "alpha": 0.01},
            {"hidden_layer_sizes": (24, 12), "learning_rate_init": 0.0005, "alpha": 0.001},
        ],
    }


def json_params(params: dict[str, Any]) -> str:
    cleaned = {k: list(v) if isinstance(v, tuple) else v for k, v in params.items()}
    return json.dumps(cleaned, ensure_ascii=False, sort_keys=True)


def make_estimator(model_name: str, params: dict[str, Any], random_state: int) -> TransformedTargetRegressor:
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", MinMaxScaler(feature_range=(0, 1)), NUMERIC_FEATURES),
            ("process", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    if model_name == "XGBoost":
        model = XGBRegressor(
            objective="reg:squarederror",
            random_state=random_state,
            n_jobs=1,
            tree_method="hist",
            verbosity=0,
            **params,
        )
    elif model_name == "SVM":
        model = SVR(**params)
    elif model_name == "BPNN":
        model = MLPRegressor(
            activation="relu",
            solver="adam",
            max_iter=1500,
            tol=1e-4,
            early_stopping=False,
            shuffle=True,
            random_state=random_state,
            **params,
        )
    else:
        raise ValueError(f"未知模型：{model_name}")

    pipeline = Pipeline([("preprocessor", preprocessor), ("regressor", model)])
    return TransformedTargetRegressor(regressor=pipeline, transformer=MinMaxScaler(feature_range=(0, 1)))


def read_data(input_path: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]]:
    if not input_path.exists():
        raise FileNotFoundError(f"找不到输入文件：{input_path}")
    frame = pd.read_excel(input_path, sheet_name="Sheet1")
    required = NUMERIC_FEATURES + CATEGORICAL_FEATURES + list(TARGETS.values())
    missing_columns = sorted(set(required) - set(frame.columns))
    if missing_columns:
        raise ValueError(f"Excel缺少建模字段：{missing_columns}")

    age_flag = "是否时效（时效过为1，未时效为0）"
    age_columns = ["时效温度_℃", "时效时间_h"]
    missing_age = frame[age_columns].isna().any(axis=1)
    unaged = pd.to_numeric(frame[age_flag], errors="coerce").eq(0)
    if (missing_age & ~unaged).any():
        bad_rows = (np.flatnonzero((missing_age & ~unaged).to_numpy()) + 2).tolist()
        raise ValueError(f"已时效样本缺少时效参数，Excel行号：{bad_rows}")
    frame = frame.copy()
    frame[age_columns] = frame[age_columns].fillna(0.0)

    numeric_columns = NUMERIC_FEATURES + list(TARGETS.values())
    numeric = frame[numeric_columns].apply(pd.to_numeric, errors="coerce")
    if numeric.isna().any().any():
        invalid = np.argwhere(numeric.isna().to_numpy())
        preview = [(int(row) + 2, numeric.columns[int(col)]) for row, col in invalid[:20]]
        raise ValueError(f"数值建模字段存在缺失或无法转换的值：{preview}")
    if frame[CATEGORICAL_FEATURES].isna().any().any():
        raise ValueError("加工路径存在缺失值，无法进行独热编码。")
    if (numeric[list(TARGETS.values())] <= 0).any().any():
        raise ValueError("目标值含0或负数，MAPE不适用，请先核查数据。")

    X = pd.concat(
        [numeric[NUMERIC_FEATURES].astype(float), frame[CATEGORICAL_FEATURES].astype(str)],
        axis=1,
    )
    y = {key: numeric[column].to_numpy(dtype=float) for key, column in TARGETS.items()}
    return frame, X, y


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "R2": float(r2_score(y_true, y_pred)),
        "RMSE": float(math.sqrt(mean_squared_error(y_true, y_pred))),
        "MAPE_pct": float(mean_absolute_percentage_error(y_true, y_pred) * 100.0),
    }


def repeated_fold_splits(n_samples: int) -> list[tuple[int, int, np.ndarray, np.ndarray]]:
    splits: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    for repeat in range(1, N_REPEATS + 1):
        cv = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED + repeat - 1)
        for fold, (train_idx, valid_idx) in enumerate(cv.split(np.arange(n_samples)), start=1):
            splits.append((repeat, fold, train_idx, valid_idx))
    return splits


def run_cross_validation(
    frame: pd.DataFrame,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    train_source_indices: np.ndarray,
    param_grid: dict[str, list[dict[str, Any]]],
    logger: logging.Logger,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[tuple[str, str], dict[str, Any]]]:
    fold_rows: list[dict[str, Any]] = []
    params_rows: list[dict[str, Any]] = []
    selected: dict[tuple[str, str], dict[str, Any]] = {}
    splits = repeated_fold_splits(len(X_train))
    total_fits = len(MODELS) * len(TARGET_ORDER) * 10 * len(splits)
    done_fits = 0
    logger.info("交叉验证拟合总数：%d（3算法×2目标×10组×100折）", total_fits)

    for model_name in MODELS:
        for target_name in TARGET_ORDER:
            candidate_rows: list[dict[str, Any]] = []
            candidates = param_grid[model_name]
            for param_id, params in enumerate(candidates, start=1):
                for repeat, fold, fit_idx, valid_idx in splits:
                    random_state = SEED + repeat * 100 + fold
                    estimator = make_estimator(model_name, params, random_state=random_state)
                    fit_warnings: list[warnings.WarningMessage]
                    with warnings.catch_warnings(record=True) as fit_warnings:
                        warnings.simplefilter("always")
                        estimator.fit(X_train.iloc[fit_idx], y_train[fit_idx])
                    train_pred = np.asarray(estimator.predict(X_train.iloc[fit_idx]), dtype=float).reshape(-1)
                    valid_pred = np.asarray(estimator.predict(X_train.iloc[valid_idx]), dtype=float).reshape(-1)
                    train_metrics = metrics(y_train[fit_idx], train_pred)
                    valid_metrics = metrics(y_train[valid_idx], valid_pred)
                    original_valid_rows = (train_source_indices[valid_idx] + 2).astype(int)
                    valid_ids = frame.iloc[train_source_indices[valid_idx]]["记录ID"].astype(str).tolist()
                    convergence_warnings = sum(issubclass(item.category, ConvergenceWarning) for item in fit_warnings)

                    row = {
                        "模型": model_name,
                        "目标": target_name,
                        "超参数组": param_id,
                        "超参数": json_params(params),
                        "重复十折编号": repeat,
                        "十折中的折号": fold,
                        "折内训练数": len(fit_idx),
                        "验证集样本数": len(valid_idx),
                        "验证集Excel行号": ",".join(map(str, original_valid_rows.tolist())),
                        "验证集记录ID": ",".join(valid_ids),
                        "训练_R2": train_metrics["R2"],
                        "训练_RMSE": train_metrics["RMSE"],
                        "训练_MAPE_%": train_metrics["MAPE_pct"],
                        "验证_R2": valid_metrics["R2"],
                        "验证_RMSE": valid_metrics["RMSE"],
                        "验证_MAPE_%": valid_metrics["MAPE_pct"],
                        "BPNN收敛警告数": convergence_warnings,
                    }
                    fold_rows.append(row)
                    candidate_rows.append(row)
                    done_fits += 1

                if param_id in (5, 10):
                    logger.info("%s-%s：已完成候选组 %d/10，累计拟合 %d/%d", model_name, target_name, param_id, done_fits, total_fits)

            candidate_frame = pd.DataFrame(candidate_rows)
            # 每组参数跨100个验证折的均值与标准差；RMSE均值是选参主指标。
            agg: dict[str, tuple[str, str]] = {}
            for column in ["训练_R2", "训练_RMSE", "训练_MAPE_%", "验证_R2", "验证_RMSE", "验证_MAPE_%"]:
                agg[f"{column}_均值"] = (column, "mean")
                agg[f"{column}_标准差"] = (column, "std")
            agg["BPNN收敛警告总数"] = ("BPNN收敛警告数", "sum")
            summary = candidate_frame.groupby("超参数组", as_index=False).agg(**agg)
            summary["模型"] = model_name
            summary["目标"] = target_name
            summary["超参数"] = [json_params(candidates[int(param_id) - 1]) for param_id in summary["超参数组"]]
            summary["验证_RMSE排名"] = summary["验证_RMSE_均值"].rank(method="min", ascending=True).astype(int)
            summary = summary.sort_values("超参数组").reset_index(drop=True)
            params_rows.extend(summary.to_dict(orient="records"))

            best_row = summary.sort_values(["验证_RMSE_均值", "验证_RMSE_标准差", "超参数组"]).iloc[0]
            best_id = int(best_row["超参数组"])
            selected[(model_name, target_name)] = {
                "param_id": best_id,
                "params": candidates[best_id - 1],
                "summary": best_row.to_dict(),
            }
            logger.info(
                "%s-%s最佳候选组=%d，CV验证RMSE均值=%.4f±%.4f",
                model_name,
                target_name,
                best_id,
                float(best_row["验证_RMSE_均值"]),
                float(best_row["验证_RMSE_标准差"]),
            )

    return pd.DataFrame(fold_rows), pd.DataFrame(params_rows), selected


def summarize_repeats(fold_df: pd.DataFrame) -> pd.DataFrame:
    metric_cols = ["训练_R2", "训练_RMSE", "训练_MAPE_%", "验证_R2", "验证_RMSE", "验证_MAPE_%"]
    grouped = fold_df.groupby(["模型", "目标", "超参数组", "超参数", "重复十折编号"], as_index=False)[metric_cols].mean()
    return grouped.rename(columns={col: f"{col}_十折均值" for col in metric_cols})


def duplicate_diagnostics(X: pd.DataFrame, train_idx: np.ndarray, test_idx: np.ndarray) -> dict[str, int]:
    duplicate_rows = int(X.duplicated(keep=False).sum())
    duplicate_groups = int(X[X.duplicated(keep=False)].drop_duplicates().shape[0])
    train_unique = X.iloc[train_idx].drop_duplicates()
    test_unique = X.iloc[test_idx].drop_duplicates()
    overlap = train_unique.merge(test_unique, how="inner", on=NUMERIC_FEATURES + CATEGORICAL_FEATURES)
    return {
        "完全相同输入特征涉及样本行数": duplicate_rows,
        "完全相同输入特征组数": duplicate_groups,
        "训练集与测试集共有输入组数": int(len(overlap)),
    }


def table3_frame(final_metrics: dict[tuple[str, str], dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for model_name in MODELS:
        row: dict[str, Any] = {"模型": model_name}
        for split in ["训练集", "测试集"]:
            for target in TARGET_ORDER:
                result = final_metrics[(model_name, target)][split]
                for metric in ["R2", "MAPE_pct", "RMSE"]:
                    row[f"{split}_{target}_{metric}"] = result[metric]
        rows.append(row)
    return pd.DataFrame(rows)


def set_plot_fonts() -> tuple[FontProperties, FontProperties]:
    chinese_file = Path(r"C:\Windows\Fonts\msyh.ttc")
    times_file = Path(r"C:\Windows\Fonts\times.ttf")
    chinese = FontProperties(fname=str(chinese_file)) if chinese_file.exists() else FontProperties()
    english = FontProperties(fname=str(times_file)) if times_file.exists() else FontProperties()
    matplotlib.rcParams["axes.unicode_minus"] = False
    matplotlib.rcParams["mathtext.fontset"] = "stix"
    return chinese, english


def plot_table3(table: pd.DataFrame, output_dir: Path) -> None:
    _, english = set_plot_fonts()
    fig, ax = plt.subplots(figsize=(17, 3.4))
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.text(0.01, 0.93, "Table 3. Evaluation metrics of property prediction models", fontproperties=english, fontsize=15, weight="bold")
    left, right = 0.01, 0.99
    model_width = 0.10
    col_width = (right - left - model_width) / 12
    centers = [left + model_width / 2] + [left + model_width + col_width * (i + 0.5) for i in range(12)]
    top = 0.78
    row_h = 0.15
    ax.hlines([top, top - 2.4 * row_h, top - 5 * row_h], left, right, color="black", linewidth=[1.4, 0.8, 1.4])
    ax.hlines(top - row_h, left + model_width, right, color="black", linewidth=0.6)
    ax.text(centers[0], top - row_h, "Models", ha="center", va="center", fontproperties=english, fontsize=10, weight="bold")
    for group_index, split in enumerate(["Training set", "Testing set"]):
        start = 1 + group_index * 6
        ax.text(np.mean(centers[start:start + 6]), top - row_h * 0.38, split, ha="center", va="center", fontproperties=english, fontsize=11, weight="bold")
        gx0 = left + model_width + group_index * 6 * col_width
        ax.hlines(top - row_h, gx0, gx0 + 6 * col_width, color="black", linewidth=0.6)
        for target_index, target in enumerate(["UTS", "EC"]):
            start2 = start + target_index * 3
            ax.text(np.mean(centers[start2:start2 + 3]), top - row_h * 1.42, target, ha="center", va="center", fontproperties=english, fontsize=10, weight="bold")
            ax.hlines(top - row_h * 1.68, centers[start2] - col_width * 1.5, centers[start2 + 2] + col_width * 1.5, color="black", linewidth=0.5)
            for metric_index, metric in enumerate(["$R^2$", "MAPE (%)", "RMSE"]):
                ax.text(centers[start2 + metric_index], top - row_h * 2.0, metric, ha="center", va="center", fontproperties=english, fontsize=9, weight="bold")

    for model_index, model_name in enumerate(MODELS):
        y_pos = top - row_h * (2.75 + model_index)
        ax.text(centers[0], y_pos, model_name, ha="center", va="center", fontproperties=english, fontsize=9.5)
        values: list[str] = []
        for split in ["训练集", "测试集"]:
            for target in TARGET_ORDER:
                row = table.loc[table["模型"] == model_name].iloc[0]
                values.extend([
                    f"{row[f'{split}_{target}_R2']:.3f}",
                    f"{row[f'{split}_{target}_MAPE_pct']:.2f}",
                    f"{row[f'{split}_{target}_RMSE']:.2f}",
                ])
        for col_index, value in enumerate(values, start=1):
            ax.text(centers[col_index], y_pos, value, ha="center", va="center", fontproperties=english, fontsize=9.2)

    fig.savefig(output_dir / "表3_模型评价指标_600dpi.png", dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(output_dir / "表3_模型评价指标.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def axis_limits(values: np.ndarray, target: str) -> tuple[float, float]:
    low, high = float(np.min(values)), float(np.max(values))
    step = 100.0 if target == "UTS" else 5.0
    margin = 0.06 * max(high - low, step)
    return math.floor((low - margin) / step) * step, math.ceil((high + margin) / step) * step


def add_diagonal_background(ax: plt.Axes, low: float, high: float) -> None:
    n = 180
    x = np.linspace(0, 1, n)
    xx, yy = np.meshgrid(x, x)
    distance = np.abs(xx - yy)
    yellow = np.array([1.00, 0.96, 0.78])
    blue = np.array([0.76, 0.91, 0.94])
    weight = np.clip(distance * 2.0, 0, 1)[..., None]
    rgb = yellow * (1 - weight) + blue * weight
    ax.imshow(rgb, extent=(low, high, low, high), origin="lower", aspect="auto", alpha=0.70, zorder=0)


def plot_figure4(final_metrics: dict[tuple[str, str], dict[str, Any]], output_dir: Path) -> None:
    _, english = set_plot_fonts()
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 9.0), constrained_layout=True)
    panel_labels = [["(a)", "(c)", "(e)"], ["(b)", "(d)", "(f)"]]
    for col, model_name in enumerate(MODELS):
        for row, target in enumerate(TARGET_ORDER):
            ax = axes[row, col]
            result = final_metrics[(model_name, target)]
            actual_train = result["y_train"]
            pred_train = result["pred_train"]
            actual_test = result["y_test"]
            pred_test = result["pred_test"]
            all_values = np.concatenate([actual_train, pred_train, actual_test, pred_test])
            low, high = axis_limits(all_values, target)
            add_diagonal_background(ax, low, high)
            ax.plot([low, high], [low, high], color="#20a44a", linewidth=1.2, zorder=1)
            train_r2 = result["训练集"]["R2"]
            test_r2 = result["测试集"]["R2"]
            ax.scatter(actual_train, pred_train, s=30, c="#d62839", edgecolors="#a50f22", linewidths=0.6, alpha=0.86, label=f"Training: $R^2$={train_r2:.2f}", zorder=3)
            ax.scatter(actual_test, pred_test, s=36, c="#3578b8", edgecolors="#15528b", linewidths=0.7, alpha=0.92, label=f"Testing: $R^2$={test_r2:.2f}", zorder=4)
            ax.set_xlim(low, high)
            ax.set_ylim(low, high)
            ax.set_aspect("equal", adjustable="box")
            unit = "MPa" if target == "UTS" else "%IACS"
            ax.set_xlabel(f"True value ({target}, {unit})", fontproperties=english, fontsize=10)
            ax.set_ylabel(f"Predicted value ({target}, {unit})", fontproperties=english, fontsize=10)
            ax.set_title(model_name, fontproperties=english, fontsize=11, pad=7)
            ax.text(-0.16, 1.04, panel_labels[row][col], transform=ax.transAxes, fontproperties=english, fontsize=10)
            ax.tick_params(direction="in", labelsize=8.5)
            for spine in ax.spines.values():
                spine.set_linewidth(0.8)
            legend = ax.legend(loc="lower right", frameon=False, fontsize=8.5, handletextpad=0.4)
            for legend_text in legend.get_texts():
                legend_text.set_fontproperties(english)
    fig.savefig(output_dir / "图4_实际值与预测值_600dpi.png", dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(output_dir / "图4_实际值与预测值.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_report(
    output_dir: Path,
    input_path: Path,
    n_samples: int,
    train_n: int,
    test_n: int,
    best_summary: pd.DataFrame,
    table3: pd.DataFrame,
    diagnostics: dict[str, int],
    elapsed_seconds: float,
) -> None:
    lines = [
        "# Cu-Ni-Si合金正向预测训练说明",
        "",
        "## 数据与预处理",
        "",
        f"本次读取有效样本{n_samples}条，按8:2随机划分为训练集{train_n}条、独立测试集{test_n}条。划分随机种子为42。输入包含Cu、Ni、Si及Cr、Zr、Mg、P、Co、Ti、Zn共10项成分，固溶温度/时间、冷变形量、时效标记和时效温度/时间共6项数值工艺字段，以及加工路径类别。记录ID和合金名称仅用于追踪样本，不作为模型输入。",
        "",
        "参考论文使用Min-Max归一化。本次所有模型统一采用MinMaxScaler，将数值输入和目标值缩放到[0,1]；加工路径用独热编码。为避免数据泄漏，每个交叉验证折只在该折的训练子集拟合输入缩放器和目标缩放器，再处理该折验证样本。最终模型的缩放器只在完整训练集拟合。R²、RMSE和MAPE均在反变换回原始单位后计算。未时效样本缺失的时效温度和时间按0处理，程序会先检查缺失值是否只出现在未时效样本。",
        "",
        "## 参数搜索与交叉验证",
        "",
        "每个算法预先列出10组候选超参数。UTS和EC分别建模；每个候选组在10次独立的10折划分中逐折拟合，共100次拟合，并记录这一折的训练集与验证集R²、RMSE、MAPE。每折验证集样本数和原始Excel行号/记录ID都在逐折明细文件中。",
        "",
        "本次共完成3种算法×2个预测目标×10组候选参数×100折=6000次交叉验证拟合。对每组参数计算100个验证RMSE的均值和标准差，以平均验证RMSE最低为该算法、该目标的入选参数。R²和MAPE同时报告，但不参与本次参数排名。",
        "",
        "选参后，程序新建模型并固定入选参数，用完整训练集重新拟合6个最终模型（3算法×2目标）。随后对始终隔离的测试集预测一次。表3中的训练集指标是最终模型对已用于拟合的训练样本的拟合指标，测试集指标来自未参与调参和拟合的样本。",
        "",
        "## 交叉验证入选参数与均值",
        "",
        "|模型|目标|超参数组|候选参数|验证R²均值±标准差|验证RMSE均值±标准差|验证MAPE均值±标准差（%）|",
        "|---|---|---:|---|---:|---:|---:|",
    ]
    for _, row in best_summary.iterrows():
        lines.append(
            f"|{row['模型']}|{row['目标']}|{int(row['超参数组'])}|`{row['超参数']}`|"
            f"{row['验证_R2_均值']:.3f} ± {row['验证_R2_标准差']:.3f}|"
            f"{row['验证_RMSE_均值']:.2f} ± {row['验证_RMSE_标准差']:.2f}|"
            f"{row['验证_MAPE_%_均值']:.2f} ± {row['验证_MAPE_%_标准差']:.2f}|"
        )
    lines.extend(["", "## 最终模型指标", "", "|模型|训练UTS R²|训练UTS RMSE (MPa)|训练UTS MAPE (%)|测试UTS R²|测试UTS RMSE (MPa)|测试UTS MAPE (%)|训练EC R²|训练EC RMSE (%IACS)|训练EC MAPE (%)|测试EC R²|测试EC RMSE (%IACS)|测试EC MAPE (%)|", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for _, row in table3.iterrows():
        values = [row["模型"]]
        for split in ["训练集", "测试集"]:
            for target in ["UTS", "EC"]:
                values.extend([f"{row[f'{split}_{target}_R2']:.3f}", f"{row[f'{split}_{target}_RMSE']:.2f}", f"{row[f'{split}_{target}_MAPE_pct']:.2f}"])
        lines.append("|" + "|".join(values) + "|")
    lines.extend([
        "",
        "## 数据解释范围",
        "",
        f"输入特征完全相同的样本共有{diagnostics['完全相同输入特征涉及样本行数']}条、涉及{diagnostics['完全相同输入特征组数']}组；其中训练集和测试集之间共有{diagnostics['训练集与测试集共有输入组数']}组重复输入条件。随机划分与普通交叉验证会按用户要求保留这些记录，重复输入可能使验证结果偏乐观。数据量较小，最优参数仅表示在本次列出的10组候选中平均验证RMSE最低，不表示所有可能参数的全局最优。",
        "",
        "## 文件说明",
        "",
        "- `CV逐折训练与验证指标.csv`：全部候选组每一折的训练/验证指标、重复编号、折号及该折验证样本ID和Excel行号。",
        "- `CV每次十折均值.csv`：每一组候选参数在每次重复十折中的平均训练/验证指标。",
        "- `CV候选参数汇总.csv`：每组候选参数100折指标均值、标准差和验证RMSE排名。",
        "- `CV入选参数汇总.csv`：六个模型目标任务的入选参数和交叉验证指标。",
        "- `候选参数设置.csv`：三种算法各10组候选参数。",
        "- `表3_模型评价指标.csv/png/pdf`：最终模型训练集和测试集指标。",
        "- `图4_实际值与预测值.png/pdf`：按论文图4排布的六联预测散点图，PNG为600 dpi。",
        "- `训练与测试预测明细.csv`：六个模型目标任务在训练集（80条/任务）和测试集（21条/任务）上的真实值与预测值。",
        "- `models/`：六个带预处理器与目标反变换器的最终模型，可直接载入预测。",
        "",
        f"总运行时间：{elapsed_seconds / 60:.1f}分钟。",
    ])
    (output_dir / "训练过程与结果说明.md").write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cu-Ni-Si合金正向机器学习训练")
    parser.add_argument("--input", type=Path, default=Path.home() / "Desktop" / "筛选后数据.xlsx", help="筛选后数据.xlsx路径")
    parser.add_argument("--output", type=Path, default=Path.home() / "Desktop" / "深度学习" / "CuNiSi_10x10_results", help="结果输出目录")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = args.input.expanduser().resolve()
    output_dir = args.output.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    models_dir = output_dir / "models"
    models_dir.mkdir(exist_ok=True)

    logger = logging.getLogger("ml_training")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    stream = logging.StreamHandler()
    stream.setFormatter(formatter)
    logger.addHandler(stream)
    file_handler = logging.FileHandler(output_dir / "训练日志.txt", mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    started = time.perf_counter()
    logger.info("读取数据：%s", input_path)
    frame, X, y_by_target = read_data(input_path)
    indices = np.arange(len(X))
    train_indices, test_indices = train_test_split(indices, test_size=TEST_SIZE, random_state=SEED, shuffle=True)
    X_train = X.iloc[train_indices].reset_index(drop=True)
    X_test = X.iloc[test_indices].reset_index(drop=True)
    split_table = frame.iloc[np.concatenate([train_indices, test_indices])][["记录ID", "合金/样品名称"]].copy()
    split_table.insert(0, "原始Excel行号", np.concatenate([train_indices, test_indices]) + 2)
    split_table.insert(1, "数据集", ["训练集"] * len(train_indices) + ["测试集"] * len(test_indices))
    split_table.sort_values("原始Excel行号").to_csv(output_dir / "训练测试集划分.csv", index=False, encoding="utf-8-sig")
    logger.info("有效样本=%d，输入特征=%d，训练=%d，测试=%d", len(X), X.shape[1], len(train_indices), len(test_indices))

    param_grid = parameter_sets()
    param_rows = [{"模型": model, "超参数组": i, "候选参数": json_params(params)} for model, candidates in param_grid.items() for i, params in enumerate(candidates, start=1)]
    pd.DataFrame(param_rows).to_csv(output_dir / "候选参数设置.csv", index=False, encoding="utf-8-sig")

    fold_frames: list[pd.DataFrame] = []
    candidate_frames: list[pd.DataFrame] = []
    selected_all: dict[tuple[str, str], dict[str, Any]] = {}
    for model in MODELS:
        # 每个算法执行自己的六任务循环；记录总数仍为6,000折内拟合。
        for target in TARGET_ORDER:
            target_rows: list[dict[str, Any]] = []
            candidates = param_grid[model]
            splits = repeated_fold_splits(len(X_train))
            logger.info("开始%s-%s的10组候选参数、100折验证", model, target)
            for param_id, params in enumerate(candidates, start=1):
                param_fold_rows: list[dict[str, Any]] = []
                for repeat, fold, fit_idx, valid_idx in splits:
                    seed = SEED + repeat * 100 + fold
                    estimator = make_estimator(model, params, random_state=seed)
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        estimator.fit(X_train.iloc[fit_idx], y_by_target[target][train_indices][fit_idx])
                    y_fit = y_by_target[target][train_indices][fit_idx]
                    y_valid = y_by_target[target][train_indices][valid_idx]
                    fit_pred = np.asarray(estimator.predict(X_train.iloc[fit_idx]), dtype=float).reshape(-1)
                    valid_pred = np.asarray(estimator.predict(X_train.iloc[valid_idx]), dtype=float).reshape(-1)
                    fit_metrics = metrics(y_fit, fit_pred)
                    valid_metrics = metrics(y_valid, valid_pred)
                    valid_source_idx = train_indices[valid_idx]
                    valid_rows = (valid_source_idx + 2).astype(int).tolist()
                    valid_ids = frame.iloc[valid_source_idx]["记录ID"].astype(str).tolist()
                    convergence_warnings = sum(issubclass(w.category, ConvergenceWarning) for w in caught)
                    record = {
                        "模型": model,
                        "目标": target,
                        "超参数组": param_id,
                        "超参数": json_params(params),
                        "重复十折编号": repeat,
                        "十折中的折号": fold,
                        "折内训练数": len(fit_idx),
                        "验证集样本数": len(valid_idx),
                        "验证集Excel行号": ",".join(map(str, valid_rows)),
                        "验证集记录ID": ",".join(valid_ids),
                        "训练_R2": fit_metrics["R2"],
                        "训练_RMSE": fit_metrics["RMSE"],
                        "训练_MAPE_%": fit_metrics["MAPE_pct"],
                        "验证_R2": valid_metrics["R2"],
                        "验证_RMSE": valid_metrics["RMSE"],
                        "验证_MAPE_%": valid_metrics["MAPE_pct"],
                        "收敛警告数": convergence_warnings,
                    }
                    param_fold_rows.append(record)
                    target_rows.append(record)
                if param_id in (5, 10):
                    logger.info("%s-%s候选组%d/10完成", model, target, param_id)

            target_frame = pd.DataFrame(target_rows)
            fold_frames.append(target_frame)
            all_candidate_rows = []
            for param_id in range(1, 11):
                part = target_frame[target_frame["超参数组"] == param_id]
                row: dict[str, Any] = {
                    "模型": model,
                    "目标": target,
                    "超参数组": param_id,
                    "超参数": json_params(candidates[param_id - 1]),
                    "收敛警告总数": int(part["收敛警告数"].sum()),
                }
                for metric_name in ["训练_R2", "训练_RMSE", "训练_MAPE_%", "验证_R2", "验证_RMSE", "验证_MAPE_%"]:
                    row[f"{metric_name}_均值"] = float(part[metric_name].mean())
                    row[f"{metric_name}_标准差"] = float(part[metric_name].std(ddof=1))
                all_candidate_rows.append(row)
            candidate_summary = pd.DataFrame(all_candidate_rows)
            candidate_summary["验证_RMSE排名"] = candidate_summary["验证_RMSE_均值"].rank(method="min", ascending=True).astype(int)
            candidate_frames.append(candidate_summary)
            best_row = candidate_summary.sort_values(["验证_RMSE_均值", "验证_RMSE_标准差", "超参数组"]).iloc[0]
            selected_all[(model, target)] = {
                "param_id": int(best_row["超参数组"]),
                "params": candidates[int(best_row["超参数组"]) - 1],
                "summary": best_row.to_dict(),
            }
            logger.info("%s-%s入选组%d，平均验证RMSE=%.4f±%.4f", model, target, int(best_row["超参数组"]), best_row["验证_RMSE_均值"], best_row["验证_RMSE_标准差"])

    all_folds = pd.concat(fold_frames, ignore_index=True)
    all_candidates = pd.concat(candidate_frames, ignore_index=True)
    all_folds.to_csv(output_dir / "CV逐折训练与验证指标.csv", index=False, encoding="utf-8-sig")
    all_candidates.to_csv(output_dir / "CV候选参数汇总.csv", index=False, encoding="utf-8-sig")
    repeats = summarize_repeats(all_folds)
    repeats.to_csv(output_dir / "CV每次十折均值.csv", index=False, encoding="utf-8-sig")

    best_summary = pd.DataFrame([
        {"模型": model, "目标": target, "超参数组": choice["param_id"], "超参数": json_params(choice["params"]), **choice["summary"]}
        for (model, target), choice in selected_all.items()
    ])
    best_summary.to_csv(output_dir / "CV入选参数汇总.csv", index=False, encoding="utf-8-sig")

    final_metrics: dict[tuple[str, str], dict[str, Any]] = {}
    prediction_rows: list[dict[str, Any]] = []
    for model in MODELS:
        for target in TARGET_ORDER:
            choice = selected_all[(model, target)]
            estimator = make_estimator(model, choice["params"], random_state=SEED)
            y_outer = y_by_target[target]
            y_train = y_outer[train_indices]
            y_test = y_outer[test_indices]
            logger.info("用全部%d条训练样本重训最终%s-%s模型", len(train_indices), model, target)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                estimator.fit(X_train, y_train)
            pred_train = np.asarray(estimator.predict(X_train), dtype=float).reshape(-1)
            pred_test = np.asarray(estimator.predict(X_test), dtype=float).reshape(-1)
            train_metrics = metrics(y_train, pred_train)
            test_metrics = metrics(y_test, pred_test)
            final_metrics[(model, target)] = {
                "训练集": train_metrics,
                "测试集": test_metrics,
                "y_train": y_train,
                "pred_train": pred_train,
                "y_test": y_test,
                "pred_test": pred_test,
                "best_params": choice["params"],
                "best_param_id": choice["param_id"],
                "final_convergence_warnings": sum(issubclass(w.category, ConvergenceWarning) for w in caught),
            }
            joblib.dump(estimator, models_dir / f"{model}_{target}.joblib")

            for subset_name, src_indices, y_true, y_pred in [
                ("训练集", train_indices, y_train, pred_train),
                ("测试集", test_indices, y_test, pred_test),
            ]:
                for local_i, source_i in enumerate(src_indices):
                    prediction_rows.append({
                        "模型": model,
                        "目标": target,
                        "参数组": choice["param_id"],
                        "数据集": subset_name,
                        "原始Excel行号": int(source_i) + 2,
                        "记录ID": str(frame.iloc[int(source_i)]["记录ID"]),
                        "实际值": float(y_true[local_i]),
                        "预测值": float(y_pred[local_i]),
                        "绝对误差": float(abs(y_pred[local_i] - y_true[local_i])),
                        "相对误差_%": float(abs(y_pred[local_i] - y_true[local_i]) / abs(y_true[local_i]) * 100),
                    })

    table3 = table3_frame(final_metrics)
    table3.to_csv(output_dir / "表3_模型评价指标.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(prediction_rows).to_csv(output_dir / "训练与测试预测明细.csv", index=False, encoding="utf-8-sig")
    plot_table3(table3, output_dir)
    plot_figure4(final_metrics, output_dir)
    diagnostics = duplicate_diagnostics(X, train_indices, test_indices)
    write_report(output_dir, input_path, len(X), len(train_indices), len(test_indices), best_summary, table3, diagnostics, time.perf_counter() - started)

    metadata = {
        "input_file": str(input_path),
        "sample_count": len(X),
        "feature_count": X.shape[1],
        "train_count": len(train_indices),
        "test_count": len(test_indices),
        "random_seed": SEED,
        "normalization": "MinMaxScaler to [0,1], fitted inside each fold on that fold's training subset; target scaled and predictions inverse-transformed",
        "cross_validation": {"repeats": N_REPEATS, "folds_per_repeat": N_SPLITS, "folds_per_candidate": N_REPEATS * N_SPLITS, "total_candidate_fits": 6000},
        "duplicate_diagnostics": diagnostics,
        "selected_parameters": {f"{model}_{target}": {"param_id": value["param_id"], "params": json.loads(json_params(value["params"]))} for (model, target), value in selected_all.items()},
        "final_metrics": {f"{model}_{target}": {"train": final_metrics[(model, target)]["训练集"], "test": final_metrics[(model, target)]["测试集"]} for model in MODELS for target in TARGET_ORDER},
    }
    (output_dir / "模型训练元信息.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("训练完成，总用时%.1f分钟，结果目录：%s", (time.perf_counter() - started) / 60, output_dir)


if __name__ == "__main__":
    main()
