from __future__ import annotations

import contextlib
import io
import json
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Iterable

import numpy as np
import pandas as pd
from fairlearn.metrics import (
    MetricFrame,
    demographic_parity_difference,
    demographic_parity_ratio,
    equalized_odds_difference,
    equalized_odds_ratio,
    false_positive_rate,
    selection_rate,
    true_positive_rate,
)
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from utils import (
    ensure_output_dir,
    get_group_fields,
    make_synthetic_credit_data,
    save_dataframe,
    save_json,
    save_text,
)


TARGET_COLUMN = "creditworthy"
ID_COLUMN = "application_id"
AUDIT_CANDIDATE_COLUMNS = ["gender", "age_group", "region_tier", "income_segment"]
DEFAULT_MODEL_NAME = "逻辑回归（Logistic Regression）"
DEFAULT_THRESHOLD_GRID = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
FIELD_LABELS = {
    "gender": "性别",
    "age_group": "年龄分层",
    "region_tier": "区域层级",
    "income_segment": "收入分层",
}
VALUE_LABELS = {
    "Female": "女性",
    "Male": "男性",
    "Tier 1": "一线区域",
    "Tier 2": "二线区域",
    "Tier 3": "三线区域",
    "East": "东部",
    "Central": "中部",
    "South": "南部",
    "West": "西部",
    "Salaried": "受薪",
    "Self-Employed": "自雇",
    "Contract": "合同制",
    "High School": "高中",
    "Bachelor": "本科",
    "Master+": "硕士及以上",
    "Low": "低收入",
    "Middle": "中等收入",
    "Upper-Middle": "中高收入",
    "High": "高收入",
    "Reference": "参考组",
    "Comparison": "比较组",
}
REPORT_COLUMN_LABELS = {
    "records": "记录数",
    "features": "特征数",
    "target_column": "目标变量",
    "group_fields": "审计字段",
    "focus_group_field": "焦点字段",
    "reference_group": "参考组",
    "comparison_group": "比较组",
    "model_name": "模型名称",
    "test_size": "测试集占比",
    "approval_threshold": "审批阈值",
    "excluded_training_columns": "训练中排除字段",
    "group_field": "审计字段",
    "group_value": "分组值",
    "sample_size": "样本量",
    "auc": "AUC",
    "true_positive_rate": "TPR",
    "false_positive_rate": "FPR",
    "selection_rate": "选中率",
    "approval_rate": "通过率",
    "demographic_parity_difference": "人口统计均等差异",
    "demographic_parity_ratio": "人口统计均等比率",
    "equalized_odds_difference": "均衡机会差异",
    "equalized_odds_ratio": "均衡机会比率",
    "group_role": "组别角色",
    "reference_group_value": "参考组值",
    "group_size": "样本量",
    "pprev": "Aequitas 通过率",
    "precision": "精确率",
    "recall": "召回率",
    "f1": "F1",
    "ks": "KS",
    "fpr": "FPR",
    "fnr": "FNR",
    "tpr": "TPR",
    "pprev_disparity": "通过率差异比率",
    "precision_disparity": "精确率差异比率",
    "fpr_disparity": "FPR 差异比率",
    "fnr_disparity": "FNR 差异比率",
    "tpr_disparity": "TPR 差异比率",
    "threshold": "阈值",
    "focus_group_field": "焦点字段",
    "reference_group": "参考组",
    "comparison_group": "比较组",
    "approval_rate_reference": "参考组通过率",
    "approval_rate_comparison": "比较组通过率",
    "approval_rate_gap": "通过率差值",
    "tpr_reference": "参考组 TPR",
    "tpr_comparison": "比较组 TPR",
    "tpr_gap": "TPR 差值",
    "fpr_reference": "参考组 FPR",
    "fpr_comparison": "比较组 FPR",
    "fpr_gap": "FPR 差值",
    "selected_threshold": "阈值标签",
}


@dataclass
class AuditResult:
    model: Pipeline
    model_name: str
    selected_group_fields: list[str]
    focus_group_field: str
    reference_group: str
    comparison_group: str
    excluded_training_columns: list[str]
    overall_metrics: dict[str, float]
    fairness_summary: pd.DataFrame
    fairlearn_group_metrics: pd.DataFrame
    group_comparison: pd.DataFrame
    threshold_sensitivity: pd.DataFrame
    prediction_frame: pd.DataFrame
    aequitas_summary: pd.DataFrame
    aequitas_comparison: pd.DataFrame
    aequitas_note: str
    audit_conclusion: str
    report_markdown: str
    artifact_paths: dict[str, str | None]
    summary_payload: dict[str, Any]


def format_field_label(value: str) -> str:
    text = str(value)
    return FIELD_LABELS.get(text, text)


def format_value_label(value: str) -> str:
    text = str(value)
    return VALUE_LABELS.get(text, text)


def localize_report_frame(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df

    localized = df.copy()

    for column in ["group_field", "focus_group_field"]:
        if column in localized.columns:
            localized[column] = localized[column].map(format_field_label)

    for column in ["group_value", "reference_group_value", "reference_group", "comparison_group"]:
        if column in localized.columns:
            localized[column] = localized[column].map(format_value_label)

    if "group_role" in localized.columns:
        localized["group_role"] = localized["group_role"].astype(str).replace(
            {"Reference": "参考组", "Comparison": "比较组"}
        )
    if "selected_threshold" in localized.columns:
        localized["selected_threshold"] = localized["selected_threshold"].replace({True: "当前阈值", False: "候选阈值"})

    return localized.rename(columns=REPORT_COLUMN_LABELS)


def round_numeric_frame(df: pd.DataFrame, digits: int = 4) -> pd.DataFrame:
    if df.empty:
        return df
    rounded = df.copy()
    numeric_columns = rounded.select_dtypes(include=["number"]).columns
    rounded[numeric_columns] = rounded[numeric_columns].round(digits)
    return rounded


def dataframe_to_markdown(df: pd.DataFrame, max_rows: int | None = None) -> str:
    if df.empty:
        return "_当前未生成可展示数据。_"

    rendered = df.copy()
    if max_rows is not None:
        rendered = rendered.head(max_rows)
    rendered = round_numeric_frame(rendered)
    headers = [str(column) for column in rendered.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    safe_frame = rendered.astype(object).where(pd.notna(rendered), "N/A")
    for row in safe_frame.itertuples(index=False, name=None):
        values = [str(value).replace("|", "/").replace("\n", " ") for value in row]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def build_baseline_pipeline(X: pd.DataFrame, random_state: int = 42) -> Pipeline:
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = [column for column in X.columns if column not in numeric_features]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=random_state,
                ),
            ),
        ]
    )


def approval_rate(y_true: Iterable[int], y_pred: Iterable[int]) -> float:
    return float(selection_rate(y_true, y_pred))


def safe_auc_metric(y_true: Iterable[int], y_score: Iterable[float]) -> float:
    y_true_array = np.asarray(y_true)
    if np.unique(y_true_array).size < 2:
        return float("nan")
    return float(roc_auc_score(y_true_array, np.asarray(y_score)))


def safe_true_positive_rate(y_true: Iterable[int], y_pred: Iterable[int]) -> float:
    y_true_array = np.asarray(y_true)
    if np.sum(y_true_array == 1) == 0:
        return float("nan")
    return float(true_positive_rate(y_true_array, np.asarray(y_pred)))


def safe_false_positive_rate(y_true: Iterable[int], y_pred: Iterable[int]) -> float:
    y_true_array = np.asarray(y_true)
    if np.sum(y_true_array == 0) == 0:
        return float("nan")
    return float(false_positive_rate(y_true_array, np.asarray(y_pred)))


def compute_ks_statistic(y_true: Iterable[int], y_score: Iterable[float]) -> float:
    y_true_array = np.asarray(y_true)
    if np.unique(y_true_array).size < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(y_true_array, np.asarray(y_score))
    return float(np.max(tpr - fpr))


def normalize_group_fields(df: pd.DataFrame, group_fields: Iterable[str] | None) -> list[str]:
    available_group_fields = get_group_fields(df)
    if group_fields is None:
        return available_group_fields[:3]

    deduplicated: list[str] = []
    missing_fields: list[str] = []
    for field in group_fields:
        if field not in df.columns:
            missing_fields.append(field)
            continue
        if field not in deduplicated:
            deduplicated.append(field)

    if missing_fields:
        raise ValueError(f"未知审计字段：{', '.join(missing_fields)}")
    if not deduplicated:
        raise ValueError("至少需要选择一个审计字段。")

    return deduplicated


def resolve_focus_group_field(selected_group_fields: list[str], focus_group_field: str | None) -> str:
    if focus_group_field is None:
        return selected_group_fields[0]
    if focus_group_field not in selected_group_fields:
        raise ValueError(f"焦点字段“{focus_group_field}”必须包含在已选审计字段中。")
    return focus_group_field


def resolve_group_pair(
    sensitive_values: pd.Series,
    reference_group: str | None,
    comparison_group: str | None,
) -> tuple[str, str]:
    counts = sensitive_values.astype(str).value_counts()
    available_groups = counts.index.tolist()

    if len(available_groups) < 2:
        raise ValueError("参考组与比较组分析至少需要两个可用分组。")

    resolved_reference = reference_group if reference_group in available_groups else available_groups[0]
    if comparison_group in available_groups and comparison_group != resolved_reference:
        resolved_comparison = comparison_group
    else:
        resolved_comparison = next(group for group in available_groups if group != resolved_reference)

    if resolved_reference == resolved_comparison:
        raise ValueError("参考组与比较组必须不同。")

    return resolved_reference, resolved_comparison


def build_threshold_grid(selected_threshold: float, threshold_grid: Iterable[float] | None = None) -> list[float]:
    candidates = list(threshold_grid or DEFAULT_THRESHOLD_GRID)
    candidates.append(float(selected_threshold))
    cleaned = sorted({round(float(value), 2) for value in candidates if 0.0 < float(value) < 1.0})
    return cleaned


def compute_overall_metrics(y_true: pd.Series, y_pred: np.ndarray, y_score: np.ndarray) -> dict[str, float]:
    metrics = {
        "auc": safe_auc_metric(y_true, y_score),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "ks": compute_ks_statistic(y_true, y_score),
    }
    return {name: round(value, 4) if pd.notna(value) else float("nan") for name, value in metrics.items()}


def compute_group_metric_table(
    y_true: pd.Series,
    y_pred: np.ndarray,
    y_score: np.ndarray,
    sensitive_values: pd.Series,
    group_field: str,
) -> pd.DataFrame:
    label_metric_frame = MetricFrame(
        metrics={
            "true_positive_rate": safe_true_positive_rate,
            "false_positive_rate": safe_false_positive_rate,
            "selection_rate": selection_rate,
            "approval_rate": approval_rate,
        },
        y_true=y_true,
        y_pred=y_pred,
        sensitive_features=sensitive_values,
    )
    score_metric_frame = MetricFrame(
        metrics={"auc": safe_auc_metric},
        y_true=y_true,
        y_pred=y_score,
        sensitive_features=sensitive_values,
    )

    label_df = label_metric_frame.by_group.reset_index()
    label_df.columns = ["group_value", *label_df.columns[1:]]

    score_df = score_metric_frame.by_group.reset_index()
    score_df.columns = ["group_value", *score_df.columns[1:]]

    counts_df = (
        sensitive_values.astype(str)
        .value_counts(dropna=False)
        .rename_axis("group_value")
        .reset_index(name="sample_size")
    )

    merged = counts_df.merge(score_df, on="group_value", how="left").merge(label_df, on="group_value", how="left")
    merged.insert(0, "group_field", group_field)
    return round_numeric_frame(merged.sort_values(["group_field", "group_value"]).reset_index(drop=True))


def compute_fairness_row(
    y_true: pd.Series,
    y_pred: np.ndarray,
    sensitive_values: pd.Series,
    group_field: str,
) -> dict[str, float | str]:
    fairness_row: dict[str, float | str] = {
        "group_field": group_field,
        "demographic_parity_difference": demographic_parity_difference(
            y_true=y_true,
            y_pred=y_pred,
            sensitive_features=sensitive_values,
        ),
        "demographic_parity_ratio": demographic_parity_ratio(
            y_true=y_true,
            y_pred=y_pred,
            sensitive_features=sensitive_values,
        ),
        "equalized_odds_difference": equalized_odds_difference(
            y_true=y_true,
            y_pred=y_pred,
            sensitive_features=sensitive_values,
        ),
        "equalized_odds_ratio": equalized_odds_ratio(
            y_true=y_true,
            y_pred=y_pred,
            sensitive_features=sensitive_values,
        ),
    }
    return {
        name: round(float(value), 4) if name != "group_field" and pd.notna(value) else value
        for name, value in fairness_row.items()
    }


def build_binary_group_snapshot(
    y_true: pd.Series,
    y_pred: np.ndarray,
    sensitive_values: pd.Series,
    group_value: str,
) -> dict[str, float]:
    mask = sensitive_values.astype(str) == str(group_value)
    if mask.sum() == 0:
        return {
            "sample_size": 0.0,
            "approval_rate": float("nan"),
            "selection_rate": float("nan"),
            "true_positive_rate": float("nan"),
            "false_positive_rate": float("nan"),
        }

    y_true_subset = y_true.loc[mask]
    y_pred_subset = y_pred[mask.to_numpy()]
    return {
        "sample_size": float(mask.sum()),
        "approval_rate": approval_rate(y_true_subset, y_pred_subset),
        "selection_rate": float(selection_rate(y_true_subset, y_pred_subset)),
        "true_positive_rate": safe_true_positive_rate(y_true_subset, y_pred_subset),
        "false_positive_rate": safe_false_positive_rate(y_true_subset, y_pred_subset),
    }


def build_aequitas_frame(
    y_true: pd.Series,
    y_pred: np.ndarray,
    y_score: np.ndarray,
    sensitive_values: pd.Series,
    group_field: str,
    reference_group: str | None = None,
) -> tuple[pd.DataFrame, str]:
    audit_frame = pd.DataFrame(
        {
            "score": y_pred.astype(int),
            "label_value": y_true.astype(int).to_numpy(),
            "score_probability": y_score,
            group_field: sensitive_values.astype(str).to_numpy(),
        }
    )

    try:
        from aequitas.bias import Bias
        from aequitas.group import Group
    except Exception as exc:  # pragma: no cover
        return pd.DataFrame(), f"{format_field_label(group_field)}：Aequitas 组件导入已跳过（{exc}）"

    try:
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter("ignore", FutureWarning)
            group = Group()
            crosstabs, _ = group.get_crosstabs(audit_frame, attr_cols=[group_field])

            bias = Bias()
            if reference_group is not None:
                disparity = bias.get_disparity_predefined_groups(
                    crosstabs,
                    original_df=audit_frame,
                    ref_groups_dict={group_field: reference_group},
                    alpha=0.05,
                    mask_significance=True,
                )
                note = (
                    f"{format_field_label(group_field)}：已使用参考组“{format_value_label(reference_group)}”"
                    "生成 Aequitas 偏差审计。"
                )
            else:
                disparity = bias.get_disparity_major_group(
                    crosstabs,
                    original_df=audit_frame,
                    alpha=0.05,
                    mask_significance=True,
                )
                note = f"{format_field_label(group_field)}：已基于样本最多的群体生成 Aequitas 偏差审计。"

        candidate_columns = [
            "attribute_name",
            "attribute_value",
            "group_size",
            "pprev",
            "precision",
            "fpr",
            "fnr",
            "tpr",
            "pprev_disparity",
            "precision_disparity",
            "fpr_disparity",
            "fnr_disparity",
            "tpr_disparity",
            "pprev_ref_group_value",
            "precision_ref_group_value",
            "fpr_ref_group_value",
            "fnr_ref_group_value",
            "tpr_ref_group_value",
        ]
        selected_columns = [column for column in candidate_columns if column in disparity.columns]
        cleaned = disparity[selected_columns].copy()

        if "attribute_name" in cleaned.columns:
            cleaned = cleaned[cleaned["attribute_name"] == group_field].drop(columns=["attribute_name"])
        if "attribute_value" in cleaned.columns:
            cleaned = cleaned.rename(columns={"attribute_value": "group_value"})

        ref_columns = [column for column in cleaned.columns if column.endswith("_ref_group_value")]
        if ref_columns:
            cleaned["reference_group_value"] = cleaned[ref_columns[0]].astype(str)
            cleaned = cleaned.drop(columns=ref_columns)
        elif reference_group is not None:
            cleaned["reference_group_value"] = reference_group

        cleaned.insert(0, "group_field", group_field)
        return round_numeric_frame(cleaned.reset_index(drop=True)), note
    except Exception as exc:  # pragma: no cover
        return pd.DataFrame(), f"{format_field_label(group_field)}：Aequitas 审计已跳过（{exc}）"


def build_group_comparison(
    fairlearn_group_metrics: pd.DataFrame,
    aequitas_summary: pd.DataFrame,
    focus_group_field: str,
    reference_group: str,
    comparison_group: str,
) -> pd.DataFrame:
    fair_subset = fairlearn_group_metrics[
        (fairlearn_group_metrics["group_field"] == focus_group_field)
        & (fairlearn_group_metrics["group_value"].isin([reference_group, comparison_group]))
    ].copy()
    fair_subset["group_role"] = np.where(
        fair_subset["group_value"] == reference_group,
        "参考组",
        "比较组",
    )
    fair_subset["group_role"] = pd.Categorical(
        fair_subset["group_role"],
        categories=["参考组", "比较组"],
        ordered=True,
    )

    aequitas_subset = aequitas_summary[
        (aequitas_summary["group_field"] == focus_group_field)
        & (aequitas_summary["group_value"].isin([reference_group, comparison_group]))
    ].copy()

    candidate_columns = [
        "group_value",
        "reference_group_value",
        "pprev",
        "pprev_disparity",
        "precision_disparity",
        "fpr_disparity",
        "fnr_disparity",
        "tpr_disparity",
    ]
    available_columns = [column for column in candidate_columns if column in aequitas_subset.columns]
    if available_columns:
        fair_subset = fair_subset.merge(
            aequitas_subset[available_columns],
            on="group_value",
            how="left",
        )

    ordered = fair_subset.sort_values("group_role").reset_index(drop=True)
    return round_numeric_frame(ordered)


def build_threshold_sensitivity(
    y_true: pd.Series,
    y_score: np.ndarray,
    sensitive_values: pd.Series,
    focus_group_field: str,
    reference_group: str,
    comparison_group: str,
    selected_threshold: float,
    threshold_grid: Iterable[float] | None = None,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for threshold in build_threshold_grid(selected_threshold, threshold_grid):
        y_pred = (y_score >= threshold).astype(int)
        fairness_row = compute_fairness_row(
            y_true=y_true,
            y_pred=y_pred,
            sensitive_values=sensitive_values,
            group_field=focus_group_field,
        )
        ref_snapshot = build_binary_group_snapshot(y_true, y_pred, sensitive_values, reference_group)
        cmp_snapshot = build_binary_group_snapshot(y_true, y_pred, sensitive_values, comparison_group)
        overall_metrics = compute_overall_metrics(y_true, y_pred, y_score)

        rows.append(
            {
                "threshold": threshold,
                "focus_group_field": focus_group_field,
                "reference_group": reference_group,
                "comparison_group": comparison_group,
                "precision": overall_metrics["precision"],
                "recall": overall_metrics["recall"],
                "f1": overall_metrics["f1"],
                "demographic_parity_difference": fairness_row["demographic_parity_difference"],
                "equalized_odds_difference": fairness_row["equalized_odds_difference"],
                "approval_rate_reference": ref_snapshot["approval_rate"],
                "approval_rate_comparison": cmp_snapshot["approval_rate"],
                "approval_rate_gap": cmp_snapshot["approval_rate"] - ref_snapshot["approval_rate"],
                "tpr_reference": ref_snapshot["true_positive_rate"],
                "tpr_comparison": cmp_snapshot["true_positive_rate"],
                "tpr_gap": cmp_snapshot["true_positive_rate"] - ref_snapshot["true_positive_rate"],
                "fpr_reference": ref_snapshot["false_positive_rate"],
                "fpr_comparison": cmp_snapshot["false_positive_rate"],
                "fpr_gap": cmp_snapshot["false_positive_rate"] - ref_snapshot["false_positive_rate"],
                "selected_threshold": threshold == round(float(selected_threshold), 2),
            }
        )

    sensitivity = pd.DataFrame(rows).sort_values("threshold").reset_index(drop=True)
    return round_numeric_frame(sensitivity)


def formulate_audit_conclusion(
    overall_metrics: dict[str, float],
    fairness_summary: pd.DataFrame,
    group_comparison: pd.DataFrame,
    threshold_sensitivity: pd.DataFrame,
    focus_group_field: str,
    reference_group: str,
    comparison_group: str,
    selected_threshold: float,
) -> str:
    max_dpd = float(fairness_summary["demographic_parity_difference"].max())
    max_eod = float(fairness_summary["equalized_odds_difference"].max())
    current_row = threshold_sensitivity.loc[
        threshold_sensitivity["threshold"] == round(float(selected_threshold), 2)
    ].iloc[0]
    best_threshold_row = threshold_sensitivity.sort_values(
        ["equalized_odds_difference", "demographic_parity_difference", "f1"],
        ascending=[True, True, False],
    ).iloc[0]

    fairness_risk = "相对可控"
    if max(max_dpd, max_eod) >= 0.15:
        fairness_risk = "较高"
    elif max(max_dpd, max_eod) >= 0.08:
        fairness_risk = "中等"

    approval_gap = float(current_row["approval_rate_gap"])
    tpr_gap = float(current_row["tpr_gap"])
    fpr_gap = float(current_row["fpr_gap"])
    focus_field_label = format_field_label(focus_group_field)
    reference_label = format_value_label(reference_group)
    comparison_label = format_value_label(comparison_group)

    focus_phrase = (
        f"在焦点字段“{focus_field_label}”下，比较组“{comparison_label}”相对参考组“{reference_label}”，"
        f"在当前阈值 {selected_threshold:.2f} 时的通过率差值为 {approval_gap:+.3f}，"
        f"TPR 差值为 {tpr_gap:+.3f}，FPR 差值为 {fpr_gap:+.3f}。"
    )

    threshold_phrase = (
        f"在已测试的阈值区间内，{best_threshold_row['threshold']:.2f} 对应最低的已观测均衡机会差异，"
        f"此时 F1 为 {best_threshold_row['f1']:.3f}。"
    )

    if group_comparison.empty:
        comparison_phrase = "当前焦点字段未生成可直接查看的参考组与比较组对比快照。"
    else:
        comparison_record = group_comparison.loc[
            group_comparison["group_value"] == comparison_group
        ].iloc[0]
        disparity_bits: list[str] = []
        for column, label in [
            ("pprev_disparity", "通过率差异比率"),
            ("tpr_disparity", "TPR 差异比率"),
            ("fpr_disparity", "FPR 差异比率"),
        ]:
            if column in comparison_record and pd.notna(comparison_record[column]):
                disparity_bits.append(f"{label}={comparison_record[column]:.3f}")
        joined_bits = "，".join(disparity_bits) if disparity_bits else "当前未提供可用的 Aequitas 差异比率"
        comparison_phrase = (
            f"Aequitas 对比结果显示，比较组“{comparison_label}”相对参考组“{reference_label}”的关键差异为：{joined_bits}。"
        )

    return (
        f"模型整体表现为 AUC={overall_metrics['auc']:.3f}、精确率={overall_metrics['precision']:.3f}、"
        f"召回率={overall_metrics['recall']:.3f}、F1={overall_metrics['f1']:.3f}。"
        f"在所选审计维度中，最高人口统计均等差异为 {max_dpd:.3f}，最高均衡机会差异为 {max_eod:.3f}，"
        f"对应{fairness_risk}公平性风险水平。"
        f"{focus_phrase} {comparison_phrase} {threshold_phrase}"
    )


def build_report_markdown(
    dataset: pd.DataFrame,
    model_name: str,
    selected_group_fields: list[str],
    focus_group_field: str,
    reference_group: str,
    comparison_group: str,
    excluded_training_columns: list[str],
    test_size: float,
    threshold: float,
    overall_metrics: dict[str, float],
    fairlearn_group_metrics: pd.DataFrame,
    fairness_summary: pd.DataFrame,
    group_comparison: pd.DataFrame,
    threshold_sensitivity: pd.DataFrame,
    aequitas_summary: pd.DataFrame,
    audit_conclusion: str,
) -> str:
    dataset_section = localize_report_frame(
        pd.DataFrame(
        [
            {
                "records": len(dataset),
                "features": dataset.shape[1] - 1,
                "target_column": TARGET_COLUMN,
                "group_fields": "、".join(format_field_label(field) for field in selected_group_fields),
                "focus_group_field": focus_group_field,
                "reference_group": reference_group,
                "comparison_group": comparison_group,
            }
        ]
        )
    )

    model_section = localize_report_frame(
        pd.DataFrame(
        [
            {
                "model_name": model_name,
                "test_size": round(test_size, 2),
                "approval_threshold": round(threshold, 2),
                "excluded_training_columns": "、".join(format_field_label(column) for column in excluded_training_columns),
            }
        ]
        )
    )

    overall_metrics_section = localize_report_frame(pd.DataFrame([overall_metrics]))
    group_metrics_section = localize_report_frame(fairlearn_group_metrics)
    fairness_section = localize_report_frame(fairness_summary)
    aequitas_section = localize_report_frame(aequitas_summary)
    comparison_section = localize_report_frame(group_comparison)
    threshold_section = localize_report_frame(threshold_sensitivity)

    report = f"""# 信用评分模型公平性审计报告

## 审计摘要

{audit_conclusion}

## 数据说明

本次审计使用结构化信用评分数据集，围绕信用评分模型的公平性分析、偏差审计与阈值治理展开。当前默认运行采用带有群体差异特征的模拟数据，用于生成一组完整的审计结果。

{dataframe_to_markdown(dataset_section)}

## 模型说明

基线模型采用 `scikit-learn` 的逻辑回归进行训练。候选审计字段不会直接进入训练特征，仅用于事后公平性分析、偏差审计与治理说明。

{dataframe_to_markdown(model_section)}

## 审计分组范围

- 审计维度：`{"、".join(format_field_label(field) for field in selected_group_fields)}`
- 焦点对比：`{format_field_label(focus_group_field)}`，参考组为 `{format_value_label(reference_group)}`，比较组为 `{format_value_label(comparison_group)}`

## 整体性能

{dataframe_to_markdown(overall_metrics_section)}

## 分组性能

{dataframe_to_markdown(group_metrics_section)}

## 公平性指标

{dataframe_to_markdown(fairness_section)}

## Aequitas 偏差审计

{dataframe_to_markdown(aequitas_section)}

## 参考组与比较组快照

{dataframe_to_markdown(comparison_section)}

## 阈值敏感性分析

下表总结了审批阈值在测试区间内变化时，焦点字段下参考组与比较组的关键差异、整体性能与公平性指标如何联动变化。

{dataframe_to_markdown(threshold_section)}

## 审计结论

{audit_conclusion}
"""
    return report.strip() + "\n"


def run_audit_pipeline(
    df: pd.DataFrame,
    group_fields: Iterable[str] | None = None,
    focus_group_field: str | None = None,
    reference_group: str | None = None,
    comparison_group: str | None = None,
    target_column: str = TARGET_COLUMN,
    id_column: str = ID_COLUMN,
    test_size: float = 0.30,
    threshold: float = 0.50,
    threshold_grid: Iterable[float] | None = None,
    random_state: int = 42,
    use_aequitas: bool = True,
    dataset_artifact_path: str | None = None,
) -> AuditResult:
    if target_column not in df.columns:
        raise ValueError(f"数据集中未找到目标字段“{target_column}”。")

    selected_group_fields = normalize_group_fields(df, group_fields)
    resolved_focus_group_field = resolve_focus_group_field(selected_group_fields, focus_group_field)
    excluded_training_columns = [column for column in AUDIT_CANDIDATE_COLUMNS if column in df.columns]

    model_features = df.drop(
        columns=[target_column, id_column, *excluded_training_columns],
        errors="ignore",
    )
    target = df[target_column].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        model_features,
        target,
        test_size=test_size,
        random_state=random_state,
        stratify=target,
    )

    model = build_baseline_pipeline(X_train, random_state=random_state)
    model.fit(X_train, y_train)

    y_score = model.predict_proba(X_test)[:, 1]
    y_pred = (y_score >= threshold).astype(int)

    test_frame = df.loc[X_test.index].copy()
    resolved_reference_group, resolved_comparison_group = resolve_group_pair(
        test_frame[resolved_focus_group_field],
        reference_group=reference_group,
        comparison_group=comparison_group,
    )

    prediction_frame = test_frame.copy()
    prediction_frame["predicted_score"] = y_score.round(6)
    prediction_frame["predicted_label"] = y_pred.astype(int)
    prediction_frame["approval_decision"] = np.where(y_pred == 1, "通过", "复核 / 拒绝")
    if id_column in prediction_frame.columns:
        prediction_frame = prediction_frame.sort_values(id_column).reset_index(drop=True)
    else:
        prediction_frame = prediction_frame.reset_index(drop=True)

    overall_metrics = compute_overall_metrics(y_test, y_pred, y_score)
    overall_metrics_frame = round_numeric_frame(pd.DataFrame([overall_metrics]))

    fairlearn_group_metrics = pd.concat(
        [
            compute_group_metric_table(
                y_true=y_test,
                y_pred=y_pred,
                y_score=y_score,
                sensitive_values=test_frame[group_field].astype(str),
                group_field=group_field,
            )
            for group_field in selected_group_fields
        ],
        ignore_index=True,
    )

    fairness_summary = pd.DataFrame(
        [
            compute_fairness_row(
                y_true=y_test,
                y_pred=y_pred,
                sensitive_values=test_frame[group_field].astype(str),
                group_field=group_field,
            )
            for group_field in selected_group_fields
        ]
    )
    fairness_summary = round_numeric_frame(fairness_summary)

    aequitas_frames: list[pd.DataFrame] = []
    aequitas_notes: list[str] = []
    for group_field in selected_group_fields:
        field_reference = resolved_reference_group if group_field == resolved_focus_group_field else None
        if not use_aequitas:
            aequitas_notes.append(f"{format_field_label(group_field)}：Aequitas 补充审计已跳过。")
            continue

        aequitas_frame, aequitas_note = build_aequitas_frame(
            y_true=y_test,
            y_pred=y_pred,
            y_score=y_score,
            sensitive_values=test_frame[group_field].astype(str),
            group_field=group_field,
            reference_group=field_reference,
        )
        aequitas_notes.append(aequitas_note)
        if not aequitas_frame.empty:
            aequitas_frames.append(aequitas_frame)

    aequitas_summary = (
        round_numeric_frame(pd.concat(aequitas_frames, ignore_index=True))
        if aequitas_frames
        else pd.DataFrame()
    )
    aequitas_note = " | ".join(aequitas_notes)

    group_comparison = build_group_comparison(
        fairlearn_group_metrics=fairlearn_group_metrics,
        aequitas_summary=aequitas_summary,
        focus_group_field=resolved_focus_group_field,
        reference_group=resolved_reference_group,
        comparison_group=resolved_comparison_group,
    )

    aequitas_comparison = aequitas_summary[
        (aequitas_summary["group_field"] == resolved_focus_group_field)
        & (
            aequitas_summary["group_value"].isin(
                [resolved_reference_group, resolved_comparison_group]
            )
        )
    ].copy()
    aequitas_comparison = round_numeric_frame(aequitas_comparison)

    threshold_sensitivity = build_threshold_sensitivity(
        y_true=y_test,
        y_score=y_score,
        sensitive_values=test_frame[resolved_focus_group_field].astype(str),
        focus_group_field=resolved_focus_group_field,
        reference_group=resolved_reference_group,
        comparison_group=resolved_comparison_group,
        selected_threshold=threshold,
        threshold_grid=threshold_grid,
    )

    audit_conclusion = formulate_audit_conclusion(
        overall_metrics=overall_metrics,
        fairness_summary=fairness_summary,
        group_comparison=group_comparison,
        threshold_sensitivity=threshold_sensitivity,
        focus_group_field=resolved_focus_group_field,
        reference_group=resolved_reference_group,
        comparison_group=resolved_comparison_group,
        selected_threshold=threshold,
    )

    report_markdown = build_report_markdown(
        dataset=df,
        model_name=DEFAULT_MODEL_NAME,
        selected_group_fields=selected_group_fields,
        focus_group_field=resolved_focus_group_field,
        reference_group=resolved_reference_group,
        comparison_group=resolved_comparison_group,
        excluded_training_columns=excluded_training_columns,
        test_size=test_size,
        threshold=threshold,
        overall_metrics=overall_metrics,
        fairlearn_group_metrics=fairlearn_group_metrics,
        fairness_summary=fairness_summary,
        group_comparison=group_comparison,
        threshold_sensitivity=threshold_sensitivity,
        aequitas_summary=aequitas_summary,
        audit_conclusion=audit_conclusion,
    )

    predictions_path = save_dataframe(prediction_frame, "model_predictions.csv")
    overall_metrics_path = save_dataframe(overall_metrics_frame, "overall_model_metrics.csv")
    fairlearn_group_metrics_path = save_dataframe(fairlearn_group_metrics, "fairlearn_group_metrics.csv")
    fairness_summary_path = save_dataframe(fairness_summary, "fairness_summary.csv")
    group_comparison_path = save_dataframe(group_comparison, "group_comparison.csv")
    threshold_sensitivity_path = save_dataframe(threshold_sensitivity, "threshold_sensitivity.csv")
    report_path = save_text(report_markdown, "model_fairness_audit_report.md")
    overall_metrics_json_path = save_json(overall_metrics, "overall_metrics.json")
    group_metrics_alias_path = save_dataframe(fairlearn_group_metrics, "group_metrics.csv")
    fairness_metrics_json_path = save_json(
        {"fairness_summary": fairness_summary.to_dict(orient="records")},
        "fairness_metrics.json",
    )
    threshold_analysis_alias_path = save_dataframe(threshold_sensitivity, "threshold_analysis.csv")
    audit_report_alias_path = save_text(report_markdown, "audit_report.md")

    artifact_paths: dict[str, str | None] = {
        "dataset": dataset_artifact_path,
        "predictions": str(predictions_path),
        "overall_metrics": str(overall_metrics_path),
        "overall_metrics_json": str(overall_metrics_json_path),
        "fairlearn_group_metrics": str(fairlearn_group_metrics_path),
        "group_metrics": str(group_metrics_alias_path),
        "fairness_summary": str(fairness_summary_path),
        "fairness_metrics_json": str(fairness_metrics_json_path),
        "group_comparison": str(group_comparison_path),
        "threshold_sensitivity": str(threshold_sensitivity_path),
        "threshold_analysis": str(threshold_analysis_alias_path),
        "aequitas_bias_audit": None,
        "report_markdown": str(report_path),
        "audit_report": str(audit_report_alias_path),
        "ai_audit_summary_json": None,
        "ai_audit_summary_markdown": None,
    }

    aequitas_artifact_file = ensure_output_dir() / "aequitas_bias_audit.csv"
    if not aequitas_summary.empty:
        aequitas_path = save_dataframe(aequitas_summary, "aequitas_bias_audit.csv")
        artifact_paths["aequitas_bias_audit"] = str(aequitas_path)
    elif aequitas_artifact_file.exists():
        aequitas_artifact_file.unlink()

    summary_payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_name": DEFAULT_MODEL_NAME,
        "target_column": target_column,
        "selected_group_fields": selected_group_fields,
        "focus_group_field": resolved_focus_group_field,
        "reference_group": resolved_reference_group,
        "comparison_group": resolved_comparison_group,
        "excluded_training_columns": excluded_training_columns,
        "test_size": round(test_size, 2),
        "threshold": round(threshold, 2),
        "threshold_grid": build_threshold_grid(threshold, threshold_grid),
        "overall_metrics": overall_metrics,
        "fairness_summary": fairness_summary.to_dict(orient="records"),
        "audit_conclusion": audit_conclusion,
        "artifact_paths": artifact_paths,
        "aequitas_note": aequitas_note,
    }
    summary_path = save_json(summary_payload, "audit_summary.json")
    artifact_paths["summary"] = str(summary_path)
    summary_payload["artifact_paths"] = artifact_paths
    ai_summary_result = {
        "status": "skipped",
        "note": "AI 审计摘要已跳过，因为尚未配置可用的 LLM 服务商。",
        "paths": {"json": None, "markdown": None},
    }
    try:
        from llm_client import generate_ai_audit_summary

        ai_summary_result = generate_ai_audit_summary(output_dir=ensure_output_dir())
    except Exception as exc:  # pragma: no cover
        ai_summary_result = {
            "status": "error",
            "note": f"AI 审计摘要生成失败：{exc}",
            "paths": {"json": None, "markdown": None},
        }

    artifact_paths["ai_audit_summary_json"] = ai_summary_result["paths"].get("json")
    artifact_paths["ai_audit_summary_markdown"] = ai_summary_result["paths"].get("markdown")
    summary_payload["artifact_paths"] = artifact_paths
    summary_payload["ai_audit_summary_status"] = ai_summary_result["status"]
    summary_payload["ai_audit_summary_note"] = ai_summary_result["note"]
    save_json(summary_payload, "audit_summary.json")

    return AuditResult(
        model=model,
        model_name=DEFAULT_MODEL_NAME,
        selected_group_fields=selected_group_fields,
        focus_group_field=resolved_focus_group_field,
        reference_group=resolved_reference_group,
        comparison_group=resolved_comparison_group,
        excluded_training_columns=excluded_training_columns,
        overall_metrics=overall_metrics,
        fairness_summary=fairness_summary,
        fairlearn_group_metrics=fairlearn_group_metrics,
        group_comparison=group_comparison,
        threshold_sensitivity=threshold_sensitivity,
        prediction_frame=prediction_frame,
        aequitas_summary=aequitas_summary,
        aequitas_comparison=aequitas_comparison,
        aequitas_note=aequitas_note,
        audit_conclusion=audit_conclusion,
        report_markdown=report_markdown,
        artifact_paths=artifact_paths,
        summary_payload=summary_payload,
    )


def run_audit(*args: Any, **kwargs: Any) -> AuditResult:
    return run_audit_pipeline(*args, **kwargs)


def main() -> None:
    dataset = make_synthetic_credit_data()
    dataset_path = save_dataframe(dataset, "synthetic_credit_data.csv")
    result = run_audit_pipeline(
        df=dataset,
        group_fields=get_group_fields(dataset)[:3],
        dataset_artifact_path=str(dataset_path),
    )
    print(
        json.dumps(
            {
                "status": "completed",
                "model_name": result.model_name,
                "selected_group_fields": result.selected_group_fields,
                "focus_group_field": result.focus_group_field,
                "reference_group": result.reference_group,
                "comparison_group": result.comparison_group,
                "artifact_paths": result.artifact_paths,
                "overall_metrics": result.overall_metrics,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
