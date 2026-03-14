from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from audit_pipeline import run_audit_pipeline
from llm_client import generate_ai_audit_summary, get_llm_config, is_llm_available, load_saved_ai_summary
from utils import ensure_output_dir, get_group_fields, make_synthetic_credit_data, save_dataframe


st.set_page_config(
    page_title="公平与合规信用评分审计平台",
    layout="wide",
)

OUTPUT_DIR = ensure_output_dir()
DEFAULT_SELECTED_GROUPS = ["age_group", "region_tier", "income_segment"]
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
    "Approve": "通过",
    "Review / Decline": "复核 / 拒绝",
    "Reference": "参考组",
    "Comparison": "比较组",
}
OVERALL_METRIC_LABELS = {
    "auc": "AUC",
    "precision": "精确率",
    "recall": "召回率",
    "f1": "F1",
    "ks": "KS",
}
GROUP_METRIC_OPTIONS = {
    "通过率": "approval_rate",
    "AUC": "auc",
    "真正例率（TPR）": "true_positive_rate",
    "假正例率（FPR）": "false_positive_rate",
    "选中率": "selection_rate",
}
CHART_COLORS = ["#16324F", "#2E6572", "#5E8F86", "#8BA3B1", "#B6A48B"]
COLUMN_LABELS = {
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
    "series": "对比序列",
    "metric": "指标",
    "value": "指标值",
}
SERIES_LABELS = {
    "approval_rate_reference": "参考组通过率",
    "approval_rate_comparison": "比较组通过率",
}
METRIC_VALUE_LABELS = {
    "pprev_disparity": "通过率差异比率",
    "tpr_disparity": "TPR 差异比率",
    "fpr_disparity": "FPR 差异比率",
    "demographic_parity_difference": "人口统计均等差异",
    "equalized_odds_difference": "均衡机会差异",
    "f1": "F1",
}
SEVERITY_LABELS = {
    "low": "低",
    "moderate": "中",
    "high": "高",
}
ANSWER_TYPE_LABELS = {
    "fact": "事实性回答",
    "interpretation": "解释性回答",
    "recommendation": "建议性回答",
    "cannot_conclude": "无法直接下结论",
}


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        :root {
            --audit-ink: #1F2E3D;
            --audit-navy: #16324F;
            --audit-teal: #2E6572;
            --audit-sage: #5E8F86;
            --audit-slate: #8BA3B1;
            --audit-sand: #B6A48B;
            --audit-paper: #FBFCFA;
            --audit-mist: #EEF3F3;
            --audit-border: rgba(22, 50, 79, 0.10);
            --primary-color: #2E6572;
            --background-color: #F7F9F8;
            --secondary-background-color: rgba(255,255,255,0.82);
            --text-color: #1F2E3D;
        }
        .stApp {
            background:
                radial-gradient(circle at 88% 10%, rgba(139,163,177,0.18), transparent 24%),
                radial-gradient(circle at 12% 18%, rgba(94,143,134,0.12), transparent 26%),
                radial-gradient(circle at 74% 80%, rgba(46,101,114,0.10), transparent 22%),
                linear-gradient(180deg, #f6f7f4 0%, #fbfcfa 26%, #eef3f5 100%);
            color: var(--audit-ink);
        }
        [data-testid="stHeader"],
        [data-testid="stToolbar"],
        [data-testid="stDecoration"] {
            display: none;
        }
        #MainMenu, footer {
            visibility: hidden;
        }
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1280px;
        }
        [data-testid="stSidebar"] > div:first-child {
            background:
                radial-gradient(circle at top left, rgba(94,143,134,0.10), transparent 24%),
                linear-gradient(180deg, rgba(251,252,250,0.98), rgba(243,247,247,0.98));
            border-right: 1px solid var(--audit-border);
            box-shadow: inset -1px 0 0 rgba(255,255,255,0.55);
        }
        h1, h2, h3, h4 {
            font-family: "Avenir Next", "PingFang SC", "Segoe UI", sans-serif;
            letter-spacing: -0.02em;
            color: var(--audit-ink);
        }
        .page-header {
            text-align: center;
            padding: 0.35rem 0 1.55rem 0;
        }
        .page-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            padding: 0.46rem 0.9rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 700;
            color: var(--audit-teal);
            background: rgba(46,101,114,0.09);
            border: 1px solid rgba(46,101,114,0.12);
            backdrop-filter: blur(8px);
        }
        .page-badge::before {
            content: "";
            width: 0.48rem;
            height: 0.48rem;
            border-radius: 999px;
            background: linear-gradient(135deg, var(--audit-teal), var(--audit-sage));
            box-shadow: 0 0 0 6px rgba(46,101,114,0.09);
        }
        .page-title {
            margin: 1rem 0 0.55rem 0;
            font-size: clamp(2.5rem, 4vw, 3.35rem);
            line-height: 1.06;
            font-weight: 800;
        }
        .page-subtitle {
            max-width: 780px;
            margin: 0 auto;
            color: #62717D;
            font-size: 1.03rem;
            line-height: 1.7;
        }
        .hero-card {
            background:
                radial-gradient(circle at top right, rgba(255,255,255,0.14), transparent 28%),
                radial-gradient(circle at bottom left, rgba(255,255,255,0.08), transparent 32%),
                linear-gradient(135deg, #16324F 0%, #275B67 56%, #5E8F86 100%);
            border: 1px solid rgba(255,255,255,0.08);
            border-radius: 28px;
            padding: 1.65rem 1.7rem;
            color: #f7f8f8;
            box-shadow: 0 24px 58px rgba(22, 50, 79, 0.18);
        }
        .hero-card h3, .hero-card p, .hero-card li {
            color: #f7f8f8;
        }
        .hero-card h3 {
            font-size: 2rem;
            line-height: 1.18;
            margin-bottom: 1rem;
        }
        .summary-card {
            background: rgba(255,255,255,0.84);
            border: 1px solid var(--audit-border);
            border-radius: 22px;
            padding: 1.08rem 1.16rem;
            box-shadow: 0 14px 30px rgba(22, 50, 79, 0.06);
            backdrop-filter: blur(14px);
            position: relative;
            overflow: hidden;
        }
        .summary-card::after {
            content: "";
            position: absolute;
            inset: auto -32px -32px auto;
            width: 112px;
            height: 112px;
            background: radial-gradient(circle, rgba(94,143,134,0.14), transparent 68%);
            pointer-events: none;
        }
        .mini-label {
            display: inline-block;
            font-size: 0.76rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            color: var(--audit-teal);
            margin-bottom: 0.4rem;
        }
        .risk-pill {
            display: inline-block;
            padding: 0.34rem 0.78rem;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 700;
            background: linear-gradient(135deg, rgba(46,101,114,0.12), rgba(94,143,134,0.18));
            color: var(--audit-navy);
            border: 1px solid rgba(46,101,114,0.10);
        }
        .section-note {
            color: #566473;
            font-size: 0.95rem;
            line-height: 1.62;
        }
        [data-testid="stMetric"] {
            background: rgba(255,255,255,0.88);
            border: 1px solid var(--audit-border);
            border-radius: 18px;
            padding: 0.95rem 1rem;
            box-shadow: 0 12px 26px rgba(22, 50, 79, 0.06);
        }
        [data-testid="stMetricLabel"] {
            color: #64707B;
            font-weight: 700;
        }
        [data-testid="stMetricValue"] {
            color: var(--audit-navy);
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.5rem;
            background: rgba(255,255,255,0.72);
            padding: 0.4rem;
            border-radius: 999px;
            border: 1px solid var(--audit-border);
            box-shadow: 0 8px 18px rgba(22, 50, 79, 0.04);
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 999px;
            padding: 0.62rem 1.06rem;
            background: transparent;
            color: #53616F;
            font-weight: 700;
        }
        .stTabs [aria-selected="true"] {
            background: linear-gradient(135deg, var(--audit-navy), var(--audit-teal));
            color: #ffffff;
            box-shadow: 0 10px 20px rgba(22, 50, 79, 0.18);
        }
        .stButton > button, .stDownloadButton > button {
            border-radius: 999px;
            border: 1px solid rgba(22, 50, 79, 0.16);
            background: linear-gradient(135deg, var(--audit-navy), var(--audit-teal));
            color: #ffffff;
            box-shadow: 0 12px 22px rgba(22, 50, 79, 0.14);
        }
        .stButton > button:hover, .stDownloadButton > button:hover {
            border-color: rgba(22, 50, 79, 0.20);
            color: #ffffff;
            transform: translateY(-1px);
        }
        div[data-testid="stDataFrame"], div[data-testid="stExpander"] {
            border-radius: 18px;
            overflow: hidden;
            border: 1px solid rgba(22, 50, 79, 0.06);
            box-shadow: 0 8px 20px rgba(22, 50, 79, 0.04);
        }
        div[data-baseweb="select"] > div,
        [data-testid="stNumberInputContainer"] input,
        [data-testid="stTextArea"] textarea {
            background: rgba(255,255,255,0.90) !important;
            border: 1px solid var(--audit-border) !important;
            border-radius: 14px !important;
            box-shadow: 0 6px 16px rgba(22, 50, 79, 0.04);
        }
        [data-baseweb="tag"] {
            background: rgba(46,101,114,0.10) !important;
            border: 1px solid rgba(46,101,114,0.12) !important;
            border-radius: 12px !important;
        }
        [data-baseweb="tag"] * {
            color: var(--audit-teal) !important;
        }
        [data-baseweb="slider"] [role="slider"] {
            background: linear-gradient(135deg, var(--audit-navy), var(--audit-teal)) !important;
            border: 2px solid rgba(255,255,255,0.96) !important;
            box-shadow: 0 0 0 6px rgba(46,101,114,0.12) !important;
        }
        [data-baseweb="slider"] > div > div > div {
            background: rgba(139,163,177,0.20);
        }
        [data-baseweb="slider"] > div > div > div:first-child {
            background: linear-gradient(90deg, rgba(22,50,79,0.86), rgba(46,101,114,0.82)) !important;
        }
        [data-testid="stCheckbox"] label {
            color: var(--audit-ink);
            font-weight: 600;
        }
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
        [data-testid="stSidebar"] label,
        [data-testid="stSidebar"] .stCaption {
            color: #5B6672;
        }
        [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
            color: var(--audit-ink);
        }
        [data-testid="stSidebar"] hr {
            border-color: rgba(22, 50, 79, 0.08);
        }
        .stAlert {
            border-radius: 16px;
            border: 1px solid rgba(22, 50, 79, 0.08);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def load_demo_dataset(n_samples: int, random_state: int) -> tuple[pd.DataFrame, Path]:
    df = make_synthetic_credit_data(n_samples=n_samples, random_state=random_state)
    path = save_dataframe(df, "synthetic_credit_data.csv")
    return df, path


def format_metric(value: float) -> str:
    if pd.isna(value):
        return "N/A"
    return f"{value:.4f}"


def format_field_label(value: str) -> str:
    text = str(value)
    return FIELD_LABELS.get(text, text)


def format_value_label(value: str) -> str:
    text = str(value)
    return VALUE_LABELS.get(text, text)


def localize_frame(df: pd.DataFrame) -> pd.DataFrame:
    localized = df.copy()

    for column in ["group_field", "focus_group_field"]:
        if column in localized.columns:
            localized[column] = localized[column].map(format_field_label)

    for column in ["group_value", "reference_group_value", "reference_group", "comparison_group", "approval_decision"]:
        if column in localized.columns:
            localized[column] = localized[column].map(format_value_label)

    if "group_role" in localized.columns:
        localized["group_role"] = localized["group_role"].astype(str).replace(
            {"Reference": "参考组", "Comparison": "比较组"}
        )
    if "series" in localized.columns:
        localized["series"] = localized["series"].replace(SERIES_LABELS)
    if "metric" in localized.columns:
        localized["metric"] = localized["metric"].replace(METRIC_VALUE_LABELS)
    if "severity" in localized.columns:
        localized["severity"] = localized["severity"].astype(str).str.lower().replace(SEVERITY_LABELS)
    if "answer_type" in localized.columns:
        localized["answer_type"] = localized["answer_type"].astype(str).replace(ANSWER_TYPE_LABELS)
    if "selected_threshold" in localized.columns:
        localized["selected_threshold"] = localized["selected_threshold"].replace({True: "当前阈值", False: "候选阈值"})

    return localized.rename(columns=COLUMN_LABELS)


def apply_chart_style(fig, height: int = 380):
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="rgba(255,255,255,0.0)",
        plot_bgcolor="rgba(255,255,255,0.95)",
        margin=dict(l=24, r=24, t=72, b=24),
        font=dict(family="Avenir Next, PingFang SC, Segoe UI, sans-serif"),
        legend_title_text="",
        height=height,
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="rgba(14,58,83,0.08)", zeroline=False)
    return fig


def render_metric_cards(title: str, metrics: dict[str, float]) -> None:
    st.subheader(title)
    slots = st.columns(len(metrics))
    for slot, (name, value) in zip(slots, metrics.items()):
        label = OVERALL_METRIC_LABELS.get(name, name)
        slot.metric(label, format_metric(value))


def build_overview_table(
    df: pd.DataFrame,
    dataset_path: str,
    result,
    use_aequitas: bool,
) -> pd.DataFrame:
    payload = result.summary_payload
    return pd.DataFrame(
        [
            {
                "运行模式": "默认演示场景",
                "样本量": len(df),
                "特征数": df.shape[1] - 1,
                "模型": result.model_name,
                "审计字段": "、".join(format_field_label(field) for field in result.selected_group_fields),
                "焦点字段": format_field_label(result.focus_group_field),
                "参考组 / 比较组": f"{format_value_label(result.reference_group)} / {format_value_label(result.comparison_group)}",
                "审批阈值": payload["threshold"],
                "测试集占比": payload["test_size"],
                "Aequitas 偏差审计": "启用" if use_aequitas else "关闭",
                "数据路径": dataset_path,
            }
        ]
    )


def build_artifact_table(artifact_paths: dict[str, str | None]) -> pd.DataFrame:
    preferred_keys = [
        "dataset",
        "predictions",
        "overall_metrics_json",
        "group_metrics",
        "fairness_metrics_json",
        "threshold_analysis",
        "aequitas_bias_audit",
        "audit_report",
        "ai_audit_summary_json",
        "ai_audit_summary_markdown",
        "summary",
    ]
    artifact_labels = {
        "dataset": "输入数据集",
        "predictions": "预测明细",
        "overall_metrics_json": "整体指标 JSON",
        "group_metrics": "分组指标 CSV",
        "fairness_metrics_json": "公平性指标 JSON",
        "threshold_analysis": "阈值分析 CSV",
        "aequitas_bias_audit": "Aequitas 偏差审计",
        "audit_report": "审计报告 Markdown",
        "ai_audit_summary_json": "AI 审计摘要 JSON",
        "ai_audit_summary_markdown": "AI 审计摘要 Markdown",
        "summary": "审计摘要 JSON",
    }
    rows = []
    for key in preferred_keys:
        if key not in artifact_paths:
            continue
        rows.append(
            {
                "产物": artifact_labels.get(key, key),
                "路径": artifact_paths.get(key) or "未生成",
            }
        )
    return pd.DataFrame(rows)


def derive_risk_posture(fairness_summary: pd.DataFrame) -> tuple[str, str]:
    max_gap = float(
        fairness_summary[["demographic_parity_difference", "equalized_odds_difference"]]
        .max()
        .max()
    )
    if max_gap >= 0.15:
        return "高公平性风险", "当前场景下的公平性差距已足以触发阈值策略、特征归因与治理流程复核。"
    if max_gap >= 0.08:
        return "中等公平性风险", "当前场景下已观察到可见差异，建议纳入持续监控和定期审计。"
    return "相对可控的公平性风险", "在当前演示场景下，公平性差距相对有限，但仍需保持监测。"


def get_best_threshold_row(result) -> pd.Series:
    return result.threshold_sensitivity.sort_values(
        ["equalized_odds_difference", "demographic_parity_difference", "f1"],
        ascending=[True, True, False],
    ).iloc[0]


def render_bullet_section(title: str, items: list[str], empty_text: str) -> None:
    st.subheader(title)
    if not items:
        st.info(empty_text)
        return
    for item in items:
        st.markdown(f"- {item}")


def main() -> None:
    inject_styles()
    st.markdown(
        """
        <div class="page-header">
          <div class="page-badge">信用评分公平性审计</div>
          <h1 class="page-title">公平与合规信用评分审计平台</h1>
          <p class="page-subtitle">
            这个项目围绕信用评分模型审计展开，统一呈现整体性能、分组表现、公平性偏差、
            阈值治理以及基于已有产物生成的 AI 审计结论。
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("审计控制台")
        n_samples = st.slider("模拟样本量", min_value=800, max_value=6000, value=2500, step=200)
        random_state = st.number_input("随机种子", min_value=1, max_value=9999, value=42, step=1)
        test_size = st.slider("测试集占比", min_value=0.20, max_value=0.40, value=0.30, step=0.05)
        threshold = st.slider("审批阈值", min_value=0.30, max_value=0.70, value=0.50, step=0.01)
        use_aequitas = st.checkbox("启用 Aequitas 偏差审计", value=True)
        st.caption(f"所有结果都会自动写入 `{OUTPUT_DIR}`")

    dataset_signature = (n_samples, int(random_state))
    if (
        "dataset" not in st.session_state
        or st.session_state.get("dataset_signature") != dataset_signature
    ):
        dataset, dataset_path = load_demo_dataset(n_samples=n_samples, random_state=int(random_state))
        st.session_state["dataset"] = dataset
        st.session_state["dataset_path"] = str(dataset_path)
        st.session_state["dataset_signature"] = dataset_signature
        st.session_state.pop("audit_result", None)

    df = st.session_state["dataset"]
    available_group_fields = get_group_fields(df)
    default_group_fields = [field for field in DEFAULT_SELECTED_GROUPS if field in available_group_fields] or available_group_fields[:1]

    with st.sidebar:
        st.subheader("审计范围")
        selected_group_fields = st.multiselect(
            "审计分组变量",
            options=available_group_fields,
            default=default_group_fields,
            help="每个分组变量都会生成 Fairlearn 分组表现与公平性诊断结果。",
            format_func=format_field_label,
        )

    if not selected_group_fields:
        st.warning("请至少选择一个审计分组变量。")
        st.stop()

    with st.sidebar:
        focus_group_field = st.selectbox(
            "焦点对比分组",
            options=selected_group_fields,
            index=0,
            help="用于参考组 / 比较组分析和阈值敏感性审计。",
            format_func=format_field_label,
        )

    focus_group_values = df[focus_group_field].astype(str).value_counts().index.tolist()
    default_reference = focus_group_values[0]
    default_comparison = next(value for value in focus_group_values if value != default_reference)

    with st.sidebar:
        st.subheader("参考组设置")
        reference_group = st.selectbox(
            "参考组",
            options=focus_group_values,
            index=focus_group_values.index(default_reference),
            help="Aequitas 会以该组作为偏差审计基准。",
            format_func=format_value_label,
        )
        comparison_candidates = [value for value in focus_group_values if value != reference_group]
        comparison_group = st.selectbox(
            "比较组",
            options=comparison_candidates,
            index=0 if default_comparison not in comparison_candidates else comparison_candidates.index(default_comparison),
            format_func=format_value_label,
        )

    run_signature = (
        tuple(selected_group_fields),
        focus_group_field,
        reference_group,
        comparison_group,
        round(float(test_size), 2),
        round(float(threshold), 2),
        bool(use_aequitas),
        dataset_signature,
    )

    if (
        "audit_result" not in st.session_state
        or st.session_state.get("run_signature") != run_signature
    ):
        with st.spinner("正在生成模型风险审计看板与输出结果..."):
            st.session_state["audit_result"] = run_audit_pipeline(
                df=df,
                group_fields=selected_group_fields,
                focus_group_field=focus_group_field,
                reference_group=reference_group,
                comparison_group=comparison_group,
                test_size=float(test_size),
                threshold=float(threshold),
                random_state=int(random_state),
                use_aequitas=bool(use_aequitas),
                dataset_artifact_path=st.session_state["dataset_path"],
            )
            st.session_state["run_signature"] = run_signature
            st.session_state["latest_ai_result"] = load_saved_ai_summary(OUTPUT_DIR)

    result = st.session_state["audit_result"]
    risk_label, risk_note = derive_risk_posture(result.fairness_summary)
    best_threshold_row = get_best_threshold_row(result)
    overview_table = build_overview_table(
        df=df,
        dataset_path=st.session_state["dataset_path"],
        result=result,
        use_aequitas=bool(use_aequitas),
    )

    hero_left, hero_right = st.columns([1.25, 0.95], gap="large")
    with hero_left:
        st.markdown(
            """
            <div class="hero-card">
              <div class="mini-label" style="color:#D7E7EC;">系统说明</div>
              <h3>用于模型风险治理的信用评分公平性审计看板</h3>
              <p>这个看板把基线模型评估、Fairlearn 公平性分析、Aequitas 偏差审计、阈值敏感性分析与 AI 审计结论放在同一个界面中，便于统一查看与追踪。</p>
              <p>项目默认使用模拟信用数据运行，也支持围绕不同审计字段、参考组、比较组和审批阈值进行交互式分析。</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with hero_right:
        st.markdown(
            f"""
            <div class="summary-card">
              <div class="mini-label">运行摘要</div>
              <div class="risk-pill">{risk_label}</div>
              <p class="section-note" style="margin-top:0.75rem;">{risk_note}</p>
              <p class="section-note"><strong>模型：</strong> {result.model_name}<br>
              <strong>焦点字段：</strong> {format_field_label(result.focus_group_field)}<br>
              <strong>参考组 / 比较组：</strong> {format_value_label(result.reference_group)} / {format_value_label(result.comparison_group)}<br>
              <strong>当前阈值：</strong> {float(threshold):.2f}</p>
              <p class="section-note"><strong>审计结论：</strong> {result.audit_conclusion}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    overview_tab, group_tab, fairness_tab, threshold_tab, ai_tab, report_tab = st.tabs(
        [
            "概览",
            "分组表现",
            "公平性与偏差",
            "阈值治理",
            "AI 审计结论",
            "审计报告",
        ]
    )

    with overview_tab:
        st.subheader("概览")
        st.markdown(
            """
            这个页面用于查看一个信用评分模型在不同群体上的表现与差异：
            先看整体性能，再看分组表现，随后量化公平性差距，比较参考组与比较组，
            最后把发现沉淀成结构化审计报告和 AI 审计结论摘要。
            """
        )

        info_left, info_right = st.columns([1.25, 0.75], gap="large")
        with info_left:
            st.subheader("数据与模型概览")
            st.dataframe(overview_table, use_container_width=True, hide_index=True)
        with info_right:
            st.subheader("当前运行配置")
            st.markdown(
                f"""
                <div class="summary-card">
                  <div class="mini-label">当前配置</div>
                  <p class="section-note">当前运行基于固定随机种子、三类审计字段与启用 Aequitas 的设置，用于生成一组稳定的基线审计结果。</p>
                  <p class="section-note"><strong>当前阈值：</strong> {float(threshold):.2f}<br>
                  <strong>测试范围内最小均衡机会差异对应阈值：</strong> {best_threshold_row['threshold']:.2f}<br>
                  <strong>该阈值下 F1：</strong> {best_threshold_row['f1']:.3f}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        render_metric_cards("整体模型表现", result.overall_metrics)

        overview_left, overview_right = st.columns([1.0, 1.0], gap="large")
        with overview_left:
            fairness_chart_frame = localize_frame(result.fairness_summary)
            fairness_chart = px.bar(
                fairness_chart_frame,
                x="审计字段",
                y=["人口统计均等差异", "均衡机会差异"],
                barmode="group",
                text_auto=".3f",
                title="不同审计维度下的公平性差距概览",
                color_discrete_sequence=CHART_COLORS[:2],
                labels={
                    "value": "指标值",
                    "审计字段": "审计字段",
                    "variable": "公平性指标",
                },
            )
            st.plotly_chart(apply_chart_style(fairness_chart, height=420), use_container_width=True)
        with overview_right:
            distribution_frame = df.copy()
            distribution_frame[result.focus_group_field] = distribution_frame[result.focus_group_field].map(format_value_label)
            distribution_chart = px.histogram(
                distribution_frame,
                x=result.focus_group_field,
                color=result.focus_group_field,
                title=f"{format_field_label(result.focus_group_field)}的样本分布",
                color_discrete_sequence=CHART_COLORS,
            )
            distribution_chart.update_xaxes(title=format_field_label(result.focus_group_field))
            distribution_chart.update_layout(showlegend=False)
            st.plotly_chart(apply_chart_style(distribution_chart, height=420), use_container_width=True)

    with group_tab:
        st.subheader("分组表现")
        st.caption("先看分组表现，再谈公平性。这个部分帮助识别不同群体上的模型行为差异。")

        metric_label = st.selectbox(
            "选择分组对比指标",
            options=list(GROUP_METRIC_OPTIONS.keys()),
            index=0,
        )
        metric_column = GROUP_METRIC_OPTIONS[metric_label]
        group_metric_frame = localize_frame(result.fairlearn_group_metrics)
        metric_column_label = COLUMN_LABELS.get(metric_column, metric_column)

        group_metric_chart = px.bar(
            group_metric_frame,
            x="分组值",
            y=metric_column_label,
            color="审计字段",
            facet_col="审计字段",
            facet_col_wrap=2,
            text_auto=".3f",
            title=f"不同分组下的模型表现：{metric_label}",
            color_discrete_sequence=CHART_COLORS,
            labels={
                "分组值": "分组值",
                metric_column_label: metric_label,
                "审计字段": "审计字段",
            },
        )
        group_metric_chart.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
        st.plotly_chart(apply_chart_style(group_metric_chart, height=620), use_container_width=True)
        st.dataframe(group_metric_frame, use_container_width=True, hide_index=True)

    with fairness_tab:
        st.subheader("公平性指标")
        left, right = st.columns([0.95, 1.05], gap="large")
        with left:
            st.dataframe(localize_frame(result.fairness_summary), use_container_width=True, hide_index=True)
        with right:
            comparison_display = localize_frame(result.group_comparison)
            comparison_chart = px.bar(
                comparison_display,
                x="组别角色",
                y="通过率",
                color="组别角色",
                text="分组值",
                title=f"{format_field_label(result.focus_group_field)}下参考组与比较组的通过率对比",
                color_discrete_sequence=CHART_COLORS[:2],
                labels={
                    "组别角色": "组别角色",
                    "通过率": "通过率",
                },
            )
            comparison_chart.update_layout(showlegend=False)
            st.plotly_chart(apply_chart_style(comparison_chart, height=390), use_container_width=True)

        st.subheader("Aequitas 偏差审计")
        st.caption(result.aequitas_note)
        bias_left, bias_right = st.columns([0.95, 1.05], gap="large")
        with bias_left:
            st.dataframe(comparison_display, use_container_width=True, hide_index=True)
        with bias_right:
            if result.aequitas_comparison.empty:
                st.info("当前焦点字段没有生成可用的 Aequitas 对比表。")
            else:
                disparity_columns = [
                    column
                    for column in ["pprev_disparity", "tpr_disparity", "fpr_disparity"]
                    if column in result.aequitas_comparison.columns
                ]
                if disparity_columns:
                    disparity_frame = result.aequitas_comparison[
                        result.aequitas_comparison["group_value"] == result.comparison_group
                    ][["group_value", *disparity_columns]].melt(
                        id_vars="group_value",
                        var_name="metric",
                        value_name="value",
                    )
                    disparity_frame = localize_frame(disparity_frame)
                    disparity_chart = px.bar(
                        disparity_frame,
                        x="指标",
                        y="指标值",
                        color="指标",
                        text_auto=".3f",
                        title="比较组在 Aequitas 下的差异比率",
                        color_discrete_sequence=CHART_COLORS[:3],
                    )
                    disparity_chart.update_layout(showlegend=False)
                    st.plotly_chart(apply_chart_style(disparity_chart, height=390), use_container_width=True)

        with st.expander("展开查看完整 Aequitas 审计表"):
            if result.aequitas_summary.empty:
                st.info("当前没有生成完整的 Aequitas 审计表。")
            else:
                st.dataframe(localize_frame(result.aequitas_summary), use_container_width=True, hide_index=True)

    with threshold_tab:
        st.subheader("阈值治理")
        st.markdown(
            f"""
            <div class="summary-card">
              <div class="mini-label">阈值敏感性</div>
              <p class="section-note">当前运行阈值为 <strong>{float(threshold):.2f}</strong>。
              在测试网格中，<strong>{best_threshold_row['threshold']:.2f}</strong> 对应最低的均衡机会差异，
              此时 F1 为 <strong>{best_threshold_row['f1']:.3f}</strong>。</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        threshold_line_frame = result.threshold_sensitivity.melt(
            id_vars="threshold",
            value_vars=["approval_rate_reference", "approval_rate_comparison"],
            var_name="series",
            value_name="value",
        )
        threshold_line_frame["series"] = threshold_line_frame["series"].replace(
            {
                "approval_rate_reference": f"参考组通过率：{format_value_label(result.reference_group)}",
                "approval_rate_comparison": f"比较组通过率：{format_value_label(result.comparison_group)}",
            }
        )
        approval_chart = px.line(
            threshold_line_frame,
            x="threshold",
            y="value",
            color="series",
            markers=True,
            title="不同阈值下参考组与比较组的通过率变化",
            color_discrete_sequence=CHART_COLORS[:2],
        )
        approval_chart.add_vline(x=float(threshold), line_dash="dash", line_color="#333333")

        fairness_threshold_frame = result.threshold_sensitivity.melt(
            id_vars="threshold",
            value_vars=["demographic_parity_difference", "equalized_odds_difference", "f1"],
            var_name="metric",
            value_name="value",
        )
        fairness_threshold_frame["metric"] = fairness_threshold_frame["metric"].replace(METRIC_VALUE_LABELS)
        fairness_threshold_chart = px.line(
            fairness_threshold_frame,
            x="threshold",
            y="value",
            color="metric",
            markers=True,
            title="不同阈值下的公平性与性能取舍",
            color_discrete_sequence=CHART_COLORS[:3],
        )
        fairness_threshold_chart.add_vline(x=float(threshold), line_dash="dash", line_color="#333333")

        left, right = st.columns(2, gap="large")
        with left:
            st.plotly_chart(apply_chart_style(approval_chart, height=400), use_container_width=True)
        with right:
            st.plotly_chart(apply_chart_style(fairness_threshold_chart, height=400), use_container_width=True)

        st.dataframe(localize_frame(result.threshold_sensitivity), use_container_width=True, hide_index=True)

    with ai_tab:
        st.subheader("AI 审计结论生成器")
        llm_config = get_llm_config()
        ai_available, ai_note = is_llm_available(llm_config.provider)
        latest_ai_result = st.session_state.get("latest_ai_result") or load_saved_ai_summary(OUTPUT_DIR)
        saved_ai_json = latest_ai_result.get("json")
        saved_ai_markdown = latest_ai_result.get("markdown")

        ai_left, ai_right = st.columns([0.9, 1.1], gap="large")
        with ai_left:
            st.markdown(
                f"""
                <div class="summary-card">
                  <div class="mini-label">LLM 配置</div>
                  <p class="section-note"><strong>当前服务商：</strong> {llm_config.provider}<br>
                  <strong>模型：</strong> {llm_config.model}<br>
                  <strong>状态：</strong> {'已配置' if ai_available else '未配置'}</p>
                  <p class="section-note">{ai_note}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with ai_right:
            st.markdown(
                """
                <div class="summary-card">
                  <div class="mini-label">模块职责</div>
                  <p class="section-note">AI 层不会改动任何底层指标，也不会重算模型结果。它只读取现有审计产物，对结果做结构化总结、解释与问答补充。</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        user_question = st.text_area(
            "向 AI 提问",
            value="哪个群体风险最大？这个结论应该如何向风险委员会解释？",
            help="AI 只能基于已有审计产物回答，不能杜撰未计算的指标。",
        )

        uploaded_image = None
        if llm_config.provider == "kimi":
            uploaded_image = st.file_uploader(
                "上传图表图片辅助解释",
                type=["png", "jpg", "jpeg"],
                help="当图片与已有数值结果一致时，Kimi 可以把图片作为辅助解释来源。",
            )
            if uploaded_image is not None:
                st.image(uploaded_image, caption="已上传的审计图片", use_container_width=True)
        else:
            st.caption("如需图片辅助解释，请将 `AUDIT_LLM_PROVIDER` 切换为 `kimi`。")

        action_left, action_right = st.columns(2)
        regenerate_ai = action_left.button("生成 / 刷新 AI 摘要", use_container_width=True)
        ask_ai = action_right.button("基于当前审计向 AI 追问", use_container_width=True)

        if regenerate_ai or ask_ai:
            if not ai_available:
                st.warning(ai_note)
            else:
                with st.spinner("正在生成 AI 审计结论..."):
                    image_bytes = uploaded_image.getvalue() if uploaded_image is not None else None
                    image_mime = uploaded_image.type if uploaded_image is not None else None
                    ai_result = generate_ai_audit_summary(
                        output_dir=OUTPUT_DIR,
                        provider=llm_config.provider,
                        user_question=user_question.strip() if ask_ai and user_question.strip() else None,
                        image_bytes=image_bytes if llm_config.provider == "kimi" else None,
                        image_mime=image_mime if llm_config.provider == "kimi" else None,
                    )
                    st.session_state["latest_ai_result"] = ai_result
                    latest_ai_result = ai_result
                    saved_ai_json = ai_result.get("json")
                    saved_ai_markdown = ai_result.get("markdown")
                    if ai_result["status"] != "completed":
                        st.warning(ai_result["note"])
                    else:
                        st.success(ai_result["note"])

        if not saved_ai_json:
            st.info("当前还没有 AI 审计摘要。配置好 LLM 服务后，可以在这个标签页直接生成。")
        else:
            st.markdown(
                f"""
                <div class="summary-card">
                  <div class="mini-label">AI 高管摘要</div>
                  <p class="section-note">{saved_ai_json['executive_summary']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            section_left, section_center, section_right = st.columns(3, gap="large")
            with section_left:
                render_bullet_section(
                    "事实性结论",
                    saved_ai_json.get("fact_based_conclusions", []),
                    "当前没有生成事实性结论。",
                )
            with section_center:
                render_bullet_section(
                    "解释性判断",
                    saved_ai_json.get("interpretive_judgments", []),
                    "当前没有生成解释性判断。",
                )
            with section_right:
                render_bullet_section(
                    "建议性结论",
                    saved_ai_json.get("recommended_actions", []),
                    "当前没有生成建议性结论。",
                )

            findings = saved_ai_json.get("major_risk_findings", [])
            st.subheader("主要风险发现")
            if not findings:
                st.info("当前没有生成主要风险发现。")
            else:
                findings_frame = pd.DataFrame(
                    [
                        {
                            "风险标题": item.get("title"),
                            "风险等级": SEVERITY_LABELS.get(str(item.get("severity", "")).lower(), item.get("severity")),
                            "证据": " | ".join(item.get("evidence", [])),
                        }
                        for item in findings
                    ]
                )
                st.dataframe(findings_frame, use_container_width=True, hide_index=True)

            caution_left, caution_right = st.columns(2, gap="large")
            with caution_left:
                render_bullet_section(
                    "谨慎提示",
                    saved_ai_json.get("cautionary_notes", []),
                    "当前没有生成谨慎提示。",
                )
            with caution_right:
                qa_response = saved_ai_json.get("qa_response")
                st.subheader("AI 问答")
                if qa_response:
                    st.markdown(f"**问题：** {qa_response['question']}")
                    st.markdown(
                        f"**回答类型：** `{ANSWER_TYPE_LABELS.get(qa_response['answer_type'], qa_response['answer_type'])}`"
                    )
                    st.markdown(f"**回答：** {qa_response['answer']}")
                    for evidence in qa_response.get("evidence", []):
                        st.markdown(f"- 依据：{evidence}")
                    for limitation in qa_response.get("limitations", []):
                        st.markdown(f"- 局限：{limitation}")
                else:
                    st.info("当前没有保存与问题对应的 AI 回答。")

            download_left, download_right = st.columns(2)
            with download_left:
                st.download_button(
                    label="下载 AI 审计摘要 Markdown",
                    data=saved_ai_markdown or "",
                    file_name="ai_audit_summary.md",
                    mime="text/markdown",
                )
            with download_right:
                st.download_button(
                    label="下载 AI 审计摘要 JSON",
                    data=json.dumps(saved_ai_json, ensure_ascii=False, indent=2),
                    file_name="ai_audit_summary.json",
                    mime="application/json",
                )

            with st.expander("展开查看 AI 摘要 Markdown 预览"):
                st.markdown(saved_ai_markdown or "")
            with st.expander("展开查看 AI 摘要 JSON"):
                st.json(saved_ai_json)

    with report_tab:
        st.subheader("审计报告")
        report_left, report_right = st.columns([0.7, 1.3], gap="large")
        with report_left:
            st.markdown(
                f"""
                <div class="summary-card">
                  <div class="mini-label">审计结论</div>
                  <p class="section-note">{result.audit_conclusion}</p>
                  <p class="section-note"><strong>报告路径：</strong><br>{result.artifact_paths['report_markdown']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.download_button(
                label="下载 Markdown 审计报告",
                data=result.report_markdown,
                file_name="model_fairness_audit_report.md",
                mime="text/markdown",
            )
            st.dataframe(build_artifact_table(result.artifact_paths), use_container_width=True, hide_index=True)
        with report_right:
            st.subheader("报告预览")
            st.markdown(result.report_markdown)

        with st.expander("展开查看审计摘要 JSON"):
            st.json(result.summary_payload)


if __name__ == "__main__":
    main()
