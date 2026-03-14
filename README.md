# 公平与合规信用评分审计平台

## 页面概览

以下页面截图基于默认模拟数据与默认审计配置生成。

<p align="center">
  <img src="assets/screens/overview.png" alt="概览页" width="100%" />
</p>

<p align="center">
  <img src="assets/screens/fairness.png" alt="公平性与偏差页" width="49%" />
  <img src="assets/screens/report.png" alt="审计报告页" width="49%" />
</p>

## 项目简介

这是一个围绕信用评分模型公平性审计构建的项目，重点放在模型表现、分组差异、偏差审计、阈值影响与审计报告输出。

当前项目包含这些核心能力：

- 用 `scikit-learn` 训练基线信用评分模型
- 用 `fairlearn` 做公平性分析与分组表现评估
- 用 `aequitas` 做参考组 / 比较组偏差审计
- 用阈值敏感性分析观察指标变化
- 自动生成结构化“模型公平性审计报告”

## 业务背景

信用评分模型常被用于授信、审批、分层定价或风险控制环节。即使模型整体效果良好，也可能在某些群体上表现出明显差异，例如：

- 某些年龄段的审批率显著偏低
- 某些区域层级的误判率偏高
- 某些收入分层在相同阈值下被系统性不利对待

在真实业务中，这类问题不仅影响客户体验和业务公平性，也可能带来：

- 模型治理风险
- 内部审计与合规审查压力
- 负责任 AI 方面的声誉风险
- 阈值策略与政策制定上的决策偏差

因此，公平性审计不只是“技术加分项”，而是模型风险管理的一部分。

## 为什么公平性审计重要

一个信用评分模型即使具备较高 `AUC`，也不代表它在治理层面是安全的。公平性审计能够帮助回答这些更关键的问题：

- 模型是否对不同群体表现出系统性审批差异
- 在相同阈值下，哪些群体承担了更高的误判风险
- 当前阈值是否放大了分组差异
- 如果调整阈值，公平性和业务表现会如何变化
- 是否需要在模型治理流程中加入更明确的审计、解释和缓解机制

## 项目定位

本项目将信用评分模型审计拆成三条主线：

1. 性能评估
   使用 `AUC`、`Precision`、`Recall`、`F1`、`KS` 评估模型整体区分能力。
2. 公平性分析
   使用 `fairlearn` 对多个审计分组字段输出分组表现和公平性指标。
3. 偏差审计与阈值治理
   使用 `aequitas` 进行参考组 / 比较组偏差审计，并对不同审批阈值进行敏感性分析。

## 使用的开源工具

- `scikit-learn`
  - 基线模型训练与评估
- `pandas` / `numpy`
  - 数据处理、结果整理与输出
- `fairlearn`
  - 公平性指标与分组表现分析
- `aequitas`
  - 参考组 / 比较组偏差审计
- `streamlit`
  - 单页交互式审计看板
- `plotly`
  - 交互图表与可视化

## 审计流程图

```mermaid
flowchart LR
    A["Synthetic / Real Credit Data"] --> B["Baseline Model Training<br/>Logistic Regression"]
    B --> C["Overall Performance<br/>AUC / Precision / Recall / F1 / KS"]
    B --> D["Fairlearn Group Metrics<br/>AUC / TPR / FPR / Approval Rate"]
    B --> E["Aequitas Bias Audit<br/>Reference vs Comparison"]
    B --> F["Threshold Sensitivity Analysis"]
    C --> G["Structured Audit Summary"]
    D --> G
    E --> G
    F --> G
    G --> H["Streamlit Audit Dashboard"]
    G --> I["Markdown Audit Report"]
```

## 当前能力

- 使用 `Logistic Regression` 训练基线模型
- 自动生成带分组字段的模拟信用数据
- 支持一个或多个审计分组变量，例如：
  - `age_group`
  - `region_tier`
  - `income_segment`
- 支持配置：
  - 焦点审计字段
  - 参考组
  - 比较组
  - 审批阈值
- 输出整体模型表现：
  - `AUC`
  - `Precision`
  - `Recall`
  - `F1`
  - `KS`
- 输出分组表现：
  - 各组 `AUC`
  - `TPR`
  - `FPR`
  - `Selection Rate`
  - `Approval Rate`
- 输出公平性指标：
  - `demographic_parity_difference`
  - `demographic_parity_ratio`
  - `equalized_odds_difference`
  - `equalized_odds_ratio`
- 输出 `Aequitas` 偏差审计结果
- 输出阈值敏感性分析
- 自动生成 Markdown 审计报告

## Streamlit 看板内容

当前应用已经收口为一个完整审计看板，包含：

- 项目简介
- 数据与模型概览
- 整体性能
- 分组性能
- 公平性指标
- Aequitas 偏差审计
- 阈值对比
- 审计报告预览与下载

## 目录结构

```text
.
├── README.md
├── requirements.txt
├── app.py
├── audit_pipeline.py
├── utils.py
└── outputs/
```

## 核心文件职责

- `audit_pipeline.py`
  - 主流程，负责训练、评估、公平性分析、Aequitas 偏差审计、阈值敏感性分析和审计报告输出
- `app.py`
  - Streamlit 看板，负责参数控制、图表、表格、报告预览和下载
- `utils.py`
  - 模拟数据生成与通用输出工具

## 如何运行

建议使用 Python 3.9+。

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

如果你只想直接生成默认演示结果：

```bash
python3 audit_pipeline.py
```

## 输出说明

运行后，`outputs/` 目录下会生成默认演示结果：

- `synthetic_credit_data.csv`
  - 模拟信用数据
- `model_predictions.csv`
  - 测试集预测明细
- `overall_model_metrics.csv`
  - 整体性能摘要
- `fairlearn_group_metrics.csv`
  - 分组表现指标
- `fairness_summary.csv`
  - 公平性摘要
- `group_comparison.csv`
  - 参考组 / 比较组关键对比
- `threshold_sensitivity.csv`
  - 阈值敏感性分析
- `aequitas_bias_audit.csv`
  - Aequitas 正式偏差审计结果
- `model_fairness_audit_report.md`
  - Markdown 审计报告
- `audit_summary.json`
  - 本次运行配置与产物路径汇总

## 公平性指标说明

- `Demographic Parity Difference`
  - 不同群体审批率差异的绝对值，越接近 `0` 越公平
- `Demographic Parity Ratio`
  - 不同群体审批率比例，越接近 `1` 越公平
- `Equalized Odds Difference`
  - 不同群体在 `TPR` 与 `FPR` 上的最大差异，越接近 `0` 越公平
- `Equalized Odds Ratio`
  - 不同群体在机会均等上的比例一致性，越接近 `1` 越公平
- `Approval Rate`
  - 业务表达下的通过率
- `TPR`
  - 真正例率
- `FPR`
  - 假正例率
- `KS`
  - 区分好坏样本能力的经典风控指标

## 审计报告说明

系统会自动生成 `model_fairness_audit_report.md`，作为结构化“模型公平性审计报告”。报告包含：

- 数据说明
- 模型说明
- 审计分组
- 整体性能
- 分组性能
- 公平性指标
- Aequitas 偏差审计
- 阈值敏感性分析
- 审计结论
