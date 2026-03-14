from __future__ import annotations

import base64
import json
import mimetypes
import os
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from utils import ensure_output_dir, save_json, save_text


DEFAULT_SYSTEM_PROMPT = """你是“AI 审计结论生成器”，服务于信用评分模型的模型风险管理、公平性审计与合规治理场景。

你的职责仅限于：总结、解释、问答、风险措辞与审计表达。
你绝不能：
1. 杜撰未在输入材料中出现的指标、阈值、群体、结论或实验结果；
2. 修改、重算、替换或质疑现有审计指标的数值；
3. 将建议性结论表述成已被验证的事实；
4. 将模拟数据审计结论包装成真实业务或法律结论。
5. 如果比较不同阈值或两个数值变化，优先使用“从 X 到 Y”这类中性表述，不要随意写成“改善”“恶化”“提升”“下降”，除非语义与数值方向完全一致。

你必须区分三类输出：
- 事实性结论：只能引用输入材料里已经存在的指标、表格和审计结果；
- 解释性判断：只能基于已有结果进行有限推断，并明确说明这是解释；
- 建议性结论：仅供模型风险管理、审计或合规治理参考。

输出必须是结构化 JSON。
如果某项材料缺失，就明确写“未提供”或“无法依据现有材料判断”。
文风应偏模型风险管理、风险委员会摘要、合规审计简报，简洁、专业、克制。
"""

DEFAULT_SUMMARY_USER_PROMPT_TEMPLATE = """请基于以下审计材料，生成一份结构化 AI 审计结论摘要。

严格要求：
1. 只能使用给定材料中的事实；
2. 不得补充任何未计算的指标；
3. 对无法直接下结论的事项，必须写入谨慎提示；
4. 建议项必须是“供审计 / 模型风险管理参考”的建议，不得表述为必然结论。

请返回 JSON，对应结构如下：
{{
  "executive_summary": "一句到三句的风险委员会风格摘要",
  "fact_based_conclusions": ["..."],
  "interpretive_judgments": ["..."],
  "major_risk_findings": [
    {{
      "title": "风险标题",
      "severity": "low|moderate|high",
      "evidence": ["引用已有指标或表格事实"]
    }}
  ],
  "cautionary_notes": ["..."],
  "recommended_actions": ["..."],
  "qa_response": null,
  "source_artifacts": ["列出使用到的产物名"]
}}

审计材料如下：
{context_json}
"""

DEFAULT_QA_USER_PROMPT_TEMPLATE = """请基于以下审计材料回答用户问题，并同时生成一份适合审计场景展示的结构化 AI 审计结论摘要。

用户问题：
{user_question}

严格要求：
1. 只能使用给定材料中的事实；
2. 不得补充任何未计算的指标；
3. 如果用户的问题超出材料范围，必须明确说“无法依据现有材料直接判断”；
4. 如果附带了图表图片，只有在图片与已有数值材料一致时，才能把图片作为辅助解释依据；
5. 输出必须区分事实、解释、建议。

请返回 JSON，对应结构如下：
{{
  "executive_summary": "一句到三句的风险委员会风格摘要",
  "fact_based_conclusions": ["..."],
  "interpretive_judgments": ["..."],
  "major_risk_findings": [
    {{
      "title": "风险标题",
      "severity": "low|moderate|high",
      "evidence": ["引用已有指标或表格事实"]
    }}
  ],
  "cautionary_notes": ["..."],
  "recommended_actions": ["..."],
  "qa_response": {{
    "question": "原始问题",
    "answer": "回答",
    "answer_type": "fact|interpretation|recommendation|cannot_conclude",
    "evidence": ["支持回答的已知材料"],
    "limitations": ["如果有局限性，写在这里"]
  }},
  "source_artifacts": ["列出使用到的产物名"]
}}

审计材料如下：
{context_json}
"""

ARTIFACT_CANDIDATES: dict[str, list[str]] = {
    "overall_metrics": ["overall_metrics.json", "overall_model_metrics.csv"],
    "group_metrics": ["group_metrics.csv", "fairlearn_group_metrics.csv"],
    "fairness_metrics": ["fairness_metrics.json", "fairness_summary.csv"],
    "threshold_analysis": ["threshold_analysis.csv", "threshold_sensitivity.csv"],
    "audit_report": ["audit_report.md", "model_fairness_audit_report.md"],
    "audit_summary": ["audit_summary.json"],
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


@dataclass
class LLMConfig:
    provider: str
    api_key: str | None
    model: str
    endpoint: str
    supports_vision: bool


def _listify(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_csv_records(path: Path) -> list[dict[str, Any]]:
    df = pd.read_csv(path)
    return df.where(pd.notna(df), None).to_dict(orient="records")


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def get_llm_config(provider: str | None = None) -> LLMConfig:
    selected_provider = (provider or os.getenv("AUDIT_LLM_PROVIDER", "deepseek")).strip().lower()

    if selected_provider == "kimi":
        api_key = os.getenv("KIMI_API_KEY") or os.getenv("MOONSHOT_API_KEY")
        model = os.getenv("KIMI_MODEL", "kimi-latest")
        endpoint = os.getenv("KIMI_API_URL", "https://api.moonshot.cn/v1/chat/completions")
        return LLMConfig(
            provider="kimi",
            api_key=api_key,
            model=model,
            endpoint=endpoint,
            supports_vision=True,
        )

    api_key = os.getenv("DEEPSEEK_API_KEY") or os.getenv("DEEPSEEK_APIKEY")
    model = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
    endpoint = os.getenv("DEEPSEEK_API_URL", "https://api.deepseek.com/chat/completions")
    return LLMConfig(
        provider="deepseek",
        api_key=api_key,
        model=model,
        endpoint=endpoint,
        supports_vision=False,
    )


def is_llm_available(provider: str | None = None) -> tuple[bool, str]:
    config = get_llm_config(provider)
    if config.api_key:
        return True, f"{config.provider} 已配置完成，当前模型为 `{config.model}`。"
    return False, f"{config.provider} 尚未配置 API Key。"


def _find_artifact(output_dir: Path, candidates: list[str]) -> Path | None:
    for candidate in candidates:
        candidate_path = output_dir / candidate
        if candidate_path.exists():
            return candidate_path
    return None


def collect_audit_artifacts(output_dir: str | Path | None = None) -> dict[str, Any]:
    resolved_output_dir = Path(output_dir) if output_dir else ensure_output_dir()

    artifact_data: dict[str, Any] = {}
    artifact_paths: dict[str, str | None] = {}

    for artifact_name, candidates in ARTIFACT_CANDIDATES.items():
        path = _find_artifact(resolved_output_dir, candidates)
        artifact_paths[artifact_name] = str(path) if path else None

        if path is None:
            artifact_data[artifact_name] = None
        elif path.suffix == ".json":
            artifact_data[artifact_name] = _read_json(path)
        elif path.suffix == ".csv":
            artifact_data[artifact_name] = _read_csv_records(path)
        else:
            artifact_data[artifact_name] = _read_text(path)

    return {
        "output_dir": str(resolved_output_dir),
        "artifact_paths": artifact_paths,
        "artifact_data": artifact_data,
    }


def _build_context_payload(output_dir: str | Path | None = None) -> dict[str, Any]:
    collected = collect_audit_artifacts(output_dir)
    artifact_data = collected["artifact_data"]

    return {
        "available_artifacts": {
            name: path for name, path in collected["artifact_paths"].items() if path
        },
        "overall_metrics": artifact_data.get("overall_metrics"),
        "group_metrics": artifact_data.get("group_metrics"),
        "fairness_metrics": artifact_data.get("fairness_metrics"),
        "threshold_analysis": artifact_data.get("threshold_analysis"),
        "audit_report_markdown": artifact_data.get("audit_report"),
        "audit_summary": artifact_data.get("audit_summary"),
    }


def _image_to_data_url(image_bytes: bytes, image_mime: str | None) -> str:
    mime = image_mime or "image/png"
    encoded = base64.b64encode(image_bytes).decode("utf-8")
    return f"data:{mime};base64,{encoded}"


def _strip_json_fence(content: str) -> str:
    cleaned = content.strip()
    if cleaned.startswith("```json"):
        cleaned = cleaned[7:]
    elif cleaned.startswith("```"):
        cleaned = cleaned[3:]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    return cleaned.strip()


def _extract_message_content(payload: dict[str, Any]) -> str:
    message = payload["choices"][0]["message"]["content"]
    if isinstance(message, str):
        return message
    if isinstance(message, list):
        text_bits = []
        for item in message:
            if isinstance(item, dict) and item.get("type") == "text":
                text_bits.append(str(item.get("text", "")))
        return "\n".join(text_bits)
    return str(message)


def _request_json_completion(
    config: LLMConfig,
    system_prompt: str,
    user_prompt: str,
    image_bytes: bytes | None = None,
    image_mime: str | None = None,
) -> dict[str, Any]:
    if not config.api_key:
        raise RuntimeError(f"{config.provider} 尚未配置 API Key。")

    if image_bytes and config.supports_vision:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_prompt},
                    {"type": "image_url", "image_url": {"url": _image_to_data_url(image_bytes, image_mime)}},
                ],
            },
        ]
    else:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    request_payload = {
        "model": config.model,
        "messages": messages,
        "temperature": 0.2,
        "response_format": {"type": "json_object"},
    }

    request = urllib.request.Request(
        config.endpoint,
        data=json.dumps(request_payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {config.api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=90) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"{config.provider} 请求失败，HTTP {exc.code}：{error_body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"{config.provider} 请求失败：{exc.reason}") from exc

    content = _extract_message_content(payload)
    return json.loads(_strip_json_fence(content))


def _normalize_findings(value: Any) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    if not isinstance(value, list):
        return normalized
    for item in value:
        if not isinstance(item, dict):
            continue
        normalized.append(
            {
                "title": str(item.get("title", "")).strip() or "未命名风险发现",
                "severity": str(item.get("severity", "moderate")).strip().lower(),
                "evidence": _listify(item.get("evidence")),
            }
        )
    return normalized


def _normalize_qa_response(value: Any, user_question: str | None) -> dict[str, Any] | None:
    if user_question is None:
        return None
    if not isinstance(value, dict):
        return {
            "question": user_question,
            "answer": "无法依据现有材料直接判断。",
            "answer_type": "cannot_conclude",
            "evidence": [],
            "limitations": ["模型未返回可解析的问答结构。"],
        }
    return {
        "question": str(value.get("question", user_question)),
        "answer": str(value.get("answer", "无法依据现有材料直接判断。")).strip(),
        "answer_type": str(value.get("answer_type", "cannot_conclude")).strip(),
        "evidence": _listify(value.get("evidence")),
        "limitations": _listify(value.get("limitations")),
    }


def _normalize_ai_output(
    raw_output: dict[str, Any],
    provider: str,
    user_question: str | None,
    source_artifacts: list[str],
) -> dict[str, Any]:
    normalized = {
        "meta": {
            "provider": provider,
            "generated_for": "AI 审计结论生成器",
        },
        "executive_summary": str(raw_output.get("executive_summary", "")).strip()
        or "未依据现有材料生成有效摘要。",
        "fact_based_conclusions": _listify(raw_output.get("fact_based_conclusions")),
        "interpretive_judgments": _listify(raw_output.get("interpretive_judgments")),
        "major_risk_findings": _normalize_findings(raw_output.get("major_risk_findings")),
        "cautionary_notes": _listify(raw_output.get("cautionary_notes")),
        "recommended_actions": _listify(raw_output.get("recommended_actions")),
        "qa_response": _normalize_qa_response(raw_output.get("qa_response"), user_question),
        "source_artifacts": _listify(raw_output.get("source_artifacts")) or source_artifacts,
    }
    return normalized


def render_ai_summary_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# AI 审计结论摘要",
        "",
        f"_服务商：{summary['meta']['provider']}_",
        "",
        "## 高管摘要",
        "",
        summary["executive_summary"],
        "",
        "## 事实性结论",
        "",
    ]

    fact_section = summary.get("fact_based_conclusions") or ["当前未生成事实性结论。"]
    lines.extend([f"- {item}" for item in fact_section])
    lines.extend(["", "## 解释性判断", ""])

    interpretive_section = summary.get("interpretive_judgments") or ["当前未生成解释性判断。"]
    lines.extend([f"- {item}" for item in interpretive_section])
    lines.extend(["", "## 主要风险发现", ""])

    findings = summary.get("major_risk_findings") or []
    if not findings:
        lines.append("- 当前未生成主要风险发现。")
    else:
        for finding in findings:
            severity = SEVERITY_LABELS.get(str(finding["severity"]).lower(), finding["severity"])
            lines.append(f"- **{finding['title']}**（{severity}）")
            for evidence in finding.get("evidence", []):
                lines.append(f"  - 证据：{evidence}")

    lines.extend(["", "## 谨慎提示", ""])
    caution_section = summary.get("cautionary_notes") or ["当前未生成谨慎提示。"]
    lines.extend([f"- {item}" for item in caution_section])

    lines.extend(["", "## 建议的后续措施", ""])
    action_section = summary.get("recommended_actions") or ["当前未生成建议的后续措施。"]
    lines.extend([f"- {item}" for item in action_section])

    qa_response = summary.get("qa_response")
    if qa_response:
        lines.extend(["", "## 用户问答", ""])
        lines.append(f"- 问题：{qa_response['question']}")
        answer_type = ANSWER_TYPE_LABELS.get(str(qa_response["answer_type"]), qa_response["answer_type"])
        lines.append(f"- 回答类型：{answer_type}")
        lines.append(f"- 回答：{qa_response['answer']}")
        for evidence in qa_response.get("evidence", []):
            lines.append(f"- 依据：{evidence}")
        for limitation in qa_response.get("limitations", []):
            lines.append(f"- 局限：{limitation}")

    lines.extend(["", "## 使用到的审计产物", ""])
    lines.extend([f"- {item}" for item in summary.get("source_artifacts", [])])
    return "\n".join(lines).strip() + "\n"


def load_saved_ai_summary(output_dir: str | Path | None = None) -> dict[str, Any]:
    resolved_output_dir = Path(output_dir) if output_dir else ensure_output_dir()
    json_path = resolved_output_dir / "ai_audit_summary.json"
    markdown_path = resolved_output_dir / "ai_audit_summary.md"

    return {
        "json_path": str(json_path) if json_path.exists() else None,
        "markdown_path": str(markdown_path) if markdown_path.exists() else None,
        "json": _read_json(json_path) if json_path.exists() else None,
        "markdown": _read_text(markdown_path) if markdown_path.exists() else None,
    }


def generate_ai_audit_summary(
    output_dir: str | Path | None = None,
    provider: str | None = None,
    user_question: str | None = None,
    image_bytes: bytes | None = None,
    image_mime: str | None = None,
) -> dict[str, Any]:
    resolved_output_dir = Path(output_dir) if output_dir else ensure_output_dir()
    config = get_llm_config(provider)
    available, note = is_llm_available(config.provider)
    if not available:
        return {
            "status": "skipped",
            "provider": config.provider,
            "note": note,
            "paths": {"json": None, "markdown": None},
            "json": None,
            "markdown": None,
        }

    context_payload = _build_context_payload(resolved_output_dir)
    source_artifacts = list(context_payload["available_artifacts"].keys())
    context_json = json.dumps(context_payload, ensure_ascii=False, indent=2)

    if user_question:
        user_prompt = DEFAULT_QA_USER_PROMPT_TEMPLATE.format(
            context_json=context_json,
            user_question=user_question,
        )
    else:
        user_prompt = DEFAULT_SUMMARY_USER_PROMPT_TEMPLATE.format(context_json=context_json)

    raw_output = _request_json_completion(
        config=config,
        system_prompt=DEFAULT_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        image_bytes=image_bytes,
        image_mime=image_mime,
    )
    normalized_output = _normalize_ai_output(
        raw_output=raw_output,
        provider=config.provider,
        user_question=user_question,
        source_artifacts=source_artifacts,
    )

    json_path = save_json(normalized_output, "ai_audit_summary.json")
    markdown = render_ai_summary_markdown(normalized_output)
    markdown_path = save_text(markdown, "ai_audit_summary.md")

    return {
        "status": "completed",
        "provider": config.provider,
        "note": f"AI 审计摘要已由 {config.provider} 生成。",
        "paths": {
            "json": str(json_path),
            "markdown": str(markdown_path),
        },
        "json": normalized_output,
        "markdown": markdown,
    }
