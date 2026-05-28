"""
LLM Response Generator
Formats retrieved KB context and calls GPT-4o-mini to produce a structured
classification and resolution recommendation for a customer complaint.

RAG grounding strategy:
  - The system prompt instructs the LLM to classify ONLY from the provided
    context, preventing hallucinated categories.
  - Including the hybrid_score in the context string helps the LLM weigh
    entries — a score of 0.91 carries more authority than 0.24.
  - temperature=0.2 makes output near-deterministic — same complaint → same
    category every time, which matters for support ticket routing.
  - response_format={"type": "json_object"} guarantees syntactic validity;
    _validate_and_coerce() guarantees schema correctness on top of that.
"""

import json

import pandas as pd
from openai import OpenAI

from src.config import settings

SYSTEM_PROMPT = """\
You are an expert customer support analyst. Your job is to classify a customer complaint \
and recommend the best resolution steps based on a provided knowledge base context.

You MUST respond with a single valid JSON object — no markdown, no code blocks, no extra text.

The JSON must follow this schema exactly:
{
  "category": "<main category of the issue>",
  "subcategory": "<specific sub-type of the issue>",
  "journey_stage": "<Pre-Purchase | Purchase | Post-Purchase>",
  "confidence": "<High | Medium | Low>",
  "summary": "<one-sentence summary of the issue>",
  "resolution_steps": ["<step 1>", "<step 2>", "..."]
}

Rules:
- Base your classification ONLY on the provided context.
- If the context is insufficient, use your best judgment and set confidence to "Low".
- resolution_steps must be an array of concise, actionable strings.
- Do not invent categories that are not present in the context.
"""

_REQUIRED_STRING_KEYS = (
    "category",
    "subcategory",
    "journey_stage",
    "confidence",
    "summary",
)


def build_context(retrieved: pd.DataFrame) -> str:
    """
    Format retrieved KB rows into a structured context string for the LLM prompt.
    The hybrid_score is included so the LLM can downweight less-relevant entries.
    """
    sections = []
    for _, row in retrieved.iterrows():
        section = (
            f"Category: {row['category']}\n"
            f"Subcategory: {row['subcategory']}\n"
            f"Journey Stage: {row['journey_stage']}\n"
            f"Issue Description: {row['issue_description']}\n"
            f"Resolution Steps: {row['resolution_steps']}\n"
            f"Relevance Score: {row['hybrid_score']:.3f}"
        )
        sections.append(section)
    return "\n\n---\n\n".join(sections)


def generate_response(complaint: str, retrieved: pd.DataFrame) -> dict:
    """
    Core RAG generation step: complaint + retrieved context → structured dict.

    Args:
        complaint: Raw customer complaint text.
        retrieved: DataFrame of top-k KB entries from HybridRetriever.retrieve().

    Returns:
        Validated dict with keys: category, subcategory, journey_stage,
        confidence, summary, resolution_steps.
    """
    settings.validate()
    client = OpenAI(api_key=settings.OPENAI_API_KEY)
    context = build_context(retrieved)

    user_message = (
        f"## Customer Complaint\n{complaint}\n\n"
        f"## Knowledge Base Context\n{context}\n\n"
        "Now classify the complaint and provide resolution steps as JSON."
    )

    response = client.chat.completions.create(
        model=settings.LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        temperature=settings.LLM_TEMPERATURE,
        response_format={"type": "json_object"},
    )

    raw = response.choices[0].message.content.strip()

    try:
        result = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"LLM returned invalid JSON: {raw}") from exc

    return _validate_and_coerce(result)


def _validate_and_coerce(result: dict) -> dict:
    """
    Validate schema and coerce types before returning to the caller.
    JSON mode guarantees syntactic validity — this guarantees semantic validity.
    """
    if not isinstance(result, dict):
        raise ValueError(
            f"LLM response must be a JSON object, got {type(result).__name__}."
        )

    for key in _REQUIRED_STRING_KEYS:
        if key not in result:
            raise ValueError(f"LLM response missing required field '{key}'.")
        if not isinstance(result[key], str) or not result[key].strip():
            raise ValueError(
                f"LLM response field '{key}' must be a non-empty string. "
                f"Got: {result[key]!r}"
            )
        result[key] = result[key].strip()

    steps = result.get("resolution_steps")

    if isinstance(steps, str):
        coerced = [s.strip() for s in steps.splitlines() if s.strip()]
        result["resolution_steps"] = coerced or [steps.strip()]
    elif isinstance(steps, list):
        coerced = [str(s).strip() for s in steps if str(s).strip()]
        if not coerced:
            raise ValueError("'resolution_steps' list is empty.")
        result["resolution_steps"] = coerced
    else:
        raise ValueError(
            f"'resolution_steps' must be list or string, got {type(steps).__name__}."
        )

    return result
