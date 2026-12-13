"""JSON cleaning, Pydantic validation, and field-level extraction metrics."""

from dataclasses import dataclass, field
import json
import re
from typing import Any, Dict, List, Optional, Tuple, Type
from pydantic import BaseModel, ValidationError


CODE_FENCE_PATTERN = re.compile(
    r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE
)


@dataclass
class CaseEvalResult:
    """Evaluation outcome for a single benchmark sample."""

    case_id: str
    valid_json: bool
    schema_valid: bool
    repaired: bool
    field_accuracy: float
    item_recall: float
    errors: List[str] = field(default_factory=list)


def strip_markdown_fences(raw_output: str) -> str:
    """Remove surrounding markdown code fences if the model wrapped its JSON."""
    text = raw_output.strip()
    match = CODE_FENCE_PATTERN.match(text)
    if match:
        return match.group(1).strip()
    return text


def parse_and_validate(
    raw_output: str, schema_cls: Type[BaseModel]
) -> Tuple[Optional[BaseModel], bool, Optional[str]]:
    """Parse raw model text as JSON and validate against a Pydantic model."""
    cleaned = strip_markdown_fences(raw_output)
    try:
        parsed_json = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        return None, False, f"JSONDecodeError: {exc}"

    try:
        model_instance = schema_cls.model_validate(parsed_json)
        return model_instance, True, None
    except ValidationError as exc:
        return None, True, f"ValidationError: {exc}"


def _normalize_scalar(value: Any) -> Any:
    if isinstance(value, str):
        return value.strip().lower()
    if isinstance(value, float):
        return round(value, 4)
    return value


def score_extraction(
    predicted: Dict[str, Any], expected: Dict[str, Any]
) -> Tuple[float, float]:
    """Compute top-level field accuracy and SKU-level item recall."""
    top_fields = ["document_id", "vendor_name", "priority"]
    matches = sum(
        1
        for key in top_fields
        if _normalize_scalar(predicted.get(key)) == _normalize_scalar(expected.get(key))
    )
    field_accuracy = matches / len(top_fields)

    expected_items = {
        _normalize_scalar(item["sku"]): item for item in expected.get("items", [])
    }
    predicted_items = {
        _normalize_scalar(item["sku"]): item for item in predicted.get("items", [])
    }

    if not expected_items:
        return field_accuracy, 1.0

    matched_skus = 0
    for sku, exp_item in expected_items.items():
        pred_item = predicted_items.get(sku)
        if not pred_item:
            continue
        if pred_item.get("quantity") == exp_item.get("quantity"):
            matched_skus += 1

    item_recall = matched_skus / len(expected_items)
    return round(field_accuracy, 4), round(item_recall, 4)


def build_repair_prompt(
    original_prompt: str, failed_output: str, validation_error: str
) -> str:
    """Create a targeted repair prompt injecting the exact schema validation error."""
    return (
        f"REPAIR: Your previous JSON output failed schema validation.\n"
        f"Validation Error:\n{validation_error}\n\n"
        f"Previous Output:\n{failed_output}\n\n"
        f"Return ONLY valid JSON matching the schema for the original request:\n"
        f"{original_prompt}"
    )
