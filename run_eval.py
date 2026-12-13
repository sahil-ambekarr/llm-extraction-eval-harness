"""CLI entrypoint for running structured LLM extraction evaluations."""

import argparse
import json
from pathlib import Path
from typing import List

from evaluators.metrics import (
    CaseEvalResult,
    build_repair_prompt,
    parse_and_validate,
    score_extraction,
)
from runners.model_runner import (
    BaseModelRunner,
    MockModelRunner,
    OllamaModelRunner,
    OpenAICompatibleRunner,
)
from schemas.extraction_schema import DocumentExtractionResult


SYSTEM_PROMPT = (
    "You are a strict JSON extraction engine. Extract document_id, vendor_name, "
    "priority (low|medium|high), and items (sku, description, quantity, unit, unit_price). "
    "Respond ONLY with valid JSON."
)


def build_runner(runner_name: str, model: str) -> BaseModelRunner:
    if runner_name == "mock":
        return MockModelRunner()
    if runner_name == "ollama":
        return OllamaModelRunner(model=model)
    if runner_name == "openai":
        return OpenAICompatibleRunner(model=model)
    raise ValueError(f"Unsupported runner: {runner_name}")


def evaluate_dataset(
    runner: BaseModelRunner, dataset_path: Path, enable_repair: bool = True
) -> List[CaseEvalResult]:
    cases = json.loads(dataset_path.read_text(encoding="utf-8"))
    results: List[CaseEvalResult] = []

    for case in cases:
        case_id = case["case_id"]
        prompt = f"Extract structured fields from:\n{case['raw_text']}"
        raw_output = runner.generate(prompt, system_prompt=SYSTEM_PROMPT)

        parsed, valid_json, error = parse_and_validate(
            raw_output, DocumentExtractionResult
        )
        repaired = False
        errors: List[str] = []

        if error:
            errors.append(error)
            if enable_repair:
                repair_prompt = build_repair_prompt(prompt, raw_output, error)
                repaired_output = runner.generate(
                    repair_prompt, system_prompt=SYSTEM_PROMPT
                )
                parsed, valid_json, repair_error = parse_and_validate(
                    repaired_output, DocumentExtractionResult
                )
                if parsed is not None:
                    repaired = True
                elif repair_error:
                    errors.append(f"RepairFailed: {repair_error}")

        if parsed is not None:
            field_acc, item_rec = score_extraction(
                parsed.model_dump(), case["expected"]
            )
            results.append(
                CaseEvalResult(
                    case_id=case_id,
                    valid_json=valid_json,
                    schema_valid=True,
                    repaired=repaired,
                    field_accuracy=field_acc,
                    item_recall=item_rec,
                    errors=errors,
                )
            )
        else:
            results.append(
                CaseEvalResult(
                    case_id=case_id,
                    valid_json=valid_json,
                    schema_valid=False,
                    repaired=False,
                    field_accuracy=0.0,
                    item_recall=0.0,
                    errors=errors,
                )
            )

    return results


def print_summary(results: List[CaseEvalResult]) -> None:
    total = len(results)
    schema_pass = sum(1 for r in results if r.schema_valid)
    avg_field = sum(r.field_accuracy for r in results) / total if total else 0.0
    avg_recall = sum(r.item_recall for r in results) / total if total else 0.0

    print("\n=== LLM Extraction Evaluation Summary ===")
    for r in results:
        status = "PASS" if r.schema_valid else "FAIL"
        repair_tag = " (repaired)" if r.repaired else ""
        print(
            f"- {r.case_id}: {status}{repair_tag} | "
            f"field_acc={r.field_accuracy:.2f} | item_recall={r.item_recall:.2f}"
        )
    print(
        f"\nTotal: {schema_pass}/{total} schema-valid | "
        f"Avg Field Accuracy: {avg_field:.2%} | Avg Item Recall: {avg_recall:.2%}\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run structured JSON extraction benchmarks against LLMs."
    )
    parser.add_argument(
        "--runner", choices=["mock", "ollama", "openai"], default="mock"
    )
    parser.add_argument("--model", default="llama3.1:8b")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path(__file__).parent / "datasets" / "sample_cases.json",
    )
    parser.add_argument("--no-repair", action="store_true")
    args = parser.parse_args()

    runner = build_runner(args.runner, args.model)
    results = evaluate_dataset(
        runner, args.dataset, enable_repair=not args.no_repair
    )
    print_summary(results)


if __name__ == "__main__":
    main()
