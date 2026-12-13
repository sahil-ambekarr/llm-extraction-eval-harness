"""Unit tests for JSON fence stripping, Pydantic validation, and scoring."""

import unittest
from pathlib import Path

from evaluators.metrics import parse_and_validate, score_extraction, strip_markdown_fences
from run_eval import evaluate_dataset
from runners.model_runner import MockModelRunner
from schemas.extraction_schema import DocumentExtractionResult


class EvalHarnessTests(unittest.TestCase):
    def test_strip_markdown_fences(self) -> None:
        wrapped = '```json\n{"a": 1}\n```'
        self.assertEqual(strip_markdown_fences(wrapped), '{"a": 1}')

    def test_parse_valid_schema(self) -> None:
        raw = (
            '{"document_id":"DOC-1","vendor_name":"Acme","priority":"low",'
            '"items":[{"sku":"A1","description":"Widget","quantity":3,"unit":"pcs"}]}'
        )
        parsed, valid_json, error = parse_and_validate(raw, DocumentExtractionResult)
        self.assertTrue(valid_json)
        self.assertIsNone(error)
        self.assertIsNotNone(parsed)

    def test_score_extraction_exact_match(self) -> None:
        expected = {
            "document_id": "DOC-1",
            "vendor_name": "Acme",
            "priority": "high",
            "items": [{"sku": "A1", "quantity": 5}],
        }
        field_acc, recall = score_extraction(expected, expected)
        self.assertEqual(field_acc, 1.0)
        self.assertEqual(recall, 1.0)

    def test_mock_dataset_evaluation_with_repair(self) -> None:
        dataset_path = (
            Path(__file__).resolve().parent.parent / "datasets" / "sample_cases.json"
        )
        results = evaluate_dataset(MockModelRunner(), dataset_path, enable_repair=True)
        self.assertEqual(len(results), 3)
        self.assertTrue(all(r.schema_valid for r in results))
        self.assertTrue(results[2].repaired)


if __name__ == "__main__":
    unittest.main()
