# LLM Extraction Eval Harness

A lightweight, extensible Python evaluation harness to benchmark and validate structured JSON extractions across local (**Ollama**) and cloud LLM APIs before deploying prompts or models to production.

## Problem

Prompting an LLM to *"return valid JSON"* works in ad-hoc demos, but breaks down in production workflows. Non-deterministic markdown fences, missing required keys, wrong primitive types, and subtle hallucinations can crash strongly typed backend deserializers and corrupt downstream databases.

## Architecture

```text
Input Dataset (JSON) ─▶ Model Runner (Mock / Ollama / OpenAI-compatible)
                              │
                              ▼
                    JSON Fence Stripper & Parser
                              │
                              ▼
                  Pydantic v2 Schema Validator
                              │
                              ▼
           Metric Calculator (Validity, Field Precision/Recall)
                              │
                              ▼
                Optional Fallback Repair Prompt Loop
```

## Project Structure

```text
llm-extraction-eval-harness/
├── datasets/
│   └── sample_cases.json        # Synthetic test cases with ground truth
├── evaluators/
│   ├── __init__.py
│   └── metrics.py               # JSON cleaning, Pydantic validation & field metrics
├── runners/
│   ├── __init__.py
│   └── model_runner.py          # Mock, Ollama, and OpenAI-compatible runners
├── schemas/
│   ├── __init__.py
│   └── extraction_schema.py     # Strict Pydantic v2 target extraction schemas
├── tests/
│   └── test_eval_harness.py     # Unit tests for parser, validator, and metrics
├── requirements.txt
└── run_eval.py                  # CLI entrypoint
```

## Setup & Usage

```bash
pip install -r requirements.txt

# Run locally with built-in deterministic mock runner (no API key required)
python run_eval.py --runner mock

# Run against a local Ollama model
python run_eval.py --runner ollama --model llama3.1:8b

# Run unit tests
python -m unittest discover -s tests
```

## What This Demonstrates

- **Schema Validation:** Strict Pydantic v2 type checking and structural assertions.
- **LLMOps Discipline:** Benchmarking prompt/model pairs against ground-truth datasets prior to deployment.
- **Edge-Case Resilience:** Markdown-wrapper stripping, field-level accuracy scoring, and automated error-repair retry prompting.
