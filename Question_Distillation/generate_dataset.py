#!/usr/bin/env python3
"""Generate a checkpointed DeepSeek teacher dataset for Qwen SFT."""

import argparse
import hashlib
import json
import logging
import math
import os
import random
import time
import uuid
from collections import Counter
from datetime import date, datetime, time as datetime_time, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import APIError, OpenAI
from tqdm import tqdm

from validate_dataset import (
    normalize_question,
    validate_questions,
    validate_training_record,
)


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_CONTEXTS = PROJECT_DIR / "dataset" / "contexts.jsonl"
DEFAULT_TRAIN = PROJECT_DIR / "dataset" / "train.jsonl"
DEFAULT_RAW = PROJECT_DIR / "dataset" / "raw"
DEFAULT_REPORT = PROJECT_DIR / "dataset" / "validation_report.json"
DEFAULT_PRICING = PROJECT_DIR / "pricing.json"
API_BASE_URL = "https://api.deepseek.com"
DEFAULT_MODEL = "deepseek-flash"

SYSTEM_PROMPT = """You are an expert educational assessment question generator.
Generate multiple-choice examination questions strictly from the supplied
educational context.

Requirements:
- Generate exactly the requested number of questions.
- Each question has exactly four options: A, B, C, and D.
- Exactly one option is correct; distractors are plausible.
- Questions are factually grounded in the context. Do not add unsupported facts.
- Avoid repetitive questions. When at least three are requested, include at
  least one easy, one medium, and one hard question.
- Do not include explanations.
- Format answer as the correct letter, a period, and the exact option text.
- Return only a JSON object with a top-level "questions" array. Each question
  has "question", "options", "answer", and "difficulty" fields.
"""

METRIC_DEFAULTS = {
    "total_api_requests": 0,
    "total_questions_generated": 0,
    "total_rejected_questions": 0,
    "duplicate_count": 0,
    "failure_count": 0,
    "failed_context_count": 0,
    "input_tokens": 0,
    "input_cache_hit_tokens": 0,
    "input_cache_miss_tokens": 0,
    "output_tokens": 0,
    "peak_requests": 0,
    "off_peak_requests": 0,
    "peak_input_cache_hit_tokens": 0,
    "peak_input_cache_miss_tokens": 0,
    "peak_output_tokens": 0,
    "off_peak_input_cache_hit_tokens": 0,
    "off_peak_input_cache_miss_tokens": 0,
    "off_peak_output_tokens": 0,
    "estimated_api_expenditure_usd": 0.0,
    "peak_cost_usd": 0.0,
    "off_peak_cost_usd": 0.0,
    "unpriced_request_count": 0,
    "pricing_model_mismatch_request_count": 0,
    "cache_token_detail_fallback_requests": 0,
}


def parse_args() -> argparse.Namespace:
    """Parse generation settings and optional input/output paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-questions", type=int, default=3000)
    parser.add_argument("--questions-per-context", type=int, default=3)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-output-tokens", type=int, default=4000)
    parser.add_argument("--retry-count", type=int, default=3)
    parser.add_argument("--request-delay", type=float, default=1.0)
    parser.add_argument(
        "--pricing-config",
        type=Path,
        default=DEFAULT_PRICING,
        help="JSON file containing model rates and peak schedule.",
    )
    parser.add_argument(
        "--pricing-period",
        choices=("auto", "peak", "off-peak"),
        default="auto",
        help="Override automatic UTC period selection for this run.",
    )
    parser.add_argument(
        "--input-price-per-million",
        type=float,
        default=None,
        help="Override both input-token rates (cache hit and miss) for both periods.",
    )
    parser.add_argument(
        "--output-price-per-million",
        type=float,
        default=None,
        help="Override output-token rates for both periods.",
    )
    parser.add_argument("--contexts", type=Path, default=DEFAULT_CONTEXTS)
    parser.add_argument("--train", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()

    if args.target_questions < 1:
        parser.error("--target-questions must be at least 1")
    if args.questions_per_context < 1:
        parser.error("--questions-per-context must be at least 1")
    if args.retry_count < 0:
        parser.error("--retry-count cannot be negative")
    if args.max_output_tokens < 1:
        parser.error("--max-output-tokens must be positive")
    if args.request_delay < 0:
        parser.error("--request-delay cannot be negative")
    if not 0 <= args.temperature <= 2:
        parser.error("--temperature must be between 0 and 2")
    for option in ("input_price_per_million", "output_price_per_million"):
        value = getattr(args, option)
        if value is not None and value < 0:
            parser.error(f"--{option.replace('_', '-')} cannot be negative")
    return args


def setup_logging(raw_dir: Path) -> None:
    """Configure persistent logging without writing secrets."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.FileHandler(raw_dir / "generator.log", encoding="utf-8"),
            logging.StreamHandler(),
        ],
        force=True,
    )


def write_json_atomic(path: Path, data: Any) -> None:
    """Write JSON through a temporary file to avoid partial checkpoints."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
        file.write("\n")
    temporary.replace(path)


def load_contexts(path: Path) -> list[dict[str, str]]:
    """Load and validate source context records from JSONL."""
    if not path.exists():
        raise FileNotFoundError(f"Context JSONL file does not exist: {path}")

    contexts = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                context = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON in {path} line {line_number}: {error}"
                ) from error
            required = ("document_id", "subject", "topic", "context")
            if not isinstance(context, dict) or any(
                not isinstance(context.get(field), str)
                or not context[field].strip()
                for field in required
            ):
                raise ValueError(
                    f"{path} line {line_number} must contain non-empty string "
                    "fields: document_id, subject, topic, and context."
                )
            contexts.append({field: context[field].strip() for field in required})
    if not contexts:
        raise ValueError(f"No context records found in {path}.")
    return contexts


def load_pricing_config(path: Path, args: argparse.Namespace) -> dict[str, Any]:
    """Load editable Flash pricing and validate its UTC peak schedule."""
    with path.open("r", encoding="utf-8") as file:
        pricing = json.load(file)
    if not isinstance(pricing, dict) or not isinstance(pricing.get("rates"), dict):
        raise ValueError(f"Invalid pricing configuration: {path}")

    rates = pricing["rates"]
    for period in ("peak", "off_peak"):
        period_rates = rates.get(period)
        if not isinstance(period_rates, dict):
            raise ValueError(f"Pricing config must define '{period}' rates.")
        for token_type in ("input_cache_hit", "input_cache_miss", "output"):
            price = period_rates.get(token_type)
            if (
                not isinstance(price, (int, float))
                or isinstance(price, bool)
                or price < 0
            ):
                raise ValueError(
                    f"Invalid {period} {token_type} price in {path}."
                )

    weekdays = pricing.get("peak_utc_weekdays")
    if not isinstance(weekdays, list) or any(
        not isinstance(day, int) or isinstance(day, bool) or not 0 <= day <= 6
        for day in weekdays
    ):
        raise ValueError("'peak_utc_weekdays' must contain weekday numbers 0-6.")
    windows = pricing.get("peak_utc_windows")
    if not isinstance(windows, list):
        raise ValueError("'peak_utc_windows' must be a list.")
    for window in windows:
        if not isinstance(window, dict):
            raise ValueError("Each peak UTC window must have start and end times.")
        try:
            start = datetime_time.fromisoformat(window["start"])
            end = datetime_time.fromisoformat(window["end"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid peak UTC window in {path}: {window}") from error
        if start >= end:
            raise ValueError(f"Peak UTC window must have start before end: {window}")

    holidays = pricing.get("chinese_public_holidays", [])
    if not isinstance(holidays, list):
        raise ValueError("'chinese_public_holidays' must be a list of ISO dates.")
    if not isinstance(pricing.get("holiday_calendar_complete", False), bool):
        raise ValueError("'holiday_calendar_complete' must be true or false.")
    for holiday in holidays:
        if not isinstance(holiday, str):
            raise ValueError("Chinese public holiday entries must be ISO date strings.")
        try:
            date.fromisoformat(holiday)
        except ValueError as error:
            raise ValueError(f"Invalid Chinese public holiday date: {holiday}") from error
    pricing["chinese_public_holidays"] = holidays

    if args.input_price_per_million is not None:
        for period_rates in rates.values():
            period_rates["input_cache_hit"] = args.input_price_per_million
            period_rates["input_cache_miss"] = args.input_price_per_million
    if args.output_price_per_million is not None:
        for period_rates in rates.values():
            period_rates["output"] = args.output_price_per_million
    return pricing


def pricing_period_for_request(
    mode: str, pricing: dict[str, Any], request_time: datetime
) -> str:
    """Select the configured tariff using the request's UTC time."""
    if mode != "auto":
        return "off_peak" if mode == "off-peak" else mode
    if request_time.tzinfo is None:
        raise ValueError("Request timestamps used for pricing must be timezone-aware.")
    request_time = request_time.astimezone(timezone.utc)
    if request_time.date().isoformat() in pricing["chinese_public_holidays"]:
        return "off_peak"
    if request_time.weekday() not in pricing["peak_utc_weekdays"]:
        return "off_peak"
    current_time = request_time.time().replace(tzinfo=None)
    for window in pricing["peak_utc_windows"]:
        start = datetime_time.fromisoformat(window["start"])
        end = datetime_time.fromisoformat(window["end"])
        if start <= current_time < end:
            return "peak"
    return "off_peak"


def context_fingerprint(context: dict[str, str]) -> str:
    """Return a stable fingerprint for resume tracking."""
    canonical = json.dumps(context, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_checkpoint(path: Path) -> tuple[set[str], dict[str, int | float]]:
    """Load successfully processed context fingerprints and cumulative metrics."""
    if not path.exists():
        return set(), dict(METRIC_DEFAULTS)
    with path.open("r", encoding="utf-8") as file:
        state = json.load(file)
    if not isinstance(state, dict):
        raise ValueError(f"Checkpoint must contain a JSON object: {path}")
    processed = state.get("processed_contexts", [])
    metrics = state.get("metrics", {})
    if not isinstance(processed, list) or not all(
        isinstance(item, str) for item in processed
    ):
        raise ValueError(f"Invalid processed context list in checkpoint: {path}")
    if not isinstance(metrics, dict):
        raise ValueError(f"Invalid metrics in checkpoint: {path}")
    result = dict(METRIC_DEFAULTS)
    legacy_request_count = metrics.get("total_api_requests", 0)
    for name in result:
        value = metrics.get(name, 0)
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or value < 0
        ):
            raise ValueError(f"Invalid checkpoint metric '{name}'.")
        result[name] = value
    if "estimated_api_expenditure_usd" not in metrics and legacy_request_count:
        result["unpriced_request_count"] = legacy_request_count
    return set(processed), result


def load_processed_from_raw(raw_dir: Path) -> set[str]:
    """Recover completed context fingerprints if interrupted after raw saving."""
    processed: set[str] = set()
    for path in raw_dir.glob("attempt_*.json"):
        with path.open("r", encoding="utf-8") as file:
            attempt = json.load(file)
        if not isinstance(attempt, dict):
            raise ValueError(f"Raw attempt must contain a JSON object: {path}")
        if attempt.get("context_processed") is True:
            fingerprint = attempt.get("context_hash")
            if isinstance(fingerprint, str):
                processed.add(fingerprint)
    return processed


def load_training_data(path: Path) -> tuple[int, set[str], set[str], Counter, Counter]:
    """Read existing training rows for safe append/resume and report totals."""
    if not path.exists():
        return 0, set(), set(), Counter(), Counter()

    accepted = 0
    seen_questions: set[str] = set()
    processed_contexts: set[str] = set()
    difficulties: Counter = Counter()
    subjects: Counter = Counter()
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON in existing training file at line {line_number}: {error}"
                ) from error
            errors, questions = validate_training_record(record)
            if errors:
                raise ValueError(
                    f"Invalid existing training example at line {line_number}: "
                    + "; ".join(errors)
                )
            accepted += len(questions)
            metadata = record["metadata"]
            fingerprint = metadata.get("context_hash")
            if isinstance(fingerprint, str):
                processed_contexts.add(fingerprint)
            subject = metadata["subject"]
            subjects[subject] += len(questions)
            for question in questions:
                normalized = normalize_question(question["question"])
                seen_questions.add(normalized)
                difficulties[question["difficulty"]] += 1
    return accepted, seen_questions, processed_contexts, difficulties, subjects


def save_checkpoint(
    path: Path, processed_contexts: set[str], metrics: dict[str, int | float]
) -> None:
    """Persist resume state atomically."""
    write_json_atomic(
        path,
        {
            "processed_contexts": sorted(processed_contexts),
            "metrics": metrics,
        },
    )


def save_raw_attempt(raw_dir: Path, attempt: dict[str, Any]) -> Path:
    """Archive a response, rejection, or API failure for later inspection."""
    path = raw_dir / f"attempt_{uuid.uuid4().hex}.json"
    write_json_atomic(path, attempt)
    return path


def build_report(
    args: argparse.Namespace,
    pricing: dict[str, Any],
    input_context_count: int,
    processed_contexts: set[str],
    metrics: dict[str, int | float],
    accepted: int,
    difficulties: Counter,
    subjects: Counter,
) -> dict[str, Any]:
    """Build the cumulative generation and manual-review report."""
    estimated_cost = None
    pricing_model_matches = args.model == pricing.get("model")
    if metrics["unpriced_request_count"] == 0 and pricing_model_matches:
        estimated_cost = round(metrics["estimated_api_expenditure_usd"], 12)
    holiday_calendar_complete = (
        args.pricing_period != "auto" or pricing["holiday_calendar_complete"]
    )
    estimate_complete = (
        metrics["unpriced_request_count"] == 0
        and holiday_calendar_complete
        and pricing_model_matches
    )
    remaining_input_contexts = max(
        0, input_context_count - len(processed_contexts)
    )
    expected_from_remaining = remaining_input_contexts * args.questions_per_context
    additional_contexts = math.ceil(
        max(0, args.target_questions - accepted - expected_from_remaining)
        / args.questions_per_context
    )
    return {
        "target_questions": args.target_questions,
        "model": args.model,
        "temperature": args.temperature,
        "max_output_tokens": args.max_output_tokens,
        "questions_per_context": args.questions_per_context,
        "total_contexts_available": input_context_count,
        "total_contexts_processed": len(processed_contexts),
        "target_shortfall": {
            "questions": max(0, args.target_questions - accepted),
            "duplicate_questions_rejected": metrics["duplicate_count"],
            "additional_contexts_needed": additional_contexts,
            "unprocessed_contexts_eligible_for_retry": remaining_input_contexts,
            "explanation": (
                "Only unique, structurally valid questions count as accepted. "
                "Rejected duplicates and failed generations are excluded."
            ),
        },
        "total_api_requests": metrics["total_api_requests"],
        "peak_requests": metrics["peak_requests"],
        "off_peak_requests": metrics["off_peak_requests"],
        "total_questions_generated": metrics["total_questions_generated"],
        "total_accepted_questions": accepted,
        "total_rejected_questions": metrics["total_rejected_questions"],
        "duplicate_count": metrics["duplicate_count"],
        "failure_count": metrics["failure_count"],
        "failed_context_count": metrics["failed_context_count"],
        "input_tokens": metrics["input_tokens"],
        "input_cache_hit_tokens": metrics["input_cache_hit_tokens"],
        "input_cache_miss_tokens": metrics["input_cache_miss_tokens"],
        "output_tokens": metrics["output_tokens"],
        "tokens_by_pricing_period": {
            period: {
                "input_cache_hit": metrics[f"{period}_input_cache_hit_tokens"],
                "input_cache_miss": metrics[f"{period}_input_cache_miss_tokens"],
                "output": metrics[f"{period}_output_tokens"],
            }
            for period in ("peak", "off_peak")
        },
        "estimated_api_expenditure_usd_by_period": {
            "peak": round(metrics["peak_cost_usd"], 12),
            "off_peak": round(metrics["off_peak_cost_usd"], 12),
        },
        "pricing": {
            "mode": args.pricing_period,
            "config_file": str(args.pricing_config),
            "model": pricing.get("model"),
            "model_matches_generation": pricing_model_matches,
            "currency": pricing.get("currency", "USD"),
            "unit": pricing.get("unit", "per_million_tokens"),
            "rates_per_million_tokens": pricing["rates"],
            "peak_utc_weekdays": pricing["peak_utc_weekdays"],
            "peak_utc_windows": pricing["peak_utc_windows"],
            "chinese_public_holidays": pricing["chinese_public_holidays"],
            "holiday_calendar_complete": pricing["holiday_calendar_complete"],
            "holiday_calendar_note": pricing.get("holiday_calendar_note"),
            "source_url": pricing.get("source_url"),
            "verified_date": pricing.get("verified_date"),
        },
        "estimated_api_expenditure_usd": estimated_cost,
        "estimated_cost_complete": estimate_complete,
        "unpriced_request_count": metrics["unpriced_request_count"],
        "pricing_model_mismatch_request_count": (
            metrics["pricing_model_mismatch_request_count"]
        ),
        "cache_token_detail_fallback_requests": (
            metrics["cache_token_detail_fallback_requests"]
        ),
        "estimated_cost_note": (
            "Cost is incomplete because one or more requests lacked token or "
            "cache-breakdown usage data or used rates for a different model."
            if metrics["unpriced_request_count"] > 0
            else (
                "Cost is not estimated because the pricing model does not match "
                "the generation model."
                if not pricing_model_matches
                else (
                    "Provisional: the configured Chinese public-holiday calendar "
                    "is marked incomplete."
                    if not holiday_calendar_complete
                    else (
                        "Estimated using each request's UTC start time and reported "
                        "cache-hit, cache-miss, and output tokens. Auto mode treats "
                        "only dates in the configured Chinese public-holiday list "
                        "as holidays."
                    )
                )
            )
        ),
        "difficulty_distribution": dict(difficulties),
        "subject_distribution": dict(subjects),
        "additional_contexts_needed_estimate": additional_contexts,
        "factual_grounding_verified": False,
        "manual_review_note": (
            "Structural validation cannot guarantee factual correctness or "
            "context grounding. Manually compare generated questions with their "
            "source contexts before fine-tuning."
        ),
    }


def write_report(
    args: argparse.Namespace,
    input_context_count: int,
    processed_contexts: set[str],
    metrics: dict[str, int | float],
    accepted: int,
    difficulties: Counter,
    subjects: Counter,
) -> None:
    """Refresh the report without touching the training dataset."""
    report = build_report(
        args,
        args.pricing_data,
        input_context_count,
        processed_contexts,
        metrics,
        accepted,
        difficulties,
        subjects,
    )
    write_json_atomic(args.report, report)


def save_training_example(
    path: Path,
    context: dict[str, str],
    fingerprint: str,
    questions: list[dict[str, Any]],
) -> None:
    """Append one TRL-compatible conversational example."""
    example = {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "document_id": context["document_id"],
                        "subject": context["subject"],
                        "topic": context["topic"],
                        "context": context["context"],
                        "number_of_questions": len(questions),
                    },
                    ensure_ascii=False,
                ),
            },
            {
                "role": "assistant",
                "content": json.dumps({"questions": questions}, ensure_ascii=False),
            },
        ],
        "metadata": {
            "document_id": context["document_id"],
            "subject": context["subject"],
            "topic": context["topic"],
            "context_hash": fingerprint,
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(example, ensure_ascii=False) + "\n")
        file.flush()
        os.fsync(file.fileno())


def make_prompt(
    context: dict[str, str], number: int, recent_questions: list[str]
) -> str:
    """Build a bounded prompt that retains the complete source context."""
    prompt = (
        f"Generate exactly {number} questions.\n\n"
        f"Document ID: {context['document_id']}\n"
        f"Subject: {context['subject']}\n"
        f"Topic: {context['topic']}\n\n"
        f"Educational context:\n{context['context']}\n\n"
    )
    if recent_questions:
        prompt += (
            "Avoid repeating or closely paraphrasing these recent questions:\n"
            + "\n".join(f"- {question}" for question in recent_questions[-20:])
            + "\n\n"
        )
    return prompt + "Return JSON only, following the required schema."


def nonnegative_int(value: Any) -> int | None:
    """Return a valid token count, or None when usage data is missing."""
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return None


def extract_token_usage(response: Any) -> tuple[int, int, int, int, bool]:
    """Read totals and the DeepSeek prompt cache hit/miss breakdown."""
    usage = getattr(response, "usage", None)
    if usage is None:
        return 0, 0, 0, 0, False

    prompt_tokens = nonnegative_int(getattr(usage, "prompt_tokens", None))
    output_tokens = nonnegative_int(getattr(usage, "completion_tokens", None))
    if prompt_tokens is None or output_tokens is None:
        return prompt_tokens or 0, 0, prompt_tokens or 0, output_tokens or 0, False

    details = getattr(usage, "prompt_tokens_details", None)
    cache_hit = nonnegative_int(
        getattr(details, "prompt_cache_hit_tokens", None)
        if details is not None
        else getattr(usage, "prompt_cache_hit_tokens", None)
    )
    cache_miss = nonnegative_int(
        getattr(details, "prompt_cache_miss_tokens", None)
        if details is not None
        else getattr(usage, "prompt_cache_miss_tokens", None)
    )
    if (
        cache_hit is None
        or cache_miss is None
        or cache_hit + cache_miss != prompt_tokens
    ):
        return prompt_tokens, 0, prompt_tokens, output_tokens, False
    return prompt_tokens, cache_hit, cache_miss, output_tokens, True


def count_batch_duplicates(candidates: Any) -> int:
    """Count repeated question texts inside a generated batch."""
    if not isinstance(candidates, list):
        return 0
    seen: set[str] = set()
    duplicates = 0
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        text = candidate.get("question")
        if not isinstance(text, str) or not text.strip():
            continue
        normalized = normalize_question(text)
        if normalized in seen:
            duplicates += 1
        else:
            seen.add(normalized)
    return duplicates


def process_context(
    *,
    client: OpenAI,
    api_key: str,
    context: dict[str, str],
    fingerprint: str,
    number: int,
    recent_questions: list[str],
    seen_questions: set[str],
    args: argparse.Namespace,
    raw_dir: Path,
    checkpoint_path: Path,
    report_context_count: int,
    processed_contexts: set[str],
    metrics: dict[str, int | float],
    accepted: int,
    difficulties: Counter,
    subjects: Counter,
) -> tuple[int, bool]:
    """Generate, archive, validate, and optionally accept one context batch."""
    prompt = make_prompt(context, number, recent_questions)
    succeeded = False
    last_failure_reason = "no valid response returned"

    for attempt_number in range(args.retry_count + 1):
        request_started_at = datetime.now(timezone.utc)
        pricing_period = pricing_period_for_request(
            args.pricing_period, args.pricing_data, request_started_at
        )
        period_key = "off_peak" if pricing_period == "off_peak" else "peak"
        metrics["total_api_requests"] += 1
        metrics[f"{period_key}_requests"] += 1
        raw: dict[str, Any] = {
            "context": context,
            "context_hash": fingerprint,
            "attempt_number": attempt_number + 1,
            "requested_questions": number,
            "prompt": prompt,
            "request_started_at_utc": request_started_at.isoformat(),
            "pricing_period": pricing_period,
            "rates_per_million_tokens": args.pricing_data["rates"][pricing_period],
            "status": "api_error",
        }
        try:
            response = client.chat.completions.create(
                model=args.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                response_format={"type": "json_object"},
                temperature=args.temperature,
                max_tokens=args.max_output_tokens,
                extra_body={"thinking": {"type": "disabled"}},
            )
            (
                input_tokens,
                cache_hit_tokens,
                cache_miss_tokens,
                output_tokens,
                usage_complete,
            ) = extract_token_usage(response)
            metrics["input_tokens"] += input_tokens
            metrics["input_cache_hit_tokens"] += cache_hit_tokens
            metrics["input_cache_miss_tokens"] += cache_miss_tokens
            metrics["output_tokens"] += output_tokens
            metrics[f"{period_key}_input_cache_hit_tokens"] += cache_hit_tokens
            metrics[f"{period_key}_input_cache_miss_tokens"] += cache_miss_tokens
            metrics[f"{period_key}_output_tokens"] += output_tokens
            if usage_complete and args.model == args.pricing_data.get("model"):
                rates = args.pricing_data["rates"][pricing_period]
                request_cost = (
                    cache_hit_tokens * rates["input_cache_hit"]
                    + cache_miss_tokens * rates["input_cache_miss"]
                    + output_tokens * rates["output"]
                ) / 1_000_000
                metrics["estimated_api_expenditure_usd"] += request_cost
                metrics[f"{period_key}_cost_usd"] += request_cost
            else:
                request_cost = None
                metrics["unpriced_request_count"] += 1
                if not usage_complete:
                    metrics["cache_token_detail_fallback_requests"] += 1
                if args.model != args.pricing_data.get("model"):
                    metrics["pricing_model_mismatch_request_count"] += 1
            message = response.choices[0].message
            content = message.content
            finish_reason = response.choices[0].finish_reason
            raw.update(
                {
                    "status": "received",
                    "response_content": content,
                    "finish_reason": finish_reason,
                    "input_tokens": input_tokens,
                    "input_cache_hit_tokens": cache_hit_tokens,
                    "input_cache_miss_tokens": cache_miss_tokens,
                    "output_tokens": output_tokens,
                    "usage_complete": usage_complete,
                    "estimated_request_cost_usd": request_cost,
                    "request_id": getattr(response, "id", None),
                }
            )
        except (AttributeError, IndexError, TypeError) as error:
            metrics["failure_count"] += 1
            safe_error = str(error).replace(api_key, "[REDACTED]")
            last_failure_reason = f"malformed API response: {safe_error}"
            raw.update(
                {
                    "status": "malformed_api_response",
                    "error_type": type(error).__name__,
                    "error": safe_error,
                }
            )
            raw_path = save_raw_attempt(raw_dir, raw)
            logging.error(
                "Document %s, topic %s, context %s: malformed API response "
                "archived at %s: %s",
                context["document_id"],
                context["topic"],
                fingerprint[:12],
                raw_path,
                safe_error,
            )
            save_checkpoint(checkpoint_path, processed_contexts, metrics)
            write_report(
                args,
                report_context_count,
                processed_contexts,
                metrics,
                accepted,
                difficulties,
                subjects,
            )
            if attempt_number < args.retry_count:
                delay = min(60.0, 2**attempt_number) + random.random()
                logging.info(
                    "Retrying document %s/context %s in %.1f seconds after "
                    "malformed API response.",
                    context["document_id"],
                    fingerprint[:12],
                    delay,
                )
                time.sleep(delay)
                if args.request_delay:
                    time.sleep(args.request_delay)
                continue
            break
        except APIError as error:
            metrics["failure_count"] += 1
            safe_error = str(error).replace(api_key, "[REDACTED]")
            last_failure_reason = f"{type(error).__name__}: {safe_error}"
            status_code = getattr(error, "status_code", None)
            retryable = (
                status_code is None or status_code == 429 or status_code >= 500
            )
            raw.update(
                {
                    "status": "api_error",
                    "error_type": type(error).__name__,
                    "error": safe_error,
                    "http_status": status_code,
                }
            )
            raw_path = save_raw_attempt(raw_dir, raw)
            logging.error(
                "API request failed for document %s, topic %s, context %s "
                "(attempt %s/%s): %s",
                context["document_id"],
                context["topic"],
                fingerprint[:12],
                attempt_number + 1,
                args.retry_count + 1,
                safe_error,
            )
            save_checkpoint(checkpoint_path, processed_contexts, metrics)
            write_report(
                args,
                report_context_count,
                processed_contexts,
                metrics,
                accepted,
                difficulties,
                subjects,
            )
            if not retryable or attempt_number == args.retry_count:
                logging.error("Archived failed request: %s", raw_path)
                break
            backoff = min(60.0, 2**attempt_number) + random.random()
            time.sleep(backoff)
            if args.request_delay:
                time.sleep(args.request_delay)
            continue

        if args.request_delay:
            time.sleep(args.request_delay)

        candidates: Any = None
        validation_errors: list[str] = []
        if not isinstance(content, str) or not content.strip():
            validation_errors.append("Teacher response content was empty.")
        elif finish_reason == "length":
            validation_errors.append("Teacher response was truncated by token limit.")
        else:
            try:
                decoded = json.loads(content)
                candidates = (
                    decoded.get("questions") if isinstance(decoded, dict) else None
                )
            except json.JSONDecodeError as error:
                validation_errors.append(f"Teacher response was not valid JSON: {error}")
            else:
                expected_errors = validate_questions(
                    candidates,
                    number,
                    require_all_difficulties=number >= 3,
                )
                validation_errors.extend(expected_errors)

        candidate_count = len(candidates) if isinstance(candidates, list) else 0
        metrics["total_questions_generated"] += candidate_count
        if validation_errors:
            last_failure_reason = "; ".join(validation_errors)
            batch_duplicate_count = count_batch_duplicates(candidates)
            metrics["duplicate_count"] += batch_duplicate_count
            metrics["total_rejected_questions"] += candidate_count
            metrics["failure_count"] += 1
            raw.update(
                {
                    "status": "rejected",
                    "parsed_question_count": candidate_count,
                    "validation_errors": validation_errors,
                }
            )
            raw_path = save_raw_attempt(raw_dir, raw)
            logging.warning(
                "Rejected response for document %s, topic %s, context %s: %s",
                context["document_id"],
                context["topic"],
                fingerprint[:12],
                "; ".join(validation_errors)
                + (
                    f" ({batch_duplicate_count} duplicate questions found)"
                    if batch_duplicate_count
                    else ""
                ),
            )
            save_checkpoint(checkpoint_path, processed_contexts, metrics)
            write_report(
                args,
                report_context_count,
                processed_contexts,
                metrics,
                accepted,
                difficulties,
                subjects,
            )
            if attempt_number < args.retry_count:
                delay = min(60.0, 2**attempt_number) + random.random()
                logging.info(
                    "Retrying document %s/context %s in %.1f seconds after "
                    "invalid JSON or structural validation failure.",
                    context["document_id"],
                    fingerprint[:12],
                    delay,
                )
                time.sleep(delay)
                if args.request_delay:
                    time.sleep(args.request_delay)
                continue
            logging.error("Archived rejected response: %s", raw_path)
            break

        unique_questions = []
        duplicate_questions = []
        for question in candidates:
            normalized = normalize_question(question["question"])
            if normalized in seen_questions:
                duplicate_questions.append(question)
            else:
                seen_questions.add(normalized)
                unique_questions.append(question)
                recent_questions.append(question["question"])
        recent_questions[:] = recent_questions[-20:]
        metrics["duplicate_count"] += len(duplicate_questions)
        metrics["total_rejected_questions"] += len(duplicate_questions)
        raw.update(
            {
                "status": "structurally_valid",
                "parsed_question_count": candidate_count,
                "duplicate_questions": duplicate_questions,
                "accepted_questions": unique_questions,
                "context_processed": False,
            }
        )
        raw_path = save_raw_attempt(raw_dir, raw)

        if unique_questions:
            save_training_example(
                args.train, context, fingerprint, unique_questions
            )
            accepted += len(unique_questions)
            difficulties.update(
                question["difficulty"] for question in unique_questions
            )
            subjects[context["subject"]] += len(unique_questions)

        raw["context_processed"] = True
        raw["accepted_question_count"] = len(unique_questions)
        write_json_atomic(raw_path, raw)
        processed_contexts.add(fingerprint)
        save_checkpoint(checkpoint_path, processed_contexts, metrics)
        write_report(
            args,
            report_context_count,
            processed_contexts,
            metrics,
            accepted,
            difficulties,
            subjects,
        )
        logging.info(
            "Processed document %s, topic %s, context %s: accepted %d, "
            "duplicate questions rejected %d.",
            context["document_id"],
            context["topic"],
            fingerprint[:12],
            len(unique_questions),
            len(duplicate_questions),
        )
        succeeded = True
        return accepted, succeeded

    metrics["failed_context_count"] += 1
    logging.error(
        "Failed document %s, topic %s, context %s after %d attempts: %s",
        context["document_id"],
        context["topic"],
        fingerprint[:12],
        args.retry_count + 1,
        last_failure_reason,
    )
    save_checkpoint(checkpoint_path, processed_contexts, metrics)
    write_report(
        args,
        report_context_count,
        processed_contexts,
        metrics,
        accepted,
        difficulties,
        subjects,
    )
    return accepted, succeeded


def main() -> None:
    """Run context processing, append accepted rows, and refresh reports."""
    args = parse_args()
    setup_logging(args.raw_dir)
    args.pricing_data = load_pricing_config(args.pricing_config, args)
    if args.model != args.pricing_data.get("model"):
        logging.warning(
            "Pricing config is for model %s, but generation uses %s; verify "
            "pricing.json before relying on the cost estimate.",
            args.pricing_data.get("model"),
            args.model,
        )
    if args.pricing_period == "auto" and not args.pricing_data[
        "holiday_calendar_complete"
    ]:
        logging.warning(
            "pricing.json marks its Chinese public-holiday calendar incomplete. "
            "Add holiday dates and set holiday_calendar_complete=true, or choose "
            "--pricing-period explicitly for this run."
        )
    load_dotenv(PROJECT_DIR / ".env")
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError(
            "DEEPSEEK_API_KEY is missing. Add it to Question_Distillation/.env."
        )

    contexts = load_contexts(args.contexts)
    checkpoint_path = args.raw_dir / "checkpoint.json"
    processed_contexts, metrics = load_checkpoint(checkpoint_path)
    processed_contexts.update(load_processed_from_raw(args.raw_dir))
    (
        accepted,
        seen_questions,
        from_training,
        difficulties,
        subjects,
    ) = load_training_data(args.train)
    processed_contexts.update(from_training)
    raw_request_count = sum(1 for _ in args.raw_dir.glob("attempt_*.json"))
    if raw_request_count > metrics["total_api_requests"]:
        metrics["unpriced_request_count"] += (
            raw_request_count - metrics["total_api_requests"]
        )
        metrics["total_api_requests"] = raw_request_count
    if accepted > args.target_questions:
        raise ValueError(
            f"Existing train file has {accepted} questions, above target "
            f"{args.target_questions}; it was not changed."
        )
    if accepted == args.target_questions:
        logging.info("Target already reached; no API requests will be made.")
        write_report(
            args,
            len(contexts),
            processed_contexts,
            metrics,
            accepted,
            difficulties,
            subjects,
        )
        return

    client = OpenAI(
        api_key=api_key,
        base_url=API_BASE_URL,
        max_retries=0,
    )
    recent_questions: list[str] = []
    if args.train.exists():
        with args.train.open("r", encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue
                record = json.loads(line)
                assistant_content = record["messages"][2]["content"]
                output = json.loads(assistant_content)
                recent_questions.extend(
                    question["question"] for question in output["questions"]
                )
    recent_questions = recent_questions[-20:]

    write_report(
        args,
        len(contexts),
        processed_contexts,
        metrics,
        accepted,
        difficulties,
        subjects,
    )
    progress = tqdm(contexts, desc="Generating dataset", unit="context")
    for context in progress:
        if accepted >= args.target_questions:
            break
        fingerprint = context_fingerprint(context)
        if fingerprint in processed_contexts:
            continue
        number = min(
            args.questions_per_context,
            args.target_questions - accepted,
        )
        accepted, succeeded = process_context(
            client=client,
            api_key=api_key,
            context=context,
            fingerprint=fingerprint,
            number=number,
            recent_questions=recent_questions,
            seen_questions=seen_questions,
            args=args,
            raw_dir=args.raw_dir,
            checkpoint_path=checkpoint_path,
            report_context_count=len(contexts),
            processed_contexts=processed_contexts,
            metrics=metrics,
            accepted=accepted,
            difficulties=difficulties,
            subjects=subjects,
        )
        progress.set_postfix(accepted=f"{accepted}/{args.target_questions}")
        if not succeeded:
            logging.error(
                "Context %s was not processed successfully; it remains eligible "
                "for retry on the next run.",
                context["document_id"],
            )

    write_report(
        args,
        len(contexts),
        processed_contexts,
        metrics,
        accepted,
        difficulties,
        subjects,
    )
    if accepted < args.target_questions:
        remaining_contexts = max(
            0, len(contexts) - len(processed_contexts)
        )
        needed = math.ceil(
            max(
                0,
                args.target_questions
                - accepted
                - remaining_contexts * args.questions_per_context,
            )
            / args.questions_per_context
        )
        logging.warning(
            "Target short by %d questions. Approximately %d new contexts are "
            "needed after retrying %d unprocessed contexts (%d questions per context).",
            args.target_questions - accepted,
            needed,
            remaining_contexts,
            args.questions_per_context,
        )
    logging.info(
        "Finished: %d accepted questions. Report: %s",
        accepted,
        args.report,
    )


if __name__ == "__main__":
    main()
