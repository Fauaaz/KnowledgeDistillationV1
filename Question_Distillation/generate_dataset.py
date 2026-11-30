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
    "output_tokens": 0,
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
        "--input-price-per-million",
        type=float,
        default=None,
        help="Input-token price in USD per million tokens.",
    )
    parser.add_argument(
        "--output-price-per-million",
        type=float,
        default=None,
        help="Output-token price in USD per million tokens.",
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


def context_fingerprint(context: dict[str, str]) -> str:
    """Return a stable fingerprint for resume tracking."""
    canonical = json.dumps(context, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_checkpoint(path: Path) -> tuple[set[str], dict[str, int]]:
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
    for name in result:
        value = metrics.get(name, 0)
        if not isinstance(value, int) or value < 0:
            raise ValueError(f"Invalid checkpoint metric '{name}'.")
        result[name] = value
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
    path: Path, processed_contexts: set[str], metrics: dict[str, int]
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
    input_context_count: int,
    processed_contexts: set[str],
    metrics: dict[str, int],
    accepted: int,
    difficulties: Counter,
    subjects: Counter,
) -> dict[str, Any]:
    """Build the cumulative generation and manual-review report."""
    input_price = args.input_price_per_million
    output_price = args.output_price_per_million
    estimated_cost = None
    if input_price is not None and output_price is not None:
        estimated_cost = round(
            metrics["input_tokens"] * input_price / 1_000_000
            + metrics["output_tokens"] * output_price / 1_000_000,
            8,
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
        "total_api_requests": metrics["total_api_requests"],
        "total_questions_generated": metrics["total_questions_generated"],
        "total_accepted_questions": accepted,
        "total_rejected_questions": metrics["total_rejected_questions"],
        "duplicate_count": metrics["duplicate_count"],
        "failure_count": metrics["failure_count"],
        "failed_context_count": metrics["failed_context_count"],
        "input_tokens": metrics["input_tokens"],
        "output_tokens": metrics["output_tokens"],
        "pricing_usd_per_million_tokens": {
            "input": input_price,
            "output": output_price,
        },
        "estimated_api_expenditure_usd": estimated_cost,
        "estimated_cost_note": (
            "Provide both token prices to calculate an estimate."
            if estimated_cost is None
            else "Estimate uses the configured prices and reported token usage."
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
    metrics: dict[str, int],
    accepted: int,
    difficulties: Counter,
    subjects: Counter,
) -> None:
    """Refresh the report without touching the training dataset."""
    report = build_report(
        args,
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


def usage_count(response: Any, name: str) -> int:
    """Safely extract a token count from an OpenAI-compatible response."""
    usage = getattr(response, "usage", None)
    value = getattr(usage, name, 0) if usage is not None else 0
    return value if isinstance(value, int) and value >= 0 else 0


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
    metrics: dict[str, int],
    accepted: int,
    difficulties: Counter,
    subjects: Counter,
) -> tuple[int, bool]:
    """Generate, archive, validate, and optionally accept one context batch."""
    prompt = make_prompt(context, number, recent_questions)
    succeeded = False

    for attempt_number in range(args.retry_count + 1):
        metrics["total_api_requests"] += 1
        raw: dict[str, Any] = {
            "context": context,
            "context_hash": fingerprint,
            "attempt_number": attempt_number + 1,
            "requested_questions": number,
            "prompt": prompt,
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
            input_tokens = usage_count(response, "prompt_tokens")
            output_tokens = usage_count(response, "completion_tokens")
            metrics["input_tokens"] += input_tokens
            metrics["output_tokens"] += output_tokens
            message = response.choices[0].message
            content = message.content
            finish_reason = response.choices[0].finish_reason
            raw.update(
                {
                    "status": "received",
                    "response_content": content,
                    "finish_reason": finish_reason,
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "request_id": getattr(response, "id", None),
                }
            )
        except (AttributeError, IndexError, TypeError) as error:
            metrics["failure_count"] += 1
            raw.update(
                {
                    "status": "malformed_api_response",
                    "error_type": type(error).__name__,
                    "error": str(error).replace(api_key, "[REDACTED]"),
                }
            )
            raw_path = save_raw_attempt(raw_dir, raw)
            logging.error(
                "Malformed API response archived at %s: %s",
                raw_path,
                str(error).replace(api_key, "[REDACTED]"),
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
                if args.request_delay:
                    time.sleep(args.request_delay)
                continue
            break
        except APIError as error:
            metrics["failure_count"] += 1
            status_code = getattr(error, "status_code", None)
            retryable = (
                status_code is None or status_code == 429 or status_code >= 500
            )
            raw.update(
                {
                    "status": "api_error",
                    "error_type": type(error).__name__,
                    "error": str(error).replace(api_key, "[REDACTED]"),
                    "http_status": status_code,
                }
            )
            raw_path = save_raw_attempt(raw_dir, raw)
            logging.error(
                "API request failed for document %s (attempt %s/%s): %s",
                context["document_id"],
                attempt_number + 1,
                args.retry_count + 1,
                str(error).replace(api_key, "[REDACTED]"),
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
                "Rejected response for document %s: %s",
                context["document_id"],
                "; ".join(validation_errors),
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
            "Processed %s: accepted %d, duplicates %d.",
            context["document_id"],
            len(unique_questions),
            len(duplicate_questions),
        )
        succeeded = True
        return accepted, succeeded

    metrics["failed_context_count"] += 1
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
    metrics["total_api_requests"] = max(
        metrics["total_api_requests"],
        sum(1 for _ in args.raw_dir.glob("attempt_*.json")),
    )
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
