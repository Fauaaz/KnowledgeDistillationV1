#!/usr/bin/env python3
"""Validate TRL chat-format training data and produce a structural report."""

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = PROJECT_DIR / "dataset" / "train.jsonl"
DEFAULT_REPORT = PROJECT_DIR / "dataset" / "validation_report.json"
VALID_DIFFICULTIES = {"easy", "medium", "hard"}
OPTION_LETTERS = ("A", "B", "C", "D")


def normalize_question(text: str) -> str:
    """Normalize whitespace and case for duplicate detection."""
    return " ".join(text.casefold().split())


def validate_questions(
    questions: Any,
    expected_count: int | None = None,
    require_all_difficulties: bool = False,
) -> list[str]:
    """Return structural validation errors for a generated question batch."""
    errors: list[str] = []
    if not isinstance(questions, list):
        return ["'questions' must be a JSON array."]
    if expected_count is not None and len(questions) != expected_count:
        errors.append(
            f"Expected {expected_count} questions, received {len(questions)}."
        )

    seen: set[str] = set()
    difficulty_labels: set[str] = set()
    for index, question in enumerate(questions):
        label = f"Question {index + 1}"
        if not isinstance(question, dict):
            errors.append(f"{label} must be a JSON object.")
            continue
        missing = {
            "question",
            "options",
            "answer",
            "difficulty",
        } - question.keys()
        if missing:
            errors.append(f"{label} is missing fields: {', '.join(sorted(missing))}.")
            continue

        text = question["question"]
        if not isinstance(text, str) or not text.strip():
            errors.append(f"{label} has an empty or invalid question.")
        else:
            normalized = normalize_question(text)
            if normalized in seen:
                errors.append(f"{label} duplicates another question in this batch.")
            seen.add(normalized)

        options = question["options"]
        if not isinstance(options, dict) or set(options) != set(OPTION_LETTERS):
            errors.append(f"{label} must have exactly options A, B, C, and D.")
            continue
        if not all(
            isinstance(options[letter], str) and options[letter].strip()
            for letter in OPTION_LETTERS
        ):
            errors.append(f"{label} has an empty or invalid option.")
            continue
        if len({options[letter].strip().casefold() for letter in OPTION_LETTERS}) != 4:
            errors.append(f"{label} has duplicate option text.")

        answer = question["answer"]
        if not isinstance(answer, str):
            errors.append(f"{label} has an invalid answer.")
        else:
            answer = answer.strip()
            matches = [
                letter
                for letter in OPTION_LETTERS
                if answer.startswith(f"{letter}.")
                and answer[2:].strip() == options[letter].strip()
            ]
            if len(matches) != 1:
                errors.append(
                    f"{label} answer must have a valid option letter and exact option text."
                )

        difficulty = question["difficulty"]
        if not isinstance(difficulty, str) or difficulty not in VALID_DIFFICULTIES:
            errors.append(
                f"{label} difficulty must be easy, medium, or hard."
            )
        else:
            difficulty_labels.add(difficulty)

    if require_all_difficulties and difficulty_labels != VALID_DIFFICULTIES:
        errors.append("Batch must include easy, medium, and hard questions.")

    return errors


def validate_training_record(record: Any) -> tuple[list[str], list[dict[str, Any]]]:
    """Validate one chat example and return its questions when parseable."""
    if not isinstance(record, dict):
        return ["Training example must be a JSON object."], []

    errors: list[str] = []
    messages = record.get("messages")
    if not isinstance(messages, list) or len(messages) != 3:
        return ["'messages' must contain system, user, and assistant messages."], []
    if [message.get("role") if isinstance(message, dict) else None for message in messages] != [
        "system",
        "user",
        "assistant",
    ]:
        errors.append("Messages must be ordered system, user, assistant.")
    if any(
        not isinstance(message, dict)
        or not isinstance(message.get("content"), str)
        or not message["content"].strip()
        for message in messages
    ):
        return errors + ["Every message must have non-empty string content."], []

    try:
        user_data = json.loads(messages[1]["content"])
        assistant_data = json.loads(messages[2]["content"])
    except json.JSONDecodeError as error:
        return errors + [f"User or assistant content is not valid JSON: {error}"], []
    if not isinstance(user_data, dict):
        return errors + ["User content must be a JSON object."], []
    if not isinstance(assistant_data, dict):
        return errors + ["Assistant content must be a JSON object."], []

    for field in ("document_id", "subject", "topic", "context"):
        if not isinstance(user_data.get(field), str) or not user_data[field].strip():
            errors.append(f"User content must include a non-empty '{field}'.")
    metadata = record.get("metadata")
    if not isinstance(metadata, dict):
        errors.append("'metadata' must be a JSON object.")
        metadata = {}
    for field in ("document_id", "subject", "topic"):
        value = user_data.get(field)
        if not isinstance(metadata.get(field), str) or metadata[field] != value:
            errors.append(f"Metadata '{field}' must match the user content.")

    expected_count = user_data.get("number_of_questions")
    if (
        not isinstance(expected_count, int)
        or isinstance(expected_count, bool)
        or expected_count < 1
    ):
        errors.append(
            "User content must include positive integer 'number_of_questions'."
        )
        expected_count = None
    questions = assistant_data.get("questions")
    errors.extend(validate_questions(questions, expected_count))
    return errors, questions if isinstance(questions, list) else []


def validate_dataset(path: Path) -> dict[str, Any]:
    """Validate JSONL rows, batch schemas, source metadata, and duplicates."""
    if not path.exists():
        raise FileNotFoundError(f"Training dataset not found: {path}")

    examples = 0
    total_questions = 0
    errors: list[dict[str, Any]] = []
    seen_questions: set[str] = set()
    difficulty_distribution: Counter[str] = Counter()
    subject_distribution: Counter[str] = Counter()
    duplicate_count = 0

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            examples += 1
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                errors.append(
                    {"line": line_number, "errors": [f"Invalid JSON: {error}"]}
                )
                continue

            row_errors, questions = validate_training_record(record)
            total_questions += len(questions)
            if row_errors:
                errors.append({"line": line_number, "errors": row_errors})

            metadata = record.get("metadata", {}) if isinstance(record, dict) else {}
            subject = metadata.get("subject", "Unknown")
            for question in questions:
                if not isinstance(question, dict):
                    continue
                difficulty = question.get("difficulty")
                if isinstance(difficulty, str):
                    difficulty_distribution[difficulty] += 1
                if isinstance(subject, str):
                    subject_distribution[subject] += 1
                text = question.get("question")
                if isinstance(text, str) and text.strip():
                    normalized = normalize_question(text)
                    if normalized in seen_questions:
                        duplicate_count += 1
                        errors.append(
                            {
                                "line": line_number,
                                "errors": [
                                    f"Duplicate question across dataset: {text}"
                                ],
                            }
                        )
                    seen_questions.add(normalized)

    if examples == 0:
        errors.append({"line": None, "errors": ["Training dataset is empty."]})

    return {
        "examples_checked": examples,
        "questions_checked": total_questions,
        "structurally_valid": not errors,
        "duplicate_questions": duplicate_count,
        "difficulty_distribution": dict(difficulty_distribution),
        "subject_distribution": dict(subject_distribution),
        "errors": errors,
        "factual_grounding_verified": False,
        "manual_review_note": (
            "Structural checks do not establish factual accuracy or context "
            "grounding. Manually review samples against their source contexts."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()

    report = {}
    if args.report.exists():
        with args.report.open("r", encoding="utf-8") as file:
            existing = json.load(file)
        if isinstance(existing, dict):
            report.update(existing)
    report["structural_validation"] = validate_dataset(args.dataset)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.report.with_name(args.report.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)
        file.write("\n")
    temporary.replace(args.report)

    summary = report["structural_validation"]
    print(
        f"Checked {summary['examples_checked']} examples and "
        f"{summary['questions_checked']} questions: "
        f"{'valid' if summary['structurally_valid'] else 'issues found'}."
    )
    print(summary["manual_review_note"])
    if summary["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
