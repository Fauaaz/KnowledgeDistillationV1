#!/usr/bin/env python3
"""Generate context-grounded multiple-choice training data with DeepSeek."""

import json
import os
import random
import time
import urllib.error
import urllib.request
from pathlib import Path


MODEL = "deepseek-flash"
TARGET_QUESTIONS = 3000
QUESTIONS_PER_CONTEXT = 3
CONTEXT_FILE = Path("dataset/contexts.jsonl")
OUTPUT_FILE = Path("dataset/train.jsonl")
API_URL = "https://api.deepseek.com/chat/completions"
MAX_API_RETRIES = 5
MAX_GENERATION_ATTEMPTS = 3

SYSTEM_PROMPT = """You are an expert educational assessment question generator.

Generate objective multiple-choice examination questions strictly from the
educational context supplied.

Rules:
1. Generate exactly the number of questions requested.
2. Every question must have exactly four options: A, B, C, and D.
3. Exactly one option must be correct.
4. Questions must be factually accurate and grounded in the context.
5. Create plausible but incorrect distractors.
6. Avoid duplicate or repetitive questions.
7. Vary question styles where appropriate.
8. Do not introduce information unsupported by the context.
9. Do not include explanations.
10. The answer must be formatted as "B. Full text of the correct option".
11. Set difficulty to exactly "easy", "medium", or "hard".

Return a JSON object in this structure:
{
  "questions": [
    {
      "question": "Question text",
      "options": {
        "A": "Option A",
        "B": "Option B",
        "C": "Option C",
        "D": "Option D"
      },
      "answer": "B. Full text of the correct option",
      "difficulty": "easy"
    }
  ]
}
"""


def load_api_key():
    """Read the key from the environment, or from a simple .env file."""
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if api_key:
        return api_key

    env_file = Path(".env")
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if stripped.startswith("export "):
                stripped = stripped[len("export ") :].lstrip()
            name, separator, value = stripped.partition("=")
            if separator and name.strip() == "DEEPSEEK_API_KEY":
                value = value.strip()
                if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                    value = value[1:-1]
                if value:
                    return value

    raise RuntimeError(
        "DEEPSEEK_API_KEY is missing. Set it in your environment or in .env."
    )


def load_contexts(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Context file not found: {path}. Create a JSONL file with "
            '{"subject": "...", "context": "..."} on each line.'
        )

    contexts = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                context = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON in {path} at line {line_number}: {error}"
                ) from error
            if (
                not isinstance(context, dict)
                or not isinstance(context.get("context"), str)
                or not context["context"].strip()
            ):
                raise ValueError(
                    f"{path} line {line_number} must be an object with a "
                    "non-empty 'context' string."
                )
            subject = context.get("subject", "General")
            if not isinstance(subject, str) or not subject.strip():
                subject = "General"
            contexts.append(
                {"subject": subject.strip(), "context": context["context"].strip()}
            )

    if not contexts:
        raise ValueError(f"No educational contexts found in {path}.")
    return contexts


def validate_questions(questions, expected_count):
    if not isinstance(questions, list) or len(questions) != expected_count:
        return False

    seen_in_batch = set()
    for question in questions:
        if not isinstance(question, dict):
            return False
        if not all(
            field in question
            for field in ("question", "options", "answer", "difficulty")
        ):
            return False

        text = question["question"]
        options = question["options"]
        answer = question["answer"]
        difficulty = question["difficulty"]
        if not isinstance(text, str) or not text.strip():
            return False
        if not isinstance(options, dict) or set(options) != {"A", "B", "C", "D"}:
            return False
        if not all(
            isinstance(option, str) and option.strip()
            for option in options.values()
        ):
            return False
        if len({option.strip().casefold() for option in options.values()}) != 4:
            return False
        if not isinstance(answer, str):
            return False
        answer = answer.strip()
        if not any(
            answer.startswith(f"{letter}.")
            and answer[2:].strip() == options[letter].strip()
            for letter in ("A", "B", "C", "D")
        ):
            return False
        if difficulty not in ("easy", "medium", "hard"):
            return False

        normalized_text = " ".join(text.casefold().split())
        if normalized_text in seen_in_batch:
            return False
        seen_in_batch.add(normalized_text)

    return True


def load_existing_dataset(path):
    """Return saved question count and normalized question texts."""
    if not path.exists():
        return 0, set(), []

    count = 0
    seen = set()
    recent_questions = []
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                example = json.loads(line)
                messages = example["messages"]
                assistant_message = next(
                    message for message in reversed(messages)
                    if message.get("role") == "assistant"
                )
                output = json.loads(assistant_message["content"])
                questions = output["questions"]
            except (json.JSONDecodeError, KeyError, TypeError, StopIteration) as error:
                raise ValueError(
                    f"Invalid training example in {path} at line {line_number}: {error}"
                ) from error
            if not isinstance(questions, list) or not validate_questions(
                questions, len(questions)
            ):
                raise ValueError(
                    f"Invalid question data in {path} at line {line_number}."
                )
            count += len(questions)
            for question in questions:
                normalized = " ".join(question["question"].casefold().split())
                seen.add(normalized)
                recent_questions.append(question["question"])
    return count, seen, recent_questions[-20:]


def request_deepseek(api_key, prompt):
    payload = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "response_format": {"type": "json_object"},
        "thinking": {"type": "disabled"},
        "max_tokens": 4000,
        "temperature": 0.7,
    }
    request = urllib.request.Request(
        API_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    for attempt in range(MAX_API_RETRIES):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                result = json.loads(response.read().decode("utf-8"))
            return result["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as error:
            details = error.read().decode("utf-8", errors="replace")
            retryable = error.code == 429 or 500 <= error.code < 600
            if not retryable or attempt == MAX_API_RETRIES - 1:
                raise RuntimeError(
                    f"DeepSeek API returned HTTP {error.code}: {details}"
                ) from error
        except (urllib.error.URLError, TimeoutError) as error:
            if attempt == MAX_API_RETRIES - 1:
                raise RuntimeError(f"DeepSeek API request failed: {error}") from error
        except (json.JSONDecodeError, KeyError, IndexError, TypeError) as error:
            if attempt == MAX_API_RETRIES - 1:
                raise RuntimeError(
                    f"Could not parse the DeepSeek API response: {error}"
                ) from error

        delay = min(60, 2**attempt) + random.random()
        print(f"API request failed; retrying in {delay:.1f} seconds.")
        time.sleep(delay)

    raise RuntimeError("DeepSeek API request failed after all retries.")


def generate_questions(api_key, context, number, recent_questions):
    excluded = ""
    if recent_questions:
        excluded = (
            "\nAvoid asking questions substantially similar to these recent "
            "questions:\n- " + "\n- ".join(recent_questions)
        )

    prompt = (
        f"Generate exactly {number} multiple-choice questions.\n\n"
        f"Subject: {context['subject']}\n\n"
        f"Educational context:\n{context['context']}\n"
        f"{excluded}\n\nReturn JSON only."
    )

    for attempt in range(MAX_GENERATION_ATTEMPTS):
        try:
            content = request_deepseek(api_key, prompt)
            if not isinstance(content, str) or not content.strip():
                raise ValueError("Empty API response.")
            data = json.loads(content)
            questions = data.get("questions") if isinstance(data, dict) else None
            if validate_questions(questions, number):
                return questions
            print("DeepSeek returned invalid questions; retrying.")
        except (RuntimeError, ValueError, json.JSONDecodeError) as error:
            print(f"Generation attempt {attempt + 1} failed: {error}")
        if attempt < MAX_GENERATION_ATTEMPTS - 1:
            time.sleep(3)

    return None


def save_example(path, context, questions):
    example = {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "subject": context["subject"],
                        "context": context["context"],
                        "number_of_questions": len(questions),
                    },
                    ensure_ascii=False,
                ),
            },
            {
                "role": "assistant",
                "content": json.dumps(
                    {"questions": questions}, ensure_ascii=False
                ),
            },
        ]
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(example, ensure_ascii=False) + "\n")


def main():
    total, seen, recent_questions = load_existing_dataset(OUTPUT_FILE)
    if total > TARGET_QUESTIONS:
        raise ValueError(
            f"{OUTPUT_FILE} already contains {total} questions, exceeding the "
            f"target of {TARGET_QUESTIONS}."
        )

    print(f"Existing questions: {total}/{TARGET_QUESTIONS}")
    if total == TARGET_QUESTIONS:
        print("Target already reached.")
        return

    api_key = load_api_key()
    contexts = load_contexts(CONTEXT_FILE)
    consecutive_empty_batches = 0
    max_empty_batches = max(10, len(contexts) * 3)
    context_index = 0

    while total < TARGET_QUESTIONS:
        context = contexts[context_index % len(contexts)]
        context_index += 1
        requested = min(QUESTIONS_PER_CONTEXT, TARGET_QUESTIONS - total)
        questions = generate_questions(
            api_key, context, requested, recent_questions
        )

        if questions is None:
            consecutive_empty_batches += 1
        else:
            unique_questions = []
            for question in questions:
                normalized = " ".join(question["question"].casefold().split())
                if normalized not in seen:
                    unique_questions.append(question)
                    seen.add(normalized)
                    recent_questions.append(question["question"])
            recent_questions = recent_questions[-20:]

            if unique_questions:
                save_example(OUTPUT_FILE, context, unique_questions)
                total += len(unique_questions)
                consecutive_empty_batches = 0
                print(f"Accepted: {total}/{TARGET_QUESTIONS}")
            else:
                consecutive_empty_batches += 1
                print("Batch contained no new questions; trying another context.")

        if consecutive_empty_batches >= max_empty_batches:
            raise RuntimeError(
                f"{consecutive_empty_batches} consecutive batches produced no "
                "new valid questions. Check the contexts or try a different "
                "model before rerunning."
            )

    print(f"Dataset generation finished: {total} questions saved to {OUTPUT_FILE}.")


if __name__ == "__main__":
    main()
