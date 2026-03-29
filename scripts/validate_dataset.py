"""
validate_dataset.py
-------------------
Step 3: Validate all .jsonl files in the inspira_dataset/ folder.

Checks:
  - Every row is valid JSON
  - Every row has the correct ChatML structure (system + user + assistant)
  - No assistant response is empty or under 20 words
  - Prints a detailed report with pass/fail per file

Usage:
    python scripts/validate_dataset.py
"""

import json
import os


# ── Config ────────────────────────────────────────────────────────────────────
DATASET_DIR = "inspira_dataset"
MIN_ASSISTANT_WORDS = 20
# ──────────────────────────────────────────────────────────────────────────────


def validate_conversation(conv: dict, line_num: int) -> list[str]:
    """
    Validate a single conversation dict.
    Returns a list of error strings (empty list = valid).
    """
    errors = []

    if not isinstance(conv, dict):
        errors.append(f"  Line {line_num}: Not a JSON object")
        return errors

    if "conversations" not in conv:
        errors.append(f"  Line {line_num}: Missing 'conversations' key")
        return errors

    messages = conv["conversations"]

    if not isinstance(messages, list) or len(messages) < 3:
        errors.append(f"  Line {line_num}: 'conversations' must have at least 3 messages")
        return errors

    # Check roles
    roles = [m.get("role") for m in messages]

    if roles[0] != "system":
        errors.append(f"  Line {line_num}: First message must have role 'system' (got '{roles[0]}')")

    if "user" not in roles:
        errors.append(f"  Line {line_num}: Missing 'user' role in conversation")

    if "assistant" not in roles:
        errors.append(f"  Line {line_num}: Missing 'assistant' role in conversation")

    # Check all messages have non-empty content
    for i, msg in enumerate(messages):
        content = msg.get("content", "")
        if not isinstance(content, str) or not content.strip():
            errors.append(f"  Line {line_num}: Message {i+1} (role='{msg.get('role')}') has empty content")

    # Check assistant response length
    for msg in messages:
        if msg.get("role") == "assistant":
            word_count = len(msg.get("content", "").split())
            if word_count < MIN_ASSISTANT_WORDS:
                errors.append(
                    f"  Line {line_num}: Assistant response too short "
                    f"({word_count} words, minimum is {MIN_ASSISTANT_WORDS})"
                )

    return errors


def validate_file(filepath: str) -> dict:
    """
    Validate a single .jsonl file.
    Returns a result dict with stats and errors.
    """
    result = {
        "filepath": filepath,
        "filename": os.path.basename(filepath),
        "exists": False,
        "total_rows": 0,
        "valid_rows": 0,
        "invalid_rows": 0,
        "errors": [],
    }

    if not os.path.exists(filepath):
        result["errors"].append(f"  File not found: {filepath}")
        return result

    result["exists"] = True

    with open(filepath, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            result["total_rows"] += 1

            # Check valid JSON
            try:
                conv = json.loads(line)
            except json.JSONDecodeError as e:
                result["invalid_rows"] += 1
                result["errors"].append(f"  Line {line_num}: Invalid JSON — {e}")
                continue

            # Check structure
            errors = validate_conversation(conv, line_num)
            if errors:
                result["invalid_rows"] += 1
                result["errors"].extend(errors)
            else:
                result["valid_rows"] += 1

    return result


def print_report(results: list[dict]):
    """Print a formatted validation report."""
    print(f"\n{'='*60}")
    print(f"  INSPIRA DATASET VALIDATION REPORT")
    print(f"{'='*60}\n")

    total_valid = 0
    total_invalid = 0
    total_rows = 0
    all_passed = True

    for r in results:
        if not r["exists"]:
            print(f"  ❌  {r['filename']} — FILE NOT FOUND")
            all_passed = False
            continue

        if r["invalid_rows"] == 0:
            status = "✅"
        else:
            status = "❌"
            all_passed = False

        print(f"  {status}  {r['filename']}")
        print(f"       Total rows    : {r['total_rows']}")
        print(f"       Valid rows    : {r['valid_rows']}")

        if r["invalid_rows"] > 0:
            print(f"       Invalid rows  : {r['invalid_rows']}")
            print(f"       Errors:")
            # Show first 10 errors to avoid flooding the terminal
            shown = r["errors"][:10]
            for err in shown:
                print(f"         {err}")
            if len(r["errors"]) > 10:
                print(f"         ... and {len(r['errors']) - 10} more errors")

        # Warn if below minimum target
        if r["valid_rows"] < 50 and r["filename"] != "clients.jsonl":
            print(f"       ⚠️  Below target (50 minimum) — consider adding more examples")
        elif r["valid_rows"] < 30 and r["filename"] == "clients.jsonl":
            print(f"       ⚠️  Below target (30 minimum) — consider adding more examples")

        print()

        total_valid += r["valid_rows"]
        total_invalid += r["invalid_rows"]
        total_rows += r["total_rows"]

    # Summary
    print(f"{'='*60}")
    print(f"  SUMMARY")
    print(f"{'='*60}")
    print(f"  Total rows across all files : {total_rows}")
    print(f"  Valid rows                  : {total_valid}")
    print(f"  Invalid rows                : {total_invalid}")
    print(f"{'='*60}")

    if all_passed and total_rows > 0:
        print(f"\n  🎉  All files passed validation!")
        print(f"  ✅  Your dataset is ready for Unsloth fine-tuning.\n")
    elif total_rows == 0:
        print(f"\n  ⚠️  No data found. Run generate_dataset.py first.\n")
    else:
        print(f"\n  ❌  Some files have errors. Fix invalid rows before fine-tuning.\n")
        print(f"  💡  Tip: Open the flagged .jsonl file, find the line numbers above,")
        print(f"           and either fix or delete those rows manually.\n")


def main():
    # Discover all .jsonl files in the dataset directory
    if not os.path.isdir(DATASET_DIR):
        print(f"❌  Dataset directory '{DATASET_DIR}' not found.")
        print(f"     Run generate_dataset.py first.")
        return

    jsonl_files = sorted([
        os.path.join(DATASET_DIR, f)
        for f in os.listdir(DATASET_DIR)
        if f.endswith(".jsonl")
    ])

    if not jsonl_files:
        print(f"❌  No .jsonl files found in '{DATASET_DIR}/'.")
        print(f"     Run generate_dataset.py first.")
        return

    results = []
    for filepath in jsonl_files:
        print(f"   Validating {os.path.basename(filepath)} ...", end=" ", flush=True)
        result = validate_file(filepath)
        results.append(result)
        if result["invalid_rows"] == 0:
            print(f"✅")
        else:
            print(f"❌  ({result['invalid_rows']} errors)")

    print_report(results)


if __name__ == "__main__":
    main()
