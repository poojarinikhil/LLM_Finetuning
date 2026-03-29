"""
augment_dataset.py
------------------
Augmentation step: for each existing conversation in the 4 .jsonl files,
generate 2 paraphrased variations with different user question styles.

The assistant answer and system prompt are copied verbatim — only the user
question is paraphrased. This prevents hallucination while diversifying
the question distribution.

Usage:
    python scripts/augment_dataset.py

Resumable: progress is saved to inspira_dataset/.augment_progress.json
"""

import copy
import json
import os
import re
import subprocess
import tempfile
import time

# ── Config ────────────────────────────────────────────────────────────────────
DATASET_DIR = "inspira_dataset"
PROGRESS_FILE = os.path.join(DATASET_DIR, ".augment_progress.json")
BATCH_SIZE = 5          # originals per Claude call
SLEEP_BETWEEN_BATCHES = 1.0
VARIANTS_PER_ORIGINAL = 2
# ──────────────────────────────────────────────────────────────────────────────

CATEGORY_FILES = {
    "company_info":            os.path.join(DATASET_DIR, "company_info.jsonl"),
    "products_services":       os.path.join(DATASET_DIR, "products_services.jsonl"),
    "technical_support_faqs":  os.path.join(DATASET_DIR, "technical_support_faqs.jsonl"),
    "clients":                 os.path.join(DATASET_DIR, "clients.jsonl"),
}


# ── I/O helpers ───────────────────────────────────────────────────────────────

def load_jsonl(filepath: str, limit: int | None = None) -> list[dict]:
    """Load up to `limit` rows from a .jsonl file."""
    rows = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def append_to_jsonl(filepath: str, conversations: list[dict]):
    """Append conversation dicts to a .jsonl file immediately."""
    with open(filepath, "a", encoding="utf-8") as f:
        for conv in conversations:
            f.write(json.dumps(conv, ensure_ascii=False) + "\n")


def count_rows(filepath: str) -> int:
    """Count non-empty lines in a .jsonl file."""
    if not os.path.exists(filepath):
        return 0
    with open(filepath, "r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


# ── Progress tracking ─────────────────────────────────────────────────────────

def load_progress() -> dict:
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_progress(progress: dict):
    with open(PROGRESS_FILE, "w", encoding="utf-8") as f:
        json.dump(progress, f, indent=2)


# ── Claude call ───────────────────────────────────────────────────────────────

def call_claude(prompt: str) -> str:
    """Call Claude via the Claude Code built-in CLI using a temp file for stdin."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8") as tmp:
        tmp.write(prompt)
        tmp_path = tmp.name

    try:
        with open(tmp_path, "r", encoding="utf-8") as stdin_file:
            result = subprocess.run(
                ["claude", "--output-format", "text"],
                stdin=stdin_file,
                capture_output=True,
                text=True,
                timeout=120,
                shell=True,
            )
    finally:
        os.unlink(tmp_path)

    if result.returncode != 0:
        raise RuntimeError(f"Claude CLI error: {result.stderr.strip()}")
    return result.stdout.strip()


# ── Prompt + parsing ──────────────────────────────────────────────────────────

def build_augment_prompt(questions: list[str]) -> str:
    """
    Ask Claude to produce 2 paraphrased variants per question.
    Returns a JSON array of objects: [{"q1": "...", "q2": "..."}, ...]
    """
    numbered = "\n".join(f"{i+1}. {q}" for i, q in enumerate(questions))
    return f"""You are a dataset engineer augmenting a fine-tuning dataset.

Below are {len(questions)} user questions asked to an AI assistant for Inspira Enterprise.
For EACH question, generate exactly 2 paraphrased alternatives that ask for the same information.

RULES:
1. Vary the phrasing style: one variant formal, one casual — OR one short, one detailed.
2. Do NOT change the topic or add new facts — only rephrase the question.
3. Each variant must still be a natural question a real visitor would ask.
4. Return ONLY a raw JSON array (no markdown, no backticks, no explanation).
5. The array must have exactly {len(questions)} objects, one per input question.

OUTPUT FORMAT:
[
  {{"q1": "first alternative phrasing", "q2": "second alternative phrasing"}},
  ...
]

ORIGINAL QUESTIONS:
{numbered}
"""


def parse_variants(raw_response: str) -> list[dict] | None:
    """Parse Claude's response into a list of {q1, q2} dicts."""
    raw_response = re.sub(r"^```[a-z]*\n?", "", raw_response, flags=re.MULTILINE)
    raw_response = re.sub(r"\n?```$", "", raw_response, flags=re.MULTILINE)
    raw_response = raw_response.strip()

    try:
        data = json.loads(raw_response)
        if isinstance(data, list) and all(
            isinstance(item, dict) and "q1" in item and "q2" in item
            for item in data
        ):
            return data
        print(f"      ⚠️  Unexpected structure: {str(data)[:200]}")
        return None
    except json.JSONDecodeError as e:
        print(f"      ⚠️  JSON parse error: {e}")
        print(f"      Raw (first 300 chars): {raw_response[:300]}")
        return None


def build_variants(originals: list[dict], variants: list[dict]) -> list[dict]:
    """
    Build new conversation dicts by copying originals and substituting
    the user.content with the paraphrased questions q1 and q2.
    """
    new_rows = []
    for original, variant in zip(originals, variants):
        for q_key in ("q1", "q2"):
            new_conv = copy.deepcopy(original)
            # Find and replace the first user message
            for msg in new_conv["conversations"]:
                if msg["role"] == "user":
                    msg["content"] = variant[q_key]
                    break
            new_rows.append(new_conv)
    return new_rows


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(DATASET_DIR, exist_ok=True)
    progress = load_progress()

    print("\n🔁  Inspira Dataset Augmentation")
    print(f"     Generating {VARIANTS_PER_ORIGINAL} variants per original conversation\n")

    grand_total_new = 0

    for cat, filepath in CATEGORY_FILES.items():
        if not os.path.exists(filepath):
            print(f"⚠️   {os.path.basename(filepath)} not found — skipping")
            continue

        # Determine how many originals to augment
        if cat in progress:
            original_count = progress[cat]["original_count"]
            batches_done = progress[cat]["batches_done"]
        else:
            original_count = count_rows(filepath)
            batches_done = 0
            progress[cat] = {"original_count": original_count, "batches_done": batches_done}
            save_progress(progress)

        originals = load_jsonl(filepath, limit=original_count)
        total_batches = (len(originals) + BATCH_SIZE - 1) // BATCH_SIZE

        print(f"📄  {os.path.basename(filepath)}")
        print(f"     {original_count} originals → {original_count * VARIANTS_PER_ORIGINAL} new rows")
        print(f"     {total_batches} batches of {BATCH_SIZE} | already done: {batches_done}\n")

        new_rows_this_file = 0

        for batch_idx in range(batches_done, total_batches):
            start = batch_idx * BATCH_SIZE
            end = min(start + BATCH_SIZE, len(originals))
            batch = originals[start:end]

            # Extract user questions from each original
            questions = []
            for conv in batch:
                user_q = next(
                    (m["content"] for m in conv["conversations"] if m["role"] == "user"),
                    ""
                )
                questions.append(user_q)

            print(f"  Batch {batch_idx + 1}/{total_batches} ({len(batch)} originals) ... ", end="", flush=True)

            try:
                prompt = build_augment_prompt(questions)
                raw = call_claude(prompt)
                variants = parse_variants(raw)

                if variants and len(variants) == len(batch):
                    new_convs = build_variants(batch, variants)
                    append_to_jsonl(filepath, new_convs)
                    new_rows_this_file += len(new_convs)
                    print(f"✅  +{len(new_convs)} rows")
                elif variants:
                    # Partial: Claude returned fewer items than expected
                    usable = min(len(variants), len(batch))
                    new_convs = build_variants(batch[:usable], variants[:usable])
                    append_to_jsonl(filepath, new_convs)
                    new_rows_this_file += len(new_convs)
                    print(f"⚠️   Partial: +{len(new_convs)} rows (expected {len(batch) * VARIANTS_PER_ORIGINAL})")
                else:
                    print("❌  No valid variants parsed — skipping batch")

            except subprocess.TimeoutExpired:
                print("⏳  Timeout — retrying once after 10s...")
                time.sleep(10)
                try:
                    raw = call_claude(prompt)
                    variants = parse_variants(raw)
                    if variants:
                        usable = min(len(variants), len(batch))
                        new_convs = build_variants(batch[:usable], variants[:usable])
                        append_to_jsonl(filepath, new_convs)
                        new_rows_this_file += len(new_convs)
                        print(f"✅  Retry: +{len(new_convs)} rows")
                    else:
                        print("❌  Retry failed — skipping batch")
                except Exception as retry_err:
                    print(f"❌  Retry error: {retry_err} — skipping batch")

            except Exception as e:
                print(f"❌  Error: {e} — skipping batch")

            # Save progress after every batch
            progress[cat]["batches_done"] = batch_idx + 1
            save_progress(progress)

            time.sleep(SLEEP_BETWEEN_BATCHES)

        final_count = count_rows(filepath)
        print(f"\n     ✅  {os.path.basename(filepath)}: {original_count} → {final_count} rows (+{new_rows_this_file} new)\n")
        grand_total_new += new_rows_this_file

    # ── Summary ───────────────────────────────────────────────────────────────
    print("=" * 55)
    print("✅  Augmentation complete!")
    print("=" * 55)
    for cat, filepath in CATEGORY_FILES.items():
        if os.path.exists(filepath):
            n = count_rows(filepath)
            icon = "✅" if n >= 150 else "⚠️ "
            print(f"  {icon}  {os.path.basename(filepath)}: {n} rows")
    print("=" * 55)
    print(f"  📊  Total new rows added: {grand_total_new}")
    print("=" * 55)
    print("\n➡️  Next step: run  python scripts/validate_dataset.py\n")


if __name__ == "__main__":
    main()
