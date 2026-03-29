"""
generate_dataset.py
-------------------
Step 2: Read raw_text.txt in 2500-word chunks, classify each chunk
into a category, generate ChatML conversations using Claude Code's
built-in CLI (no API key required), and append results immediately
to the correct .jsonl file.

Usage:
    python scripts/generate_dataset.py

Requirements:
    - Run inside Claude Code (uses 'claude' CLI automatically)
    - No API key or extra installs needed
"""

import json
import os
import re
import subprocess
import tempfile
import time


# ── Config ────────────────────────────────────────────────────────────────────
RAW_TEXT_FILE = "raw_text.txt"
DATASET_DIR = "inspira_dataset"
CHUNK_SIZE = 2500            # words per chunk
CONVERSATIONS_PER_CHUNK = 4  # conversations to generate per chunk per category
SLEEP_BETWEEN_CHUNKS = 1.0   # seconds between chunks
CATEGORY_THRESHOLD = 0.05    # normalized score floor for multi-category inclusion
# ──────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = (
    "You are a knowledgeable and professional AI assistant for Inspira Enterprise "
    "(inspiraenterprise.com). You help users understand the company's background, "
    "services, clients, and answer any support or general questions. Always be "
    "helpful, concise, and accurate. Represent the Inspira brand with confidence "
    "and warmth. If you are unsure about something, direct the user to "
    "inspiraenterprise.com or suggest they contact the Inspira team directly."
)

CATEGORY_FILES = {
    "company_info":            os.path.join(DATASET_DIR, "company_info.jsonl"),
    "products_services":       os.path.join(DATASET_DIR, "products_services.jsonl"),
    "technical_support_faqs":  os.path.join(DATASET_DIR, "technical_support_faqs.jsonl"),
    "clients":                 os.path.join(DATASET_DIR, "clients.jsonl"),
}

CATEGORY_KEYWORDS = {
    "company_info": [
        "about us", "founded", "founding", "history", "mission", "vision",
        "values", "team", "leadership", "headquarters", "office", "location",
        "awards", "achievements", "milestones", "overview", "who we are",
    ],
    "products_services": [
        "service", "services", "product", "products", "solution", "solutions",
        "offering", "features", "package", "platform", "tool", "software",
        "what we do", "capabilities", "expertise", "provide", "deliver",
    ],
    "technical_support_faqs": [
        "how to", "how do", "faq", "frequently asked", "troubleshoot",
        "issue", "problem", "guide", "steps", "process", "support",
        "help", "contact", "onboarding", "getting started", "setup",
    ],
    "clients": [
        "client", "clients", "customer", "customers", "partner", "partners",
        "case study", "testimonial", "industry", "portfolio", "project",
        "worked with", "collaboration", "success story",
    ],
}


def chunk_text(text: str, chunk_size: int) -> list[str]:
    """Split text into chunks of approximately chunk_size words."""
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size):
        chunks.append(" ".join(words[i: i + chunk_size]))
    return chunks


def classify_chunk_multi(chunk: str) -> list[str]:
    """
    Classify a text chunk into one or more categories using normalized scoring.
    Normalizes each category's raw keyword count by the number of keywords in
    that category, removing the bias toward keyword-rich categories like
    products_services. Returns all categories whose normalized score meets
    CATEGORY_THRESHOLD. Always returns at least one category.
    """
    chunk_lower = chunk.lower()
    raw_scores = {cat: 0 for cat in CATEGORY_KEYWORDS}
    for cat, keywords in CATEGORY_KEYWORDS.items():
        for kw in keywords:
            raw_scores[cat] += chunk_lower.count(kw)

    # Normalize by keyword list length
    norm_scores = {
        cat: raw_scores[cat] / len(keywords)
        for cat, keywords in CATEGORY_KEYWORDS.items()
    }

    # Include all categories above threshold
    result = [cat for cat, score in norm_scores.items() if score >= CATEGORY_THRESHOLD]

    # Fallback: return best single category if nothing clears the threshold
    if not result:
        result = [max(norm_scores, key=lambda c: norm_scores[c])]

    return result


def build_generation_prompt(chunk: str, category: str) -> str:
    """Build the prompt sent to Claude to generate ChatML conversations."""
    category_descriptions = {
        "company_info":           "company background, mission, vision, history, team, and achievements",
        "products_services":      "products, services, features, solutions, and offerings",
        "technical_support_faqs": "technical support, FAQs, how-to guides, and processes",
        "clients":                "clients, case studies, testimonials, partnerships, and industries served",
    }
    desc = category_descriptions.get(category, "general company information")

    return f"""You are a dataset engineer creating fine-tuning data for an AI chatbot for Inspira Enterprise.

Below is a chunk of text from Inspira Enterprise's company documents.
Your task is to generate exactly {CONVERSATIONS_PER_CHUNK} high-quality ChatML conversations based ONLY on the information in this chunk.

CATEGORY: {category} ({desc})

RULES:
1. Generate exactly {CONVERSATIONS_PER_CHUNK} conversations.
2. Each conversation must be a natural Q&A a real visitor or customer would have.
3. Vary the question style: some formal, some casual, some short, some detailed.
4. Assistant answers must be accurate and based ONLY on the text below — never hallucinate.
5. Assistant answers must be at least 30 words.
6. For process-based topics, create a multi-turn conversation (user → assistant → user → assistant).
7. Return ONLY a JSON array of conversation objects. No extra text, no markdown fences.

SYSTEM PROMPT TO USE IN EVERY CONVERSATION:
"{SYSTEM_PROMPT}"

OUTPUT FORMAT (return only this — a raw JSON array, no backticks, no explanation):
[
  {{
    "conversations": [
      {{"role": "system", "content": "<system prompt>"}},
      {{"role": "user", "content": "<question>"}},
      {{"role": "assistant", "content": "<answer>"}}
    ]
  }}
]

SOURCE TEXT:
\"\"\"
{chunk}
\"\"\"
"""


def call_claude(prompt: str) -> str:
    """
    Call Claude via the Claude Code built-in CLI.
    Writes prompt to a temp file and feeds it via stdin to avoid
    Windows command-line length limits (~8191 chars).
    """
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


def parse_conversations(raw_response: str) -> list[dict]:
    """Parse Claude's response into a list of conversation dicts."""
    # Strip accidental markdown fences
    raw_response = re.sub(r"^```[a-z]*\n?", "", raw_response, flags=re.MULTILINE)
    raw_response = re.sub(r"\n?```$", "", raw_response, flags=re.MULTILINE)
    raw_response = raw_response.strip()

    try:
        data = json.loads(raw_response)
        if isinstance(data, list):
            return data
        return []
    except json.JSONDecodeError as e:
        print(f"\n      ⚠️  JSON parse error: {e}")
        print(f"      Raw response (first 300 chars): {raw_response[:300]}")
        return []


def append_to_jsonl(filepath: str, conversations: list[dict]):
    """Append conversation dicts to a .jsonl file immediately."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "a", encoding="utf-8") as f:
        for conv in conversations:
            f.write(json.dumps(conv, ensure_ascii=False) + "\n")


def count_rows(filepath: str) -> int:
    """Count existing rows in a .jsonl file."""
    if not os.path.exists(filepath):
        return 0
    with open(filepath, "r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def main():
    # ── Preflight checks ──────────────────────────────────────────────────────
    if not os.path.exists(RAW_TEXT_FILE):
        print(f"❌  '{RAW_TEXT_FILE}' not found. Run extract_text.py first.")
        return

    os.makedirs(DATASET_DIR, exist_ok=True)

    # ── Load and chunk ────────────────────────────────────────────────────────
    with open(RAW_TEXT_FILE, "r", encoding="utf-8") as f:
        full_text = f.read()

    chunks = chunk_text(full_text, CHUNK_SIZE)
    total_chunks = len(chunks)
    print(f"\n📂  Loaded '{RAW_TEXT_FILE}' — {len(full_text.split()):,} words")
    print(f"⚙️   Split into {total_chunks} chunks of ~{CHUNK_SIZE} words each")
    print(f"🚀  Starting dataset generation (using Claude Code CLI)...\n")

    # ── Resume support ────────────────────────────────────────────────────────
    counts = {cat: count_rows(path) for cat, path in CATEGORY_FILES.items()}
    if any(v > 0 for v in counts.values()):
        print("📋  Existing rows found — resuming from where we left off:")
        for cat, n in counts.items():
            print(f"     {cat}: {n} rows")
        print()

    # ── Process each chunk ────────────────────────────────────────────────────
    for idx, chunk in enumerate(chunks, start=1):
        categories = classify_chunk_multi(chunk)
        print(f"[{idx}/{total_chunks}] categories: {categories}")

        for category in categories:
            output_file = CATEGORY_FILES[category]
            print(f"  → {category}", end=" ... ", flush=True)

            try:
                prompt = build_generation_prompt(chunk, category)
                raw_response = call_claude(prompt)
                conversations = parse_conversations(raw_response)

                if conversations:
                    append_to_jsonl(output_file, conversations)
                    counts[category] += len(conversations)
                    print(f"✅  +{len(conversations)} → {os.path.basename(output_file)}")
                else:
                    print(f"⚠️  No valid conversations parsed — skipping")

            except subprocess.TimeoutExpired:
                print(f"\n⏳  Timeout — waiting 10s then retrying...")
                time.sleep(10)
                try:
                    raw_response = call_claude(prompt)
                    conversations = parse_conversations(raw_response)
                    if conversations:
                        append_to_jsonl(output_file, conversations)
                        counts[category] += len(conversations)
                        print(f"✅  Retry success: +{len(conversations)} conversations")
                except Exception as retry_err:
                    print(f"❌  Retry failed: {retry_err} — skipping")

            except Exception as e:
                print(f"❌  Error: {e} — skipping")

        time.sleep(SLEEP_BETWEEN_CHUNKS)

    # ── Final summary ─────────────────────────────────────────────────────────
    total = sum(counts.values())
    print(f"\n{'='*55}")
    print(f"✅  Dataset generation complete!")
    print(f"{'='*55}")
    for cat, path in CATEGORY_FILES.items():
        icon = "✅" if counts[cat] >= 50 else "⚠️ "
        print(f"  {icon}  {os.path.basename(path)}: {counts[cat]} conversations")
    print(f"{'='*55}")
    print(f"  📊  Total conversations: {total}")
    print(f"{'='*55}\n")
    print("➡️  Next step: run  python scripts/validate_dataset.py\n")


if __name__ == "__main__":
    main()
