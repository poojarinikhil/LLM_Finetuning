# Inspira Enterprise — ChatML Dataset Generator

## Project Overview
This project converts 2 large PDF documents from Inspira Enterprise into a
ChatML-style fine-tuning dataset for Unsloth LLM fine-tuning.
The goal is to train a custom AI assistant that answers questions about
Inspira Enterprise accurately and professionally.

## Company Details
- **Name:** Inspira Enterprise
- **Website:** inspiraenterprise.com
- **Language:** English
- **PDF Size:** Large (50+ pages each)

---

## Project Folder Structure
```
LLM_Finetuning/
├── CLAUDE.md                        ← You are here
├── pdfs/
│   ├── Inspira Overview 2.pdf             ← Source PDF 1
│   └── Inspira Services.pdf             ← Source PDF 2
├── scripts/
│   ├── extract_text.py              ← Step 1: PDF → raw_text.txt
│   ├── generate_dataset.py          ← Step 2: raw_text.txt → .jsonl files
│   └── validate_dataset.py          ← Step 3: Validate all .jsonl files
├── raw_text.txt                     ← Intermediate file (can delete after dataset is done)
└── inspira_dataset/
    ├── company_info.jsonl
    ├── products_services.jsonl
    ├── technical_support_faqs.jsonl
    └── clients.jsonl
```

---

## Non-Negotiable Rules (Follow Every Session)

1. **NEVER load entire PDF or raw_text.txt into memory/context at once**
2. **Always process raw_text.txt in chunks of 2500 words maximum**
3. **Always append to .jsonl files immediately after processing each chunk**
4. **Never hallucinate — only use information present in the PDFs**
5. **Confirm completion of each step before moving to the next**
6. **If context is running low, save progress and stop — do not rush**
7. **Every .jsonl row must be valid JSON on a single line**

---

## Python Libraries to Use
- `pymupdf` (fitz) — PDF text extraction
- `json` — standard library
- `os`, `pathlib` — standard library
- `re` — standard library for text cleaning

Install command:
```bash
pip install pymupdf
```

---

## Dataset Categories & Output Files

| Category | Output File | What to Include |
|---|---|---|
| Company Info | company_info.jsonl | About us, founding story, mission, vision, team, location, achievements, history |
| Products & Services | products_services.jsonl | Service names, features, offerings, solutions, packages, what Inspira does |
| Technical Support & FAQs | technical_support_faqs.jsonl | How-to guides, troubleshooting, processes, common questions, steps |
| Clients | clients.jsonl | Client names, case studies, testimonials, industries served, portfolio, partnerships |

**If a chunk covers multiple categories → split into separate conversations per category.**

---

## System Prompt (Use This Exactly in Every Conversation Row)

```
You are a knowledgeable and professional AI assistant for Inspira Enterprise
(inspiraenterprise.com). You help users understand the company's background,
services, clients, and answer any support or general questions. Always be
helpful, concise, and accurate. Represent the Inspira brand with confidence
and warmth. If you are unsure about something, direct the user to
inspiraenterprise.com or suggest they contact the Inspira team directly.
```

---

## ChatML Conversation Format

### Single-turn (most common):
```json
{
  "conversations": [
    {
      "role": "system",
      "content": "You are a knowledgeable and professional AI assistant for Inspira Enterprise (inspiraenterprise.com)..."
    },
    {
      "role": "user",
      "content": "A natural question a customer or visitor would ask"
    },
    {
      "role": "assistant",
      "content": "A detailed, accurate answer based strictly on the PDF content"
    }
  ]
}
```

### Multi-turn (for processes, onboarding, follow-ups):
```json
{
  "conversations": [
    {
      "role": "system",
      "content": "You are a knowledgeable and professional AI assistant for Inspira Enterprise..."
    },
    {
      "role": "user",
      "content": "Opening question"
    },
    {
      "role": "assistant",
      "content": "First response"
    },
    {
      "role": "user",
      "content": "Follow-up question"
    },
    {
      "role": "assistant",
      "content": "Follow-up response"
    }
  ]
}
```

---

## Conversation Generation Rules

- Rephrase content as natural Q&A — **never copy raw text directly**
- Generate **3 to 5 conversations per topic/concept** from each chunk
- **Vary user question styles:** formal, casual, short, detailed
- Keep assistant responses **factual and grounded in PDF content only**
- Each conversation must be **self-contained** (makes sense without context)
- Use **multi-turn format** for topics involving processes or back-and-forth
- **Never hallucinate** or add information not present in the PDFs
- Assistant responses should be **minimum 20 words**, ideally 50-150 words

---

## Processing Steps (Run in Order)

### Step 1 — Extract PDF Text
Run `scripts/extract_text.py`
- Extracts text from both PDFs using PyMuPDF
- Cleans text (removes page numbers, excess whitespace, headers/footers)
- Saves to `raw_text.txt`
- Prints total word count on completion

### Step 2 — Generate Dataset
Run `scripts/generate_dataset.py`
- Reads `raw_text.txt` in **2500-word chunks**
- Classifies each chunk into 1 or more categories
- Generates 3-5 ChatML conversations per chunk
- Appends immediately to the correct `.jsonl` file
- Prints live progress: `"Processed chunk X/Y → saved to category_name.jsonl"`
- Prints final summary: total conversations per file + grand total

### Step 3 — Validate Dataset
Run `scripts/validate_dataset.py`
- Opens each `.jsonl` file
- Validates every row is valid JSON
- Validates every row has system + user + assistant roles
- Checks no assistant response is empty or under 20 words
- Prints report:
  - `"✅ company_info.jsonl — 120 valid rows"`
  - `"❌ clients.jsonl — 3 invalid rows (lines: 45, 67, 89)"`

---

## Target Dataset Size

| File | Minimum | Ideal |
|---|---|---|
| company_info.jsonl | 50 | 100+ |
| products_services.jsonl | 50 | 100+ |
| technical_support_faqs.jsonl | 50 | 100+ |
| clients.jsonl | 30 | 60+ |
| **Total** | **180** | **360+** |

---

## Resuming After Context Reset

If the session resets mid-task:
1. Read this `CLAUDE.md` first
2. Check which `.jsonl` files exist and count current rows with:
   ```bash
   wc -l inspira_dataset/*.jsonl
   ```
3. Check how much of `raw_text.txt` has been processed by reviewing
   the last printed progress log
4. Resume from the last unprocessed chunk — do not reprocess completed chunks

---

## Final Deliverables Checklist

- [ ] `inspira_dataset/company_info.jsonl` — 100+ rows
- [ ] `inspira_dataset/products_services.jsonl` — 100+ rows
- [ ] `inspira_dataset/technical_support_faqs.jsonl` — 100+ rows
- [ ] `inspira_dataset/clients.jsonl` — 60+ rows
- [ ] All files pass validation script with zero errors
- [ ] `raw_text.txt` can be deleted after validation passes
