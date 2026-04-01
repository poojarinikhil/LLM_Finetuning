# Inspira Enterprise — LLM Fine-tuning Project

## Project Goal
Fine-tune a small LLM (using Unsloth) to act as an AI assistant
for Inspira Enterprise (inspiraenterprise.com). The model should answer questions
about the company's background, services, clients, and provide support — trained
entirely on Inspira's own company data.

---

## ✅ What Has Been Completed

### Phase 1 — Dataset Generation (DONE)
- Extracted text from 2 large Inspira Enterprise PDF documents (50+ pages each)
- Converted all content into ChatML-style fine-tuning conversations
- Generated and validated a 1,008-conversation dataset across 4 categories

### Validated Dataset (inspira_dataset/)
| File | Rows | Status |
|---|---|---|
| company_info.jsonl | 252 | ✅ All valid |
| products_services.jsonl | 252 | ✅ All valid |
| technical_support_faqs.jsonl | 252 | ✅ All valid |
| clients.jsonl | 252 | ✅ All valid |
| **Total** | **1,008** | **✅ Ready** |

All 1,008 rows passed validation:
- Valid JSON on every row
- Correct ChatML structure (system + user + assistant roles)
- No assistant response under 20 words
- Zero invalid rows

---

## 📁 Current Project Structure

```
inspira-dataset/
├── CLAUDE.md                         ← You are here
├── pdfs/
│   ├── Inspira Overview 2.pdf              ← 
│   ├── Inspira Services.pdf              ← 
│   └── website_content.txt              ← 
├── scripts/
│   ├── extract_text.py               ← Phase 1 script (DONE, ignore)
│   ├── generate_dataset.py           ← Phase 1 script (DONE, ignore)
│   └── validate_dataset.py           ← Phase 1 script (DONE, ignore)
├── raw_text.txt                      ← Intermediate file (can delete)
└── inspira_dataset/
    ├── company_info.jsonl            ← 252 rows ✅
    ├── products_services.jsonl       ← 252 rows ✅
    ├── technical_support_faqs.jsonl  ← 252 rows ✅
    └── clients.jsonl                 ← 252 rows ✅
```

---

## 🎯 What We Are Doing Next — Phase 2: Fine-tuning

### Objective
Fine-tune a base LLM on the 1,008-conversation dataset using **Unsloth** on
**Google Colab** (free T4 GPU). The output will be a LoRA adapter that makes
the model behave as Inspira's AI assistant.

### Chosen Approach
- **Framework:** Unsloth (2x faster training, 50-80% less VRAM than standard HuggingFace)
- **Training method:** QLoRA (4-bit quantized LoRA — efficient, runs on free Colab GPU)
- **Platform:** Google Colab (free T4 GPU) or Colab Pro
- **Base model:** One of the following (to be decided based on GPU availability):
  - `unsloth/llama-3.1-8b-instruct` (recommended — best quality)
  - `unsloth/mistral-7b-instruct-v0.3` (good alternative)
  - `unsloth/Qwen2.5-7B-Instruct` (lightweight option)

### Dataset Format Used
ChatML format — each row in the .jsonl files looks like this:
```json
{
  "conversations": [
    {
      "role": "system",
      "content": "You are a knowledgeable and professional AI assistant for Inspira Enterprise (inspiraenterprise.com). You help users understand the company's background, services, clients, and answer any support or general questions. Always be helpful, concise, and accurate. Represent the Inspira brand with confidence and warmth. If you are unsure about something, direct the user to inspiraenterprise.com or suggest they contact the Inspira team directly."
    },
    {
      "role": "user",
      "content": "User question here"
    },
    {
      "role": "assistant",
      "content": "Assistant answer here"
    }
  ]
}
```

---

## 🔧 Phase 2 Task List

- [ ] Upload all 4 .jsonl files to Google Colab or HuggingFace Dataset
- [ ] Set up Unsloth fine-tuning notebook on Google Colab
- [ ] Merge all 4 .jsonl files into a single combined_dataset.jsonl for training
- [ ] Configure LoRA hyperparameters (r=16, lora_alpha=16, target_modules)
- [ ] Run training and monitor loss
- [ ] Test the fine-tuned model with sample Inspira questions
- [ ] Save and export the LoRA adapter
- [ ] (Optional) Push adapter to HuggingFace Hub

---

## 🧠 Key Technical Decisions Already Made

| Decision | Choice | Reason |
|---|---|---|
| Fine-tuning framework | Unsloth | 2x faster, less VRAM, free Colab compatible |
| Training method | QLoRA (4-bit) | Runs on free T4 GPU, efficient |
| Dataset format | ChatML | Best supported by Unsloth's SFTTrainer |
| Dataset size | 1,008 conversations | Good quality for domain-specific fine-tuning |
| Categories | 4 (company, products, support, clients) | Covers all Inspira content areas |
| Language | English | PDFs were in English |

---

## 📋 Unsloth Fine-tuning — Key Code Reference

### Install
```python
%%capture
!pip install unsloth
!pip install --upgrade --no-cache-dir "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
```

### Load Model
```python
from unsloth import FastLanguageModel

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = "unsloth/llama-3.1-8b-instruct",
    max_seq_length = 2048,
    dtype = None,
    load_in_4bit = True,
)
```

### Add LoRA Adapters
```python
model = FastLanguageModel.get_peft_model(
    model,
    r = 16,
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj"],
    lora_alpha = 16,
    lora_dropout = 0,
    bias = "none",
    use_gradient_checkpointing = "unsloth",
    random_state = 42,
)
```

### Load Dataset
```python
from datasets import load_dataset

dataset = load_dataset("json", data_files={
    "train": [
        "inspira_dataset/company_info.jsonl",
        "inspira_dataset/products_services.jsonl",
        "inspira_dataset/technical_support_faqs.jsonl",
        "inspira_dataset/clients.jsonl",
    ]
})
```

### Training
```python
from trl import SFTTrainer
from transformers import TrainingArguments
import torch

trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    train_dataset = dataset["train"],
    dataset_text_field = "conversations",
    max_seq_length = 2048,
    args = TrainingArguments(
        per_device_train_batch_size = 2,
        gradient_accumulation_steps = 4,
        warmup_steps = 5,
        max_steps = 60,
        learning_rate = 2e-4,
        fp16 = not torch.cuda.is_bf16_supported(),
        bf16 = torch.cuda.is_bf16_supported(),
        logging_steps = 1,
        output_dir = "outputs",
        optim = "adamw_8bit",
        seed = 42,
    ),
)
trainer.train()
```

---

## 💡 Important Notes for This New Device / Session

1. **Phase 1 is fully complete** — do not re-run any Phase 1 scripts
2. **Dataset is validated** — do not modify the .jsonl files
3. **Primary goal now** is writing and running the Unsloth Colab notebook
4. The system prompt used in training every conversation is:
   > *"You are a knowledgeable and professional AI assistant for Inspira Enterprise (inspiraenterprise.com)..."*
5. Keep the 4 .jsonl files separate when uploading to HuggingFace (easier to debug per category if model underperforms)
6. Target metric: training loss should decrease steadily and settle below 1.0
7. After training, always test the model with at least 5 sample Inspira questions before saving

---

## 🚀 First Thing To Do — Tell Claude Code This

```
Read CLAUDE.md. Phase 1 (dataset generation) is fully complete.
We have 1,008 validated ChatML conversations across 4 .jsonl files
in the inspira_dataset/ folder. We are now starting Phase 2.
Help me write a complete Google Colab notebook to fine-tune an LLM
using Unsloth on this dataset. The notebook should handle: installing
dependencies, loading the model, loading and merging the 4 dataset
files, configuring LoRA, running training, testing the model, and
saving the adapter.
```
