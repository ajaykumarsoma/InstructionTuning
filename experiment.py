"""
Instruction Tuning — Teaching GPT-2 to Follow the Alpaca Template
==================================================================
Fine-tunes GPT-2 Small on 120 curated instruction-response pairs using LoRA
(to keep training fast), then evaluates whether the model has learned to:
  1. Follow the ### Instruction / ### Response template
  2. Produce correct answers for verifiable tasks (sentiment, Q&A)
  3. Generate shorter, more direct responses instead of free-form continuation

Honest expectations for GPT-2 Small:
  GPT-2 was not trained with any instruction-following objective. At this
  scale and with 200 training steps, it can learn the TEMPLATE (format
  compliance) but not genuine instruction-following (that requires RLHF,
  much more data, and larger models). This experiment is designed to measure
  exactly how far template learning gets you — and where it breaks down.
  The finding motivates why InstructGPT / ChatGPT needed RLHF on top of SFT.

Dataset: 120 examples across 4 instruction types (30 each)
  - Sentiment: classify as Positive / Negative / Neutral
  - QA:        factual fill-in-the-blank (single-word answers)
  - Reformat:  convert comma list → numbered list
  - Complete:  finish a sentence in the same register

Fine-tuning: LoRA r=8 on c_attn + c_proj, 200 steps, AdamW lr=3e-4
Eval:        template compliance rate + exact-match accuracy on 20 held-out items

Hardware: CPU only. ~5 minutes.
"""
import os, math, copy
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from transformers.pytorch_utils import Conv1D

DEVICE      = torch.device("cpu")
SEED        = 42
torch.manual_seed(SEED); np.random.seed(SEED)
PLOTS_DIR   = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

LORA_RANK   = 8
LORA_ALPHA  = 16
TRAIN_STEPS = 200
BATCH       = 4
LR          = 3e-4
MAX_NEW     = 30    # tokens to generate during eval
TEMPLATE    = "### Instruction:\n{instruction}\n\n### Response:\n{response}"
PROMPT_ONLY = "### Instruction:\n{instruction}\n\n### Response:\n"

# ── Dataset ───────────────────────────────────────────────────────────────────
DATA = {
  "sentiment": [
    ("The film was absolutely brilliant and moving.", "Positive"),
    ("I hated every minute of this tedious film.", "Negative"),
    ("The product arrived on time and worked fine.", "Neutral"),
    ("What a stunning performance by the lead actor.", "Positive"),
    ("The food was cold and the service was terrible.", "Negative"),
    ("The package was delivered as expected.", "Neutral"),
    ("This is the best book I have read in years.", "Positive"),
    ("The lecture was dull and impossible to follow.", "Negative"),
    ("The meeting lasted about forty minutes.", "Neutral"),
