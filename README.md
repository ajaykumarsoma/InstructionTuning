# InstructionTuning

**Fine-tuning GPT-2 Small with LoRA on 100 Alpaca-style instruction pairs shows exactly where template learning ends and genuine instruction-following begins: structured tasks gain 20–40% accuracy, but open-ended sentence completion stays at 0%.**

---

## Setup

- **Model:** GPT-2 Small (124M parameters), LoRA r=8 α=16 on all attention projections
- **Trainable params:** 442,368 (0.354% of total)
- **Dataset:** 120 curated instruction-response pairs across 4 types (30 per type)
- **Split:** 25 train / 5 val per type = 100 train, 20 val
- **Steps:** 200  (~2.5 minutes on M4 CPU)
- **Format:** Alpaca-style `### Instruction:\n...\n\n### Response:\n...`

**Instruction types:**

| Type | Example instruction | Expected response |
|---|---|---|
| Sentiment | "Classify the sentiment of: The film was brilliant." | "Positive" |
| QA | "What is the capital of France?" | "Paris" |
| Reformat | "Convert to a numbered list: cats, dogs, rabbits" | "1. Cats\n2. Dogs\n3. Rabbits" |
| Complete | "The best way to learn a new skill is to" | "practise it consistently every day." |

---

## Results

| Metric | Before fine-tuning | After fine-tuning | Δ |
|---|---|---|---|
| Template compliance | 95% | 90% | −5% |
| Sentiment accuracy | 0% | **40%** | +40% |
| Q&A accuracy | 0% | **20%** | +20% |
| Reformat accuracy | 0% | **40%** | +40% |
| Completion accuracy | 0% | **0%** | 0% |

---

## The Key Finding

**GPT-2 learns template mapping but not instruction-following.**

200 steps at 0.354% of parameters is enough for:
- **Structured classification** (sentiment, reformat): the model learns to produce short, labelled responses in the expected format. Sentiment jumps from 0% to 40% because labels like "Positive"/"Negative"/"Neutral" are short, consistent, and appear many times in training.
- **Simple Q&A**: 20% accuracy — the model sometimes produces the right single-word answer but often hallucinates related content.

It is *not* enough for:
- **Open-ended sentence completion**: 0% unchanged. These tasks require understanding the content of the instruction and producing a semantically appropriate continuation. GPT-2 at this scale doesn't have the capacity to generalise from 25 completion examples to new instructions.

**Why this matters:** this experiment shows why supervised fine-tuning (SFT) alone is insufficient for general instruction-following:
1. With enough training data, SFT produces template compliance and improved accuracy on seen task formats.
2. But generalisation to unseen or open-ended tasks requires reinforcement learning from human feedback (RLHF), which penalises plausible-but-wrong outputs that SFT cannot distinguish.
3. The quality of responses (factual accuracy, coherence) also requires scale — GPT-2 Small lacks the world knowledge needed for factual Q&A and complex reasoning.

The reformat task shows the clearest improvement because it has a mechanical structure that maps directly to the training examples: input tokens appear in the output in a predictable transformation.

---

## Generation Examples

**Reformat (improved):**
- Before: `"Convert to a numbered list: atom, molecule"` (truncated, no format)
- After: `"1. Atom\n2. Molecule\n3. Compound\n4. Complex..."` (correct format, continues too far)

**Q&A (partially improved):**
- Before: `"The atomic number of hydrogen is the number of atoms in a molecule..."` (hallucination)
- After: `"1\n\n2\n\n3..."` (correct first token, then over-generates)

**Completion (unchanged):**
- Before: `"The language learning process is a process of learning..."` (loops)
- After: `"Transitivity, Transitivity, Trans..."` (template corrupts the response)

---

## Plots

`plots/instruction_tuning.png` — three panels:
1. Training loss curve (drops from ~4.5 to ~0.4 over 200 steps)
2. Template compliance before/after (95% → 90%)
3. Per-type accuracy before/after (four grouped bars)

---

## Limitations

- **200 steps is a lower bound.** More steps (2000+) and more data (1000+ examples) would improve all task types. This is intentionally minimal to isolate the template-learning effect.
- **Gold-in-response metric is lenient.** A response containing "Positive" as part of "Positive feedback made..." counts as correct. True evaluation would require exact match or human rating.
- **No chain-of-thought or prompt engineering.** Modern instruction-tuned models use carefully designed system prompts and CoT. GPT-2's decoder can't use a system prompt.

---

## Connection to Portfolio

| Project | Relationship |
|---|---|
| **LoRA** | Same LoRALayer implementation; InstructionTuning shows LoRA applied to a task objective (instruction-following) rather than language modelling |
| **PlausibilityTrap** | Both demonstrate an honest null on a subset of tasks — here, sentence completion; generalised instruction-following is out of reach at this scale |
| **ActivationSteering** | Steering moves behaviour without gradient updates; instruction tuning uses gradient updates but still fails at open-ended tasks — different limitations |

---

## Reference

Wei et al. (2022). *Finetuned Language Models Are Zero-Shot Learners.* ICLR 2022. https://arxiv.org/abs/2109.01652  
Taori et al. (2023). *Alpaca: A Strong, Replicable Instruction-Following Model.* Stanford CRFM.
