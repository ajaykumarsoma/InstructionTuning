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
    ("She gave an incredible speech that inspired everyone.", "Positive"),
    ("The holiday was ruined by constant rain and delays.", "Negative"),
    ("The report was submitted before the deadline.", "Neutral"),
    ("The concert was breathtaking from start to finish.", "Positive"),
    ("The app crashes every time I try to open it.", "Negative"),
    ("The train arrived three minutes late.", "Neutral"),
    ("Their customer support was exceptionally helpful.", "Positive"),
    ("The new policy has made everything far more complicated.", "Negative"),
    ("The office closes at five on Fridays.", "Neutral"),
    ("The renovation transformed the space beautifully.", "Positive"),
    ("I was deeply disappointed by the ending of the series.", "Negative"),
    ("The store is located on the high street.", "Neutral"),
    ("The coach's feedback was motivating and precise.", "Positive"),
    ("The repairs were done badly and need to be redone.", "Negative"),
    ("The committee met on Tuesday to review the proposals.", "Neutral"),
    ("She handled the difficult situation with remarkable grace.", "Positive"),
    ("The noise from the construction was unbearable.", "Negative"),
    ("The invoice was sent to the accounts department.", "Neutral"),
    ("The documentary was eye-opening and beautifully shot.", "Positive"),
    ("The update removed several features I used daily.", "Negative"),
    ("The meeting room is on the second floor.", "Neutral"),
  ],
  "qa": [
    ("What is the capital of France?", "Paris"),
    ("What is the chemical symbol for gold?", "Au"),
    ("Who wrote Hamlet?", "Shakespeare"),
    ("What is the largest planet in the solar system?", "Jupiter"),
    ("What is the currency of Japan?", "Yen"),
    ("What is the capital of Japan?", "Tokyo"),
    ("What is the chemical symbol for water?", "H2O"),
    ("Who painted the Mona Lisa?", "Leonardo"),
    ("What is the closest planet to the Sun?", "Mercury"),
    ("What is the currency of the United Kingdom?", "Pound"),
    ("What is the capital of Germany?", "Berlin"),
    ("What is the boiling point of water in Celsius?", "100"),
    ("Who wrote Romeo and Juliet?", "Shakespeare"),
    ("What is the largest ocean?", "Pacific"),
    ("What is the capital of Italy?", "Rome"),
    ("What element does Fe represent?", "Iron"),
    ("What is the square root of 144?", "12"),
    ("Who invented the telephone?", "Bell"),
    ("What is the capital of Spain?", "Madrid"),
    ("What gas do plants absorb from the atmosphere?", "CO2"),
    ("What is the capital of Australia?", "Canberra"),
    ("What is the chemical symbol for sodium?", "Na"),
    ("Who discovered penicillin?", "Fleming"),
    ("What is the longest river in the world?", "Nile"),
    ("What is the capital of Canada?", "Ottawa"),
    ("What is the atomic number of hydrogen?", "1"),
    ("Who wrote 1984?", "Orwell"),
    ("What is the fastest land animal?", "Cheetah"),
    ("What is the capital of Brazil?", "Brasilia"),
    ("What is the speed of light in km/s approximately?", "300000"),
  ],
  "reformat": [
    ("Convert to a numbered list: apples, oranges, bananas", "1. Apples\n2. Oranges\n3. Bananas"),
    ("Convert to a numbered list: cats, dogs, rabbits", "1. Cats\n2. Dogs\n3. Rabbits"),
    ("Convert to a numbered list: red, green, blue", "1. Red\n2. Green\n3. Blue"),
    ("Convert to a numbered list: Paris, London, Tokyo", "1. Paris\n2. London\n3. Tokyo"),
    ("Convert to a numbered list: running, swimming, cycling", "1. Running\n2. Swimming\n3. Cycling"),
    ("Convert to a numbered list: Monday, Wednesday, Friday", "1. Monday\n2. Wednesday\n3. Friday"),
    ("Convert to a numbered list: salt, pepper, oregano", "1. Salt\n2. Pepper\n3. Oregano"),
    ("Convert to a numbered list: Python, Java, C++", "1. Python\n2. Java\n3. C++"),
    ("Convert to a numbered list: trumpet, violin, piano", "1. Trumpet\n2. Violin\n3. Piano"),
    ("Convert to a numbered list: bronze, silver, gold", "1. Bronze\n2. Silver\n3. Gold"),
    ("Convert to a numbered list: north, south, east, west", "1. North\n2. South\n3. East\n4. West"),
    ("Convert to a numbered list: bread, butter, jam", "1. Bread\n2. Butter\n3. Jam"),
    ("Convert to a numbered list: Earth, Mars, Jupiter", "1. Earth\n2. Mars\n3. Jupiter"),
    ("Convert to a numbered list: comedy, drama, thriller", "1. Comedy\n2. Drama\n3. Thriller"),
    ("Convert to a numbered list: oak, pine, birch", "1. Oak\n2. Pine\n3. Birch"),
    ("Convert to a numbered list: login, search, checkout", "1. Login\n2. Search\n3. Checkout"),
    ("Convert to a numbered list: spring, summer, autumn, winter", "1. Spring\n2. Summer\n3. Autumn\n4. Winter"),
    ("Convert to a numbered list: milk, eggs, flour", "1. Milk\n2. Eggs\n3. Flour"),
    ("Convert to a numbered list: neurons, synapses, axons", "1. Neurons\n2. Synapses\n3. Axons"),
    ("Convert to a numbered list: guitar, bass, drums", "1. Guitar\n2. Bass\n3. Drums"),
    ("Convert to a numbered list: calcium, iron, zinc", "1. Calcium\n2. Iron\n3. Zinc"),
    ("Convert to a numbered list: input, process, output", "1. Input\n2. Process\n3. Output"),
    ("Convert to a numbered list: protons, neutrons, electrons", "1. Protons\n2. Neutrons\n3. Electrons"),
    ("Convert to a numbered list: thesis, antithesis, synthesis", "1. Thesis\n2. Antithesis\n3. Synthesis"),
    ("Convert to a numbered list: read, write, execute", "1. Read\n2. Write\n3. Execute"),
    ("Convert to a numbered list: soprano, alto, tenor, bass", "1. Soprano\n2. Alto\n3. Tenor\n4. Bass"),
    ("Convert to a numbered list: atom, molecule, compound", "1. Atom\n2. Molecule\n3. Compound"),
    ("Convert to a numbered list: seed, sprout, plant, flower", "1. Seed\n2. Sprout\n3. Plant\n4. Flower"),
    ("Convert to a numbered list: draft, review, publish", "1. Draft\n2. Review\n3. Publish"),
    ("Convert to a numbered list: observe, hypothesise, test", "1. Observe\n2. Hypothesise\n3. Test"),
  ],
  "complete": [
    ("The best way to learn a new skill is to", "practise it consistently every day."),
    ("A healthy diet should include plenty of", "fruits, vegetables, and whole grains."),
    ("Before starting any exercise programme, you should", "consult a qualified medical professional."),
    ("The key to a successful presentation is", "clear structure and confident delivery."),
    ("To improve your writing, it helps to", "read widely and write regularly."),
    ("When debugging code, the first step is to", "reproduce the error reliably."),
    ("A good night's sleep is essential for", "cognitive performance and physical recovery."),
    ("To stay motivated on a long project, try to", "break it into smaller achievable milestones."),
    ("When meeting someone for the first time, it is polite to", "introduce yourself clearly and listen attentively."),
    ("The most effective way to manage stress is to", "identify the source and address it directly."),
    ("Before submitting any document, always remember to", "proofread carefully for errors."),
    ("To make a good first impression in an interview, you should", "arrive on time and prepare thoroughly."),
    ("The purpose of a literature review is to", "summarise and evaluate existing research on a topic."),
    ("When planning a journey, the first thing to consider is", "the most efficient and safe route."),
    ("To build strong relationships at work, it is important to", "communicate openly and show respect."),
    ("A thesis statement should clearly", "express the main argument of the essay."),
    ("The best approach to conflict resolution is to", "listen to all parties before responding."),
    ("To protect personal data online, users should", "use strong unique passwords and enable two-factor authentication."),
    ("When giving feedback, it is more effective to", "be specific, constructive, and respectful."),
    ("The role of the introduction in an essay is to", "engage the reader and state the main argument."),
    ("A scientific hypothesis must be", "testable and falsifiable by experiment."),
    ("Before making a major financial decision, you should", "seek independent professional advice."),
    ("To improve team collaboration, leaders should", "encourage open communication and shared goals."),
    ("The main advantage of renewable energy is that it", "produces no greenhouse gas emissions during generation."),
    ("A well-structured argument should include", "a clear claim, evidence, and logical reasoning."),
    ("To learn a new language effectively, immersion in", "real conversations and authentic materials is essential."),
    ("The purpose of peer review is to", "ensure the quality and validity of published research."),
    ("To reduce carbon emissions, individuals can", "use public transport, reduce meat consumption, and save energy."),
    ("When choosing a research method, consider whether", "the approach matches the question being asked."),
    ("The difference between a summary and a paraphrase is that", "a summary is shorter while a paraphrase retains the length."),
  ],
}

TYPES = list(DATA.keys())

# Split 25 train / 5 val per type
TRAIN_DATA, VAL_DATA = [], []
for t in TYPES:
    items = DATA[t]
    for instr, resp in items[:25]:
        TRAIN_DATA.append(TEMPLATE.format(instruction=instr, response=resp))
    for instr, resp in items[25:]:
        VAL_DATA.append((t, instr, resp))

np.random.shuffle(TRAIN_DATA)

# ── LoRA (same implementation as LoRA project) ────────────────────────────────
class LoRALayer(nn.Module):
    def __init__(self, layer, rank, alpha):
        super().__init__()
        self.layer = layer
        for p in self.layer.parameters():
            p.requires_grad = False
        if isinstance(layer, Conv1D):
            d_in, d_out = layer.weight.shape
        else:
            d_out, d_in = layer.weight.shape
        self.scale  = alpha / rank
        self.lora_A = nn.Parameter(torch.empty(d_in, rank))
        self.lora_B = nn.Parameter(torch.zeros(rank, d_out))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        return self.layer(x) + (x @ self.lora_A @ self.lora_B) * self.scale

def apply_lora(model, rank, alpha):
    for blk in model.transformer.h:
        attn = blk.attn
        attn.c_attn = LoRALayer(attn.c_attn, rank, alpha)
        attn.c_proj = LoRALayer(attn.c_proj, rank, alpha)
    for p in model.parameters():
        if not isinstance(p, nn.Parameter) or p.requires_grad:
            pass
    # Ensure only LoRA params are trainable
    for name, p in model.named_parameters():
        if "lora_A" not in name and "lora_B" not in name:
            p.requires_grad = False
        else:
            p.requires_grad = True

# ── Load model + tokeniser ────────────────────────────────────────────────────
print("=" * 58)
print("Instruction Tuning — GPT-2 + LoRA on Alpaca-style Data")
print("=" * 58)
print(f"\n  Train examples : {len(TRAIN_DATA)}")
print(f"  Val examples   : {len(VAL_DATA)}")
print(f"  Types          : {TYPES}")
print(f"  LoRA rank      : {LORA_RANK}  alpha={LORA_ALPHA}")
print(f"  Steps          : {TRAIN_STEPS}")

print("\nLoading GPT-2 Small...")
tokeniser = GPT2Tokenizer.from_pretrained("gpt2")
tokeniser.pad_token = tokeniser.eos_token
_base = GPT2LMHeadModel.from_pretrained("gpt2")
_base.eval()

def tokenise(text, max_len=128):
    return tokeniser(text, return_tensors="pt", truncation=True,
                     max_length=max_len, padding="max_length")

# ── Evaluation helpers ────────────────────────────────────────────────────────
def generate_response(model, instruction, max_new=MAX_NEW):
    prompt = PROMPT_ONLY.format(instruction=instruction)
    inp = tokeniser(prompt, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(
            **inp, max_new_tokens=max_new,
            do_sample=False, pad_token_id=tokeniser.eos_token_id)
    full = tokeniser.decode(out[0], skip_special_tokens=True)
    # Extract what comes after "### Response:"
    marker = "### Response:\n"
    idx    = full.rfind(marker)
    return full[idx + len(marker):].strip() if idx >= 0 else full.strip()

def evaluate(model, verbose=False):
    """Returns template_compliance, type_accuracy dict."""
    model.eval()
    compliant, correct_by_type = 0, {t: [] for t in TYPES}
