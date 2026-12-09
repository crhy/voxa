#!/usr/bin/env bash
# vx18: fine-tune a small router for Voxa with Unsloth LoRA. NOT RUN by the task:
# it needs the GPU, and Claude runs it with Strata stopped (crhy/spaced-0.8b
# plan.md Stage 2: "Needs the graphics card, so it runs when Strata is not
# loaded" - and the fleet itself runs on the Strata server).
#
#   usage: tools/router_train.sh [0.8b|2b]      # default: both
#
# Hyper-parameters come from the video rhY watched (LoRA r16/alpha32, 1 epoch,
# batch 16 lifted 20.4% -> 69.8% on 5,000 labelled rows), plus the dropout/lr
# the same video quoted. Data: data/router/train.jsonl (chat format), built by
# tools/router_make_dataset.py; eval.jsonl is never trained on.
#
# After training, follow spaced-0.8b plan.md Stage 2 conventions: merge the
# adapter into the full-precision base, convert to GGUF, quantise Q8_0 and
# Q4_K_M, and score both with tools/router_eval.py before anything ships.
set -euo pipefail

BASES=("Qwen/Qwen3.5-0.8B" "Qwen/Qwen3.5-2B")
OUT_ROOT="/media/rhy/data/voxa-router"
TRAIN_FILE="$(dirname "$0")/../data/router/train.jsonl"
BATCH=16
EPOCHS=1
LR=2e-4
WARMUP=0.05
LORA_R=16
LORA_ALPHA=32
LORA_DROPOUT=0.05

pick=("${BASES[@]}")
if [[ "${1:-}" == "0.8b" ]]; then pick=("Qwen/Qwen3.5-0.8B"); fi
if [[ "${1:-}" == "2b" ]]; then pick=("Qwen/Qwen3.5-2B"); fi

mkdir -p "$OUT_ROOT"
python3 - "$(echo "${pick[@]}")" <<'PY'
import json, sys
from pathlib import Path

from unsloth import FastLanguageModel
from trl import SFTTrainer, SFTConfig

bases = sys.argv[1].split()
train_file = Path("data/router/train.jsonl")
rows = [json.loads(line) for line in train_file.read_text(encoding="utf-8").splitlines()]
# strip the source/relabelled bookkeeping: Unsloth trains on the messages only
rows = [{"messages": r["messages"]} for r in rows]

for base in bases:
    name = base.rsplit("/", 1)[-1]
    out = f"/media/rhy/data/voxa-router/{name}-lora"
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=base, max_seq_length=1024, load_in_4bit=False, full_precision=True
    )
    # spaced-0.8b plan.md Stage 2: LoRA over all attention AND MLP projections
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth",
        random_state=20261204,
    )
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=rows,
        dataset_text_field=None,
        sft_config=SFTConfig(
            output_dir=out,
            num_train_epochs=1,
            per_device_train_batch_size=16,
            gradient_accumulation_steps=1,
            learning_rate=2e-4,
            warmup_ratio=0.05,
            optim="adamw_torch_8bit",
            logging_steps=10,
            save_strategy="epoch",
            seed=20261204,
        ),
    )
    trainer.train()
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    print(f"saved LoRA adapter for {base} -> {out}")
PY

# Not run automatically (GPU + time): merge and quantise once the adapter scores
# well on data/router/eval.jsonl. See the header comment for the GGUF chain.
