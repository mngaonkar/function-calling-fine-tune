# train_fc_tinyllama.py
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
from trl import SFTTrainer
from peft import LoraConfig
import transformers, torch
from datetime import datetime, date, time

MODEL_ID = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"  # example; use your exact tag

tok = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)
tok.pad_token = tok.eos_token

def _default_json(o):
    if isinstance(o, (datetime, date, time)):
        return o.isoformat()
    # If you *really* want to be permissive, you could return str(o) here.
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")

def format_example(ex):
    return (
        "<|system|>\n" + ex["system"].strip() + "\n"
        "<|tools|>\n" + json.dumps(ex["tools"], ensure_ascii=False) + "\n"
        "<|user|>\n" + ex["user"].strip() + "\n"
        "<|assistant|>\n" + json.dumps(ex["target_json"], ensure_ascii=False, default=_default_json) + "\n"
    )

import json
def map_fn(e):
    e["text"] = format_example(e)
    return e

ds = load_dataset("json", data_files={"train":"data/train.jsonl","eval":"data/val.jsonl"})
ds = ds.map(map_fn, remove_columns=ds["train"].column_names)

bnb_config = transformers.BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, quantization_config=bnb_config, device_map="auto"
)
config = AutoConfig.from_pretrained(MODEL_ID)

peft_config = LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05,
    target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]
)

trainer = SFTTrainer(
    model=model,
    train_dataset=ds["train"],
    eval_dataset=ds["eval"],
    peft_config=peft_config,
    args=transformers.TrainingArguments(
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        num_train_epochs=1.5,
        bf16=True,
        logging_steps=50,
        eval_strategy="steps",
        eval_steps=500,
        save_steps=500,
        output_dir="out-fc-tinyllama",
        report_to="none"
    ),
)

trainer.train()
trainer.save_model("out-fc-tinyllama-merged")      # merges LoRA into base
config.save_pretrained("out-fc-tinyllama-merged")
tok.save_pretrained("out-fc-tinyllama-merged")
