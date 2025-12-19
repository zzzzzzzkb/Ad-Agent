import json
from pathlib import Path
import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)


BASE_MODEL_DIR = Path("data/internlm2-1_8b")
TRAIN_FILE = Path("data/finetune/train.json")
OUTPUT_DIR = Path("outputs/lora_ad_writer")


def format_example(example: dict) -> str:
    instruction = example.get("instruction", "")
    inp = example.get("input", "")
    out = example.get("output", "")
    return f"指令: {instruction}\n输入:\n{inp}\n输出:\n{out}"


def build_tokenizer_and_model():
    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL_DIR,
        trust_remote_code=True,
        use_fast=False,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_DIR,
        trust_remote_code=True,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        low_cpu_mem_usage=True,
    )

    # LoRA config；target_modules 需根据实际模型结构适当调整
    lora_config = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules="all-linear",
    )

    model = get_peft_model(model, lora_config)

    if torch.cuda.is_available():
        model = model.to("cuda")
    return tokenizer, model


def main():
    assert TRAIN_FILE.exists(), f"Train file not found: {TRAIN_FILE}"

    tokenizer, model = build_tokenizer_and_model()

    dataset = load_dataset("json", data_files=str(TRAIN_FILE))
    train_ds = dataset["train"]

    def tokenize_fn(ex):
        text = format_example(ex)
        tokens = tokenizer(
            text,
            max_length=512,
            truncation=True,
            padding="max_length",
        )
        tokens["labels"] = tokens["input_ids"].copy()
        return tokens

    tokenized = train_ds.map(tokenize_fn, remove_columns=train_ds.column_names)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(OUTPUT_DIR),
        per_device_train_batch_size=2,
        num_train_epochs=3,
        learning_rate=1e-4,
        logging_steps=5,
        save_steps=50,
        save_total_limit=2,
        bf16=False,
        gradient_accumulation_steps=1,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        report_to=[],
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized,
    )

    trainer.train()
    model.save_pretrained(str(OUTPUT_DIR))


if __name__ == "__main__":
    main()
