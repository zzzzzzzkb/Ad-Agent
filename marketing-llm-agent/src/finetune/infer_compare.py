from pathlib import Path
from typing import List, Dict

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


BASE_MODEL_DIR = Path("data/internlm2-1_8b")
LORA_DIR = Path("outputs/lora_ad_writer")
RESULT_BEFORE = Path("outputs/eval_before.jsonl")
RESULT_AFTER = Path("outputs/eval_after.jsonl")


TEST_CASES: List[Dict[str, str]] = [
    {
        "id": "case_1",
        "ad_slot": "抖音信息流，15秒竖屏短视频",
        "persona": "一二线城市25-35岁职场女性，关注护肤、颜值和效率",
        "product": "抗初老精华液",
    },
    {
        "id": "case_2",
        "ad_slot": "小红书信息流图文",
        "persona": "新手妈妈，关注宝宝健康、安全成分",
        "product": "婴儿肌肤专用洗衣液",
    },
    {
        "id": "case_3",
        "ad_slot": "微信朋友圈原生广告",
        "persona": "中小商家老板，关心拉新、复购和投放效果",
        "product": "本地商家数字营销SaaS工具",
    },
    {
        "id": "case_4",
        "ad_slot": "B站前贴片视频广告，10秒",
        "persona": "在校大学生，喜欢二次元和游戏，预算有限",
        "product": "轻薄长续航学生党笔记本电脑",
    },
    {
        "id": "case_5",
        "ad_slot": "小红书种草笔记合作",
        "persona": "年轻职场人，喜欢咖啡、在意生活仪式感",
        "product": "家用胶囊咖啡机",
    },
]


def build_prompt(ad_slot: str, persona: str, product: str) -> str:
    instruction = (
        "根据广告位信息和目标人群画像，生成一段中文广告文案，"
        "语气贴近电商广告，简洁有力度。"
    )
    inp = f"【广告位】{ad_slot}\n【人群画像】{persona}\n【产品】{product}"
    return f"指令: {instruction}\n输入:\n{inp}\n输出:\n"


def load_base(tokenizer_only: bool = False):
    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL_DIR,
        trust_remote_code=True,
        use_fast=False,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    if tokenizer_only:
        return tokenizer, None

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_DIR,
        trust_remote_code=True,
        device_map="auto",
    )
    model.eval()
    return tokenizer, model


@torch.no_grad()
def generate_one(model, tokenizer, prompt: str, max_new_tokens: int = 128) -> str:
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        top_p=0.9,
        temperature=0.8,
        eos_token_id=tokenizer.eos_token_id,
    )
    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    if "输出:" in text:
        text = text.split("输出:", 1)[-1].strip()
    return text


def run_before():
    RESULT_BEFORE.parent.mkdir(parents=True, exist_ok=True)
    tokenizer, base_model = load_base()
    with RESULT_BEFORE.open("w", encoding="utf-8") as f:
        for case in TEST_CASES:
            prompt = build_prompt(case["ad_slot"], case["persona"], case["product"])
            answer = generate_one(base_model, tokenizer, prompt)
            record = {"id": case["id"], "prompt": prompt, "output": answer}
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def run_after():
    from peft import PeftModel

    assert LORA_DIR.exists(), f"LoRA dir not found: {LORA_DIR}"
    RESULT_AFTER.parent.mkdir(parents=True, exist_ok=True)

    tokenizer, base_model = load_base()
    lora_model = PeftModel.from_pretrained(base_model, LORA_DIR)
    lora_model.eval()

    with RESULT_AFTER.open("w", encoding="utf-8") as f:
        for case in TEST_CASES:
            prompt = build_prompt(case["ad_slot"], case["persona"], case["product"])
            answer = generate_one(lora_model, tokenizer, prompt)
            record = {"id": case["id"], "prompt": prompt, "output": answer}
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["before", "after", "both"], default="both")
    args = parser.parse_args()

    if args.stage in {"before", "both"}:
        run_before()
    if args.stage in {"after", "both"}:
        run_after()
