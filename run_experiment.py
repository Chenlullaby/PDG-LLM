# run_experiment_5methods.py
from dotenv import load_dotenv
load_dotenv()

import os
import json
import pandas as pd
from llm_client import LLMClient
from ner_methods import (
    run_method_1,
    run_method_2,
    run_method_3,
    run_method_4,
    run_method_5,
)

# ============ 加载数据集（CSV）===========
df = pd.read_csv("data/agri_realstyle_800.csv")  # 农业实体数据集

# ============ 加载 prompt 文件 ============
def load_prompt(path):
    with open(path, "r", encoding="utf8") as f:
        return f.read()

p1 = load_prompt("prompts/method1.txt")
p2_span = load_prompt("prompts/method2_span.txt")
p2_type = load_prompt("prompts/method2_type.txt")

# 新增：分别给 m1、m2 校验用的提示词
p3_m1_verify = load_prompt("prompts/method3_verify_m1.txt")
p4_m2_verify = load_prompt("prompts/method4_verify_m2.txt")

p5_fusion = load_prompt("prompts/method5_fusion.txt")

# ============ 创建模型实例 ============
models = {
    "deepseek": LLMClient("deepseek"),
    "ernie": LLMClient("ernie"),
}

# ============ 输出 JSONL 文件路径 ============
output_file = "experiment_results_5methods.jsonl"
if not os.path.exists(output_file):
    open(output_file, "w", encoding="utf-8").close()

# ============ 断点续跑：记录上次跑到哪一条 ============
progress_file = "last_index_5methods.txt"
if os.path.exists(progress_file):
    with open(progress_file, "r", encoding="utf-8") as f:
        start_index = int(f.read().strip())
else:
    start_index = 0

# ============ 主循环 ============
for idx in range(start_index, len(df)):
    row = df.iloc[idx]
    text = row["text"]
    gold = row["entities"]

    print(f"[{idx+1}/{len(df)}] running...")

    for model_name, client in models.items():
        # 1) 直接抽取
        out1 = run_method_1(text, client, p1)

        # 2) span→type
        out2 = run_method_2(text, client, p2_span, p2_type)

        # 3) 校验 method1
        out3 = run_method_3(text, client, p3_m1_verify, out1)

        # 4) 校验 method2
        out4 = run_method_4(text, client, p4_m2_verify, out2)

        # 5) 融合 3 & 4
        out5 = run_method_5(text, client, out1, out3, out4, p5_fusion)


        record = {
            "id": int(row["id"]),
            "model": model_name,
            "text": text,
            "method1": out1,
            "method2": out2,
            "method3": out3,
            "method4": out4,
            "method5": out5,
            "gold": gold,
        }

        # 写入 JSONL 每一条
        with open(output_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    # 更新断点
    with open(progress_file, "w", encoding="utf-8") as f:
        f.write(str(idx + 1))

    if (idx + 1) % 10 == 0:
        print("✓ 已处理 10 条，实时保存中...")

print("DONE. 实验已完成。结果在 experiment_results_5methods.jsonl")
