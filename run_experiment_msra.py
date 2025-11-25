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
    run_method_6,
)

# ================================================
# API 调用统计
# ================================================
api_calls = {f"method{i}": 0 for i in range(1, 7)}
api_calls["total"] = 0


class CountLLMClient(LLMClient):
    def __init__(self, model_name, method_tag=None):
        super().__init__(model_name)
        self.method_tag = method_tag

    def ask(self, prompt):
        if self.method_tag:
            api_calls[self.method_tag] += 1
            api_calls["total"] += 1
        return super().ask(prompt)


# ================================================
# 数据集
# ================================================
df = pd.read_csv("data/msra_ner_2000.csv")


# ================================================
# 加载两个提示词
# ================================================
def load_prompt(path):
    with open(path, "r", encoding="utf8") as f:
        return f.read()

p_method1 = load_prompt("prompts/method1.txt")
p_cg = load_prompt("prompts/method2_cg.txt")


# ================================================
# 模型
# ================================================
models = {
    "deepseek": CountLLMClient("deepseek"),
    "ernie": CountLLMClient("ernie"),
}

# ================================================
# 输出文件 + 断点文件
# ================================================
output_file = "experiment_results_msra_final.jsonl"
progress_file = "experiment_progress_msra.txt"

# 如果结果文件不存在，先创建空文件
if not os.path.exists(output_file):
    open(output_file, "w", encoding="utf-8").close()

# 断点续跑：读取上次的位置
if os.path.exists(progress_file):
    with open(progress_file, "r", encoding="utf-8") as f:
        start_idx = int(f.read().strip())
else:
    start_idx = 0


print(f">>> 从文本索引 {start_idx} 开始继续运行（断点续跑） <<<")


# ================================================
# 主循环（带断点）
# ================================================
try:
    for idx in range(start_idx, len(df)):
        row = df.iloc[idx]
        text = row["text"]
        gold = row["entities"]

        print(f"[{idx+1}/{len(df)}] running...")

        for model_name, client in models.items():

            #### Method1 baseline ####
            client.method_tag = "method1"
            out1 = run_method_1(text, client, p_method1)

            #### Method2 ####
            client.method_tag = "method2"
            out2 = run_method_2(text, client, p_method1, p_cg)

            #### Method3 ####
            client.method_tag = "method3"
            out3 = run_method_3(text, client, p_method1, p_cg)

            #### Method4 ####
            client.method_tag = "method4"
            out4 = run_method_4(text, client, p_method1, p_cg)

            #### Method5 ####
            client.method_tag = "method5"
            out5 = run_method_5(text, client, p_method1, p_cg)

            #### Method6 ####
            client.method_tag = "method6"
            out6 = run_method_6(text, client, p_method1, p_cg)

            # 保存记录
            record = {
                "id": int(row["id"]) if "id" in df.columns else idx,
                "model": model_name,
                "text": text,
                "method1": out1,
                "method2": out2,
                "method3": out3,
                "method4": out4,
                "method5": out5,
                "method6": out6,
                "gold": gold,
            }

            with open(output_file, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")

        # 写断点
        with open(progress_file, "w", encoding="utf-8") as f:
            f.write(str(idx + 1))

except KeyboardInterrupt:
    print("\n>>> 实验已被手动中断，进度已经保存。安全退出。\n")
    exit(0)


# ================================================
# 输出 API 消耗
# ================================================
print("\n=== API CALL SUMMARY ===")
for i in range(1, 7):
    print(f"method{i}: {api_calls[f'method{i}']} calls")
print(f"TOTAL: {api_calls['total']} calls")
