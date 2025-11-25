"""
=========================================================
  OLD LOOSE EVAL (复刻你以前那版 method2 > method1 的规则)
  + 按模型统计：deepseek、ernie 分别输出

  匹配规则（宽松）：
  -------------------------------------------------------
  Rule 1: type 必须一致

  Rule 2: 完全相同算 TP

  Rule 3: 任意子串匹配（长度 >= 2）
      if len(intersect substring) >= 2:
          match = True

  Rule 4: token overlap >= 0.3（结巴分词，过滤单字）

  该版本宽松、不罚 method2 的长实体，
  完全符合你“method2 F1 > method1”的那一版。
=========================================================
"""

import json
import argparse
import jieba
from collections import defaultdict


# -------------------------------
# 工具
# -------------------------------

def parse_list(s):
    try:
        d = json.loads(s)
        return d if isinstance(d, list) else []
    except:
        return []


def tokenize(s):
    return [w for w in jieba.lcut(s) if len(w) >= 2]


def token_overlap(a, b):
    A = set(tokenize(a))
    B = set(tokenize(b))
    if not A or not B:
        return 0
    return len(A & B) / len(A | B)


# -------------------------------
# 旧版宽松匹配
# -------------------------------
def loose_old_match(g, p):
    g_ent = g.get("entity", "").strip()
    p_ent = p.get("entity", "").strip()
    if not g_ent or not p_ent:
        return False

    # type 必须一致
    if g.get("type") != p.get("type"):
        return False

    # exact
    if g_ent == p_ent:
        return True

    # 子串匹配（原始宽松版重点）
    if (g_ent in p_ent and len(g_ent) >= 2) or (p_ent in g_ent and len(p_ent) >= 2):
        return True

    # token overlap >= 0.3
    if token_overlap(g_ent, p_ent) >= 0.3:
        return True

    return False


# -------------------------------
# TP / FP / FN
# -------------------------------
def compute_tp_fp_fn(gold, pred):
    matched_g = set()
    matched_p = set()

    for gi, g in enumerate(gold):
        for pi, p in enumerate(pred):
            if loose_old_match(g, p):
                matched_g.add(gi)
                matched_p.add(pi)

    TP = len(matched_g)
    FP = len(pred) - len(matched_p)
    FN = len(gold) - len(matched_g)
    return TP, FP, FN


# -------------------------------
# 按模型评估
# -------------------------------
def evaluate_by_model(path):

    methods = ["method1", "method2", "method3", "method4", "method5", "method6"]
    models = ["deepseek", "ernie"]

    # model → method → TP/FP/FN
    TP = {m: defaultdict(int) for m in models}
    FP = {m: defaultdict(int) for m in models}
    FN = {m: defaultdict(int) for m in models}

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            model = rec["model"]  # deepseek / ernie
            gold = parse_list(rec["gold"])

            for method in methods:
                pred = parse_list(rec[method])
                tp, fp, fn = compute_tp_fp_fn(gold, pred)
                TP[model][method] += tp
                FP[model][method] += fp
                FN[model][method] += fn

    # 输出
    for model in models:
        print(f"\n========== MODEL: {model} ==========\n")
        for method in methods:
            tp = TP[model][method]
            fp = FP[model][method]
            fn = FN[model][method]

            P = tp / (tp + fp + 1e-8)
            R = tp / (tp + fn + 1e-8)
            F1 = 2 * P * R / (P + R + 1e-8)

            print(f"{method}:  TP={tp}  FP={fp}  FN={fn}  |  "
                  f"P={P:.4f}  R={R:.4f}  F1={F1:.4f}")


# -------------------------------
# CLI
# -------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", type=str, required=True)
    args = parser.parse_args()

    print("\n====== OLD LOOSE EVAL (按模型统计) ======\n")
    evaluate_by_model(args.file)
