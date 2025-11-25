#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
把 MSRA NER 的 BIO 标注文件，转成和农业 NER 一样的 CSV：
id, text, entities（JSON 字符串）
"""

import json
import os
import pandas as pd

# TODO: 按你本机实际路径改一下，建议用相对路径或 raw string
# 例如：r"D:\workproject\code\plant-disease-graphrag-web\test1\data\data_work\msra_ner_bio.txt"
INPUT_FILE = r"D:\workproject\code\plant-disease-graphrag-web\test1\data\data_work\msra_ner_bio.txt"

OUT_DIR = "data"
OUT_PATH = os.path.join(OUT_DIR, "msra_ner_2000.csv")


def bio_to_entities(tokens, tags):
    """
    从 BIO 标注抽实体：
    B-LOC / I-LOC / O
    返回： [{"entity": "...", "type": "LOC"}, ...]
    """
    entities = []
    cur_chars = []
    cur_type = None

    for ch, tag in zip(tokens, tags):
        if tag.startswith("B-"):
            # 收尾之前的实体
            if cur_chars:
                entities.append({"entity": "".join(cur_chars), "type": cur_type})
                cur_chars = []

            cur_type = tag[2:]
            cur_chars = [ch]

        elif tag.startswith("I-") and cur_chars:
            cur_chars.append(ch)

        else:
            # O 或其他，结束当前实体
            if cur_chars:
                entities.append({"entity": "".join(cur_chars), "type": cur_type})
                cur_chars = []
                cur_type = None

    if cur_chars:
        entities.append({"entity": "".join(cur_chars), "type": cur_type})

    return entities


def parse_msra_bio(path, max_sent=None):
    """
    读取 BIO 文件，每段空行分句。
    返回：[(chars, tags), ...]
    """
    sentences = []
    chars, tags = [], []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                if chars:
                    sentences.append((chars, tags))
                    chars, tags = [], []
                    if max_sent is not None and len(sentences) >= max_sent:
                        break
                continue

            parts = line.split()
            if len(parts) != 2:
                continue
            ch, tag = parts
            chars.append(ch)
            tags.append(tag)

    if chars and (max_sent is None or len(sentences) < max_sent):
        sentences.append((chars, tags))

    return sentences


def convert_msra():
    os.makedirs(OUT_DIR, exist_ok=True)

    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(f"找不到输入文件：{INPUT_FILE}")

    # 这里取前 2000 句，你可以调大
    sents = parse_msra_bio(INPUT_FILE, max_sent=2000)
    print(f"读取到 {len(sents)} 条句子")

    rows = []
    for i, (chars, tags) in enumerate(sents):
        text = "".join(chars)
        ents = bio_to_entities(chars, tags)
        rows.append({
            "id": i,
            "text": text,
            "entities": json.dumps(ents, ensure_ascii=False)
        })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_PATH, index=False, encoding="utf-8-sig")
    print(f"已保存到 {OUT_PATH}")


if __name__ == "__main__":
    convert_msra()
