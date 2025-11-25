import json
from typing import List, Dict, Any


# ======================================
# 工具函数
# ======================================

def safe_json_extract(raw: str) -> str:
    raw = raw.strip()
    try:
        _ = json.loads(raw)
        return raw
    except:
        pass

    # 从 [ ... ] 或 { ... } 中截取
    for l, r in [('[', ']'), ('{', '}')]:
        try:
            li = raw.index(l)
            ri = raw.rindex(r)
            sub = raw[li:ri+1]
            _ = json.loads(sub)
            return sub
        except:
            continue
    return "[]"


def _parse_json_list(json_str: str) -> List[Dict[str, Any]]:
    try:
        data = json.loads(json_str)
        if isinstance(data, list):
            return data
    except:
        pass
    return []


def _dedup_entities(ents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    res = []
    for e in ents:
        key = (e.get("entity", "").strip(), e.get("type", "").strip())
        if not key[0]:
            continue
        if key in seen:
            continue
        seen.add(key)
        res.append(e)
    return res


# ======================================
# Method1：baseline 直接抽取
# ======================================

def run_method_1(text: str, client, p_m1: str) -> str:
    prompt = p_m1.replace("{sentence}", text)
    raw = client.ask(prompt)
    return safe_json_extract(raw)


# ======================================
# 内部函数：执行一轮 CG + Filter + Replace
# ======================================

def _sasr_round(text: str, client, p_cg: str, base_list: List[Dict[str, Any]],
                use_filter: bool, use_replace: bool) -> List[Dict[str, Any]]:

    cg_prompt = p_cg.replace("{sentence}", text).replace(
        "{base}", json.dumps(base_list, ensure_ascii=False)
    )
    raw = client.ask(cg_prompt)
    cg_json = safe_json_extract(raw)

    try:
        cg = json.loads(cg_json)
    except:
        cg = {}

    new_list = cg.get("new_entities", [])
    kor_list = cg.get("keep_or_replace", [])

    # ===== SafeFilter =====
    if use_filter:
        filtered_new = []
        for e in new_list:
            ent = e.get("entity", "")
            if len(ent) < 2:
                continue
            # 不允许成为 base_list 中实体的子串
            if any(ent in b["entity"] for b in base_list):
                continue
            filtered_new.append(e)
        new_list = filtered_new

    # ===== Replace =====
    result = []
    for old in base_list:
        replaced = False
        if use_replace:
            for pair in kor_list:
                if old.get("entity") == pair.get("old", {}).get("entity"):
                    result.append(pair.get("new", old))
                    replaced = True
                    break
        if not replaced:
            result.append(old)

    # ===== append new candidates =====
    for e in new_list:
        result.append(e)

    return _dedup_entities(result)


# ======================================
# Method2：SASR（多轮 + Voting）
# ======================================

def run_method_2(text: str, client, p_m1: str, p_cg: str,
                 rounds: int = 3, vote_k: int = 2) -> str:

    # baseline
    raw = client.ask(p_m1.replace("{sentence}", text))
    E_base = _parse_json_list(safe_json_extract(raw))

    round_outputs = []

    E_curr = E_base
    for _ in range(rounds):
        E_next = _sasr_round(
            text, client, p_cg, E_curr,
            use_filter=True,
            use_replace=True
        )
        round_outputs.append(E_next)
        E_curr = E_next

    # ===== Voting =====
    from collections import Counter

    flat = [(e["entity"], e["type"])
            for lst in round_outputs
            for e in lst]

    freq = Counter(flat)

    voted = [{"entity": ent, "type": typ}
             for (ent, typ), c in freq.items()
             if c >= vote_k]

    # baseline + voted
    final_map = {(e["entity"], e["type"]): e for e in E_base}
    for e in voted:
        final_map[(e["entity"], e["type"])] = e

    return json.dumps(_dedup_entities(list(final_map.values())),
                      ensure_ascii=False)


# ======================================
# Method3：CG only（单轮）
# ======================================

def run_method_3(text: str, client, p_m1: str, p_cg: str) -> str:
    raw = client.ask(p_m1.replace("{sentence}", text))
    E1 = _parse_json_list(safe_json_extract(raw))

    E2 = _sasr_round(
        text, client, p_cg, E1,
        use_filter=False,
        use_replace=False
    )
    return json.dumps(E2, ensure_ascii=False)


# ======================================
# Method4：CG + SafeFilter（单轮）
# ======================================

def run_method_4(text: str, client, p_m1: str, p_cg: str) -> str:
    raw = client.ask(p_m1.replace("{sentence}", text))
    E1 = _parse_json_list(safe_json_extract(raw))

    E2 = _sasr_round(
        text, client, p_cg, E1,
        use_filter=True,
        use_replace=False
    )
    return json.dumps(E2, ensure_ascii=False)


# ======================================
# Method5：CG + SafeFilter + Replace（单轮）
# ======================================

def run_method_5(text: str, client, p_m1: str, p_cg: str) -> str:
    raw = client.ask(p_m1.replace("{sentence}", text))
    E1 = _parse_json_list(safe_json_extract(raw))

    E2 = _sasr_round(
        text, client, p_cg, E1,
        use_filter=True,
        use_replace=True
    )
    return json.dumps(E2, ensure_ascii=False)


# ======================================
# Method6：多轮（无 voting）
# ======================================

def run_method_6(text: str, client, p_m1: str, p_cg: str,
                 rounds: int = 3) -> str:

    raw = client.ask(p_m1.replace("{sentence}", text))
    E_curr = _parse_json_list(safe_json_extract(raw))

    for _ in range(rounds):
        E_curr = _sasr_round(
            text, client, p_cg, E_curr,
            use_filter=True,
            use_replace=True
        )

    return json.dumps(_dedup_entities(E_curr), ensure_ascii=False)
