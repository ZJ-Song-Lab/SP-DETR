# -*- coding: utf-8 -*-
"""分析 OM 算子结构 dump（atc --mode=1 --json 产物），按 tap 段分类统计算子类型。

用法: python om_seg_stats.py [om.json]

分段（与 make_tap_onnx.py 的 tap 锚点对应）:
    A_emb      输入 -> t_emb   (encoder/embeddings: patch conv + pos embed)
    H_backbone_enc  t_emb 之后的 DINOv2 encoder blocks
    B_proj     -> t_proj  (projector/stages.0)
    C_dec0     -> t_dec0  (decoder/layers.0)
    D_dec1     -> t_dec1  (decoder/layers.1)
    E_dec_rest decoder 其余部分 (query embed/Concat 等)
    F_trans_other /transformer/ 非 decoder 部分 (含 t_out 锚点 Concat_4)
    Z_other    其余（head 等）
"""
import collections
import json
import re
import sys

DEFAULT = r"code\runs\atlas_m1_fp16\om_json_fp32.json"


def seg(n: str) -> str:
    nl = n.lower()
    m = re.search(r"decoder/layers\.(\d+)/", nl)
    if m:
        return "C_dec0" if m.group(1) == "0" else "D_dec1"
    if "decoder" in nl:
        return "E_dec_rest"
    if "projector" in nl:
        return "B_proj"
    if "embeddings" in nl:
        return "A_emb"
    if "/encoder/encoder/" in nl:
        return "H_backbone_enc"
    if "transformer" in nl:
        return "F_trans_other"
    return "Z_other"


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    ops = d["graph"][0]["op"]
    c = collections.defaultdict(collections.Counter)
    other_names = []
    for o in ops:
        if o["type"] == "Const":
            continue
        s = seg(o["name"])
        c[s][o["type"]] += 1
        if s == "Z_other":
            other_names.append(o["name"])
    print(f"OM: {path}  非Const算子 {sum(sum(v.values()) for v in c.values())}")
    for s, v in sorted(c.items()):
        print(f"\n[{s}] {sum(v.values())} ops")
        for t, n in v.most_common(15):
            print(f"    {t:24s} {n}")
    if other_names:
        print("\n[Z_other] 算子名（前 15 个，用于改进分段规则）:")
        for n in other_names[:15]:
            print(f"    {n}")


if __name__ == "__main__":
    main()
