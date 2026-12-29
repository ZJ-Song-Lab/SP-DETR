# -*- coding: utf-8 -*-
"""检查 base ONNX 的规格与 initializer 命名，评估权重手术可行性。

对照:
  ONNX : code/remote_artifacts/output_nano_s13/onnx/rfdetr-nano.onnx (M1 板上部署同源)
  权重 : code/remote_artifacts/output_acm_nano_s13/checkpoint_best_total.pth
"""
import onnx
import torch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ONNX_PATH = ROOT / "remote_artifacts/output_nano_s13/onnx/rfdetr-nano.onnx"
CKPT_PATH = ROOT / "remote_artifacts/output_acm_nano_s13/checkpoint_best_total.pth"

m = onnx.load(str(ONNX_PATH))
print("opset:", [(o.domain or "ai.onnx", o.version) for o in m.opset_import])
for i in m.graph.input:
    dims = [d.dim_value or d.dim_param for d in i.type.tensor_type.shape.dim]
    print(f"input  {i.name}: {dims} ({i.type.tensor_type.elem_type})")
for o in m.graph.output:
    dims = [d.dim_value or d.dim_param for d in o.type.tensor_type.shape.dim]
    print(f"output {o.name}: {dims}")

inits = {t.name: t for t in m.graph.initializer}
print(f"\ninitializers: {len(inits)}")

sd = torch.load(str(CKPT_PATH), map_location="cpu", weights_only=False)["model"]
sd = {k: v for k, v in sd.items() if not k.startswith("pv_head.")}

init_names = set(inits)
sd_names = set(sd)
matched = sd_names & init_names
print(f"state_dict 键: {len(sd_names)}，与 initializer 同名: {len(matched)}")
print(f"仅 state_dict: {sorted(sd_names - init_names)[:10]}")
extra = [n for n in sorted(init_names - sd_names) if inits[n].data_size > 100]
print(f"仅 initializer 且元素>100（可能是折叠常量）: {len(extra)}")
for n in extra[:20]:
    print(f"  {n}: {list(inits[n].dims)}")

# 抽查数值对齐：取 3 个同名 initializer 与 ACM 权重比对形状
for k in sorted(matched)[:3] + ["class_head.0.weight"] if "class_head.0.weight" in matched else sorted(matched)[:3]:
    t = inits[k]
    w = sd[k]
    print(f"[check] {k}: onnx {list(t.dims)} vs ckpt {list(w.shape)}")
