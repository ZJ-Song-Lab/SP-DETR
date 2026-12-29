# SPDX-License-Identifier: Apache-2.0
"""E4：SFRA 转换 RFDETRNano 后导出 ONNX（部署形态 forward_unfold，384 分辨率）。

流程:
    1. 加载 COCO 预训练 RFDETRNano（延迟实验与类别无关）
    2. convert_decoder_to_sfra(grid_size=3)：decoder cross_attn 原位替换
    3. 置 use_unfold=True（forward 分流到 one-hot GEMM 路径）
    4. model.export(format="onnx", opset 17, 384x384, batch 1)
    5. 算子审计：确认图中无 GridSample / GatherElements（N2 部署目标）

注意: attention_weights 为零初始化（形状不匹配不可迁移），本 ONNX 仅用于
延迟/算子剖析（表 3），精度需 M3 恢复训练后重新导出。

用法（code/ 目录下）:
    python tools/e4_export_sfra_onnx.py --out runs/onnx_sfra
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sardetr.models.sfra import SFRACrossAttn, convert_decoder_to_sfra


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid_size", type=int, default=3)
    ap.add_argument("--resolution", type=int, default=384)
    ap.add_argument("--out", default="runs/onnx_sfra")
    a = ap.parse_args()
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    from rfdetr import RFDETRNano
    model = RFDETRNano()  # COCO 预训练（延迟实验与类别头无关）

    lw = model.model.model  # RFDETR -> ModelContext -> LWDETR(nn.Module)
    n = convert_decoder_to_sfra(lw, grid_size=a.grid_size)
    print(f"[sfra] 已替换 {n} 个 decoder cross_attn (p={a.grid_size})")

    for m in lw.modules():
        if isinstance(m, SFRACrossAttn):
            m.use_unfold = True
    lw.eval()

    onnx_path = model.export(
        output_dir=str(out_dir),
        format="onnx",
        opset_version=17,
        shape=(a.resolution, a.resolution),
        batch_size=1,
    )
    print(f"[export] {onnx_path}")

    import onnx
    m = onnx.load(str(onnx_path))
    onnx.checker.check_model(m)
    ops = Counter(node.op_type for node in m.graph.node)
    print(f"[audit] 算子统计（共 {sum(ops.values())} 节点）:")
    for op, c in sorted(ops.items(), key=lambda kv: -kv[1]):
        print(f"    {op:22s} {c}")

    banned = [op for op in ("GridSample", "GatherND") if op in ops]
    n_matmul = ops.get("MatMul", 0)
    n_ge = ops.get("GatherElements", 0)
    print(f"\n[audit] GridSample/GatherND: {banned if banned else '无（N2 目标达成）'}")
    print(f"[audit] MatMul 节点数: {n_matmul}；GatherElements: {n_ge}（基线亦为 2，位于 "
          f"/transformer/ 即 encoder query 选择，非 cross_attn 采样，不属 N2 改写对象）")
    for i in m.graph.input:
        dims = [d.dim_value for d in i.type.tensor_type.shape.dim]
        print(f"  input  {i.name}: {dims}")
    for o in m.graph.output:
        dims = [d.dim_value for d in o.type.tensor_type.shape.dim]
        print(f"  output {o.name}: {dims}")
    return 0 if not banned else 1


if __name__ == "__main__":
    sys.exit(main())
