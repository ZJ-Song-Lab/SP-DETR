# SPDX-License-Identifier: Apache-2.0
# 本文件改编自 RF-DETR / LW-DETR / Deformable-DETR 的多尺度可变形注意力（Apache-2.0）
"""N2 SFRA：免采样规则网格解码交叉注意力（Sampling-Free RoI Attention）。

动机（kimipaper/01 创新点 N2，需 M0-2 偏移坍缩实证支撑）:
    RF-DETR 解码器的多尺度可变形交叉注意力依赖动态 gather/grid_sample（rank-5），
    是昇腾 ATC 转换与 INT8 量化的主要算子陷阱；若 SAR 紧凑目标导致学习到的采样偏移
    坍缩在参考点附近（offset collapse，见 tools/m0_offset_stats.py 实证），
    则可变形性对 SAR 是过参数化，可用规则网格等价改写、把采样从图中彻底消除。

等价改写:
    采样点 = 参考点（框）周围 p×p 规则网格，偏移冻结为静态值（零学习参数）。
    由于网格静态，multi_scale_deformable_attention 退化为
        对 value 特征图 unfold(im2col) 展开邻域 + 与注意力权重做 GEMM，
    全图仅剩静态 shape 算子，ATC/INT8 友好（E4 等价性验证：<1e-4）。

接口:
    SFRACrossAttn             与 MSDeformAttn 同签名的模块（reference_points 末维支持 2 或 4）
    convert_decoder_to_sfra(model, p)   原位替换 decoder 各层 cross_attn（迁移 value/output_proj 权重）
    make_reference_deformable(sfra)     生成"偏移冻结为同规则网格"的 MSDeformAttn（等价验证参照物）
    check_equivalence(...)              两实现数值对比
"""
from __future__ import annotations

import copy
import math

import torch
from torch import Tensor, nn

from rfdetr.models.ops.functions import ms_deform_attn_core_pytorch
from rfdetr.models.ops.modules import MSDeformAttn


class SFRACrossAttn(nn.Module):
    """规则网格版多尺度交叉注意力：采样点静态、无可学习偏移。

    与 MSDeformAttn 的区别:
        - 采样点 = 参考点(或参考框)中心展开的 p×p 规则网格（静态 buffer，不参与梯度）;
        - 注意力权重仍为可学习 Linear，输出维度 n_heads*n_levels*p*p;
        - 无 sampling_offsets 参数；forward 内部走同一 ms_deform_attn_core_pytorch，
          保证与"偏移冻结网格"的可变形注意力数值一致；
        - forward_unfold 提供纯 unfold+GEMM 等价实现（NPU/部署路径，E4 验证对象）。
    """

    def __init__(self, d_model: int = 256, n_levels: int = 4, n_heads: int = 8,
                 grid_size: int = 3) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_levels = n_levels
        self.n_heads = n_heads
        self.grid_size = grid_size
        self.n_points = grid_size * grid_size  # 对齐 MSDeformAttn 语义（每 head 每 level 采样数）
        # 部署开关：True 时 forward 走 forward_unfold（无 grid_sample/gather，纯静态 shape
        # 元素算子 + GEMM，ONNX/ATC 友好）。仅用于推理导出；训练恢复（M3）必须保持 False。
        self.use_unfold = False

        self.attention_weights = nn.Linear(d_model, n_heads * n_levels * self.n_points)
        self.value_proj = nn.Linear(d_model, d_model)
        self.output_proj = nn.Linear(d_model, d_model)

        # 静态规则网格偏移（像素单位，稍后由参考框尺度缩放）：[-(p-1)/2 .. (p-1)/2]
        half = (grid_size - 1) / 2.0
        lin = torch.arange(-half, half + 1, dtype=torch.float32)
        gy, gx = torch.meshgrid(lin, lin, indexing="ij")
        grid = torch.stack([gx, gy], dim=-1).view(-1, 2)  # (p*p, 2)  (x, y)
        self.register_buffer("grid_offsets", grid, persistent=False)

        self._init_weights()

    def _init_weights(self) -> None:
        nn.init.constant_(self.attention_weights.weight, 0.0)
        nn.init.constant_(self.attention_weights.bias, 0.0)
        nn.init.xavier_uniform_(self.value_proj.weight)
        nn.init.constant_(self.value_proj.bias, 0.0)
        nn.init.xavier_uniform_(self.output_proj.weight)
        nn.init.constant_(self.output_proj.bias, 0.0)

    def _sampling_locations(self, reference_points: Tensor, spatial_hw: Tensor) -> Tensor:
        """构造规则网格采样位置，输出 (N, Q, H, L, P, 2)，数值在 [0,1] 归一化坐标。"""
        # reference_points: (N, Q, L, 2) 点 或 (N, Q, L, 4) 框(cx,cy,w,h)
        # 框：网格在框内均匀展开（等价可变形注意力的 reference-box 模式）
        if reference_points.shape[-1] == 4:
            scale = reference_points[:, :, None, :, None, 2:] * 0.5  # (N,Q,1,L,1,2)
            base = reference_points[:, :, None, :, None, :2]
            off = self.grid_offsets.view(1, 1, 1, 1, self.n_points, 2) * scale
            loc = base + off
        else:
            base = reference_points[:, :, None, :, None, :]
            # 点：网格按特征尺度缩放到像素再归一化（与 MSDeformAttn 的 /normalizer 约定一致）
            normalizer = torch.stack([spatial_hw[..., 1], spatial_hw[..., 0]], -1)  # (L,2) (W,H)
            off = self.grid_offsets.to(reference_points.dtype).view(1, 1, 1, 1, self.n_points, 2) \
                / normalizer[None, None, None, :, None, :]
            loc = base + off
        # 规则网格与 head 无关，而 ms_deform_attn_core_pytorch 要求 (N, Q, H, L, P, 2)
        return loc.expand(-1, -1, self.n_heads, -1, -1, -1)

    def forward(
        self,
        query: Tensor,
        reference_points: Tensor,
        input_flatten: Tensor,
        input_spatial_shapes: Tensor,
        input_level_start_index: Tensor,
        input_padding_mask: Tensor | None = None,
        input_spatial_shapes_hw: list[tuple[int, int]] | None = None,
    ) -> Tensor:
        """与 MSDeformAttn.forward 完全同签名，可直接原位替换。"""
        if self.use_unfold:
            return self.forward_unfold(query, reference_points, input_flatten,
                                      input_spatial_shapes, input_level_start_index,
                                      input_padding_mask)
        N, Len_q, _ = query.shape
        _, Len_in, _ = input_flatten.shape
        value = self.value_proj(input_flatten)
        if input_padding_mask is not None:
            value = value.masked_fill(input_padding_mask[..., None], 0.0)

        attn = self.attention_weights(query).view(N, Len_q, self.n_heads,
                                                  self.n_levels * self.n_points)
        attn = attn.softmax(-1)

        sampling_locations = self._sampling_locations(reference_points, input_spatial_shapes)
        value = (value.transpose(1, 2).contiguous()
                 .view(N, self.n_heads, self.d_model // self.n_heads, Len_in))
        out = ms_deform_attn_core_pytorch(
            value, input_spatial_shapes, sampling_locations, attn,
            value_spatial_shapes_hw=input_spatial_shapes_hw,
            grid_sample=MSDeformAttn.grid_sample,
        )
        return self.output_proj(out)

    # ------------------------------------------------------------------ 纯 GEMM 等价路径（NPU 目标实现）
    @torch.no_grad()
    def forward_unfold(self, query: Tensor, reference_points: Tensor, input_flatten: Tensor,
                       input_spatial_shapes: Tensor, input_level_start_index: Tensor,
                       input_padding_mask: Tensor | None = None) -> Tensor:
        """unfold+GEMM 等价实现：不调用任何 grid_sample/gather。

        与 ms_deform_attn_core_pytorch（_bilinear_grid_sample, align_corners=False,
        padding_mode="zeros"）逐位镜像:
            px = loc_x * W - 0.5, py = loc_y * H - 0.5   （[0,1] -> 像素坐标）
            x0 = floor(px), y0 = floor(py), tx = px-x0, ty = py-y0
            4 角 (y0,x0)/(y0,x0+1)/(y1,x0)/(y1,x0+1) 各自越界贡献 0
            v = (1-tx)(1-ty)*V00 + tx(1-ty)*V10 + (1-tx)ty*V01 + tx*ty*V11

        动态索引用 one-hot 选择矩阵消除（全静态 shape）:
            S[n, k, j] = Equal(线性索引[n,k], j) ∧ 越界掩码[n,k]   （元素算子 Equal/And）
            sampled = S @ V  （GEMM）
        输出聚合与原实现相同: (v * attn).sum(-1)。仅含 Equal/And/Floor/Cast/
        MatMul/Mul/ReduceSum 等标准 ONNX 算子，规避 GridSampler2D 与 GatherElements。
        """
        N, Len_q, _ = query.shape
        _, Len_in, _ = input_flatten.shape
        H, Dh = self.n_heads, self.d_model // self.n_heads
        L, P = self.n_levels, self.n_points

        value = self.value_proj(input_flatten)                    # (N, Len_in, D)
        if input_padding_mask is not None:
            value = value.masked_fill(input_padding_mask[..., None], 0.0)

        attn = self.attention_weights(query).view(N, Len_q, H, L * P).softmax(-1)

        # 采样位置与 head 无关（规则网格对 head 广播），取 head 0: (N, Q, L, P, 2) ∈ [0,1]
        loc = self._sampling_locations(reference_points, input_spatial_shapes)[:, :, 0]

        shapes = [(int(h), int(w)) for h, w in input_spatial_shapes]
        starts = []
        acc = 0
        for h, w in shapes:
            starts.append(acc)
            acc += h * w

        v_levels = []
        for l, (hl, wl) in enumerate(shapes):
            V_l = value[:, starts[l]: starts[l] + hl * wl, :]     # (N, Len_l, D)
            loc_l = loc[:, :, l]                                  # (N, Q, P, 2)
            px = loc_l[..., 0] * wl - 0.5                         # align_corners=False 反归一化
            py = loc_l[..., 1] * hl - 0.5
            x0f, y0f = px.floor(), py.floor()
            tx, ty = px - x0f, py - y0f
            x0 = x0f.to(torch.int32)
            y0 = y0f.to(torch.int32)
            # 4 角坐标与权重，顺序与 _bilinear_grid_sample 一致: 00, 10, 01, 11
            xs = torch.stack([x0, x0 + 1, x0, x0 + 1], dim=-1)     # (N, Q, P, 4)
            ys = torch.stack([y0, y0, y0 + 1, y0 + 1], dim=-1)
            ws = torch.stack([(1 - tx) * (1 - ty), tx * (1 - ty),
                              (1 - tx) * ty, tx * ty], dim=-1)     # (N, Q, P, 4)
            valid = (xs >= 0) & (xs < wl) & (ys >= 0) & (ys < hl)  # 越界角 → S 行全零
            idx = ys * wl + xs                                    # (N, Q, P, 4) 层内线性索引
            ar = torch.arange(hl * wl, dtype=idx.dtype, device=idx.device)
            S = (idx.reshape(N, -1, 1) == ar.reshape(1, 1, -1)) & valid.reshape(N, -1, 1)
            S = S.to(V_l.dtype)                                   # (N, Q*P*4, Len_l)
            sampled = torch.bmm(S, V_l).view(N, Len_q, P, 4, -1)   # (N, Q, P, 4, D)
            v_levels.append((sampled * ws.unsqueeze(-1)).sum(dim=3))  # (N, Q, P, D)

        v = torch.stack(v_levels, dim=2)                          # (N, Q, L, P, D)
        # 注意力聚合（与原实现 (sampling_values * attention_weights).sum(-1) 同序）:
        out = (v.view(N, Len_q, L * P, H, Dh).permute(0, 1, 3, 2, 4)
               * attn.view(N, Len_q, H, L * P, 1)).sum(dim=3)     # (N, Q, H, Dh)
        return self.output_proj(out.reshape(N, Len_q, self.d_model))


# ------------------------------------------------------------------ 模型级转换


def convert_decoder_to_sfra(model: nn.Module, grid_size: int = 3, verbose: bool = True) -> int:
    """把 model 中所有 MSDeformAttn 原位替换为 SFRACrossAttn（迁移可复用权重）。

    可迁移: value_proj / output_proj（尺寸一致）。
    不可迁移: attention_weights（采样点语义不同：n_points=dec_n_points vs p*p），用零初始化，
             需轻量恢复训练（论文 3.4.3 的恢复训练同时覆盖）。
    返回替换模块数。
    """
    n_replaced = 0
    for name, mod in model.named_modules():
        if type(mod) is not MSDeformAttn:
            continue
        sfra = SFRACrossAttn(mod.d_model, mod.n_levels, mod.n_heads, grid_size).to(
            device=mod.value_proj.weight.device, dtype=mod.value_proj.weight.dtype)
        sfra.value_proj.load_state_dict(mod.value_proj.state_dict())
        sfra.output_proj.load_state_dict(mod.output_proj.state_dict())
        # attention_weights 形状不同，保持零初始化
        parent_name, attr = name.rsplit(".", 1)
        parent = model.get_submodule(parent_name)
        setattr(parent, attr, sfra)
        n_replaced += 1
        if verbose:
            print(f"[SFRA] {name}: n_points {mod.n_points} -> {sfra.n_points} (p={grid_size}), "
                  "attention_weights 重新初始化")
    return n_replaced


def make_reference_deformable(sfra: SFRACrossAttn, bias_scale: float = 1.0) -> MSDeformAttn:
    """生成与 SFRA 数值等价的"冻结偏移" MSDeformAttn（等价验证参照物）。

    做法: MSDeformAttn(n_points=grid_size*grid_size)，把 sampling_offsets 权重清零、
    bias 设为规则网格值（按 init 约定：bias 布局 (H, L, P, 2)），attention_weights /
    value_proj / output_proj 直接拷贝。此时其采样点与 SFRA 完全一致。

    bias_scale 用于吸收两种参考点模式下的换算系数:
        - reference_points 末维 4（框）: MSDeformAttn 采样位置为
              ref_xy + offsets / n_points * (w, h) * 0.5
          而 SFRA 为 ref_xy + grid * (w, h) * 0.5，故 bias = grid * n_points；
        - reference_points 末维 2（点）: 两者均为 ref + offsets / (W, H)，bias = grid。
    """
    ref = MSDeformAttn(sfra.d_model, sfra.n_levels, sfra.n_heads, sfra.n_points)
    ref = ref.to(device=sfra.attention_weights.weight.device, dtype=sfra.attention_weights.weight.dtype)
    with torch.no_grad():
        ref.sampling_offsets.weight.zero_()
        grid = sfra.grid_offsets.to(ref.sampling_offsets.bias.dtype) * bias_scale  # (P,2) (x,y)
        bias = grid.view(1, 1, sfra.n_points, 2).repeat(sfra.n_heads, sfra.n_levels, 1, 1)
        ref.sampling_offsets.bias.copy_(bias.reshape(-1))
        ref.attention_weights.load_state_dict(sfra.attention_weights.state_dict())
        ref.value_proj.load_state_dict(sfra.value_proj.state_dict())
        ref.output_proj.load_state_dict(sfra.output_proj.state_dict())
    return ref


@torch.no_grad()
def check_equivalence(sfra: SFRACrossAttn, query: Tensor, reference_points: Tensor,
                      input_flatten: Tensor, input_spatial_shapes: Tensor,
                      input_level_start_index: Tensor, tol: float = 1e-4) -> dict:
    """SFRA.forward 与冻结偏移 MSDeformAttn 的数值对比（E4 验收：max_abs_err < tol）。"""
    # 框模式需把网格偏移换算到"每层采样偏移"的量纲（见 make_reference_deformable）
    bias_scale = float(sfra.n_points) if reference_points.shape[-1] == 4 else 1.0
    ref = make_reference_deformable(sfra, bias_scale=bias_scale).eval()
    sfra.eval()
    out_a = sfra(query, reference_points, input_flatten, input_spatial_shapes,
                 input_level_start_index)
    out_b = ref(query, reference_points, input_flatten, input_spatial_shapes,
                input_level_start_index)
    err = (out_a - out_b).abs().max().item()
    return {"max_abs_err": err, "passed": err < tol,
            "note": "ref 采样点与 SFRA 规则网格一致；attn softmax 两次计算容差按 1e-4 收"}
