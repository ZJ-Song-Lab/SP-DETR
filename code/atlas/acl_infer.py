#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Atlas 200I DK 上用 pyACL 加载 RF-DETR OM 模型做 SAR 舰船检测推理。

前置（板上）:
    source /usr/local/Ascend/ascend-toolkit/set_env.sh   # 使 python3 能 import acl
    pip3 install numpy pillow

模型契约（与 remote/export_onnx.py 导出一致）:
    输入 "input"   : 1x3xHxW fp32 NCHW，RGB [0,1] 后 ImageNet 归一化
                     mean=[0.485,0.456,0.406] std=[0.229,0.224,0.225]
                     resize 用 bilinear half-pixel 无 antialias（与 RFDETR.predict 一致，
                     不是 PIL 的 BILINEAR——PIL 下采样自带 antialias 会让分数漂移）
    输出 "dets"    : 1xQx4 归一化 cxcywh
         "labels"  : 1xQxC 原始 logits，逐类 sigmoid（不是 softmax）
    后处理          : Q*C 展平取全局 top-k（threshold 之前）→ 阈值过滤 →
                     cxcywh*原图宽高 → xyxy 并 clip 到图像内

用法:
    # 单张图：打印检测并保存可视化
    python3 acl_infer.py --om model.om --input ship.jpg --vis 1

    # 整个 test 目录：输出 COCO results json（本地再用 post_eval.py 算 mAP）
    python3 acl_infer.py --om model.om \
        --input /root/data/ssdd_roboflow/test \
        --ann   /root/data/ssdd_roboflow/test/_annotations.coco.json \
        --out results --conf 0.3

产物:
    <out>/coco_results.json   COCO 检测格式（image_id/category_id/bbox/score）
    <out>/vis/*.jpg           可视化（--vis N 控制数量，0 关闭）
    <out>/summary.txt         每张图检测数量
"""
import argparse
import ctypes
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

try:
    import acl
except ImportError:
    acl = None  # 板外导入本模块（如做后处理一致性测试）时允许为空


def _require_acl():
    if acl is None:
        sys.exit("无法 import acl —— 先执行: source /usr/local/Ascend/ascend-toolkit/set_env.sh")

# ---------------------------------------------------------------- 常量
ACL_MEM_MALLOC_HUGE_FIRST = 0
ACL_MEMCPY_HOST_TO_DEVICE = 1
ACL_MEMCPY_DEVICE_TO_HOST = 2
ACL_FLOAT, ACL_FLOAT16 = 0, 1
NUMPY_DTYPE = {ACL_FLOAT: np.float32, ACL_FLOAT16: np.float16}

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


# ---------------------------------------------------------------- pyACL 兼容层
# 旧版 pyACL: 函数返回 (值, 错误码) 或纯错误码；新版: 直接返回值，出错抛异常。
def _val(fn, *args):
    """调用返回值的 pyACL 接口，两种风格归一化。"""
    r = fn(*args)
    if isinstance(r, tuple):
        code = r[-1]
        if isinstance(code, int) and code != 0:
            raise RuntimeError(f"{getattr(fn, '__name__', fn)} 失败 code={code}")
        return r[0]
    return r


def _status(fn, *args):
    """调用纯状态返回的 pyACL 接口（旧版返回码，新版返回 None，混合版返回 (None, 0)）。"""
    r = fn(*args)
    if isinstance(r, tuple):
        r = r[-1] if isinstance(r[-1], int) else 0
    if isinstance(r, int) and r != 0:
        raise RuntimeError(f"{getattr(fn, '__name__', fn)} 失败 code={r}")


def np_to_ptr(arr: np.ndarray) -> int:
    """numpy 数组 -> 可用于 memcpy 的主机内存地址。"""
    util = getattr(acl, "util", None)
    if util is not None and hasattr(util, "numpy_to_ptr"):
        return util.numpy_to_ptr(arr)
    return arr.ctypes.data


def ptr_to_bytes(ptr: int, size: int) -> bytes:
    """设备/主机指针 -> bytes。"""
    util = getattr(acl, "util", None)
    if util is not None and hasattr(util, "ptr_to_bytes"):
        return util.ptr_to_bytes(ptr, size)
    return bytes((ctypes.c_ubyte * size).from_address(ptr))


def _get_desc(model_id):
    """新旧版 get_desc 签名不同：新版 get_desc(model_id)，旧版 get_desc(desc, model_id)。"""
    try:
        return _val(acl.mdl.get_desc, model_id)
    except TypeError:
        desc = _val(acl.mdl.create_desc)
        _status(acl.mdl.get_desc, desc, model_id)
        return desc


def _dims_of(desc, getter, idx):
    """get_*_dims 归一化为 [1,3,672,672]。

    不同 CANN 版本返回三种形态：
        [[1,3,672,672]]                       （仅 dims 列表）
        {'name':..,'dimCount':4,'dims':[...]} （带描述的 dict）
        ({'name':..,'dims':[...]}, 0)         （dict + 返回码，旧版 pyACL 实测）
    """
    dims = _val(getter, desc, idx)
    if isinstance(dims, dict):
        dims = dims.get("dims", [])
    if dims and isinstance(dims[0], (list, tuple)):
        dims = list(dims[0])
    return [int(d) for d in dims]


def _acl_fn(*paths):
    """按 acl.mdl.xxx → acl.xxx 的顺序找接口（不同 CANN 版本 data buffer 接口位置不同）。"""
    for root, name in paths:
        fn = getattr(root, name, None)
        if fn is not None:
            return fn
    return None


def _create_data_buffer(ptr: int, size: int) -> int:
    fn = _acl_fn((acl.mdl, "create_data_buffer"), (acl, "create_data_buffer"))
    if fn is None:
        raise RuntimeError("pyACL 缺少 create_data_buffer（acl.mdl 与 acl 顶层均无）")
    try:
        return _val(fn, ptr, size)
    except TypeError:
        return _val(fn, ptr, size, 0)


def _destroy_data_buffer(buf: int):
    fn = _acl_fn((acl.mdl, "destroy_data_buffer"), (acl, "destroy_data_buffer"))
    if fn is not None:
        _status(fn, buf)


class RFDETR_ACL:
    """单输入单/多输出 OM 模型封装（同步 execute）。"""

    def __init__(self, om_path: str, device_id: int = 0):
        self.device_id = device_id
        _status(acl.init)
        _status(acl.rt.set_device, device_id)
        self.context = _val(acl.rt.create_context, device_id)

        self.model_id = _val(acl.mdl.load_from_file, om_path)
        self.desc = _get_desc(self.model_id)

        n_in = _val(acl.mdl.get_num_inputs, self.desc)
        n_out = _val(acl.mdl.get_num_outputs, self.desc)
        self.in_sizes = [_val(acl.mdl.get_input_size_by_index, self.desc, i) for i in range(n_in)]
        self.out_sizes = [_val(acl.mdl.get_output_size_by_index, self.desc, i) for i in range(n_out)]
        self.in_dims = [_dims_of(self.desc, acl.mdl.get_input_dims, i) for i in range(n_in)]
        self.out_dims = [_dims_of(self.desc, acl.mdl.get_output_dims, i) for i in range(n_out)]
        # 输出数据类型（fp16 精度模式下可能为 float16）
        self.out_dtypes = []
        for i in range(n_out):
            try:
                dt = _val(acl.mdl.get_output_data_type, self.desc, i)
            except Exception:
                dt = ACL_FLOAT
            self.out_dtypes.append(NUMPY_DTYPE.get(int(dt), np.float32))

        print(f"[acl] 模型: {om_path}")
        print(f"[acl] 输入: {self.in_dims} {self.in_sizes}B")
        print(f"[acl] 输出: {self.out_dims} dtype={self.out_dtypes}")

        self.in_dataset, self.in_dev = self._make_dataset(self.in_sizes)
        self.out_dataset, self.out_dev = self._make_dataset(self.out_sizes)

    def _make_dataset(self, sizes):
        dataset = _val(acl.mdl.create_dataset)
        dev_ptrs = []
        for sz in sizes:
            ptr = _val(acl.rt.malloc, sz, ACL_MEM_MALLOC_HUGE_FIRST)
            buf = _create_data_buffer(ptr, sz)
            _status(acl.mdl.add_dataset_buffer, dataset, buf)
            dev_ptrs.append(ptr)
        return dataset, dev_ptrs

    def infer(self, x: np.ndarray):
        """x: (1,3,H,W) float32 连续内存 -> 输出数组列表（按模型输出顺序）。"""
        x = np.ascontiguousarray(x, dtype=np.float32)
        assert x.nbytes <= self.in_sizes[0], \
            f"输入字节 {x.nbytes} 超过模型输入 {self.in_sizes[0]}，检查 H/W 与模型是否一致"
        _status(acl.rt.memcpy, self.in_dev[0], x.nbytes,
                np_to_ptr(x), x.nbytes, ACL_MEMCPY_HOST_TO_DEVICE)
        _status(acl.mdl.execute, self.model_id, self.in_dataset, self.out_dataset)

        outs = []
        for i in range(len(self.out_sizes)):
            raw = ptr_to_bytes(self.out_dev[i], self.out_sizes[i])
            arr = np.frombuffer(raw, dtype=self.out_dtypes[i])
            total = int(np.prod(self.out_dims[i])) if self.out_dims[i] else arr.size
            outs.append(arr[:total].reshape(self.out_dims[i]).astype(np.float32))
        return outs

    def destroy(self):
        for ds, ptrs in ((getattr(self, "in_dataset", None), getattr(self, "in_dev", [])),
                         (getattr(self, "out_dataset", None), getattr(self, "out_dev", []))):
            if ds is None:
                continue
            n = _val(acl.mdl.get_dataset_num_buffers, ds)
            for i in range(n):
                _destroy_data_buffer(_val(acl.mdl.get_dataset_buffer, ds, i))
            _status(acl.mdl.destroy_dataset, ds)
            for p in ptrs:
                _status(acl.rt.free, p)
        if hasattr(self, "model_id"):
            _status(acl.mdl.unload, self.model_id)
        if hasattr(self, "context"):
            _status(acl.rt.destroy_context, self.context)
        _status(acl.rt.reset_device, self.device_id)
        _status(acl.finalize)


# ---------------------------------------------------------------- 预处理（忠实复刻）
def bilinear_resize_half_pixel(src: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """numpy 版 F.interpolate(bilinear, align_corners=False, antialias=False)。

    与 rfdetr/export/_resize.py 完全一致的算式（half-pixel 中心、无抗锯齿）。
    src: (C, src_h, src_w) float32
    """
    src_h, src_w = src.shape[-2], src.shape[-1]
    src_y = (np.arange(out_h, dtype=np.float32) + 0.5) * (src_h / out_h) - 0.5
    src_x = (np.arange(out_w, dtype=np.float32) + 0.5) * (src_w / out_w) - 0.5
    src_y = np.clip(src_y, 0.0, src_h - 1)
    src_x = np.clip(src_x, 0.0, src_w - 1)
    y0 = np.floor(src_y).astype(np.int64)
    x0 = np.floor(src_x).astype(np.int64)
    y1 = np.minimum(y0 + 1, src_h - 1)
    x1 = np.minimum(x0 + 1, src_w - 1)
    dy = (src_y - y0)[:, None]
    dx = (src_x - x0)[None, :]
    a = src[..., y0[:, None], x0[None, :]]
    b = src[..., y0[:, None], x1[None, :]]
    c = src[..., y1[:, None], x0[None, :]]
    d = src[..., y1[:, None], x1[None, :]]
    out = (1 - dy) * ((1 - dx) * a + dx * b) + dy * ((1 - dx) * c + dx * d)
    return np.asarray(out, dtype=np.float32)


def preprocess(pil_img: Image.Image, height: int, width: int) -> np.ndarray:
    """PIL 图 -> (1,3,H,W) float32（RFDETR.predict 同款预处理）。"""
    arr = np.asarray(pil_img.convert("RGB"), dtype=np.float32) / 255.0
    chw = arr.transpose(2, 0, 1)
    chw = bilinear_resize_half_pixel(chw, height, width)
    chw = (chw - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(chw[None], dtype=np.float32)


# ---------------------------------------------------------------- 后处理（忠实复刻）
def decode_detections(boxes_cwh, logits, image_size_wh, threshold=0.3, num_select=None,
                      background_class_id=None):
    """复刻 rfdetr.export._runtime.decode.decode_detections。

    逐类 sigmoid -> （可选剔除背景列）-> Q*C 展平全局 top-k（阈值之前）->
    阈值过滤 -> cxcywh*原图 -> xyxy 并 clip。返回 (xyxy, scores, class_ids)。
    """
    logits = logits.astype(np.float32)
    scores_all = 1.0 / (1.0 + np.exp(-np.clip(logits, -88, 88)))
    q_num, c_num = scores_all.shape
    class_ids = np.arange(c_num, dtype=np.int64)
    if background_class_id is not None:
        keep_cols = class_ids != background_class_id % c_num
        scores_all = scores_all[:, keep_cols]
        class_ids = class_ids[keep_cols]
        c_num = int(keep_cols.sum())

    cap = q_num if num_select is None else num_select
    flat = scores_all.reshape(-1)
    cap = min(cap, flat.size)
    # PyTorch 降序排序把 NaN 排最前（官方先 NaN->inf），NaN 槽位随后被 > threshold 过滤
    flat_idx = np.arange(flat.size, dtype=np.int64)
    sort_scores = np.where(np.isnan(flat), np.inf, flat)
    # 降序分数、升序索引（稳定），与官方 _select_topk_multiclass 的 tie 规则一致
    top_idx = np.lexsort((flat_idx, -sort_scores))[:cap]

    topk_scores = flat[top_idx]
    keep = topk_scores > threshold
    scores = topk_scores[keep]
    idx = top_idx[keep]
    query_idx = idx // c_num
    cls = class_ids[idx % c_num]

    cx, cy, bw, bh = boxes_cwh[query_idx].T
    w, h = image_size_wh
    scale = np.array([w, h, w, h], dtype=np.float32)
    xyxy = np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], axis=1)
    xyxy = np.clip(xyxy * scale, 0.0, scale)
    return xyxy.astype(np.float32), scores.astype(np.float32), cls


def split_outputs(outs, out_dims):
    """按输出形状识别 dets（尾维=4）与 labels；歧义时按位置（0=dets,1=labels）。"""
    if len(outs) == 2:
        d0, d1 = out_dims
        if d0[-1] == 4 and d1[-1] != 4:
            return outs[0][0], outs[1][0]
        if d1[-1] == 4 and d0[-1] != 4:
            return outs[1][0], outs[0][0]
        return outs[0][0], outs[1][0]  # 位置兜底
    raise ValueError(f"预期 2 个输出，实际 {len(outs)}: {out_dims}")


# ---------------------------------------------------------------- 可视化
def draw_image(pil_img, xyxy, scores, out_path):
    img = pil_img.convert("RGB")
    draw = ImageDraw.Draw(img)
    for (x1, y1, x2, y2), s in zip(xyxy, scores):
        draw.rectangle([x1, y1, x2, y2], outline=(0, 255, 0), width=2)
        draw.text((x1, max(0, y1 - 10)), f"{s:.2f}", fill=(255, 255, 0))
    img.save(out_path, quality=90)


# ---------------------------------------------------------------- 主流程
def collect_images(a):
    """返回 [(image_id|None, path), ...]。--ann 提供时用其 file_name/image_id。"""
    inp = Path(a.input)
    items = []
    if a.ann:
        ann = json.loads(Path(a.ann).read_text(encoding="utf-8"))
        for im in ann["images"]:
            cand = [inp / im["file_name"], inp / Path(im["file_name"]).name]
            path = next((c for c in cand if c.exists()), None)
            if path is None:
                print(f"[warn] 找不到图片 {im['file_name']}")
                continue
            items.append((int(im["id"]), path))
    elif inp.is_file():
        items.append((None, inp))
    else:
        items = [(None, p) for p in sorted(inp.rglob("*")) if p.suffix.lower() in IMG_EXTS]
    if not items:
        sys.exit(f"没有可推理的图片: {a.input}")
    if a.max_images:
        items = items[: a.max_images]
    return items


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--om", required=True, help="OM 模型路径")
    ap.add_argument("--input", required=True, help="单张图片或目录")
    ap.add_argument("--ann", default=None, help="COCO 标注 json（--input 为目录时推荐，用于生成可评估的 results）")
    ap.add_argument("--out", default="results", help="输出目录")
    ap.add_argument("--conf", type=float, default=0.3, help="置信度阈值")
    ap.add_argument("--vis", type=int, default=0, help="可视化前 N 张（0=关闭）")
    ap.add_argument("--max-images", type=int, default=0, help="只推理前 N 张（0=全部）")
    ap.add_argument("--device", type=int, default=0)
    a = ap.parse_args()

    out_dir = Path(a.out)
    (out_dir / "vis").mkdir(parents=True, exist_ok=True)

    _require_acl()
    model = RFDETR_ACL(a.om, device_id=a.device)
    try:
        dims = model.in_dims[0]           # [1,3,H,W]
        _, _, height, width = dims
        items = collect_images(a)
        print(f"[infer] 共 {len(items)} 张图，分辨率 {height}x{width}，阈值 {a.conf}")

        results = []
        summary = []
        t0 = time.time()
        for n, (image_id, path) in enumerate(items, 1):
            with Image.open(path) as im:
                im.load()
                orig_wh = im.size
                x = preprocess(im, height, width)
            outs = model.infer(x)
            boxes_cwh, logits = split_outputs(outs, model.out_dims)
            xyxy, scores, cls = decode_detections(boxes_cwh, logits, orig_wh,
                                                  threshold=a.conf,
                                                  background_class_id=-1)
            if image_id is not None:
                for (x1, y1, x2, y2), s, c in zip(xyxy, scores, cls):
                    results.append({
                        "image_id": image_id,
                        "category_id": int(c),
                        "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                        "score": float(s),
                    })
            summary.append(f"{path.name}: {len(scores)} 船")
            if a.vis and n <= a.vis:
                with Image.open(path) as im:
                    draw_image(im, xyxy, scores, out_dir / "vis" / f"{path.stem}.jpg")
            if n % 20 == 0 or n == len(items):
                dt = time.time() - t0
                print(f"  [{n}/{len(items)}] 累计 {dt:.0f}s，均 {dt/n:.2f}s/张，"
                      f"检测总数 {len(results)}")

        dt = time.time() - t0
        print(f"\n[done] {len(items)} 张，总耗时 {dt:.0f}s（{dt/max(len(items),1):.2f}s/张）")
        print(f"[done] 平均每张检测 {len(results)/max(len(items),1):.1f} 个目标")

        (out_dir / "coco_results.json").write_text(
            json.dumps(results, indent=1), encoding="utf-8")
        (out_dir / "summary.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
        print(f"[done] 结果: {out_dir/'coco_results.json'}")
        if a.ann:
            print("[done] 回到本地用 post_eval.py 评估 mAP")
        if a.vis:
            print(f"[done] 可视化: {out_dir/'vis'}")
    finally:
        model.destroy()


if __name__ == "__main__":
    main()
