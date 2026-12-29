#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E7 部署基准：OM 模型延迟 + 板载功耗采样（03-实验方案.md §7）。

口径:
    - latency_exec : 同步 aclmdlExecute 墙钟时间（表 4 各量化档的可比口径）
    - latency_e2e  : 另含 H2D 输入拷贝 + D2H 输出拷贝（不含图片前后处理）
    - 功耗         : npu-smi 后台线程采样（默认 0.5s/次），按阶段聚合 idle/warmup/bench
    - FPS/W        = 1/mean(exec) / bench 阶段平均功耗（共享板含底噪，idle 均值可供扣除）
    - 流程         : idle 采样 5s → warmup 50（不计时）→ 正式 500 次计时 → post 3s

板上用法（/root/atlas_exp 下，需先 source set_env.sh）:
    python3 acl_bench.py --om rfdetr_nano_ssdd512_m1.om \
        --input data/000011.jpg --out bench_nano_fp16
    快速冒烟: --warmup 5 --runs 20

产物（--out 目录）:
    bench.json   全部数值（延迟分位数 / 功耗各阶段 / FPS / FPS/W）
    bench.txt    人读摘要
"""
import argparse
import json
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import acl
from acl_infer import (RFDETR_ACL, preprocess, _status, np_to_ptr, ptr_to_bytes)

ACL_MEMCPY_HOST_TO_DEVICE = 1

_NPU_SMI = None


def _npu_smi():
    """npu-smi 绝对路径（nohup 非登录 shell 的 PATH 不含 /usr/local/sbin，实测采样全空）。"""
    global _NPU_SMI
    if _NPU_SMI is None:
        _NPU_SMI = shutil.which("npu-smi") or next(
            (p for p in ("/usr/local/sbin/npu-smi",
                         "/usr/local/Ascend/driver/tools/npu-smi") if Path(p).exists()),
            "npu-smi")
    return _NPU_SMI


class PowerSampler:
    """后台线程轮询 npu-smi 采样功耗/温度，按 phase 标签归档。"""

    def __init__(self, interval: float = 0.5):
        self.interval = interval
        self.samples = []  # (t, phase, power_w, temp_c)
        self.phase = "idle"
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _read_once(self):
        try:
            txt = subprocess.run([_npu_smi(), "info"], capture_output=True,
                                 text=True, timeout=10).stdout
        except Exception:
            return None
        # npu-smi info 为竖线分隔表格：| 0  310B4 | OK | 8.7  42 | ...，
        # 功耗/温度在第 4 字段（与 conf01_power.sh 的 awk 解析同一口径；
        # 表头行 "Power(W) Temp(C)" 无数字、非 310B 行不匹配，自动跳过）
        pw, tp = [], []
        for line in txt.splitlines():
            if "|" not in line or "310B" not in line:
                continue
            cols = line.split("|")
            if len(cols) < 4:
                continue
            f = cols[3].split()
            for i, acc in ((0, pw), (1, tp)):
                if len(f) > i:
                    try:
                        acc.append(float(f[i]))
                    except ValueError:
                        pass
        if not pw:
            return None
        return float(np.mean(pw)), (float(np.mean(tp)) if tp else None)

    def _run(self):
        while not self._stop.is_set():
            r = self._read_once()
            if r is not None:
                self.samples.append((time.time(), self.phase, r[0], r[1]))
            self._stop.wait(self.interval)

    def start(self):
        self._t.start()

    def stop(self):
        self._stop.set()
        self._t.join(timeout=5)

    def set_phase(self, p):
        self.phase = p

    def by_phase(self, p):
        vals = [s[2] for s in self.samples if s[1] == p]
        if not vals:
            return {"n": 0}
        a = np.asarray(vals)
        return {"n": int(a.size), "mean": float(a.mean()),
                "min": float(a.min()), "max": float(a.max())}


def stats_ms(v):
    a = np.asarray(v, dtype=np.float64)
    return {"n": int(a.size), "mean": float(a.mean()),
            "p50": float(np.percentile(a, 50)), "p90": float(np.percentile(a, 90)),
            "p99": float(np.percentile(a, 99)), "min": float(a.min()),
            "max": float(a.max()), "std": float(a.std())}


def timed_bench(model, x, warmup, runs, on_bench_start=None):
    """warmup 不计时；正式 runs 逐次记录 exec 与 e2e（ms）。"""
    x = np.ascontiguousarray(x, dtype=np.float32)
    nbytes = int(x.nbytes)
    in_ptr = np_to_ptr(x)

    for _ in range(warmup):
        _status(acl.rt.memcpy, model.in_dev[0], nbytes, in_ptr, nbytes,
                ACL_MEMCPY_HOST_TO_DEVICE)
        _status(acl.mdl.execute, model.model_id, model.in_dataset, model.out_dataset)

    if on_bench_start is not None:
        on_bench_start()  # 切换功耗采样 phase（warmup → bench 标签）
    exec_ms, e2e_ms = [], []
    for _ in range(runs):
        t0 = time.perf_counter()
        _status(acl.rt.memcpy, model.in_dev[0], nbytes, in_ptr, nbytes,
                ACL_MEMCPY_HOST_TO_DEVICE)
        t1 = time.perf_counter()
        _status(acl.mdl.execute, model.model_id, model.in_dataset, model.out_dataset)
        t2 = time.perf_counter()
        for i in range(len(model.out_sizes)):  # D2H 拷贝（不做 numpy 转换）
            ptr_to_bytes(model.out_dev[i], model.out_sizes[i])
        t3 = time.perf_counter()
        exec_ms.append((t2 - t1) * 1000.0)
        e2e_ms.append((t3 - t0) * 1000.0)
    return exec_ms, e2e_ms


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--om", required=True, help="OM 模型路径")
    ap.add_argument("--input", default=None,
                    help="真实图片（缺省用固定种子随机张量——固定 shape OM 延迟与内容无关）")
    ap.add_argument("--out", default="bench", help="输出目录")
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--runs", type=int, default=500)
    ap.add_argument("--idle-seconds", type=int, default=5, help="bench 前空闲功耗采样时长")
    ap.add_argument("--sample-interval", type=float, default=0.5, help="功耗采样间隔(s)")
    ap.add_argument("--device", type=int, default=0)
    a = ap.parse_args()

    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = RFDETR_ACL(a.om, device_id=a.device)
    try:
        _, _, height, width = model.in_dims[0]
        if a.input:
            from PIL import Image
            with Image.open(a.input) as im:
                im.load()
                x = preprocess(im, height, width)
            print(f"[input] 真实图 {a.input} -> 1x3x{height}x{width}")
        else:
            rng = np.random.default_rng(0)
            x = rng.standard_normal((1, 3, height, width)).astype(np.float32)
            print(f"[input] 固定种子随机张量 1x3x{height}x{width}（未提供 --input）")

        sampler = PowerSampler(a.sample_interval)
        sampler.start()
        print(f"[power] idle 采样 {a.idle_seconds}s ...")
        time.sleep(a.idle_seconds)

        print(f"[bench] warmup {a.warmup} 次（不计时）...")
        sampler.set_phase("warmup")
        t0 = time.perf_counter()
        exec_ms, e2e_ms = timed_bench(model, x, a.warmup, a.runs,
                                      on_bench_start=lambda: sampler.set_phase("bench"))
        wall = time.perf_counter() - t0

        sampler.set_phase("post")
        time.sleep(3)
        sampler.stop()

        es, es2 = stats_ms(exec_ms), stats_ms(e2e_ms)
        pw = {p: sampler.by_phase(p) for p in ("idle", "warmup", "bench", "post")}
        bench_power = pw["bench"].get("mean")
        fps = 1000.0 / es["mean"]
        fps_per_w = (fps / bench_power) if bench_power else None

        result = {
            "om": a.om, "input": a.input, "dims": model.in_dims[0],
            "out_dims": model.out_dims, "warmup": a.warmup, "runs": a.runs,
            "latency_exec_ms": es, "latency_e2e_ms": es2,
            "throughput_over_wall_fps": a.runs / wall, "wall_s": wall,
            "fps_exec": fps, "fps_e2e": 1000.0 / es2["mean"],
            "power_w": pw,
            "fps_per_watt": fps_per_w,
            "note": ("exec=同步 aclmdlExecute 墙钟；e2e 另含 H2D/D2H 拷贝；"
                     "共享板功耗含底噪，idle 阶段均值可供扣除；"
                     "板端时钟未同步，以本地取回时间为准"),
            "board_time": time.strftime("%F %T"),
        }
        (out_dir / "bench.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

        bench_pw_s = f"{bench_power:.1f}" if bench_power is not None else "n/a"
        lines = [
            f"OM           : {a.om}",
            f"输入          : 1x3x{height}x{width} fp32",
            f"warmup/runs  : {a.warmup}/{a.runs}",
            f"exec  (ms)   : mean={es['mean']:.2f} p50={es['p50']:.2f} "
            f"p90={es['p90']:.2f} p99={es['p99']:.2f} max={es['max']:.2f}",
            f"e2e   (ms)   : mean={es2['mean']:.2f} p50={es2['p50']:.2f}",
            f"FPS(exec)    : {fps:.2f}",
            f"功耗 (W)     : idle={pw['idle'].get('mean', float('nan')):.1f} "
            f"bench={bench_pw_s} (max {pw['bench'].get('max', float('nan')):.1f})",
        ]
        if fps_per_w:
            lines.append(f"FPS/W        : {fps_per_w:.3f}")
        lines.append(f"产物          : {out_dir / 'bench.json'}")
        txt = "\n".join(lines)
        (out_dir / "bench.txt").write_text(txt + "\n", encoding="utf-8")
        print("\n" + txt)
    finally:
        model.destroy()


if __name__ == "__main__":
    main()
