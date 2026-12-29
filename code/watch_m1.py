# -*- coding: utf-8 -*-
"""M1 队列本地监控器（配合 run_train.py queue 使用）。

用法:
    python watch_m1.py --once            # 单次状态检查后退出
    python watch_m1.py                    # 持续监控：每 --interval 分钟轮询一次，
                                          #   直到 M1 队列结束（成功/失败）才退出

判定（持续模式）:
    - logs/queue_m1.log 出现 "队列结束（fail=0）" 且六组 eval_results.json 齐全 -> 退出码 0
    - 出现 "fail=1"，或连续 3 轮无进程且无结束标记（队列疑似中途死亡）-> 退出码 1

每次轮询输出: 时间 / GPU 占用 / 队列与训练进程 / 六组状态 / 队列日志尾部 /
当前组的 metrics.csv 与训练日志尾部。SSH 每轮重连，断线自动跳过该轮。
"""
import argparse
import re
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from remote_utils import Remote, load_config  # noqa: E402

GROUPS = ["nano_s13", "nano_s23", "small_s13", "small_s23", "nano_s7", "small_s7"]
# 中括号防 bash -c 包装进程自匹配（run_train.py 同款技巧）
PROC_RE = "train_ssdd[.]py|queue_m1[.]sh|eval_ssdd[.]py"


def probe(r: Remote) -> dict:
    ws = r.cfg["workspace"]
    st = {"ts": datetime.now().strftime("%F %T")}

    rc, out = r.exec(f'pgrep -af "{PROC_RE}" || true', check=False, show=False)
    st["procs"] = [l for l in out.strip().splitlines() if l.strip()]

    rc, out = r.exec(
        "nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu "
        "--format=csv,noheader", check=False, show=False)
    st["gpu"] = out.strip()

    groups = []
    for g in GROUPS:
        rc, out = r.exec(
            f"test -f {ws}/output_{g}/eval_results.json && echo EVAL_DONE"
            f" || (test -f {ws}/output_{g}/checkpoint_best_total.pth && echo CKPT_ONLY || echo MISSING)",
            check=False, show=False)
        groups.append(f"{g}={out.strip()}")
    st["groups"] = groups

    rc, out = r.exec(f"tail -n 10 {ws}/logs/queue_m1.log 2>/dev/null || true",
                     check=False, show=False)
    st["qlog_tail"] = out.strip().splitlines()
    rc, out = r.exec(f'grep -a "队列结束" {ws}/logs/queue_m1.log 2>/dev/null | tail -n 1',
                     check=False, show=False)
    st["end_marker"] = out.strip()

    # 正在训练/评估的组 -> 指标尾部
    cur = ""
    for line in st["procs"]:
        m = re.search(r"output_([A-Za-z0-9_]+)", line)
        if m and m.group(1) in GROUPS:
            cur = m.group(1)
            break
    st["current"] = cur
    if cur:
        rc, out = r.exec(f"tail -n 2 {ws}/output_{cur}/metrics.csv 2>/dev/null || true",
                         check=False, show=False)
        st["metrics_tail"] = out.strip()
        rc, out = r.exec(f"tail -n 3 {ws}/logs/{cur}.log 2>/dev/null || true",
                         check=False, show=False)
        st["train_log_tail"] = out.strip()
    else:
        st["metrics_tail"] = st["train_log_tail"] = ""
    return st


def show(st: dict):
    print(f"\n===== {st['ts']} =====")
    print(f"GPU: {st['gpu'] or '(n/a)'}")
    if st["procs"]:
        for l in st["procs"]:
            print("PROC:", l[:170])
    else:
        print("PROC: (无 —— 队列未在运行)")
    print("GROUPS: " + " | ".join(st["groups"]))
    if st["qlog_tail"]:
        print("QLOG 尾部:")
        for l in st["qlog_tail"]:
            print("  ", l[:170])
    if st["current"]:
        print(f"当前组: {st['current']}")
        if st["metrics_tail"]:
            print("  metrics:", " || ".join(x[:130] for x in st["metrics_tail"].splitlines()))
        for l in st["train_log_tail"].splitlines()[-2:]:
            print("  trainlog:", l[:170])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true", help="只检查一次就退出")
    ap.add_argument("--interval", type=float, default=10, help="轮询间隔分钟数（默认 10）")
    a = ap.parse_args()
    cfg = load_config()

    if a.once:
        r = Remote(cfg)
        st = probe(r)
        r.close()
        show(st)
        return

    miss = 0
    while True:
        try:
            r = Remote(cfg)
            st = probe(r)
            r.close()
            show(st)
        except Exception as e:  # SSH 断线等瞬时故障：跳过本轮
            print(f"[watch] 探测异常: {e!r}（{a.interval:.0f} 分钟后重试）")
            time.sleep(a.interval * 60)
            continue

        if st["end_marker"]:
            if "fail=0" in st["end_marker"] and all(
                    g.endswith("EVAL_DONE") for g in st["groups"]):
                print("\n[watch] M1 队列全部完成（fail=0，六组 eval 齐全）—— 可以 download-m1")
                sys.exit(0)
            print(f"\n[watch] 队列已结束但未全部成功: {st['end_marker']}")
            sys.exit(1)

        if not st["procs"]:
            miss += 1
            print(f"[watch] 无进程且无结束标记（连续 {miss}/3 轮）")
            if miss >= 3:
                print("[watch] 队列疑似中途死亡，需人工检查。")
                sys.exit(1)
        else:
            miss = 0

        time.sleep(a.interval * 60)


if __name__ == "__main__":
    main()
