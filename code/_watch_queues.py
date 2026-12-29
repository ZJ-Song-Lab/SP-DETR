# -*- coding: utf-8 -*-
"""三队列看护（本地跑，SSH 到远程 GPU）。

用法:
    python _watch_queues.py --once   # 单次巡检，打印原始状态后退出
    python _watch_queues.py          # 轮询(默认10min)，以下情况退出并通知:
        阶段切换 M1->ACM->HRSID / 全部完成 / 链路疑似死亡 / SSH 连续失联
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from remote_utils import Remote  # noqa: E402

WS = "/root/autodl-tmp/rfdetr_ssdd"
POLL_SEC = 600
DEAD_N = 2   # 连续 N 次无进程才判死（防队列间空隙误报）
SSH_N = 3    # 连续 N 次 SSH 失败才告警

M1_GROUPS = ["nano_s13", "nano_s23", "small_s13", "small_s23", "nano_s7", "small_s7"]

CHK = (
    "date '+NOW %F %T'; "
    "nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; "
    "echo PROCS; pgrep -af 'queue_m1.sh|queue_acm.sh|queue_hrsid.sh|train_ssdd.py|"
    "train_acm.py|eval_ssdd.py|eval_acm.py|ghost_attribution|fppi_eval|summarize_acm' "
    "| grep -v pgrep || true; "
    "echo STATE; "
    f"for g in {' '.join(M1_GROUPS)}; do o={WS}/output_$g; printf 'm1_%s ' $g; "
    "if [ -f $o/eval_results.json ]; then echo done; "
    "elif [ -f $o/checkpoint_best_total.pth ]; then echo trained; "
    "elif [ -f $o/last.ckpt ]; then echo partial; else echo none; fi; done; "
    f"o={WS}/output_acm_nano_s13; printf 'acm_train '; "
    "if [ -f $o/TRAIN_DONE ]; then echo done; "
    "elif [ -f $o/last.ckpt ]; then echo partial; else echo none; fi; "
    f"echo acm_eval_done $(ls -d {WS}/eval_acm/*/DONE 2>/dev/null | wc -l); "
    f"echo fppi_groups $(ls -d {WS}/fppi_acm/*/ 2>/dev/null | wc -l); "
    f"[ -f {WS}/acm_summary.md ] && echo acm_summary yes || echo acm_summary no; "
    f"o={WS}/output_hrsid_nano_s7; printf 'hrsid '; "
    "if [ -f $o/eval_results.json ]; then echo done; "
    "elif [ -f $o/last.ckpt ]; then echo partial; else echo none; fi; "
    "echo LOGS; "
    f"tail -n 1 {WS}/logs/queue_m1.log 2>/dev/null; "
    f"tail -n 1 {WS}/logs/queue_acm.log 2>/dev/null; "
    f"tail -n 1 {WS}/logs/queue_hrsid.log 2>/dev/null; "
    f"tail -n 3 {WS}/logs/queue_all_console.log 2>/dev/null; "
    "echo END"
)


def parse(text):
    st = {"now": "", "gpu": "", "procs": [], "m1": {}, "acm": "none", "acm_eval": 0,
          "fppi": 0, "summary": "no", "hrsid": "none", "logs": []}
    sect = None
    for ln in text.splitlines():
        s = ln.strip()
        if not s:
            continue
        if s == "PROCS":
            sect = "p"; continue
        if s == "STATE":
            sect = "s"; continue
        if s == "LOGS":
            sect = "l"; continue
        if s == "END":
            break
        if sect is None:
            if s.startswith("NOW "):
                st["now"] = s[4:]
            else:
                st["gpu"] = s
        elif sect == "p":
            st["procs"].append(s)
        elif sect == "s":
            p = s.split()
            key, val = p[0], (p[1] if len(p) > 1 else "")
            if key in ("acm_eval_done", "fppi_groups"):
                st["acm_eval" if key == "acm_eval_done" else "fppi"] = int(val or 0)
            elif key in ("acm_train", "hrsid"):
                st["acm" if key == "acm_train" else "hrsid"] = val or "none"
            elif key == "acm_summary":
                st["summary"] = val or "no"
            elif key.startswith("m1_"):
                st["m1"][key[3:]] = val or "none"
        else:
            st["logs"].append(s)
    return st


def active_phase(procs):
    """当前队列阶段：取非父进程的 queue_*.sh 子进程。"""
    ph = None
    for ln in procs:
        if "bash -c" in ln:
            continue  # 串联父进程 cmdline 含三个脚本名，跳过
        for key, tag in [("queue_m1.sh", "M1"), ("queue_acm.sh", "ACM"),
                         ("queue_hrsid.sh", "HRSID")]:
            if key in ln:
                ph = tag
    return ph


def detail(st):
    m1 = " ".join(f"{g}:{v}" for g, v in st["m1"].items())
    logs = " | ".join(x for x in st["logs"] if x)
    return (f"now={st['now']} gpu={st['gpu']}\n  m1[{m1}]\n"
            f"  acm_train={st['acm']} acm_eval={st['acm_eval']} fppi={st['fppi']} "
            f"summary={st['summary']} hrsid={st['hrsid']}\n  logs: {logs}")


def main():
    r = Remote()
    if "--once" in sys.argv:
        r.exec(CHK, timeout=180, check=False)
        return 0
    t0 = time.time()
    prev, dead, sshfail = None, 0, 0
    while True:
        try:
            rc, text = r.exec(CHK, timeout=150, check=False, show=False)
            st = parse(text) if rc == 0 else None
        except Exception as e:
            st = None
            print(f"[watch] SSH 异常: {e}", flush=True)
            try:
                r.close()
            except Exception:
                pass
            try:
                r = Remote()
                print("[watch] 已重连", flush=True)
            except Exception as e2:
                print(f"[watch] 重连失败: {e2}", flush=True)
        if st is None:
            sshfail += 1
            print(f"[watch {(time.time()-t0)/60:.0f}min] SSH 失败 x{sshfail}", flush=True)
            if sshfail >= SSH_N:
                print("ALERT: SSH 连续失联，请人工检查实例（可能关机/到期）", flush=True)
                return 3
            time.sleep(60)
            continue
        sshfail = 0
        ph = active_phase(st["procs"])
        m1d = sum(1 for v in st["m1"].values() if v == "done")
        print(f"[watch {(time.time()-t0)/60:.0f}min] {st['now']} phase={ph} gpu={st['gpu']} "
              f"m1={m1d}/6 acm_train={st['acm']} eval={st['acm_eval']} fppi={st['fppi']} "
              f"hrsid={st['hrsid']}", flush=True)
        if st["hrsid"] == "done":
            print("ALL_DONE: 三队列全部完成，可开始取回产物 "
                  "(download-m1 -> download-acm -> download-hrsid)", flush=True)
            print(detail(st), flush=True)
            return 0
        if ph is None:
            dead += 1
            if dead >= DEAD_N:
                print(f"ALERT: 连续 {dead} 次无队列进程且未全部完成，需排查"
                      "logs/queue_all_console.log 后重启串联命令续训", flush=True)
                print(detail(st), flush=True)
                return 2
        else:
            dead = 0
            if prev is not None and ph != prev:
                print(f"TRANSITION: {prev} -> {ph} 阶段切换，请确认交接后重启看护", flush=True)
                print(detail(st), flush=True)
                return 0
            prev = ph
        time.sleep(POLL_SEC)


if __name__ == "__main__":
    sys.exit(main() or 0)
