# -*- coding: utf-8 -*-
"""M1 自动驾驶: 等 setup 结束 -> 验证环境 -> 自动启动队列 -> 持续监控到队列结束。

退出码: 0=六组全部完成; 1=任一环节失败(原因见输出); 2=等待 setup 超时
整个流程在一个后台任务里跑完，结束时会自动通知。
"""
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from remote_utils import Remote  # noqa: E402
import watch_m1  # noqa: E402

SETUP_PAT = "setup_env[.]sh|pi[p] install"
PY = "/root/miniconda3/bin/python"


def setup_running(r: Remote) -> bool:
    rc, out = r.exec(f'pgrep -af "{SETUP_PAT}" || true', check=False, show=False)
    return bool(out.strip())


def env_ready(r: Remote) -> bool:
    ok = True
    checks = [
        f"{PY} -c 'import torch; print(torch.__version__, torch.cuda.is_available())'",
        f"{PY} -c 'import rfdetr; print(rfdetr.__file__)'",
        f"{PY} -c 'from rfdetr.training import RFDETRDataModule, RFDETRModelModule, build_trainer; print(\"API_OK\")'",
        f"{PY} -c 'from rfdetr.config import TrainConfig; import inspect; "
        "sig = inspect.signature(TrainConfig); "
        "assert all(f in sig.parameters for f in "
        '("early_stopping_patience", "expanded_scales", "resume", "class_names")); '
        "print(\"FIELDS_OK\")'",
    ]
    for c in checks:
        rc, _ = r.exec(c, check=False, show=False)
        if rc != 0:
            print(f"[autopilot] 验证失败: {c}")
            ok = False
    return ok


# ---------------------------------------------------------------- 1) 等 setup
print("[autopilot] 阶段1: 等待远程 setup 结束（最长 40 分钟）...")
deadline = time.time() + 40 * 60
while True:
    r = Remote()
    running = setup_running(r)
    r.close()
    if not running:
        print(f"[autopilot] setup 进程已结束（{time.strftime('%H:%M:%S')}）")
        break
    if time.time() > deadline:
        print("[autopilot] 等待 setup 超时 40 分钟，退出码 2")
        sys.exit(2)
    print(f"[autopilot] setup 仍在运行 {time.strftime('%H:%M:%S')}，60s 后再看")
    time.sleep(60)

time.sleep(5)  # pip 落盘缓冲

# ---------------------------------------------------------------- 2) 验证环境
print("[autopilot] 阶段2: 验证 rfdetr 环境 ...")
r = Remote()
if not env_ready(r):
    r.close()
    print("[autopilot] 环境验证失败（setup 可能中途出错），退出码 1")
    sys.exit(1)
r.close()
print("[autopilot] 环境就绪")

# ---------------------------------------------------------------- 3) 启动队列
print("[autopilot] 阶段3: 启动 M1 队列 ...")
import argparse
import run_train  # noqa: E402

r = Remote()
cmd_queue_ok = False
try:
    run_train.cmd_queue(r, argparse.Namespace(with_base=False))
    cmd_queue_ok = True
finally:
    r.close()
if not cmd_queue_ok:
    sys.exit(1)

# ---------------------------------------------------------------- 4) 持续监控
print("[autopilot] 阶段4: 进入监控循环（每 10 分钟一次，直到队列结束）...")
cfg = r.cfg
miss = 0
while True:
    try:
        rr = Remote(cfg)
        st = watch_m1.probe(rr)
        rr.close()
        watch_m1.show(st)
    except Exception as e:
        print(f"[autopilot] 探测异常: {e!r}，10 分钟后重试")
        time.sleep(10 * 60)
        continue

    if st["end_marker"]:
        if "fail=0" in st["end_marker"] and all(
                g.endswith("EVAL_DONE") for g in st["groups"]):
            print("\n[autopilot] M1 六组全部完成！下一步: python run_train.py download-m1")
            sys.exit(0)
        print(f"\n[autopilot] 队列结束但有组未完成: {st['end_marker']}")
        sys.exit(1)

    if not st["procs"]:
        miss += 1
        print(f"[autopilot] 无进程且无结束标记（连续 {miss}/3 轮）")
        if miss >= 3:
            print("[autopilot] 队列疑似中途死亡，需人工检查")
            sys.exit(1)
    else:
        miss = 0

    time.sleep(10 * 60)
