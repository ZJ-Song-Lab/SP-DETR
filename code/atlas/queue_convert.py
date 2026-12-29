# -*- coding: utf-8 -*-
"""共享板排队转换监视器：等其他用户 atc 结束 -> 启动本方 tap2 转换 -> 等 OM 产出。

用法: python queue_convert.py（后台运行，OM 就绪时打印 OM_READY）
"""
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from board_utils import board_exec

OM = "/root/atlas_exp/rfdetr_nano_tap2_fp32.om"

LAUNCH = (
    "cd /root/atlas_exp && . /usr/local/Ascend/ascend-toolkit/set_env.sh && "
    "nohup atc --model=rfdetr_nano_tap2.onnx --framework=5 "
    "--output=rfdetr_nano_tap2_fp32 --soc_version=Ascend310B4 "
    "--input_shape=input:1,3,512,512 --input_format=NCHW "
    "--precision_mode=must_keep_origin_dtype --log=error "
    "< /dev/null > atc_tap2_fp32.log 2>&1 & echo LAUNCHED"
)


def others_atc_count() -> int:
    """其他用户(HwHiAiUser)运行中的 atc.bin 进程数；连接失败返回 -1（下轮重试）。"""
    try:
        rc, text = board_exec("pgrep -u HwHiAiUser atc.bin | wc -l", timeout=30)
        m = re.search(r"\d+", text)
        return int(m.group()) if m else -1
    except Exception as e:
        print(f"[warn] SSH 抖动: {e}", flush=True)
        return -1


def om_exists() -> bool:
    try:
        rc, text = board_exec(f"ls -la {OM}", timeout=30)
        return "No such file" not in text and ".om" in text
    except Exception as e:
        print(f"[warn] SSH 抖动: {e}", flush=True)
        return False


def main():
    # 1) 等其他用户 atc 结束（最多 90 分钟）
    waited = 0
    while True:
        n = others_atc_count()
        if n == 0:
            break
        time.sleep(120)
        waited += 120
        print(f"[wait] 其他用户 atc 进程 {n} 个仍在跑（已等 {waited // 60} 分钟）", flush=True)
        if waited >= 90 * 60:
            print("[timeout] 等待他人转换超时，放弃")
            return

    # 2) 启动本方转换（稍等 30 秒避免其 worker 未完全退出）
    time.sleep(30)
    rc, text = board_exec(LAUNCH, timeout=60)
    print(f"[launch] rc={rc} {text}", flush=True)
    if "LAUNCHED" not in text:
        print("[fail] 启动失败，检查 /root/atlas_exp/atc_tap2_fp32.log")
        return

    # 3) 等本方 OM（最多 60 分钟）
    for i in range(60):
        time.sleep(60)
        if om_exists():
            rc, text = board_exec(f"ls -la {OM}", timeout=30)
            print("OM_READY")
            print(text)
            return
    print("[timeout] 60 分钟内未产出 OM", flush=True)


if __name__ == "__main__":
    main()
