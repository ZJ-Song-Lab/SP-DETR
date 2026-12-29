# -*- coding: utf-8 -*-
"""ACM 板上评测全流程驱动（本机运行，经 paramiko SSH 操作 Atlas 200I DK）。

流程（复刻 M1 先例，见 runs/atlas_m1_fp16）:
  1. 上传 ONNX（rfdetr_nano_ssdd512_acm.onnx）与 ATC 排队脚本到板；
  2. 板上 nohup 启动 atc_acm_512_queue.sh（等共享板空闲后 ATC 转 OM）；
  3. 轮询 OM 产出（上限 120 分钟）；
  4. 板上 acl_infer.py 全 test 集推理（46 图，与 M1 同参：conf 0.3）；
  5. 拉回 coco_results.json 至 runs/atlas_acm/results_acm_nano/。

用法:
  python run_acm_board.py            # 全流程（各步幂等：OM/结果已存在则跳过）
  python run_acm_board.py --stage infer   # 只跑板上推理（OM 已就绪时）
  python run_acm_board.py --stage fetch   # 只拉回结果
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from board_utils import board_exec, board_put, board_get

ROOT = Path(__file__).resolve().parents[1]  # code/
BOARD_EXP = "/root/atlas_exp"
ONNX_LOCAL = ROOT / "runs/atlas_acm/onnx/rfdetr_nano_ssdd512_acm.onnx"
OM_BOARD = f"{BOARD_EXP}/rfdetr_nano_ssdd512_acm.om"
RESULT_LOCAL = ROOT / "runs/atlas_acm/results_acm_nano"


def stage_upload():
    assert ONNX_LOCAL.exists(), f"缺 {ONNX_LOCAL}（先跑 export_acm_onnx.py）"
    board_put(str(ROOT / "atlas/atc_acm_512_queue.sh"), f"{BOARD_EXP}/atc_acm_512_queue.sh")
    board_put(str(ONNX_LOCAL), f"{BOARD_EXP}/rfdetr_nano_ssdd512_acm.onnx")
    board_exec(f"chmod +x {BOARD_EXP}/atc_acm_512_queue.sh")


def stage_atc():
    rc, text = board_exec(f"ls -la {OM_BOARD} 2>/dev/null")
    if ".om" in text and "No such file" not in text:
        print(f"[atc] OM 已存在，跳过")
        return True
    board_exec(
        f"cd {BOARD_EXP} && nohup bash atc_acm_512_queue.sh "
        f"< /dev/null > atc_acm_512.log 2>&1 & echo LAUNCHED"
    )
    print("[atc] ATC 排队脚本已启动（等共享板空闲），日志 atc_acm_512.log")
    return False


def wait_om(timeout_min=120):
    t0 = time.time()
    while time.time() - t0 < timeout_min * 60:
        rc, text = board_exec(f"ls -la {OM_BOARD} 2>/dev/null")
        if ".om" in text and "No such file" not in text:
            print(f"[om] {text.strip()}")
            return True
        if time.time() - t0 > 120:
            rc, log = board_exec(f"tail -5 {BOARD_EXP}/atc_acm_512.log 2>/dev/null")
            print(f"[wait] 已等 {int((time.time()-t0)/60)} 分钟，ATC 日志尾部:\n{log}")
        time.sleep(60)
    print("[timeout] OM 未产出，查板上 atc_acm_512.log")
    return False


def stage_infer():
    rc, text = board_exec(f"ls -la {OM_BOARD} 2>/dev/null")
    assert ".om" in text and "No such file" not in text, "OM 不存在，先完成 ATC"
    # 与 M1 同参：全 test 集、conf 0.3
    board_exec(
        f"cd {BOARD_EXP} && . /usr/local/Ascend/ascend-toolkit/set_env.sh && "
        f"PYTHONPATH=/root/atlas_exp/pylibs_np1:/root/atlas_exp/pylibs:$PYTHONPATH "
        f"python3 acl_infer.py --om {OM_BOARD} --input data "
        f"--ann data/_annotations.coco.json --out results_acm_nano --conf 0.3 --vis 0",
        timeout=3600,
    )


def stage_fetch():
    RESULT_LOCAL.mkdir(parents=True, exist_ok=True)
    board_get(f"{BOARD_EXP}/results_acm_nano/coco_results.json",
              str(RESULT_LOCAL / "coco_results.json"))
    print(f"[fetch] 完成，本地评估: python atlas/post_eval.py --dt {RESULT_LOCAL/'coco_results.json'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["all", "upload", "atc", "infer", "fetch"], default="all")
    a = ap.parse_args()
    if a.stage in ("all", "upload"):
        stage_upload()
    if a.stage in ("all", "atc"):
        if not stage_atc() and a.stage == "all":
            wait_om()
    if a.stage in ("all", "infer"):
        stage_infer()
    if a.stage in ("all", "fetch"):
        stage_fetch()


if __name__ == "__main__":
    main()
