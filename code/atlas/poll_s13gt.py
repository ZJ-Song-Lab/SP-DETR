# -*- coding: utf-8 -*-
"""轮询板上 gathertok s13 流水线：ATC -> 全 test -> results_s13gt/coco_results.json。
每 5 分钟一次，最多 100 分钟；完成后打印队列日志尾部。"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from board_utils import board_exec

OM = "/root/atlas_exp/rfdetr-nano-s13-gt-fp16.om"
RES = "/root/atlas_exp/results_s13gt/coco_results.json"

for i in range(21):
    rc, t = board_exec(
        f'ls -la {OM} 2>/dev/null | tr -s " "; ls -la {RES} 2>/dev/null | tr -s " "')
    if RES in t:
        print(f"[POLL {i}] results 就绪:\n{t}")
        rc, log = board_exec('tail -15 /root/atlas_exp/queue_s13gt.log')
        print(log)
        print("PIPELINE_DONE")
        break
    print(f"[POLL {i}] 未就绪（OM {'有' if OM in t else '无'}, results 无）")
    if i < 20:
        time.sleep(300)
else:
    print("TIMEOUT: 100 分钟未完成")
