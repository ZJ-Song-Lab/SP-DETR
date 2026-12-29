# -*- coding: utf-8 -*-
"""M1/HRSID 组质量抽查：eval mAP + 实际训练 epoch 数。
用法: python _check_m1.py [组名...]（默认 nano_s13 nano_s23）"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from remote_utils import Remote  # noqa: E402

WS = "/root/autodl-tmp/rfdetr_ssdd"
groups = sys.argv[1:] or ["nano_s13", "nano_s23"]

r = Remote()
for g in groups:
    print(f"\n===== {g} =====")
    r.exec(f"cat {WS}/output_{g}/eval_results.json 2>/dev/null || echo '(无 eval_results)'",
           check=False)
    r.exec(f"wc -l < {WS}/output_{g}/metrics.csv 2>/dev/null && "
           f"tail -n 1 {WS}/output_{g}/metrics.csv 2>/dev/null || echo '(无 metrics)'",
           check=False)
    r.exec(f"tail -n 30 {WS}/logs/{g}.log 2>/dev/null", check=False)
r.close()
