# -*- coding: utf-8 -*-
"""看首组 nano_s13 训练日志尾部 + metrics。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from remote_utils import Remote  # noqa: E402

r = Remote()
ws = r.cfg["workspace"]
print("== nano_s13 训练日志尾部 ==")
r.exec(f"tail -n 25 {ws}/logs/nano_s13.log", check=False)
print("== metrics.csv ==")
r.exec(f"test -f {ws}/output_nano_s13/metrics.csv && cat {ws}/output_nano_s13/metrics.csv "
       "|| echo '(尚无 metrics——首个 epoch 未完成，正常)'", check=False)
r.close()
