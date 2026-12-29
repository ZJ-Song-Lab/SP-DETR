# -*- coding: utf-8 -*-
"""现场快照: setup/队列/训练进程 + GPU + 队列日志。"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from remote_utils import Remote  # noqa: E402
import watch_m1  # noqa: E402

r = Remote()
print("== setup/pip 进程 ==")
r.exec('pgrep -af "setup_env[.]sh|pi[p] install" || echo NO_SETUP', check=False)
st = watch_m1.probe(r)
r.close()
watch_m1.show(st)
