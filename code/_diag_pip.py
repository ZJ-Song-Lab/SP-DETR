# -*- coding: utf-8 -*-
"""诊断 pip 是否卡死: 运行时长 / CPU / 网络流量 / 临时下载目录增长。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from remote_utils import Remote  # noqa: E402

r = Remote()
print("== pip 进程运行时长/CPU ==")
r.exec("ps -o pid,etime,pcpu,stat,cmd -p 3161 2>/dev/null || echo PIP_GONE", check=False)
print("== 两次采样 /proc/3161/io（间隔5s，看是否仍有读写）==")
r.exec("cat /proc/3161/io 2>/dev/null | grep -E 'read_bytes|write_bytes'; sleep 5; echo '---- 5s后 ----'; cat /proc/3161/io 2>/dev/null | grep -E 'read_bytes|write_bytes'", check=False, timeout=60)
print("== pip 临时下载目录（最新下载的包）==")
r.exec("ls -lt /tmp/pip-* 2>/dev/null | head -5; find /tmp -maxdepth 3 -name '*.whl' -mmin -3 2>/dev/null | head -5", check=False)
print("== pip 子进程（解压/构建）==")
r.exec("ps --ppid 3161 -o pid,etime,pcpu,cmd 2>/dev/null || echo NO_CHILD", check=False)
r.close()
