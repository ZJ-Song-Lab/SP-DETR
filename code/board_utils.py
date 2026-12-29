# -*- coding: utf-8 -*-
"""Atlas 200I DK 板端操作辅助（paramiko SSH）。用法: python board_utils.py <cmd...>"""
import sys
from pathlib import Path

import paramiko

HOST, PORT, USER, PWD = "192.168.0.2", 22, "root", "root"


def board_exec(cmd: str, timeout: int = 600):
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(HOST, port=PORT, username=USER, password=PWD, timeout=15)
    try:
        _, out, err = ssh.exec_command(cmd, timeout=timeout)
        o = out.read().decode("utf-8", "replace")
        e = err.read().decode("utf-8", "replace")
        rc = out.channel.recv_exit_status()
        text = o + (("\n[stderr]\n" + e) if e.strip() else "")
        print(text if text.strip() else "(无输出)")
        return rc, text
    finally:
        ssh.close()


def board_put(local: str, remote: str):
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(HOST, port=PORT, username=USER, password=PWD, timeout=15)
    try:
        sftp = ssh.open_sftp()
        import time
        t0 = time.time()
        sftp.put(local, remote)
        st = sftp.stat(remote)
        print(f"[put] {local} -> {remote} 完成 ({st.st_size/1e6:.1f}MB, {time.time()-t0:.0f}s)")
        sftp.close()
    finally:
        ssh.close()


def board_get(remote: str, local: str):
    ssh = paramiko.SSHClient()
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.connect(HOST, port=PORT, username=USER, password=PWD, timeout=15)
    try:
        sftp = ssh.open_sftp()
        import time
        from pathlib import Path as _P
        _P(local).parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        sftp.get(remote, local)
        print(f"[get] {remote} -> {local} 完成 ({_P(local).stat().st_size/1e6:.2f}MB, {time.time()-t0:.0f}s)")
        sftp.close()
    finally:
        ssh.close()


if __name__ == "__main__":
    if sys.argv[1] == "put":
        board_put(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "get":
        board_get(sys.argv[2], sys.argv[3])
    else:
        board_exec(" ".join(sys.argv[1:]))
