# -*- coding: utf-8 -*-
"""paramiko SSH/SFTP 远程操作封装。

被 run_upload.py / run_train.py 使用；也可单独测试连接:
    python remote_utils.py ping
"""
import json
import sys
import time
from pathlib import Path

try:
    import paramiko
except ImportError:  # pragma: no cover
    paramiko = None

CODE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = CODE_DIR / "server_config.json"

TEMPLATE = {
    "_说明": "远程 GPU 训练服务器连接信息（新服务器开机后填写 host/password 即可）",
    "host": "",
    "port": 22,
    "user": "root",
    "password": "",
    "python": "",
    "workspace": "/root/autodl-tmp/rfdetr_ssdd",
    "data_dir": "/root/autodl-tmp/data/ssdd_roboflow",
}


def load_config() -> dict:
    """读取 server_config.json，未填写 host/password 时给出明确报错。"""
    if not CONFIG_PATH.exists():
        CONFIG_PATH.write_text(
            json.dumps(TEMPLATE, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        raise SystemExit("已生成 server_config.json 模板，请填写 host/port/user/password 后重试")
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    if not cfg.get("host"):
        raise SystemExit("server_config.json: host 未填写（服务器已开机后请补充连接信息）")
    if not cfg.get("password"):
        raise SystemExit("server_config.json: password 未填写")
    cfg.setdefault("port", 22)
    cfg.setdefault("user", "root")
    cfg.setdefault("python", "")
    cfg.setdefault("workspace", TEMPLATE["workspace"])
    cfg.setdefault("data_dir", TEMPLATE["data_dir"])
    return cfg


class Remote:
    """SSH/SFTP 客户端。exec 执行命令，put/get 传文件（带进度）。"""

    def __init__(self, cfg: dict | None = None, connect: bool = True):
        if paramiko is None:
            raise SystemExit("缺少 paramiko，请先执行: pip install paramiko")
        self.cfg = cfg or load_config()
        self.ssh = paramiko.SSHClient()
        self.ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
        self._py: str | None = None
        if connect:
            self.connect()

    def connect(self):
        print(f"[ssh] 连接 {self.cfg['user']}@{self.cfg['host']}:{self.cfg['port']} ...")
        self.ssh.connect(
            self.cfg["host"],
            port=int(self.cfg["port"]),
            username=self.cfg["user"],
            password=self.cfg["password"],
            timeout=25,
            banner_timeout=25,
            auth_timeout=25,
        )
        print("[ssh] 连接成功")

    @property
    def python(self) -> str:
        """远程 python 解释器路径（缓存探测结果）。"""
        if self._py:
            return self._py
        cand = [self.cfg["python"], "/root/miniconda3/bin/python", "python3"]
        for c in cand:
            if not c:
                continue
            rc, out = self.exec(f"{c} --version 2>/dev/null", check=False, show=False)
            if rc == 0 and "Python" in out:
                self._py = c
                return c
        raise SystemExit("找不到远程 python（请把 server_config.json 的 python 字段填成绝对路径）")

    def exec(self, cmd: str, timeout: int = 900, check: bool = True, show: bool = True):
        """执行远程命令，返回 (rc, stdout+stderr 文本)。"""
        _, stdout, stderr = self.ssh.exec_command(cmd, timeout=timeout)
        out = stdout.read().decode("utf-8", "replace")
        err = stderr.read().decode("utf-8", "replace")
        rc = stdout.channel.recv_exit_status()
        text = out + (("\n[stderr]\n" + err) if err.strip() else "")
        if show:
            print(text if text.strip() else "(无输出)")
        if check and rc != 0:
            raise RuntimeError(f"远程命令失败 rc={rc}: {cmd}\n{text[-2000:]}")
        return rc, text

    # ------------------------------------------------------------------ SFTP
    def _sftp_makedirs(self, sftp, remote_dir: str):
        parts = [p for p in remote_dir.split("/") if p]
        cur = ""
        for p in parts:
            cur += "/" + p
            try:
                sftp.stat(cur)
            except FileNotFoundError:
                sftp.mkdir(cur)

    def put(self, local, remote, label: str = ""):
        """上传文件（带进度），自动创建远程父目录。"""
        local = Path(local)
        remote = str(remote).replace("\\", "/")
        sftp = self.ssh.open_sftp()
        try:
            self._sftp_makedirs(sftp, remote.rsplit("/", 1)[0])
            size = local.stat().st_size
            shown = [0]

            def cb(done, total):
                pct = int(done * 100 / max(total, 1))
                if pct - shown[0] >= 5 or done == total:
                    shown[0] = pct
                    print(f"\r[put] {label or local.name} {pct:3d}% ({done/1e6:.1f}/{total/1e6:.1f}MB)", end="")
                if done == total:
                    print()

            t0 = time.time()
            sftp.put(str(local), remote, callback=cb)
            print(f"[put] {label or local.name} -> {remote} 完成 "
                  f"({size/1e6:.1f}MB, {time.time()-t0:.0f}s)")
        finally:
            sftp.close()

    def get(self, remote, local, label: str = ""):
        """下载文件。"""
        remote = str(remote).replace("\\", "/")
        local = Path(local)
        local.parent.mkdir(parents=True, exist_ok=True)
        sftp = self.ssh.open_sftp()
        try:
            st = sftp.stat(remote)
            shown = [0]

            def cb(done, total):
                pct = int(done * 100 / max(total, 1))
                if pct - shown[0] >= 5 or done == total:
                    shown[0] = pct
                    print(f"\r[get] {label or Path(remote).name} {pct:3d}%", end="")
                if done == total:
                    print()

            t0 = time.time()
            sftp.get(remote, str(local), callback=cb)
            print(f"[get] {remote} -> {local} 完成 ({st.st_size/1e6:.1f}MB, {time.time()-t0:.0f}s)")
        finally:
            sftp.close()

    def get_dir(self, remote_dir, local_dir, label: str = ""):
        """递归下载目录。"""
        remote_dir = str(remote_dir).replace("\\", "/")
        local_dir = Path(local_dir)
        sftp = self.ssh.open_sftp()
        try:
            entries = sftp.listdir_attr(remote_dir)
            for e in entries:
                rpath = f"{remote_dir}/{e.filename}"
                lpath = local_dir / e.filename
                from stat import S_ISDIR

                if S_ISDIR(e.st_mode):
                    self.get_dir(rpath, lpath, label)
                else:
                    self.get(rpath, lpath, label)
        finally:
            sftp.close()

    def close(self):
        try:
            self.ssh.close()
        except Exception:
            pass


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "ping":
        r = Remote()
        r.exec("hostname && uname -a && nvidia-smi --query-gpu=name,memory.total --format=csv")
        r.exec("df -h /root/autodl-tmp 2>/dev/null || df -h ~")
        print("远程 python:", r.python)
        r.close()
    else:
        print("用法: python remote_utils.py ping")
