# -*- coding: utf-8 -*-
"""远程训练编排 CLI（本地运行，通过 SSH 控制远程 GPU 服务器）。

前置: server_config.json 已填 host/password，且已执行 python run_upload.py all

命令:
    python run_train.py setup      # 远程安装环境（执行 remote/setup_env.sh）
    python run_train.py smoke      # 1 epoch 冒烟验证整条训练链路
    python run_train.py start      # nohup 后台启动正式训练（防重复启动）
    python run_train.py status     # 进程 / GPU / 日志尾部 / 指标 一览
    python run_train.py log        # 查看训练日志尾部（--lines 80，可反复执行）
    python run_train.py stop       # 停止训练进程
    python run_train.py eval       # 最佳权重评估 val + test（前台，写 eval_results.json）
    python run_train.py export     # 从最佳权重导出 ONNX
    python run_train.py download   # 下载全部产物到本地 code/remote_artifacts/
    python run_train.py queue      # M1 补齐队列（后台串行：4 组重跑 + 2 组补 eval；--with-base 连 base 重训）
    python run_train.py queue-status   # 队列进度：进程 / GPU / 日志 / 各组状态
    python run_train.py download-m1    # 队列产物分组取回到 remote_artifacts/output_*/

超参透传 train_ssdd.py（start/smoke 时生效）:
    --variant base --resolution 672 --epochs 100 --batch_size 4
    --grad_accum_steps 4 --lr 1e-4 --lr_encoder 1e-4 --no_multi_scale ...
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from remote_utils import CODE_DIR, Remote, load_config  # noqa: E402

ARTIFACTS = CODE_DIR / "remote_artifacts"


def paths(r: Remote) -> dict:
    cfg = r.cfg
    ws = cfg["workspace"]
    return {
        "ws": ws,
        "data": cfg["data_dir"],
        "output": f"{ws}/output",
        "smoke": f"{ws}/output_smoke",
        "log_file": f"{ws}/logs/train.log",
    }


def remote_exists(r: Remote, path: str) -> bool:
    rc, _ = r.exec(f"test -e '{path}'", check=False, show=False)
    return rc == 0


# ---------------------------------------------------------------- 命令实现

def cmd_setup(r: Remote, a):
    p = paths(r)
    r.exec(f"cd {p['ws']} && bash remote/setup_env.sh {p['ws']} {r.python}",
           timeout=3600)
    print("\n环境就绪。下一步: python run_train.py smoke（可选）或 python run_train.py start")


def cmd_smoke(r: Remote, a):
    p = paths(r)
    py = r.python
    flags = _train_flags(a)
    cmd = (f"cd {p['ws']} && PYTHONUNBUFFERED=1 {py} remote/train_ssdd.py "
           f"--dataset_dir {p['data']} --output_dir {p['smoke']} "
           f"--epochs 1 --no_multi_scale {flags}")
    print("[smoke] 1 epoch 冒烟训练开始（前台等待，用于验证环境/数据/显存）...")
    r.exec(cmd, timeout=7200)
    print("\n[smoke] 完成 —— 链路可用。下一步: python run_train.py start")


def _train_flags(a) -> str:
    parts = [
        f"--variant {a.variant}",
        f"--resolution {a.resolution}",
        f"--batch_size {a.batch_size}",
        f"--grad_accum_steps {a.grad_accum_steps}",
        f"--num_workers {a.num_workers}",
        f"--lr {a.lr}",
        f"--lr_encoder {a.lr_encoder}",
        f"--seed {a.seed}",
        f"--early_stopping_patience {a.early_stopping_patience}",
    ]
    if a.epochs:
        parts.append(f"--epochs {a.epochs}")
    if a.no_multi_scale:
        parts.append("--no_multi_scale")
    if a.resume:
        parts.append(f"--resume {a.resume}")
    return " ".join(parts)


def _running(r: Remote) -> bool:
    # paramiko exec 的 bash -c 包装进程命令行里含模式串会造成误报：
    # 转义点让正则匹配不到带反斜杠的自身，grep -v pgrep 再滤掉 pgrep 行
    rc, out = r.exec("pgrep -af 'train_ssdd\\.py' | grep -v pgrep",
                     check=False, show=False)
    return rc == 0 and out.strip() != ""


def cmd_start(r: Remote, a):
    p = paths(r)
    py = r.python
    if _running(r):
        print("训练进程已在运行（先 stop 或用 status 查看）:")
        r.exec("pgrep -af 'train_ssdd\\.py' | grep -v pgrep", check=False)
        return
    flags = _train_flags(a)
    cmd = (f"cd {p['ws']} && mkdir -p logs && "
           f"PYTHONUNBUFFERED=1 nohup {py} remote/train_ssdd.py "
           f"--dataset_dir {p['data']} --output_dir {p['output']} "
           f"{flags} > logs/train.log 2>&1 < /dev/null &")
    r.exec(cmd, show=False)
    time.sleep(6)
    if not _running(r):
        raise SystemExit("启动后未检测到训练进程，请查看日志: python run_train.py log")
    print("[start] 训练已后台启动，日志:", p["log_file"])
    r.exec(f"tail -n 15 {p['log_file']}", check=False)
    print("\n跟踪进度: python run_train.py status")


def cmd_status(r: Remote, a):
    p = paths(r)
    print("== 训练进程 ==")
    r.exec("pgrep -af 'train_ssdd\\.py' | grep -v pgrep || echo '(未在运行)'",
           check=False)
    print("== GPU ==")
    r.exec("nvidia-smi | head -20", check=False)
    print("== 日志尾部 ==")
    r.exec(f"test -f {p['log_file']} && tail -n {a.lines} {p['log_file']} "
           f"|| echo '(暂无日志)'", check=False)
    print("== 指标尾部 ==")
    r.exec(f"test -f {p['output']}/metrics.csv && "
           f"head -1 {p['output']}/metrics.csv && tail -n 3 {p['output']}/metrics.csv "
           f"|| echo '(暂无 metrics.csv)'", check=False)
    print("== 已有产物 ==")
    r.exec(f"ls -lh {p['output']} 2>/dev/null | "
           f"grep -E 'checkpoint|metrics|eval|onnx' || echo '(暂无产物)'", check=False)


def cmd_log(r: Remote, a):
    p = paths(r)
    r.exec(f"test -f {p['log_file']} && tail -n {a.lines} {p['log_file']} "
           f"|| echo '(暂无日志)'", check=False)


def cmd_stop(r: Remote, a):
    if not _running(r):
        print("没有正在运行的训练进程")
        return
    r.exec("pkill -f train_ssdd.py", check=False)
    time.sleep(4)
    if _running(r):
        r.exec("pkill -9 -f train_ssdd.py", check=False)
        time.sleep(2)
    print("已停止" if not _running(r) else "仍检测到进程，请手动检查")
    print("提示: output/last.ckpt 仍在，start 会自动续训")


def cmd_eval(r: Remote, a):
    p = paths(r)
    py = r.python
    if not remote_exists(r, f"{p['output']}/checkpoint_best_total.pth"):
        raise SystemExit(f"未找到 {p['output']}/checkpoint_best_total.pth，先训练")
    cmd = (f"cd {p['ws']} && {py} remote/eval_ssdd.py "
           f"--dataset_dir {p['data']} --output_dir {p['output']} "
           f"--variant {a.variant} --resolution {a.resolution}")
    r.exec(cmd, timeout=3600)
    print("\n下一步: python run_train.py export && python run_train.py download")


def cmd_export(r: Remote, a):
    p = paths(r)
    py = r.python
    if not remote_exists(r, f"{p['output']}/checkpoint_best_total.pth"):
        raise SystemExit("未找到 checkpoint_best_total.pth，先训练")
    cmd = (f"cd {p['ws']} && {py} remote/export_onnx.py "
           f"--output_dir {p['output']} "
           f"--variant {a.variant} --resolution {a.resolution}")
    r.exec(cmd, timeout=1800)
    print("\n下一步: python run_train.py download  取回 ONNX 后在 Atlas 上执行 atlas/atc_convert.sh")


def cmd_download(r: Remote, a):
    p = paths(r)
    ARTIFACTS.mkdir(exist_ok=True)
    print(f"下载到: {ARTIFACTS}")

    # 1) 单文件
    single = [
        (f"{p['output']}/checkpoint_best_total.pth", "最佳权重"),
        (f"{p['output']}/last.ckpt", "最新权重"),
        (f"{p['output']}/metrics.csv", "指标CSV"),
        (f"{p['output']}/eval_results.json", "评估结果"),
    ]
    for remote, label in single:
        if remote_exists(r, remote):
            r.get(remote, ARTIFACTS / Path(remote).name, label)
        else:
            print(f"[skip] {label}: {remote} 不存在")

    # 2) ONNX 目录
    onnx_dir = f"{p['output']}/onnx"
    if remote_exists(r, onnx_dir):
        r.get_dir(onnx_dir, ARTIFACTS / "onnx", "ONNX")
    else:
        print(f"[skip] ONNX 目录不存在（先 export）: {onnx_dir}")

    # 3) TensorBoard 事件文件
    try:
        sftp = r.ssh.open_sftp()
        try:
            names = [n for n in sftp.listdir(p["output"])
                     if n.startswith("events.out.tfevents")]
        finally:
            sftp.close()
        tb = ARTIFACTS / "tensorboard"
        for n in names:
            r.get(f"{p['output']}/{n}", tb / n, "tfevents")
        if not names:
            print("[skip] 无 tfevents 文件")
    except FileNotFoundError:
        print("[skip] output 目录不存在")

    print("\n下载完成。内容:")
    for f in sorted(ARTIFACTS.rglob("*")):
        if f.is_file():
            print(f"  {f.relative_to(ARTIFACTS)}  ({f.stat().st_size/1e6:.1f} MB)")


# ---------------------------------------------------------------- M1 补齐队列

M1_RERUN = ["nano_s13", "nano_s23", "small_s13", "small_s23"]  # ckpt 丢失或未跑成，队列重跑
M1_EVAL_ONLY = ["nano_s7", "small_s7"]             # 幸存 checkpoint 上传后仅补 eval


def cmd_queue(r: Remote, a):
    p = paths(r)
    ws = p["ws"]
    rc, out = r.exec("pgrep -af 'queue_m1\\.sh|train_ssdd\\.py' | grep -v pgrep",
                     check=False, show=False)
    if rc == 0 and out.strip():
        raise SystemExit("已有队列/训练进程在运行:\n" + out.strip())
    if not remote_exists(r, f"{ws}/remote/queue_m1.sh"):
        raise SystemExit(f"未找到 {ws}/remote/queue_m1.sh，先执行: python run_upload.py code")
    r.exec(f"cd {ws} && bash -n remote/queue_m1.sh && echo 'SYNTAX_OK'")  # 远端语法自检
    base_env = "INCLUDE_BASE=1 " if a.with_base else ""
    cmd = (f"cd {ws} && mkdir -p logs && "
           f"{base_env}nohup bash remote/queue_m1.sh > logs/queue_m1_console.log 2>&1 < /dev/null &")
    r.exec(cmd, show=False)
    time.sleep(6)
    rc, out = r.exec("pgrep -af 'queue_m1\\.sh|train_ssdd\\.py' | grep -v pgrep",
                     check=False, show=False)
    if rc == 0 and out.strip():
        eta = "约 16-17h（含 base）" if a.with_base else "约 11h"
        print(f"[queue] M1 补齐队列已后台启动（{eta}）")
        print(out.strip())
        print("队列日志:", f"{ws}/logs/queue_m1.log")
        print("跟踪进度: python run_train.py queue-status")
    else:
        print("[queue] 未检测到队列进程，查看控制台日志:")
        r.exec(f"tail -n 30 {ws}/logs/queue_m1_console.log", check=False)


def cmd_queue_status(r: Remote, a):
    p = paths(r)
    ws = p["ws"]
    print("== 队列/训练/eval 进程 ==")
    r.exec("pgrep -af 'queue_m1\\.sh|train_ssdd\\.py|eval_ssdd\\.py' | grep -v pgrep "
           "|| echo '(未在运行——若已全部完成则正常)'", check=False)
    print("== GPU ==")
    r.exec("nvidia-smi | head -18", check=False)
    print("== 队列日志尾部 ==")
    r.exec(f"test -f {ws}/logs/queue_m1.log && tail -n {a.lines} {ws}/logs/queue_m1.log "
           f"|| echo '(暂无队列日志)'", check=False)
    print("== 各组状态 ==")
    r.exec("for g in nano_s13 nano_s23 small_s13 small_s23 nano_s7 small_s7 base_s7; do "
           f"o={ws}/output_$g; printf '%-10s ' $g; "
           "if [ -f $o/eval_results.json ]; then echo 'eval done'; "
           "elif [ -f $o/checkpoint_best_total.pth ]; then echo 'trained, eval pending'; "
           "elif [ -f $o/last.ckpt ]; then echo 'training interrupted (重启队列会续训)'; "
           "else echo 'not started'; fi; done", check=False)


def _get_with_backup(r: Remote, remote_path: str, local: Path, label: str):
    """下载文件；本地已有同名旧产物时先备份为 .bakN，不直接覆盖。"""
    if local.exists():
        n = 1
        while local.with_name(f"{local.name}.bak{n}").exists():
            n += 1
        local.rename(local.with_name(f"{local.name}.bak{n}"))
        print(f"[bak] {local.name} -> {local.name}.bak{n}")
    r.get(remote_path, local, label)


def cmd_download_m1(r: Remote, a):
    p = paths(r)
    ws = p["ws"]
    ARTIFACTS.mkdir(exist_ok=True)
    logs_dir = ARTIFACTS / "logs"
    logs_dir.mkdir(exist_ok=True)
    print(f"下载到: {ARTIFACTS}")

    # 重跑组（+ 可选 base）：checkpoint + eval 结果 + metrics + 训练/eval 日志
    for name in M1_RERUN + ["base_s7"]:
        out = f"{ws}/output_{name}"
        gdir = ARTIFACTS / f"output_{name}"
        gdir.mkdir(exist_ok=True)
        for rel, label in [("checkpoint_best_total.pth", "最佳权重"),
                           ("eval_results.json", "评估结果"),
                           ("metrics.csv", "指标CSV")]:
            rp = f"{out}/{rel}"
            if remote_exists(r, rp):
                _get_with_backup(r, rp, gdir / rel, f"{name}/{label}")
            elif name != "base_s7":
                print(f"[skip] {name}/{label}: 远程不存在（该组未完成?）")
        for logf in [f"logs/{name}.log", f"logs/{name}_eval.log"]:
            rp = f"{ws}/{logf}"
            if remote_exists(r, rp):
                _get_with_backup(r, rp, logs_dir / Path(logf).name, f"{name} 日志")
        # TensorBoard 逐 epoch 曲线（eval 会重写 metrics.csv，tfevents 才是完整曲线）
        try:
            sftp = r.ssh.open_sftp()
            try:
                tbs = [n for n in sftp.listdir(out) if n.startswith("events.out.tfevents")]
            finally:
                sftp.close()
            for n in tbs:
                _get_with_backup(r, f"{out}/{n}", gdir / n, f"{name} tfevents")
        except FileNotFoundError:
            pass

    # 幸存组：只取 eval 结果（checkpoint 本地已有，不重复下载）
    for name in M1_EVAL_ONLY:
        gdir = ARTIFACTS / f"output_{name}"
        gdir.mkdir(exist_ok=True)
        rp = f"{ws}/output_{name}/eval_results.json"
        if remote_exists(r, rp):
            _get_with_backup(r, rp, gdir / "eval_results.json", f"{name}/评估结果")
        else:
            print(f"[skip] {name}/eval_results.json: 不存在（eval 未完成?）")

    # 队列日志
    rp = f"{ws}/logs/queue_m1.log"
    if remote_exists(r, rp):
        _get_with_backup(r, rp, logs_dir / "queue_m1.log", "队列日志")

    print("\n下载完成。M1 各组本地产物:")
    for name in M1_RERUN + M1_EVAL_ONLY + ["base_s7"]:
        g = ARTIFACTS / f"output_{name}"
        if g.is_dir():
            files = ", ".join(f.name for f in sorted(g.iterdir()) if f.is_file())
            print(f"  output_{name}/: {files or '(空)'}")


# ---------------------------------------------------------------- ACM / HRSID 队列

ACM_OUT_NAME = "acm_nano_s13"
HRSID_GROUPS = ["hrsid_nano_s7"]


def _get_group_files(r: Remote, ws: str, name: str, gdir: Path,
                     with_ckpt: bool = True):
    """单组产物取回: ckpt/eval/metrics/日志/tfevents（存在才取，旧文件自动备份）。"""
    out = f"{ws}/output_{name}"
    gdir.mkdir(exist_ok=True)
    rels = [("eval_results.json", "评估结果"), ("metrics.csv", "指标CSV")]
    if with_ckpt:
        rels += [("checkpoint_best_total.pth", "最佳权重"), ("last.ckpt", "最新权重")]
    for rel, label in rels:
        rp = f"{out}/{rel}"
        if remote_exists(r, rp):
            _get_with_backup(r, rp, gdir / rel, f"{name}/{label}")
    for logf in [f"{name}.log", f"{name}_eval.log"]:
        rp = f"{ws}/logs/{logf}"
        if remote_exists(r, rp):
            _get_with_backup(r, rp, ARTIFACTS / "logs" / logf, f"{name} 日志")
    try:
        sftp = r.ssh.open_sftp()
        try:
            tbs = [n for n in sftp.listdir(out) if n.startswith("events.out.tfevents")]
        finally:
            sftp.close()
        for n in tbs:
            _get_with_backup(r, f"{out}/{n}", gdir / n, f"{name} tfevents")
    except FileNotFoundError:
        pass


def cmd_download_acm(r: Remote, a):
    """ACM 全量产物: 模型组 + eval_acm 推理/归因 + fppi_acm + acm_summary.md。"""
    p = paths(r)
    ws = p["ws"]
    ARTIFACTS.mkdir(exist_ok=True)
    (ARTIFACTS / "logs").mkdir(exist_ok=True)
    print(f"下载到: {ARTIFACTS}")
    _get_group_files(r, ws, ACM_OUT_NAME, ARTIFACTS / f"output_{ACM_OUT_NAME}")
    for d, label in [("eval_acm", "ACM推理+归因"), ("fppi_acm", "ACM FPPI")]:
        if remote_exists(r, f"{ws}/{d}"):
            r.get_dir(f"{ws}/{d}", ARTIFACTS / d, label)
        else:
            print(f"[skip] {d}/ 不存在（队列未跑到评估?）")
    rp = f"{ws}/acm_summary.md"
    if remote_exists(r, rp):
        _get_with_backup(r, rp, ARTIFACTS / "acm_summary.md", "ACM 汇总表")
    rp = f"{ws}/logs/queue_acm.log"
    if remote_exists(r, rp):
        _get_with_backup(r, rp, ARTIFACTS / "logs" / "queue_acm.log", "ACM 队列日志")
    print("下载完成。看 acm_summary.md 即得表1/表2（ACM 对照）素材。")


def cmd_download_hrsid(r: Remote, a):
    """HRSID 基线组取回（remote/queue_hrsid.sh 产物）。"""
    p = paths(r)
    ws = p["ws"]
    ARTIFACTS.mkdir(exist_ok=True)
    (ARTIFACTS / "logs").mkdir(exist_ok=True)
    print(f"下载到: {ARTIFACTS}")
    for name in HRSID_GROUPS:
        _get_group_files(r, ws, name, ARTIFACTS / f"output_{name}")
    rp = f"{ws}/logs/queue_hrsid.log"
    if remote_exists(r, rp):
        _get_with_backup(r, rp, ARTIFACTS / "logs" / "queue_hrsid.log", "HRSID 队列日志")
    print("下载完成。")


# ---------------------------------------------------------------- 入口

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["setup", "smoke", "start", "stop", "status",
                                    "log", "eval", "export", "download",
                                    "queue", "queue-status", "download-m1",
                                    "download-acm", "download-hrsid"])
    ap.add_argument("--variant", default="base")
    ap.add_argument("--resolution", type=int, default=672)
    ap.add_argument("--epochs", type=int, default=0, help="0=用 train_ssdd.py 默认 100")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--grad_accum_steps", type=int, default=2)
    ap.add_argument("--num_workers", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr_encoder", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--early_stopping_patience", type=int, default=25)
    ap.add_argument("--no_multi_scale", action="store_true")
    ap.add_argument("--resume", default=None,
                   help="显式 ckpt 路径；缺省自动找 output/last.ckpt")
    ap.add_argument("--lines", type=int, default=80, help="status/log 显示行数")
    ap.add_argument("--with-base", action="store_true",
                    help="queue 连 base_s7 一起全量重训（约再加 5-6h）")
    a = ap.parse_args()

    r = Remote(load_config())
    try:
        {"setup": cmd_setup, "smoke": cmd_smoke, "start": cmd_start,
         "stop": cmd_stop, "status": cmd_status, "log": cmd_log,
         "eval": cmd_eval, "export": cmd_export, "download": cmd_download,
         "queue": cmd_queue, "queue-status": cmd_queue_status,
         "download-m1": cmd_download_m1,
         "download-acm": cmd_download_acm, "download-hrsid": cmd_download_hrsid}[a.cmd](r, a)
    finally:
        r.close()


if __name__ == "__main__":
    main()
