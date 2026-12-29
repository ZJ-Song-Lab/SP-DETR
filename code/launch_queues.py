# -*- coding: utf-8 -*-
"""补强 + 消融双队列一键启动器（本地运行，实例开机后执行一次）。

流程:
    1. SSH 连接（server_config.json）；
    2. 上传补丁与队列文件（覆盖旧版）:
         sardetr/data/acm_inject.py      （drop_artefact_labels 补丁）
         sardetr/training/acm_setup.py   （install_acm 透传）
         remote/train_acm.py             （--acm_inject_only）
         remote/queue_supp.sh / supp_summary.py        （多种子补强）
         remote/queue_ablation.sh / ablation_summary.py（ACM 内部消融）
    3. 远程 bash -n 语法校验 + --acm_inject_only 自检；
    4. nohup 串行启动: queue_supp.sh 成功后自动跑 queue_ablation.sh
       （预计 8h + 14h ≈ 22h，日志 $WS/logs/queues_all.log）。

用法:
    python launch_queues.py          # 上传 + 校验 + 启动
    python launch_queues.py --check  # 仅测连接与产物状态，不上传不启动
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from remote_utils import Remote, load_config  # noqa: E402

CODE = Path(__file__).resolve().parent

# (本地路径, 远程相对 $WS 路径)
UPLOADS = [
    (CODE / "sardetr/data/acm_inject.py",        "sardetr/data/acm_inject.py"),
    (CODE / "sardetr/training/acm_setup.py",     "sardetr/training/acm_setup.py"),
    (CODE / "remote/train_acm.py",               "remote/train_acm.py"),
    (CODE / "remote/queue_supp.sh",              "remote/queue_supp.sh"),
    (CODE / "remote/supp_summary.py",            "remote/supp_summary.py"),
    (CODE / "remote/queue_ablation.sh",          "remote/queue_ablation.sh"),
    (CODE / "remote/ablation_summary.py",        "remote/ablation_summary.py"),
]


def main():
    check_only = "--check" in sys.argv
    cfg = load_config()
    ws = cfg["workspace"]
    r = Remote(cfg)

    # ---- 布局自检 ----
    r.exec(f"test -d {ws}/sardetr/data && test -d {ws}/remote && test -d {ws}/ghost_evalset "
           f"&& echo LAYOUT_OK || echo LAYOUT_MISSING")
    r.exec(f"ls {ws}/output_acm_nano_s13/checkpoint_best_total.pth "
           f"{ws}/output_nano_s13/checkpoint_best_total.pth >/dev/null 2>&1 "
           f"&& echo CKPT_OK || echo CKPT_MISSING")

    if check_only:
        r.exec(f"ls {ws}/SUPP_DONE {ws}/ABL_DONE 2>/dev/null; "
               f"tail -n 5 {ws}/logs/queue_supp.log {ws}/logs/queue_abl.log 2>/dev/null", check=False)
        r.close()
        return

    # ---- 上传 ----
    for local, rel in UPLOADS:
        r.put(local, f"{ws}/{rel}", label=rel)

    # ---- 远程校验 ----
    r.exec(f"cd {ws} && bash -n remote/queue_supp.sh && bash -n remote/queue_ablation.sh && echo BASH_SYNTAX_OK")
    r.exec(f"cd {ws} && {r.python} remote/train_acm.py --help 2>&1 | grep -c acm_inject_only")

    # ---- 串行启动（supp 成功才跑 ablation）----
    r.exec(
        f"cd {ws} && mkdir -p logs && "
        f"nohup bash -c 'bash remote/queue_supp.sh && bash remote/queue_ablation.sh' "
        f"> logs/queues_all.log 2>&1 & echo STARTED_PID=$!",
    )
    print(f"""
[启动完成] 监控（SSH 到实例后）:
    tail -f {ws}/logs/queues_all.log      # 总日志
    tail -f {ws}/logs/queue_supp.log      # 补强队列
    tail -f {ws}/logs/queue_abl.log       # 消融队列
完成后产物:
    {ws}/supp_summary.md        (3 种子 mean±std)
    {ws}/ablation_summary.md    (4 组内部消融)
    标志位: SUPP_DONE / ABL_DONE
""")
    r.close()


if __name__ == "__main__":
    main()
