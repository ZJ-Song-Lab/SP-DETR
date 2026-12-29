# -*- coding: utf-8 -*-
"""打包并上传训练物料到远程 GPU 服务器（M1 租卡重跑，2026-11）。

上传内容:
    - RF-DETR 源码   (rfdetr_src.tar.gz -> workspace/RF-DETR)
    - SSDD 数据集    (ssdd_roboflow.tar.gz -> data_dir，由 prepare_dataset.py 生成)
    - remote/ 脚本   (train/eval/export/setup/queue_m1/queue_acm)
    - sardetr 包 + tools/ghost_attribution.py + tools/fppi_eval.py
                      (ACM 队列依赖，随 code 一并上传到 workspace/)
    - 鬼影评测集    (ghost_evalset 四数据目录 -> workspace/ghost_evalset/，
                      ACM 队列归因/FPPI 的输入，'ghost' 命令)
    - 预训练权重     (rf-detr-nano/small.pth -> ~/.roboflow/models/，--variant 可指定)
    - 幸存 checkpoint (remote_artifacts 的 nano_s7/small_s7 best -> workspace/output_*/，
                       供 queue_m1.sh 跳过训练直接 eval)

命令:
    python run_upload.py check              # 本地物料自检（M1 重跑所需全部物料）
    python run_upload.py download-weights   # 官方 URL 下载预训练权重到 code/weights/（默认 nano+small）
    python run_upload.py code               # 只传源码 + 远程脚本
    python run_upload.py data               # 只传数据集
    python run_upload.py weights            # 只传预训练权重（--variant nano small，默认两者）
    python run_upload.py checkpoints        # 只传幸存 checkpoint（nano_s7 / small_s7）
    python run_upload.py ghost              # 只传鬼影评测集（ACM 队列归因/FPPI 输入）
    python run_upload.py all                # 全部（code + data + weights + checkpoints + ghost）
"""
import argparse
import hashlib
import posixpath
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from remote_utils import CODE_DIR, Remote, load_config  # noqa: E402

RFDETR_SRC = Path(r"D:\3-dinghuibianyuan\background\RF-DETR")
DATASET_DIR = CODE_DIR / "dataset_ssdd"
TAR_SRC = CODE_DIR / "rfdetr_src.tar.gz"
TAR_DATA = CODE_DIR / "ssdd_roboflow.tar.gz"
TAR_DATA_H = CODE_DIR / "hrsID_roboflow.tar.gz"
WEIGHTS_DIR = CODE_DIR / "weights"
REMOTE_DIR = CODE_DIR / "remote"
ARTIFACTS = CODE_DIR / "remote_artifacts"
SARDETR_DIR = CODE_DIR / "sardetr"
TAR_SARDETR = CODE_DIR / "sardetr.tar.gz"
GHOST_DIR = CODE_DIR / "runs" / "ghost_evalset"
TAR_GHOST = CODE_DIR / "ghost_evalset.tar.gz"
# 鬼影评测集四个数据目录（46+46 SSDD / 200+200 HRSID 图 + artefacts GT）；
# rf_* 评估布局与 ort_* 参照结果不上传——rf 布局由 remote/queue_acm.sh 在远端重建
GHOST_SUBS = ("ssdd_clean", "ssdd_inj", "hrs200_clean", "hrs200_inj")
# ACM 队列在 $WS/tools 下调用的评估工具（独立脚本，随 code 上传）
TOOL_SCRIPTS = ("ghost_attribution.py", "fppi_eval.py")

# 旧 3080Ti 实例（2026-11-02 已释放）幸存的 best checkpoint：nano_s7 跑满 100ep、
# small_s7 early-stop@50，本地 remote_artifacts/output_*/ 下。上传后 queue_m1.sh
# 视为"训练已完成"跳过重训、直接 eval。base_s7 是 1-epoch 权宜产物，不上传。
SURVIVOR_CKPTS = ["nano_s7", "small_s7"]

# 与 background/RF-DETR/src/rfdetr/assets/model_weights.py 中的官方 URL/MD5 保持一致
# 注意: 本地保存名 rf-detr-<variant>.pth，远程 URL 名可能不同（如 base 为 rf-detr-base-coco.pth）
WEIGHT_URLS = {
    "nano": "https://repo.roboflow.com/rfdetr/nano_coco/checkpoint_best_regular.pth",
    "base": "https://repo.roboflow.com/rfdetr/rf-detr-base-coco.pth",
    "small": "https://repo.roboflow.com/rfdetr/small_coco/checkpoint_best_regular.pth",
    "medium": "https://repo.roboflow.com/rfdetr/medium_coco/checkpoint_best_regular.pth",
    "large": "https://repo.roboflow.com/rfdetr/rf-detr-large-2026.pth",
}
WEIGHT_MD5 = {
    "nano": "fb6504cce7fbdc783f7a46991f07639f",
    "base": "b4d3ce46099eaed50626ede388caf979",
    "small": "fb37061c1af7bace359c91b723a8d5c1",
    "medium": "7223f764a87b863f02eb8d52bf0ce2ee",
    "large": "5cb72153541cbcb9aa6efa26222acc75",
}
EXCLUDE_DIRS = {".git", "__pycache__", ".venv", "node_modules", ".pytest_cache",
                ".ruff_cache", ".mypy_cache", "output", "outputs"}


def make_tar(src_dir: Path, tar_path: Path, top_name: str):
    if tar_path.exists():
        tar_path.unlink()
    n = 0
    with tarfile.open(tar_path, "w:gz") as tar:
        for p in sorted(src_dir.rglob("*")):
            if any(part in EXCLUDE_DIRS for part in p.parts):
                continue
            if p.is_file() or p.is_dir():
                tar.add(p, arcname=f"{top_name}/{p.relative_to(src_dir).as_posix()}")
                n += 1
    print(f"[pack] {tar_path} ({tar_path.stat().st_size/1e6:.1f} MB, {n} 项)")


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_weights(variant: str = "base"):
    """下载官方 COCO 预训练权重，带进度条与 MD5 校验。

    用 requests 而非 urllib：repo.roboflow.com 对默认 urllib UA 返回 403。
    """
    import requests
    from tqdm import tqdm

    WEIGHTS_DIR.mkdir(exist_ok=True)
    dst = WEIGHTS_DIR / f"rf-detr-{variant}.pth"
    if dst.exists():
        expect = WEIGHT_MD5.get(variant)
        if not expect or _md5(dst) == expect:
            print(f"已存在: {dst}")
            return dst
        print(f"已存在但 MD5 不符，重新下载: {dst}")
        dst.unlink()

    url = WEIGHT_URLS[variant]
    print(f"下载 {url}\n     -> {dst}")
    tmp = dst.with_suffix(".pth.part")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length") or 0)
        with open(tmp, "wb") as f, tqdm(total=total, unit="iB", unit_scale=True,
                                        unit_divisor=1024, desc=dst.name) as bar:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                bar.update(len(chunk))

    expect = WEIGHT_MD5.get(variant)
    if expect:
        got = _md5(tmp)
        if got != expect:
            tmp.unlink()
            raise SystemExit(f"MD5 校验失败\nexpected {expect}\ngot      {got}")
        print(f"MD5 校验通过: {expect}")
    tmp.replace(dst)
    print(f"完成: {dst} ({dst.stat().st_size/1e6:.1f} MB)")
    return dst


def find_weights(variant: str = "base") -> Path | None:
    """优先 code/weights/，其次本地 roboflow 缓存 ~/.roboflow/models/。"""
    name = f"rf-detr-{variant}.pth"
    for c in [WEIGHTS_DIR / name,
              Path.home() / ".roboflow" / "models" / name]:
        if c.exists():
            return c
    return None


def check():
    print("== 本地条件检查（M1 租卡重跑物料）==")
    ok = True
    for p, desc in [(RFDETR_SRC, "RF-DETR 源码"),
                    (TAR_DATA, "数据集包 ssdd_roboflow.tar.gz"),
                    (TAR_DATA_H, "数据集包 hrsID_roboflow.tar.gz（主实验二）"),
                    (REMOTE_DIR, "remote 脚本")]:
        print(f"  [{'ok' if p.exists() else 'MISSING'}] {desc}: {p}")
        ok &= p.exists()
    for v in ("nano", "small"):
        w = find_weights(v)
        print(f"  [{'ok' if w else 'MISSING'}] 预训练权重 {v}: {w or '先运行 download-weights --variant ' + v}")
        ok &= w is not None
    print(f"  [{'ok' if SARDETR_DIR.exists() else 'MISSING'}] sardetr 包（ACM 队列依赖）: {SARDETR_DIR}")
    ok &= SARDETR_DIR.exists()
    for sub in GHOST_SUBS:
        p = GHOST_DIR / sub / "_annotations.coco.json"
        print(f"  [{'ok' if p.exists() else 'MISSING'}] 鬼影评测集 {sub}")
        ok &= p.exists()
    for name in SURVIVOR_CKPTS:
        c = ARTIFACTS / f"output_{name}" / "checkpoint_best_total.pth"
        print(f"  [{'ok' if c.exists() else 'MISSING'}] 幸存 checkpoint {name}: {c}")
        ok &= c.exists()
    try:
        import paramiko  # noqa: F401
        print("  [ok] paramiko")
    except ImportError:
        print("  [MISSING] paramiko: pip install paramiko")
        ok = False
    print("总体:", "就绪（租卡填好 server_config.json 后即可 run_upload.py all）" if ok else "有缺失项，见上")
    return ok


def upload_code(r: Remote):
    ws = r.cfg["workspace"]
    make_tar(RFDETR_SRC, TAR_SRC, "RF-DETR")
    r.put(TAR_SRC, f"{ws}/rfdetr_src.tar.gz", "RF-DETR源码")
    r.exec(f"cd {ws} && rm -rf RF-DETR && tar xzf rfdetr_src.tar.gz && ls RF-DETR | head -5")
    # remote 脚本
    r.exec(f"mkdir -p {ws}/remote")
    for f in sorted(REMOTE_DIR.iterdir()):
        if f.is_file():
            r.put(f, f"{ws}/remote/{f.name}", f.name)
    r.exec(f"chmod +x {ws}/remote/setup_env.sh && ls {ws}/remote")
    # sardetr 包（train_acm/eval_acm 的 sys.path parents[1] = $WS，import sardetr.*）
    if SARDETR_DIR.exists():
        make_tar(SARDETR_DIR, TAR_SARDETR, "sardetr")
        r.put(TAR_SARDETR, f"{ws}/sardetr.tar.gz", "sardetr包")
        r.exec(f"cd {ws} && rm -rf sardetr && tar xzf sardetr.tar.gz && ls sardetr")
    else:
        print("[warn] 缺 sardetr/，ACM 队列会失败。先建 sardetr 包再重传 code")
    # ACM 队列调用的评估工具 -> $WS/tools/
    r.exec(f"mkdir -p {ws}/tools")
    for t in TOOL_SCRIPTS:
        src = CODE_DIR / "tools" / t
        if src.exists():
            r.put(src, f"{ws}/tools/{t}", f"tools/{t}")
        else:
            print(f"[warn] 缺 {src}，ACM 队列归因/FPPI 步骤会失败")
    r.exec(f"ls {ws}/tools 2>/dev/null")


def upload_data(r: Remote):
    cfg = r.cfg
    if not TAR_DATA.exists():
        print("未找到 ssdd_roboflow.tar.gz，先运行: python prepare_dataset.py")
        sys.exit(1)
    # 远程是 Linux 路径，必须用 posixpath（Windows 的 pathlib 会转成反斜杠）
    data_dir = cfg["data_dir"].rstrip("/")
    parent = posixpath.dirname(data_dir)
    r.put(TAR_DATA, f"{cfg['workspace']}/ssdd_roboflow.tar.gz", "SSDD数据集")
    r.exec(f"mkdir -p {parent} && "
           f"rm -rf {data_dir} && tar xzf {cfg['workspace']}/ssdd_roboflow.tar.gz "
           f"-C {parent}")
    # 远程不一定有系统 python3（AutoDL 只有 conda 的 python），统一用探测到的解释器
    r.exec(f"ls {data_dir}/train | head -3 && "
           f"{r.python} -c \"import json;d=json.load(open('{data_dir}/train/_annotations.coco.json'));"
           f"print('train imgs', len(d['images']), 'anns', len(d['annotations']))\"")
    # HRSID（主实验二；tar 内 arcname=hrsID_roboflow/，解压到同一 data 父目录）
    if not TAR_DATA_H.exists():
        print("[warn] 未找到 hrsID_roboflow.tar.gz，HRSID 基线无法训练。先运行: python prepare_hrsid.py --pack")
        return
    hrs_dir = f"{parent}/hrsID_roboflow"
    r.put(TAR_DATA_H, f"{cfg['workspace']}/hrsID_roboflow.tar.gz", "HRSID数据集")
    r.exec(f"rm -rf {hrs_dir} && tar xzf {cfg['workspace']}/hrsID_roboflow.tar.gz -C {parent}")
    r.exec(f"ls {hrs_dir}/train | head -3 && "
           f"{r.python} -c \"import json;d=json.load(open('{hrs_dir}/train/_annotations.coco.json'));"
           f"print('train imgs', len(d['images']), 'anns', len(d['annotations']))\"")


def upload_weights(r: Remote, variant: str = "base"):
    w = find_weights(variant)
    if not w:
        print(f"本地无 rf-detr-{variant}.pth，先运行: python run_upload.py download-weights")
        sys.exit(1)
    # SFTP 不展开 $HOME/~，先取真实 home 路径
    _, home = r.exec("echo $HOME", check=True, show=False)
    home = home.strip().splitlines()[-1].strip()
    models_dir = f"{home}/.roboflow/models"
    r.exec(f"mkdir -p {models_dir}")
    r.put(w, f"{models_dir}/{w.name}", "预训练权重")
    r.exec(f"ls -lh {models_dir}/")


def upload_ckpts(r: Remote):
    """上传幸存 checkpoint -> workspace/output_*/。

    queue_m1.sh 见 checkpoint_best_total.pth 即视为"训练已完成"，跳过训练直接 eval。
    """
    ws = r.cfg["workspace"]
    for name in SURVIVOR_CKPTS:
        local = ARTIFACTS / f"output_{name}" / "checkpoint_best_total.pth"
        if not local.exists():
            raise SystemExit(f"缺幸存 checkpoint: {local}")
        r.put(local, f"{ws}/output_{name}/checkpoint_best_total.pth", f"{name} best权重")
    r.exec(f"ls -lh {ws}/output_nano_s7/ {ws}/output_small_s7/")


def upload_ghost(r: Remote):
    """上传鬼影评测集（ACM 队列归因/FPPI 的输入）-> workspace/ghost_evalset/。

    只打包四个数据目录（46+46 SSDD / 200+200 HRSID 图 + _annotations + artefacts GT）。
    """
    ws = r.cfg["workspace"]
    if TAR_GHOST.exists():
        TAR_GHOST.unlink()
    n = 0
    with tarfile.open(TAR_GHOST, "w:gz") as tar:
        for sub in GHOST_SUBS:
            src = GHOST_DIR / sub
            if not src.is_dir():
                raise SystemExit(f"缺 {src}（鬼影评测集未构建）")
            for p in sorted(src.iterdir()):
                if p.is_file():
                    tar.add(p, arcname=f"ghost_evalset/{sub}/{p.name}")
                    n += 1
    print(f"[pack] {TAR_GHOST} ({TAR_GHOST.stat().st_size / 1e6:.1f} MB, {n} 文件)")
    r.put(TAR_GHOST, f"{ws}/ghost_evalset.tar.gz", "鬼影评测集")
    r.exec(f"cd {ws} && rm -rf ghost_evalset && tar xzf ghost_evalset.tar.gz")
    for sub in GHOST_SUBS:
        r.exec(f"ls {ws}/ghost_evalset/{sub} | grep -c jpg")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "download-weights", "code", "data",
                                    "weights", "checkpoints", "ghost", "all"])
    ap.add_argument("--variant", nargs="+", default=["nano", "small"],
                    help="预训练权重变体（默认 nano small，可指定 base 等）")
    args = ap.parse_args()

    if args.cmd == "check":
        sys.exit(0 if check() else 1)
    if args.cmd == "download-weights":
        for v in args.variant:
            download_weights(v)
        return

    cfg = load_config()
    r = Remote(cfg)
    try:
        if args.cmd in ("code", "all"):
            upload_code(r)
        if args.cmd in ("data", "all"):
            upload_data(r)
        if args.cmd in ("weights", "all"):
            for v in args.variant:
                upload_weights(r, v)
        if args.cmd in ("checkpoints", "all"):
            upload_ckpts(r)
        if args.cmd in ("ghost", "all"):
            upload_ghost(r)
        if args.cmd == "all":
            print("\n上传完成。下一步: python run_train.py setup，再三队列串联（README §3.1）")
    finally:
        r.close()


if __name__ == "__main__":
    main()
