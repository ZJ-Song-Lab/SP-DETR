#!/usr/bin/env bash
# RF-DETR 训练环境安装（Ubuntu / AutoDL，CUDA 12.x + conda）
# 用法: bash setup_env.sh [workspace目录] [python解释器]
set -euo pipefail

WORKSPACE=${1:-/root/autodl-tmp/rfdetr_ssdd}
PY=${2:-python3}
PYPY="pypi.tuna.tsinghua.edu.cn/simple"

echo "== 1/4 系统信息 =="
$PY --version
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true

echo "== 2/4 检查 torch / CUDA =="
$PY - <<'EOF'
import sys, torch
print("python:", sys.version.split()[0])
print("torch:", torch.__version__)
# 镜像自带 GPU 版 torch 是前提。若这里就不满足，后面 pip install 会把 torch
# 替换成 PyPI 的 CPU wheel，训练会在第一步 forward 时崩，且报错信息完全不相关。
assert torch.cuda.is_available(), (
    "CUDA 不可用！请确认实例镜像是 GPU 版 torch（AutoDL 建议 'PyTorch 2.x / CUDA 12.1'）")
base = torch.__version__.split("+")[0].split(".")
# 本项目 vendored 的 rfdetr 依赖 transformers>=5.1，而 transformers 5.x 在 import 时
# 要求 torch>=2.6（低于此版本会直接禁用 PyTorch，报 BackboneConfigMixin 导入失败）。
assert tuple(int(x) for x in base[:2]) >= (2, 6), (
    f"torch {torch.__version__} < 2.6，rfdetr(transformers>=5.1) 要求 >=2.6；"
    "AutoDL 默认镜像多为 2.5.1，需先执行："
    "pip install -U torch==2.6.0 torchvision==0.21.0 -i https://pypi.tuna.tsinghua.edu.cn/simple")
vram = torch.cuda.get_device_properties(0).total_memory / 1e9
print("gpu:", torch.cuda.get_device_name(0))
print("vram(GB):", round(vram, 1))
assert vram >= 8, f"显存仅 {vram:.1f} GB，base@672 无法训练（需 >=10GB）"
if vram < 11.5:
    print(f"[warn] 显存 {vram:.1f} GB 偏紧：smoke 若 OOM，改用 --batch_size 2 --grad_accum_steps 8")
EOF

# rfdetr 依赖 transformers 5.x，而 transformers 5.x 硬要求 torch>=2.6。镜像自带 2.5.x 时
# transformers 只会静默禁用 PyTorch（一行 warning），随后 rfdetr 导入报与真因无关的
# ImportError: cannot import name 'BackboneConfigMixin'。这里必须先修好 torch 版本。
TORCH_GE_26=$($PY -c "import torch;v=tuple(int(x) for x in torch.__version__.split('+')[0].split('.')[:2]);print(1 if v>=(2,6) else 0)")
if [ "$TORCH_GE_26" != "1" ]; then
    echo "[fix] torch 低于 2.6，升级 torch 2.6.0 + torchvision 0.21.0"
    $PY -m pip install torch==2.6.0 torchvision==0.21.0 -i "https://$PYPY"
fi

echo "== 3/4 安装 RF-DETR (train extra) =="
if [ ! -d "$WORKSPACE/RF-DETR" ]; then
    echo "未找到 $WORKSPACE/RF-DETR，请先执行: python run_upload.py all"
    exit 1
fi
cd "$WORKSPACE/RF-DETR"
# 用约束文件把镜像自带的 torch/torchvision 钉死，防止 pip 在解依赖时
# 顺手升级成 PyPI 的 CPU wheel（这一步一旦发生，训练必崩且极难定位）
$PY -m pip freeze 2>/dev/null | grep -iE '^(torch|torchvision|torchaudio)==' > /tmp/torch_pins.txt || true
cat /tmp/torch_pins.txt
$PY -m pip install -e '.[train]' -i "https://$PYPY" -c /tmp/torch_pins.txt

echo "== 4/4 验证导入 =="
$PY -c "import torch; assert torch.cuda.is_available(), 'torch 已被 pip 换成 CPU 版，请重装镜像'; print('torch cuda ok:', torch.__version__)"
$PY -c "import rfdetr; print('rfdetr:', rfdetr.__file__)"
$PY -c "from rfdetr.training import RFDETRDataModule, RFDETRModelModule, build_trainer; print('training API ok')"
$PY - <<'EOF'
from rfdetr.config import TrainConfig
import inspect
sig = inspect.signature(TrainConfig)
for f in ("early_stopping_patience", "expanded_scales", "resume", "class_names"):
    assert f in sig.parameters, f"TrainConfig 缺字段 {f}"
print("TrainConfig 字段校验 ok")
EOF

echo "环境安装完成。下一步: python run_train.py start"
