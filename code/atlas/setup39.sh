#!/bin/bash
# 搭建板上 python3.9 环境（modelslim .so 只支持 cp37/38/39，系统仅 3.10）
set -e
cd /root/atlas_exp
mkdir -p py39 wheels39/ext
[ -f py39/bin/python3.9 ] || tar xzf py39.tar.gz -C py39 --strip-components=1
cd wheels39
unzip -oq ../wheels39.zip
for w in *.whl; do unzip -oq "$w" -d ext; done
/root/atlas_exp/py39/bin/python3.9 -c "import numpy, onnx, onnxruntime; print('PY39 ENV OK', numpy.__version__, onnxruntime.__version__)"
