#!/bin/bash
# 解压 wheels39 下全部 whl 到 ext/（供 miniconda py3.9 sys.path 直用）
set -e
cd /root/atlas_exp/wheels39
mkdir -p ext
for w in *.whl; do unzip -oq "$w" -d ext; done
ls ext | head -20
echo WHEELS_EXTRACTED
