"""训练期伪影注入：对 roboflow/CocoDetection 数据集的 TV 变换管线做最小侵入包装。

包装点（不改 RF-DETR 源码）：
    ``RFDETRDataModule.setup("fit")`` 里经 ``rfdetr.training.module_data.build_dataset``
    构建 train/valid 数据集；monkeypatch 该符号，仅对 ``image_set == "train"`` 的
    ``CocoDetection`` 实例，把 ``dataset._transforms``（TV/Compose 可调用对象，
    输出 (归一化图像张量, targets)，boxes 为归一化 cxcywh）再包一层
    :class:`ArtefactTransformWrap`：

        1. 先跑原管线（resize/crop/flip/归一化等）；
        2. 以 p=inject_prob 概率：反归一化到 [0,1] float、boxes 转 xyxy 像素，
           过 ``ArtifactInjector``（InjectConfig 默认参数），物理 GT 框不变；
           图像替换为注入后图像，再重新归一化；
        3. 无论是否注入，都给 target 附加两个张量键（保持批内键集一致，
           PackedTargets 打包不退化）：
             - ``artefact_boxes``: [M, 4] 归一化 cxcywh（与 targets["boxes"] 同格式）
             - ``artefact_source``: [M] int64，每个伪影对应的物理 GT 下标
           未注入时为空张量。

    注入发生在整条几何/光度变换之后，因此 artefact_source 始终指向变换后
    （裁剪/过滤后）的物理框列表；PER_BATCH 多尺度由
    ``on_train_batch_start`` 的整批插值完成，注入随批一起缩放，坐标始终有效。

    valid/test 数据集不包装（keys 无 artefact 字段，criterion 自动走基线路径）。

多进程/多 epoch 随机性：DataLoader worker 内首次调用时用
``torch.initial_seed()``（含 worker_id 与每 epoch 的 base seed）重播种注入
RNG，避免各 worker 同序列；主进程（num_workers=0）保持显式种子，冒烟可复现。
"""

from __future__ import annotations

import numpy as np
import torch

from rfdetr.utilities.box_ops import box_cxcywh_to_xyxy, box_xyxy_to_cxcywh

from sardetr.data.artifact_synth import ArtifactInjector

#: TV Normalize 用的 ImageNet 统计（rfdetr.datasets.transforms.Normalize 默认）。
_IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
_IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class ArtefactTransformWrap:
    """包住 ``CocoDetection._transforms`` 的注入包装（可 pickle，供 worker 使用）。"""

    def __init__(
        self,
        inner,
        injector: ArtifactInjector | None,
        prob: float = 0.5,
        seed: int = 42,
        drop_artefact_labels: bool = False,
    ):
        self.inner = inner
        self.injector = injector
        self.prob = float(prob)
        self.seed = int(seed)
        self.drop_artefact_labels = bool(drop_artefact_labels)
        self.rng = np.random.default_rng(self.seed)
        self._worker_seeded = False
        # 冒烟/统计用（主进程可见；worker 内的副本各自计数）
        self.stats = {"calls": 0, "injected": 0, "artefacts": 0, "ghost_images": 0}

    # ------------------------------------------------------------------ #
    def _reseed_for_worker_once(self) -> None:
        if self._worker_seeded:
            return
        self._worker_seeded = True
        info = torch.utils.data.get_worker_info()
        if info is not None and info.num_workers > 0:
            ws = torch.initial_seed() % (2**32)  # 含 worker_id，每 epoch 重新播种
            self.rng = np.random.default_rng(ws)
            if self.injector is not None:
                self.injector.rng = np.random.default_rng((ws + 1) % (2**32))

    # ------------------------------------------------------------------ #
    def __call__(self, img, target):
        img, target = self.inner(img, target)
        self._reseed_for_worker_once()
        self.stats["calls"] += 1

        boxes = target["boxes"]
        n_phys = int(boxes.shape[0])
        art_boxes = torch.zeros((0, 4), dtype=torch.float32)
        art_source = torch.zeros((0,), dtype=torch.int64)

        do_inject = (
            self.injector is not None
            and n_phys > 0
            and img.dim() == 3
            and float(self.rng.random()) < self.prob
        )
        if do_inject:
            try:
                h, w = int(img.shape[-2]), int(img.shape[-1])
                # 反归一化到 [0,1] float（CHW -> HWC numpy）
                img01 = (img.detach() * _IMAGENET_STD + _IMAGENET_MEAN).clamp(0.0, 1.0)
                np_img = np.ascontiguousarray(img01.numpy().transpose(1, 2, 0))
                np_boxes = (
                    box_cxcywh_to_xyxy(boxes.detach()) * torch.tensor([w, h, w, h], dtype=boxes.dtype)
                ).numpy()
                res = self.injector(np_img, np_boxes)
                art_np = res["artefact_boxes"]
                if art_np is not None and len(art_np) > 0:
                    out_img = np.asarray(res["image"], dtype=np.float32)
                    img = torch.from_numpy(
                        np.ascontiguousarray(out_img.transpose(2, 0, 1))
                    )
                    img = ((img - _IMAGENET_MEAN) / _IMAGENET_STD).to(img01.dtype)
                    art_xyxy = torch.as_tensor(np.asarray(art_np), dtype=torch.float32)
                    art_boxes = (
                        box_xyxy_to_cxcywh(art_xyxy) / torch.tensor([w, h, w, h], dtype=torch.float32)
                    ).to(boxes.dtype)
                    art_source = torch.as_tensor(
                        np.asarray(res["artefact_source"], dtype=np.int64).reshape(-1)
                    )
                    self.stats["injected"] += 1
                    self.stats["artefacts"] += int(art_boxes.shape[0])
            except Exception:  # 注入失败不阻断训练：保留原图 + 空伪影键
                self.stats["ghost_images"] += 1

        if self.drop_artefact_labels:
            # 消融（inject-only）：图像照常注入（困难负样本），但伪影标签置空——
            # criterion 仍走联合匹配路径，空伪影列 => 与基线一对一匹配严格等价，
            # 伪影只作为 IA-BCE 背景负样本出现。
            art_boxes = torch.zeros((0, 4), dtype=torch.float32)
            art_source = torch.zeros((0,), dtype=torch.int64)

        target["artefact_boxes"] = art_boxes
        target["artefact_source"] = art_source
        return img, target


def wrap_dataset_for_injection(dataset, injector: ArtifactInjector, prob: float, seed: int,
                               drop_artefact_labels: bool = False):
    """把 dataset._transforms 替换为注入包装（幂等）。"""
    if getattr(dataset, "_sardetr_acm_wrapped", False):
        return dataset
    if not hasattr(dataset, "_transforms") or dataset._transforms is None:
        return dataset
    dataset._transforms = ArtefactTransformWrap(
        dataset._transforms, injector, prob=prob, seed=seed,
        drop_artefact_labels=drop_artefact_labels)
    dataset._sardetr_acm_wrapped = True
    return dataset


def patch_dataset_builder(inject_prob: float = 0.5, seed: int = 42,
                          drop_artefact_labels: bool = False) -> None:
    """monkeypatch ``rfdetr.training.module_data.build_dataset``（幂等，全局一次）。

    仅包装 train split；valid/test 原样。必须在 ``trainer.fit``（内部才调
    ``datamodule.setup("fit")``）之前调用。``drop_artefact_labels=True`` 时注入
    图像但不附着伪影标签（inject-only 消融）。
    """
    import rfdetr.training.module_data as _module_data

    if getattr(_module_data.build_dataset, "_sardetr_acm_patched", False):
        return

    _orig_build_dataset = _module_data.build_dataset

    def _build_dataset_with_acm(image_set, ns, resolution):
        ds = _orig_build_dataset(image_set, ns, resolution)
        if image_set == "train" and ds is not None:
            wrap_dataset_for_injection(
                ds, ArtifactInjector(), prob=inject_prob, seed=seed,
                drop_artefact_labels=drop_artefact_labels
            )
        return ds

    _build_dataset_with_acm._sardetr_acm_patched = True
    _module_data.build_dataset = _build_dataset_with_acm
