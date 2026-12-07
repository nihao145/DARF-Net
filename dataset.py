# -*- coding: utf-8 -*-
"""
DARF-Net  数据集模块

"""

import os
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF
from torchvision.transforms import v2

from configs import Config


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class RandomResolutionDegrade:
    """
    随机"降采样→再上采样"

    """

    def __init__(self, size, prob=0.35, scale_range=(0.35, 0.75)):
        self.size = int(size)
        self.prob = float(prob)
        self.scale_range = scale_range

    def __call__(self, image):
        if torch.rand(1).item() > self.prob:
            return image

        low, high = self.scale_range
        scale = low + torch.rand(1).item() * (high - low)
        side = max(int(round(self.size * scale)), 48)

        image = TF.resize(
            image,
            [side, side],
            interpolation=InterpolationMode.BILINEAR,
            antialias=True,
        )
        image = TF.resize(
            image,
            [self.size, self.size],
            interpolation=InterpolationMode.BILINEAR,
            antialias=True,
        )

        return image


class RandomShortcutOcclusion:
    

    PALETTE = (
        (235, 205, 25),    # 水印黄
        (245, 245, 245),   # 白
        (25, 25, 25),      # 黑
        (240, 140, 30),    # 橙
        (128, 128, 128),   # 灰
        (200, 40, 40),     # 红
    )

    def __init__(self, strip_prob=0.20, rect_prob=0.30):
        self.strip_prob = float(strip_prob)
        self.rect_prob = float(rect_prob)

    def __call__(self, image):
        if not torch.is_tensor(image):
            image = TF.pil_to_tensor(image)

        channels, height, width = image.shape
        image = image.clone()

        def fill(top, left, box_height, box_width):
            color = self.PALETTE[
                int(torch.randint(len(self.PALETTE), (1,)).item())
            ]
            patch = torch.tensor(
                color, dtype=image.dtype
            ).view(channels, 1, 1)
            image[
                :,
                top:min(top + box_height, height),
                left:min(left + box_width, width),
            ] = patch

        # 底部字幕条
        if torch.rand(1).item() < self.strip_prob:
            strip_height = max(
                8,
                int(
                    height
                    * float(0.08 + 0.14 * torch.rand(1).item())
                ),
            )
            fill(height - strip_height, 0, strip_height, width)

        # 随机亮色文字块
        if torch.rand(1).item() < self.rect_prob:
            count = int(torch.randint(1, 4, (1,)).item())

            for _ in range(count):
                box_height = max(
                    4,
                    int(
                        height
                        * float(0.03 + 0.07 * torch.rand(1).item())
                    ),
                )
                box_width = max(
                    8,
                    int(
                        width
                        * float(0.10 + 0.30 * torch.rand(1).item())
                    ),
                )
                top = int(
                    torch.randint(
                        max(1, height - box_height), (1,)
                    ).item()
                )
                left = int(
                    torch.randint(
                        max(1, width - box_width), (1,)
                    ).item()
                )
                fill(top, left, box_height, box_width)

        return image


def get_transforms():
    """
    返回 (train_transform, eval_transform)。

    """

    size = int(Config.IMAGE_SIZE)

    train_ops = [
        v2.RandomResizedCrop(
            size=(size, size),
            scale=(
                float(getattr(Config, "TRAIN_CROP_SCALE_MIN", 0.40)),
                float(getattr(Config, "TRAIN_CROP_SCALE_MAX", 1.0)),
            ),
            ratio=(0.75, 1.3333),
        ),
        v2.RandomHorizontalFlip(p=0.5),
        v2.ToImage(),
    ]

    if Config.USE_SHORTCUT_OCCLUSION:
        train_ops.append(
            RandomShortcutOcclusion(
                strip_prob=Config.OCCLUSION_STRIP_PROB,
                rect_prob=Config.OCCLUSION_RECT_PROB,
            )
        )

    if Config.USE_RESOLUTION_DEGRADE:
        train_ops.append(
            RandomResolutionDegrade(
                size,
                prob=Config.RESOLUTION_DEGRADE_PROB,
            )
        )

    if Config.USE_JPEG_AUG:
        train_ops.append(
            v2.RandomApply(
                [v2.JPEG(quality=(30, 90))],
                p=Config.JPEG_AUG_PROB,
            )
        )

    train_ops.append(v2.ToDtype(torch.float32, scale=True))

    if Config.USE_RANDAUGMENT:
        train_ops.append(
            v2.RandAugment(
                num_ops=Config.RANDAUGMENT_NUM_OPS,
                magnitude=Config.RANDAUGMENT_MAGNITUDE,
            )
        )

    train_ops.extend([
        v2.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.2,
            hue=0.02,
        ),
        v2.RandomErasing(
            p=0.25,
            scale=(0.02, 0.15),
            ratio=(0.3, 3.3),
            value=0,
        ),
        v2.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD,
        ),
    ])

    train_transform = v2.Compose(train_ops)

    eval_transform = v2.Compose([
        v2.Resize(
            int(Config.IMAGE_SIZE * 1.14),
            antialias=True,
        ),
        v2.CenterCrop(Config.IMAGE_SIZE),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(
            mean=IMAGENET_MEAN,
            std=IMAGENET_STD,
        ),
    ])

    return train_transform, eval_transform


def check_directory(path):
    """检查数据目录是否存在。"""

    if not os.path.isdir(path):
        raise FileNotFoundError(
            f"找不到数据目录：{path}\n"
            "请检查 configs.py 中的 DATA_ROOT。"
            "（旧版会自动回退到 data/leopard9，但该目录 val 与 test 是同一批图，"
            "会造成指标失真，因此这里直接报错。）"
        )


def load_val_exclude(root=None, exclude_path=None):
    """
    读取“应从验证集排除”的相对路径集合。

    用于剔除与训练集近重复的验证图（tools/find_val_leak.py 生成，
    路径相对 DATA_ROOT，例如 "val/01_Arabian/xxx.jpg"）。
    """

    exclude_path = exclude_path or Config.VAL_EXCLUDE_PATH
    root = root or Config.DATA_ROOT

    if not os.path.isfile(exclude_path):
        return set()

    root = Path(root).resolve()

    excluded = set()

    with open(exclude_path, "r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()

            if not line or line.startswith("#"):
                continue

            path = (root / line).resolve()

            if path.is_file():
                excluded.add(str(path))

    if excluded:
        print(
            f"[val] 已从验证集排除 {len(excluded)} 张"
            "与训练集近重复的图片（干净选模）"
        )

    return excluded


def _apply_exclusion(dataset, excluded_paths):
    """原地过滤 ImageFolder 的样本列表（保持 classes 等属性）。"""

    if not excluded_paths:
        return dataset

    kept = [
        (path, target)
        for path, target in dataset.samples
        if str(Path(path).resolve()) not in excluded_paths
    ]

    if len(kept) == len(dataset.samples):
        return dataset

    dataset.samples = kept
    dataset.imgs = kept
    dataset.targets = [target for _, target in kept]

    return dataset


def build_datasets():
    """创建训练集、验证集和测试集。"""

    train_dir = Config.TRAIN_DIR

    if (
        bool(getattr(Config, "USE_EXTRA_TRAIN", False))
        and os.path.isdir(getattr(Config, "EXTRA_TRAIN_DIR", ""))
    ):
        train_dir = Config.EXTRA_TRAIN_DIR
        print(
            f"[data] 旧数据增训实验：训练集使用 {train_dir}"
            f"（当前 train 硬链接 + 去重后的新图）"
        )

    use_validation = bool(getattr(Config, "USE_VALIDATION", True))

    paths = [train_dir, Config.TEST_DIR]

    if use_validation:
        paths.insert(1, Config.VAL_DIR)

    for path in paths:
        check_directory(path)

    train_tf, eval_tf = get_transforms()

    train_ds = datasets.ImageFolder(
        train_dir,
        transform=train_tf,
    )

    val_ds = (
        datasets.ImageFolder(Config.VAL_DIR, transform=eval_tf)
        if use_validation
        else None
    )

    test_ds = datasets.ImageFolder(
        Config.TEST_DIR,
        transform=eval_tf,
    )

    # 检查各数据集类别目录是否一致
    expected = train_ds.classes

    for split_name, ds in (
        ("验证集", val_ds),
        ("测试集", test_ds),
    ):
        if ds is not None and ds.classes != expected:
            raise ValueError(
                f"{split_name}类别目录和训练集不一致："
                f"{ds.classes} != {expected}"
            )

    if len(expected) != Config.NUM_CLASSES:
        raise ValueError(
            f"检测到 {len(expected)} 类，"
            f"但 Config.NUM_CLASSES={Config.NUM_CLASSES}"
        )

    if expected != Config.CLASS_FOLDERS:
        raise ValueError(
            "类别文件夹顺序和 Config.CLASS_FOLDERS 不一致。\n"
            f"数据集目录顺序：{expected}\n"
            f"配置顺序：{Config.CLASS_FOLDERS}"
        )

    # 干净验证集：剔除与训练集近重复的验证图（若清单存在）
    # 注意：清单里的路径是相对 DATA_ROOT 的（例如 val/01_Arabian/xxx.jpg）。
    if val_ds is not None:
        excluded = load_val_exclude(Config.DATA_ROOT)
        _apply_exclusion(val_ds, excluded)
    else:
        print("[data] USE_VALIDATION=False：验证集已并入训练集，不再使用验证集")

    # 打印每个数据集的类别数量
    print("\n========== 数据集统计 ==========")

    for split, ds in (
        ("训练集", train_ds),
        ("验证集", val_ds),
        ("测试集", test_ds),
    ):
        if ds is None:
            continue

        counts = Counter(ds.targets)

        print(f"{split}: {len(ds)} 张")

        for idx, name in enumerate(ds.classes):
            print(
                f"  {name}: "
                f"{counts.get(idx, 0)} 张"
            )

    print("================================\n")

    return train_ds, val_ds, test_ds


def build_cropped_val_loader():
    """
    裁剪版验证集（run15/17/18 的“裁剪尺度”实验用）。

    实验已归档，且测试集已还原为原来的全图 test，这里默认关闭、直接返回 None，
    保证训练/选模与 77% 基线（run12）完全一致。
    """

    return None


def build_dataloaders():
    """构建数据加载器。"""

    train_ds, val_ds, test_ds = build_datasets()

    sampler = None
    shuffle = True

    if Config.USE_BALANCED_SAMPLER:
        counts = Counter(train_ds.targets)

        class_weights = {
            idx: 1.0 / (
                max(counts.get(idx, 0), 1)
                ** Config.SAMPLER_POWER
            )
            for idx in range(Config.NUM_CLASSES)
        }

        weights = torch.tensor(
            [
                class_weights[int(label)]
                for label in train_ds.targets
            ],
            dtype=torch.double,
        )

        sampler = WeightedRandomSampler(
            weights=weights,
            num_samples=len(train_ds),
            replacement=True,
        )

        shuffle = False

        print(
            "已启用类别均衡采样，"
            f"SAMPLER_POWER={Config.SAMPLER_POWER}"
        )

    common = {
        "batch_size": Config.BATCH_SIZE,
        "num_workers": Config.NUM_WORKERS,
        "pin_memory": Config.PIN_MEMORY,
    }

    train_loader = DataLoader(
        train_ds,
        sampler=sampler,
        shuffle=shuffle,
        drop_last=False,
        **common,
    )

    val_loader = (
        DataLoader(
            val_ds,
            shuffle=False,
            **common,
        )
        if val_ds is not None
        else None
    )

    test_loader = DataLoader(
        test_ds,
        shuffle=False,
        **common,
    )

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    train_loader, _, _ = build_dataloaders()

    images, labels = next(iter(train_loader))

    print(
        "训练批次图像形状：",
        tuple(images.shape),
    )

    print(
        "训练批次标签：",
        labels.tolist(),
    )
