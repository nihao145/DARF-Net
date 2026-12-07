# split_dataset.py
# DARF-Net：

import csv
import math
import random
import shutil
from pathlib import Path

from configs import Config


# 支持的图片格式
IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
    ".tif",
    ".tiff"
}


def get_class_images(class_dir):
    """递归读取指定类别目录中的所有图片。"""

    return sorted([
        path
        for path in class_dir.rglob("*")
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    ])


def calculate_split_counts(
    total,
    train_ratio,
    val_ratio,
    test_ratio
):
    """
    计算一个类别在训练集、验证集和测试集中的图片数量。

    使用最大余数法分配图片，并确保每个集合至少有一张图片。
    因此，每个类别至少需要 3 张图片。
    """

    if total < 3:
        raise ValueError(
            f"当前类别只有 {total} 张图片，"
            "无法同时分入训练集、验证集和测试集。"
            "每个类别至少需要 3 张图片。"
        )

    ratios = [
        train_ratio,
        val_ratio,
        test_ratio
    ]

    raw_counts = [
        total * ratio
        for ratio in ratios
    ]

    counts = [
        math.floor(value)
        for value in raw_counts
    ]

    # 剩余图片优先分给小数部分最大的集合。
    remainder = total - sum(counts)

    order = sorted(
        range(3),
        key=lambda index: (
            raw_counts[index] - counts[index]
        ),
        reverse=True
    )

    for index in order[:remainder]:
        counts[index] += 1

    # 对极少量图片的类别，确保三个集合各有至少一张。
    for empty_index in range(3):
        if counts[empty_index] == 0:
            donors = [
                index
                for index in range(3)
                if counts[index] > 1
            ]

            if not donors:
                raise RuntimeError(
                    "无法完成数据集划分，请检查比例和图片数量。"
                )

            donor_index = max(
                donors,
                key=lambda index: counts[index]
            )

            counts[donor_index] -= 1
            counts[empty_index] += 1

    assert sum(counts) == total
    assert all(count >= 1 for count in counts)

    return counts


def validate_configuration():
    """检查划分比例以及原始数据目录。"""

    ratios = [
        Config.TRAIN_RATIO,
        Config.VAL_RATIO,
        Config.TEST_RATIO
    ]

    if any(ratio <= 0 for ratio in ratios):
        raise ValueError("训练集、验证集和测试集比例必须都大于 0。")

    if not math.isclose(
        sum(ratios),
        1.0,
        abs_tol=1e-8
    ):
        raise ValueError(
            "训练集、验证集和测试集比例之和必须等于 1。"
        )

    raw_root = Path(Config.RAW_DATA_DIR)

    if not raw_root.is_dir():
        raise FileNotFoundError(
            f"找不到原始数据目录：{raw_root}\n"
            "请先创建该文件夹，并在里面放入九个类别文件夹。"
        )

    # 注意：输出目录和训练使用的 DATA_ROOT 分开，
    # 避免误删当前正在使用的 data/leopard9_split。
    output_root = Path(Config.SPLIT_OUTPUT_DIR)

    # 禁止划分输出路径与原始数据相同或相互嵌套，
    # 避免误删原始数据。
    raw_resolved = raw_root.resolve()
    output_resolved = output_root.resolve()

    if (
        raw_resolved == output_resolved
        or raw_resolved.is_relative_to(output_resolved)
        or output_resolved.is_relative_to(raw_resolved)
    ):
        raise ValueError(
            "原始数据目录与划分结果目录不能相同或互相嵌套。\n"
            f"原始目录：{raw_resolved}\n"
            f"输出目录：{output_resolved}"
        )

    return raw_root, output_root


def split_one_class(
    class_name,
    image_paths,
    output_root,
    rng
):
    """随机划分一个类别，并复制图片到目标目录。"""

    image_paths = list(image_paths)
    rng.shuffle(image_paths)

    train_count, val_count, test_count = (
        calculate_split_counts(
            total=len(image_paths),
            train_ratio=Config.TRAIN_RATIO,
            val_ratio=Config.VAL_RATIO,
            test_ratio=Config.TEST_RATIO
        )
    )

    train_images = image_paths[
        :train_count
    ]

    val_images = image_paths[
        train_count:train_count + val_count
    ]

    test_images = image_paths[
        train_count + val_count:
    ]

    split_images = {
        "train": train_images,
        "val": val_images,
        "test": test_images
    }

    for split_name, files in split_images.items():
        class_output_dir = (
            output_root
            / split_name
            / class_name
        )

        for image_path in files:
            # 保留类别目录内部的相对路径，
            # 避免同名图片相互覆盖。
            relative_path = image_path.relative_to(
                Path(Config.RAW_DATA_DIR) / class_name
            )

            target_path = (
                class_output_dir / relative_path
            )

            target_path.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            shutil.copy2(
                image_path,
                target_path
            )

    return {
        "class_name": class_name,
        "total": len(image_paths),
        "train": len(train_images),
        "val": len(val_images),
        "test": len(test_images)
    }


def save_summary(summary_rows):
    """保存每个类别的划分统计信息。"""

    summary_path = Path(
        Config.SPLIT_SUMMARY_PATH
    )

    summary_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        summary_path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "class_name",
                "total",
                "train",
                "val",
                "test"
            ]
        )

        writer.writeheader()
        writer.writerows(summary_rows)

        total_row = {
            "class_name": "TOTAL",
            "total": sum(row["total"] for row in summary_rows),
            "train": sum(row["train"] for row in summary_rows),
            "val": sum(row["val"] for row in summary_rows),
            "test": sum(row["test"] for row in summary_rows)
        }

        writer.writerow(total_row)

    print(f"\n划分统计表已保存：{summary_path}")


def main():
    print("=" * 65)
    print("DARF-Net 自动划分数据集")
    print("=" * 65)

    raw_root, output_root = validate_configuration()

    print(f"原始数据目录：{raw_root}")
    print(f"输出数据目录：{output_root}")

    # --------------------------------------------------------
    # 1. 检查原始类别目录
    # --------------------------------------------------------

    actual_classes = sorted([
        path.name
        for path in raw_root.iterdir()
        if path.is_dir()
    ])

    expected_classes = sorted(
        Config.CLASS_NAMES
    )

    if actual_classes != expected_classes:
        missing_classes = sorted(
            set(expected_classes) - set(actual_classes)
        )

        unexpected_classes = sorted(
            set(actual_classes) - set(expected_classes)
        )

        raise ValueError(
            "原始数据的类别文件夹与配置不一致。\n"
            f"缺少类别：{missing_classes}\n"
            f"额外类别：{unexpected_classes}\n"
            f"检测到的目录：{actual_classes}"
        )

    # --------------------------------------------------------
    # 2. 预先读取图片并检查每类样本数
    # --------------------------------------------------------

    class_images = {}

    for class_name in Config.CLASS_NAMES:
        class_dir = raw_root / class_name

        images = get_class_images(class_dir)

        if len(images) < 3:
            raise ValueError(
                f"类别 {class_name} 只有 {len(images)} 张有效图片。"
                "为了同时生成训练集、验证集和测试集，"
                "每个类别至少需要 3 张图片。"
            )

        class_images[class_name] = images

        print(
            f"{class_name}: "
            f"{len(images)} 张图片"
        )

    # --------------------------------------------------------
    # 3. 清理旧的划分结果
    # --------------------------------------------------------

    # 注意：这里仅删除 Config.SPLIT_OUTPUT_DIR（自动生成的划分目录），
    # 不会删除当前训练使用的 data/leopard9_split。
    if output_root.exists():
        print(
            "\n发现已有的划分结果目录，将重新生成："
            f"\n{output_root}"
        )

        shutil.rmtree(output_root)

    output_root.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------------
    # 4. 逐类划分
    # --------------------------------------------------------

    rng = random.Random(
        Config.SEED
    )

    summary_rows = []

    for class_name in Config.CLASS_NAMES:
        summary = split_one_class(
            class_name=class_name,
            image_paths=class_images[class_name],
            output_root=output_root,
            rng=rng
        )

        summary_rows.append(summary)

        print(
            f"\n{class_name} 划分结果："
            f"训练集 {summary['train']} 张，"
            f"验证集 {summary['val']} 张，"
            f"测试集 {summary['test']} 张"
        )

    # --------------------------------------------------------
    # 5. 保存划分统计
    # --------------------------------------------------------

    save_summary(summary_rows)

    total_images = sum(
        row["total"]
        for row in summary_rows
    )

    total_train = sum(
        row["train"]
        for row in summary_rows
    )

    total_val = sum(
        row["val"]
        for row in summary_rows
    )

    total_test = sum(
        row["test"]
        for row in summary_rows
    )

    print("\n" + "=" * 65)
    print("数据集自动划分完成")
    print("=" * 65)

    print(f"原始图片总数：{total_images}")
    print(f"训练集：{total_train} 张")
    print(f"验证集：{total_val} 张")
    print(f"测试集：{total_test} 张")

    print(f"\n训练集路径：{output_root / 'train'}")
    print(f"验证集路径：{output_root / 'val'}")
    print(f"测试集路径：{output_root / 'test'}")

    print("\n下一步：如需使用新划分结果，请把 configs.py 中的 DATA_ROOT")
    print("改为上面的输出目录；默认仍使用 data/leopard9_split。")
    print("=" * 65)


if __name__ == "__main__":
    main()