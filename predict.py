# -*- coding: utf-8 -*-
"""
DARF-Net 豹亚种分类预测程序。

"""

import argparse
import csv
import json
import os
import sys
import time
from collections import Counter

import torch
from PIL import Image

from configs import Config
from dataset import get_transforms
from model import (
    build_model,
    combine_branch_probabilities,
    ensemble_probabilities,
)


# checkpoint 中模型权重的候选键，按优先级从高到低
WEIGHT_KEYS = (
    "ema_state_dict",
    "model_state_dict",
    "state_dict",
)


# ============================================================
# 预处理
# ============================================================

def get_transform():
    """
    预测时使用与验证/测试集完全一致的预处理。

    直接复用 dataset.get_transforms() 返回的 eval_transform（下标 1），
    避免在 predict.py 中重复维护一套变换。
    """

    train_transform, eval_transform = get_transforms()

    return eval_transform


# ============================================================
# checkpoint 加载与元信息校验
# ============================================================

def _to_jsonable(value):
    """把 checkpoint 中可能出现的 numpy / torch 标量转成可 JSON 序列化对象。"""

    if isinstance(value, dict):
        return {
            str(key): _to_jsonable(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [
            _to_jsonable(item)
            for item in value
        ]

    if hasattr(value, "item") and callable(value.item):
        try:
            return value.item()
        except (TypeError, ValueError):
            return str(value)

    if isinstance(value, (str, int, float, bool)) or value is None:
        return value

    return str(value)


def _strip_module_prefix(state_dict):
    """兼容 DataParallel 保存的 "module.xxx" 权重键。"""

    if not state_dict:
        return state_dict

    keys = list(state_dict.keys())

    if keys and all(
        str(key).startswith("module.")
        for key in keys
    ):
        return {
            str(key)[len("module."):]: value
            for key, value in state_dict.items()
        }

    return state_dict


def _inspect_checkpoint(checkpoint, checkpoint_path):
    """
    校验 checkpoint 元信息与当前 configs.py 是否一致。

    返回元信息 dict；不一致时抛 ValueError（中文、可定位）。
    """

    if not isinstance(checkpoint, dict):
        raise ValueError(
            "checkpoint 格式无法识别（期望 dict，实际为 "
            f"{type(checkpoint).__name__}）：{checkpoint_path}"
        )

    checkpoint_config = checkpoint.get("config")

    if not isinstance(checkpoint_config, dict):
        checkpoint_config = {}

    # ---------- 类别顺序 ----------
    raw_class_names = checkpoint.get("class_names")
    class_names = None

    if raw_class_names is None:
        print(
            "[警告] checkpoint 中没有 class_names，"
            "无法校验类别顺序，按 Config.CLASS_NAMES 处理。"
        )
    else:
        class_names = [
            Config.LEGACY_NAME_MAP.get(str(name), str(name))
            for name in raw_class_names
        ]

        expected_names = [
            str(name)
            for name in Config.CLASS_NAMES
        ]

        if class_names != expected_names:
            raise ValueError(
                "checkpoint 的 class_names 与 "
                "configs.Config.CLASS_NAMES 不一致，拒绝加载，"
                "避免预测时类别错位。\n"
                f"  checkpoint: {class_names}\n"
                f"  configs   : {expected_names}\n"
                "请确认权重由当前 9 分类数据集训练，"
                "或把 configs.py 的 CLASS_NAMES 改回与权重一致。"
            )

    # ---------- 数值 / 字符串配置 ----------
    errors = []

    checkpoint_num_classes = checkpoint_config.get("num_classes")

    if checkpoint_num_classes is None and class_names is not None:
        checkpoint_num_classes = len(class_names)

    if checkpoint_num_classes is not None:
        if int(checkpoint_num_classes) != int(Config.NUM_CLASSES):
            errors.append(
                "num_classes：checkpoint="
                f"{int(checkpoint_num_classes)}，"
                f"configs.Config.NUM_CLASSES={int(Config.NUM_CLASSES)}"
            )
    else:
        print(
            "[警告] checkpoint 的 config 中没有 num_classes，"
            "跳过该字段校验。"
        )

    checkpoint_image_size = checkpoint_config.get("image_size")

    if checkpoint_image_size is not None:
        if int(checkpoint_image_size) != int(Config.IMAGE_SIZE):
            errors.append(
                "image_size：checkpoint="
                f"{int(checkpoint_image_size)}，"
                f"configs.Config.IMAGE_SIZE={int(Config.IMAGE_SIZE)}"
            )
    else:
        print(
            "[警告] checkpoint 的 config 中没有 image_size，"
            "跳过该字段校验。"
        )

    checkpoint_model_name = checkpoint_config.get("model_name")

    if checkpoint_model_name is not None:
        if str(checkpoint_model_name) != str(Config.MODEL_NAME):
            errors.append(
                "model_name：checkpoint="
                f"{checkpoint_model_name}，"
                f"configs.Config.MODEL_NAME={Config.MODEL_NAME}"
            )

    checkpoint_branch_dim = checkpoint_config.get("branch_dim")

    if checkpoint_branch_dim is not None:
        if int(checkpoint_branch_dim) != int(Config.BRANCH_DIM):
            errors.append(
                "branch_dim：checkpoint="
                f"{int(checkpoint_branch_dim)}，"
                f"configs.Config.BRANCH_DIM={int(Config.BRANCH_DIM)}"
            )

    if errors:
        raise ValueError(
            "checkpoint 的元信息与当前 configs.py 不一致，"
            "拒绝加载（避免预测结果错位）：\n"
            + "\n".join(
                f"  - {item}"
                for item in errors
            )
            + "\n请确认权重与 configs.py 来自同一次实验，"
            "或把 configs.py 改回训练该权重时的配置。"
        )

    metrics = checkpoint.get("metrics")

    if metrics is None and checkpoint.get("best_macro_f1") is not None:
        metrics = {
            "best_macro_f1": checkpoint.get("best_macro_f1")
        }

    return {
        "checkpoint_path": os.path.abspath(checkpoint_path),
        "class_names": class_names or list(Config.CLASS_NAMES),
        "config": _to_jsonable(checkpoint_config),
        "epoch": _to_jsonable(checkpoint.get("epoch")),
        "metrics": _to_jsonable(metrics),
        "weights_key": None,
    }


def _select_state_dict(checkpoint):
    """按 EMA > model_state_dict > state_dict 的优先级选择权重。"""

    if isinstance(checkpoint, dict):
        for key in WEIGHT_KEYS:
            candidate = checkpoint.get(key)

            if isinstance(candidate, dict) and len(candidate) > 0:
                return candidate, key

        # 兼容"直接保存 state_dict"的旧 checkpoint
        if checkpoint and all(
            isinstance(value, torch.Tensor)
            for value in checkpoint.values()
        ):
            return checkpoint, "raw_state_dict"

    available = (
        sorted(checkpoint.keys())
        if isinstance(checkpoint, dict)
        else type(checkpoint).__name__
    )

    raise ValueError(
        "checkpoint 中找不到模型权重，需要 ema_state_dict / "
        "model_state_dict / state_dict 之一。\n"
        f"  实际顶层内容：{available}"
    )


def load_model(checkpoint_path=None):
    """
    加载 checkpoint 并构建模型。

    返回 (model, info)；info 包含实际使用的权重键、epoch 与
    checkpoint 中保存的指标，便于在终端打印模型来源。
    """

    checkpoint_path = (
        checkpoint_path
        or Config.BEST_MODEL_PATH
    )

    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(
            f"找不到 checkpoint：{checkpoint_path}\n"
            "请先运行 train.py 训练，或用 --checkpoint 指向有效的 .pth 文件。"
        )

    # 检查点中的学习率是 numpy 标量（LambdaLR 产生），
    # torch>=2.6 下 weights_only=True 会报 UnpicklingError。
    checkpoint = torch.load(
        checkpoint_path,
        map_location=Config.DEVICE,
        weights_only=False,
    )

    info = _inspect_checkpoint(
        checkpoint,
        checkpoint_path,
    )

    state_dict, weights_key = _select_state_dict(
        checkpoint
    )

    state_dict = _strip_module_prefix(state_dict)

    info["weights_key"] = weights_key

    model = build_model(pretrained=False)

    try:
        model.load_state_dict(state_dict, strict=True)
    except RuntimeError as error:
        raise RuntimeError(
            "checkpoint 权重与当前 model.py 的模型结构不兼容，"
            "请确认权重与代码版本一致（或重新训练）：\n"
            f"{error}"
        ) from error

    model.to(Config.DEVICE)
    model.eval()

    return model, info


def load_ensemble(checkpoint_paths):
    """加载集成的多个模型，返回 (models, infos)。"""

    if not checkpoint_paths:
        raise ValueError("ENSEMBLE_CHECKPOINTS 为空，无法加载集成模型。")

    models = []
    infos = []

    for path in checkpoint_paths:
        model, info = load_model(path)
        models.append(model)
        infos.append(info)

    return models, infos


def print_ensemble_info(infos):
    """打印集成模型的信息。"""

    print("=" * 68)
    print("DARF-Net 豹亚种分类预测（多模型集成）")
    print(
        f"集成模型数: {len(infos)} | "
        f"分支={Config.ENSEMBLE_BRANCH} | "
        f"翻转TTA={Config.ENSEMBLE_USE_FLIP}"
    )

    for index, info in enumerate(infos, 1):
        print(
            f"  [{index}] {os.path.basename(info['checkpoint_path'])} | "
            f"权重来源={info['weights_key']} | epoch={info['epoch']}"
        )

    print("=" * 68)


def print_checkpoint_info(info):
    """打印实际加载的权重来源与 checkpoint 元信息。"""

    print("=" * 68)
    print("DARF-Net 豹亚种分类预测")
    print(f"checkpoint : {info['checkpoint_path']}")
    print(
        f"权重来源   : {info['weights_key']} | "
        f"epoch={info['epoch']}"
    )

    if info["metrics"]:
        print(
            "checkpoint 指标: "
            + json.dumps(
                info["metrics"],
                ensure_ascii=False,
            )
        )

    checkpoint_config = info["config"]

    print(
        "配置       : "
        f"num_classes={checkpoint_config.get('num_classes', Config.NUM_CLASSES)} | "
        f"image_size={checkpoint_config.get('image_size', Config.IMAGE_SIZE)} | "
        f"model_name={checkpoint_config.get('model_name', Config.MODEL_NAME)}"
    )
    print("=" * 68)


# ============================================================
# 推理
# ============================================================

def _extract_logits(outputs):
    """从模型输出中提取主预测 logits。"""

    if isinstance(outputs, dict):
        for key in ("logits", "fusion_logits"):
            value = outputs.get(key)

            if torch.is_tensor(value) and value.ndim == 2:
                return value

        raise RuntimeError(
            "模型输出 dict 中找不到 logits/fusion_logits 张量，"
            "请检查 model.py 的 forward 返回值。"
        )

    if torch.is_tensor(outputs):
        return outputs

    raise RuntimeError(
        "无法从模型输出中提取 logits，"
        f"实际类型：{type(outputs).__name__}"
    )


def load_image_tensor(image_path, transform):
    """读取图片并做评估预处理，返回 [3, H, W] 张量。"""

    try:
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            return transform(image)
    except (OSError, ValueError) as error:
        raise RuntimeError(
            f"无法读取图片：{image_path}\n{error}"
        ) from error


@torch.inference_mode()
def predict_paths(
    models,
    image_paths,
    top_k=3,
    batch_size=16,
    show_progress=True,
):
    """批量预测图片，返回每张图片的 [(类别名, 概率), ...] 列表。

    models 可以是单个模型（走 Config.FINAL_LOGITS_MODE 配方），
    也可以是模型列表（走集成配方：ENSEMBLE_BRANCH + ENSEMBLE_USE_FLIP）。
    """

    if not image_paths:
        raise ValueError("没有可预测的图片。")

    if batch_size < 1:
        raise ValueError("batch_size 必须 >= 1。")

    model_list = (
        list(models)
        if isinstance(models, (list, tuple))
        else [models]
    )

    if not model_list:
        raise ValueError("没有可用的模型。")

    class_count = len(Config.CLASS_NAMES)
    k = min(max(1, int(top_k)), class_count)

    transform = get_transform()
    device = Config.DEVICE

    total = len(image_paths)
    total_batches = (total + batch_size - 1) // batch_size
    results = []
    start_time = time.time()

    for batch_index, start in enumerate(
        range(0, total, batch_size),
        1,
    ):
        batch_paths = image_paths[start:start + batch_size]

        tensors = [
            load_image_tensor(path, transform)
            for path in batch_paths
        ]

        images = torch.stack(tensors).to(device)

        if len(model_list) == 1:
            # 单模型：与 train.py::evaluate 使用同一推理配方
            # （Config.FINAL_LOGITS_MODE，默认"融合 + 差异分支"概率平均）
            outputs = model_list[0](images)
            probabilities = combine_branch_probabilities(outputs)
        else:
            # 多模型集成：fusion 分支概率 + 水平翻转 TTA（clean val 选出）
            probabilities = ensemble_probabilities(
                model_list,
                images,
                branch=Config.ENSEMBLE_BRANCH,
                use_flip=Config.ENSEMBLE_USE_FLIP,
            )

        probabilities = probabilities.float()

        values, indices = torch.topk(
            probabilities,
            k=k,
            dim=1,
        )

        values = values.cpu().tolist()
        indices = indices.cpu().tolist()

        for item_values, item_indices in zip(values, indices):
            results.append([
                (
                    Config.CLASS_NAMES[int(class_index)],
                    float(probability),
                )
                for probability, class_index in zip(
                    item_values,
                    item_indices,
                )
            ])

        if show_progress:
            processed = min(start + batch_size, total)
            elapsed = time.time() - start_time

            print(
                f"  [batch {batch_index}/{total_batches}] "
                f"已完成 {processed}/{total} 张"
                f"（{elapsed:.1f}s）",
                flush=True,
            )

    return results


def predict_one(model, image_path, top_k=3):
    """预测一张图片，返回前 K 个类别及其概率。"""

    results = predict_paths(
        model,
        [image_path],
        top_k=top_k,
        batch_size=1,
        show_progress=False,
    )

    return results[0]


def list_images(folder):
    """递归获取文件夹中的图像路径。"""

    valid_extensions = {
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".webp",
        ".tif",
        ".tiff",
    }

    image_paths = []

    for root, _, filenames in os.walk(folder):
        for filename in filenames:
            extension = os.path.splitext(filename)[1].lower()

            if extension in valid_extensions:
                image_paths.append(
                    os.path.join(root, filename)
                )

    return sorted(image_paths)


def save_predictions_csv(output_path, image_paths, results):
    """把批量预测结果写成 CSV。"""

    output_parent = os.path.dirname(
        os.path.abspath(output_path)
    )

    os.makedirs(output_parent, exist_ok=True)

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.writer(file)

        writer.writerow([
            "image_path",
            "predicted_class",
            "confidence",
            "top_k",
        ])

        for image_path, item in zip(image_paths, results):
            predicted_name, confidence = item[0]

            top_k_text = " | ".join(
                f"{name}:{probability:.4f}"
                for name, probability in item
            )

            writer.writerow([
                image_path,
                predicted_name,
                confidence,
                top_k_text,
            ])


def print_batch_summary(results, elapsed_seconds):
    """打印批量预测汇总。"""

    class_counts = Counter(
        item[0][0]
        for item in results
    )

    average_confidence = sum(
        item[0][1]
        for item in results
    ) / max(len(results), 1)

    print("\n========== 批量预测完成 ==========")
    print(
        f"图片总数：{len(results)} | "
        f"平均 top-1 置信度：{average_confidence:.2%} | "
        f"用时：{elapsed_seconds:.1f}s"
    )

    print("预测类别分布：")

    for class_name, count in class_counts.most_common():
        print(f"  {class_name}: {count}")


# ============================================================
# 主流程
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="DARF-Net 豹亚种分类预测",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--image",
        type=str,
        help="单张图片路径",
    )

    parser.add_argument(
        "--folder",
        type=str,
        help="待预测图片文件夹（递归扫描）",
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help=(
            "单模型权重路径；不指定时：若 configs.Config.USE_ENSEMBLE=True "
            "则使用 ENSEMBLE_CHECKPOINTS 集成，否则使用 best_model.pth"
        ),
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="输出前 K 个类别",
    )

    parser.add_argument(
        "--output",
        type=str,
        default=os.path.join(
            Config.OUTPUT_DIR,
            "prediction_results.csv",
        ),
        help="批量预测结果 CSV 保存路径",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="批量预测时每个 batch 的图片数",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    if bool(args.image) == bool(args.folder):
        print(
            "[错误] 必须且只能指定 --image 或 --folder 其中一个。",
            file=sys.stderr,
        )
        return 2

    if args.batch_size < 1:
        print(
            "[错误] --batch-size 必须 >= 1。",
            file=sys.stderr,
        )
        return 2

    start_time = time.time()

    # ---------- 加载模型：单模型 / 集成 ----------
    if args.checkpoint:
        models, infos = load_model(args.checkpoint)
        print_checkpoint_info(infos)
    elif getattr(Config, "USE_ENSEMBLE", False) and getattr(
        Config, "ENSEMBLE_CHECKPOINTS", None
    ):
        models, infos = load_ensemble(Config.ENSEMBLE_CHECKPOINTS)
        print_ensemble_info(infos)
    else:
        models, infos = load_model(Config.BEST_MODEL_PATH)
        print_checkpoint_info(infos)

    # ---------- 单张图片预测 ----------
    if args.image:
        if not os.path.isfile(args.image):
            raise FileNotFoundError(
                f"找不到图片：{args.image}"
            )

        results = predict_one(
            models,
            args.image,
            args.top_k,
        )

        print(f"图片：{args.image}")

        for rank, (name, probability) in enumerate(
            results,
            1,
        ):
            print(
                f"Top-{rank}: "
                f"{name} ({probability:.2%})"
            )

        return 0

    # ---------- 文件夹批量预测 ----------
    if not os.path.isdir(args.folder):
        raise FileNotFoundError(
            f"找不到图片文件夹：{args.folder}"
        )

    image_paths = list_images(args.folder)

    if not image_paths:
        raise FileNotFoundError(
            f"文件夹中没有找到图片：{args.folder}"
        )

    print(
        f"找到 {len(image_paths)} 张图片，"
        f"开始批量推理（batch={args.batch_size}）..."
    )

    results = predict_paths(
        models,
        image_paths,
        top_k=args.top_k,
        batch_size=args.batch_size,
        show_progress=True,
    )

    save_predictions_csv(
        args.output,
        image_paths,
        results,
    )

    print_batch_summary(
        results,
        time.time() - start_time,
    )

    print("预测结果已保存：", os.path.abspath(args.output))

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (FileNotFoundError, ValueError, RuntimeError) as error:
        print(f"\n[错误] {error}", file=sys.stderr)
        sys.exit(1)
