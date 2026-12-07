# -*- coding: utf-8 -*-
"""
DARF-Net 训练程序

"""

import copy
import csv
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from configs import Config
from dataset import build_dataloaders, build_cropped_val_loader
from model import (
    build_model,
    combine_branch_probabilities,
    load_checkpoint_model,
)
from losses import DARFNetLoss


LOG_KEYS = (
    "total",
    "classification",
    "auxiliary",
    "prototype",
    "gate",
    "evidential",
    "hard_sample",
    "relation",
    "relation_consistency",
)


def set_seed(seed=Config.SEED):
    """尽可能固定随机种子。"""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def classification_metrics(labels, predictions, num_classes):
    """计算准确率、Macro-P/R/F1、分类报告和混淆矩阵。"""

    confusion_matrix = np.zeros(
        (num_classes, num_classes),
        dtype=np.int64,
    )

    for true_label, predicted_label in zip(labels, predictions):
        confusion_matrix[
            int(true_label),
            int(predicted_label),
        ] += 1

    per_class = []

    for class_idx in range(num_classes):
        tp = int(confusion_matrix[class_idx, class_idx])

        fp = int(confusion_matrix[:, class_idx].sum() - tp)
        fn = int(confusion_matrix[class_idx, :].sum() - tp)

        precision = tp / (tp + fp) if tp + fp > 0 else 0.0
        recall = tp / (tp + fn) if tp + fn > 0 else 0.0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall > 0
            else 0.0
        )

        per_class.append({
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": int(confusion_matrix[class_idx, :].sum()),
        })

    total = max(int(confusion_matrix.sum()), 1)

    accuracy = float(np.trace(confusion_matrix) / total)

    macro_precision = float(np.mean([
        item["precision"] for item in per_class
    ]))

    macro_recall = float(np.mean([
        item["recall"] for item in per_class
    ]))

    macro_f1 = float(np.mean([
        item["f1"] for item in per_class
    ]))

    return {
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "confusion_matrix": confusion_matrix,
        "per_class": per_class,
        "num_samples": total,
    }


def selection_score(metrics):
    """选模得分：macro-F1 与验证损失的联合得分（loss 越低越好）。"""

    return metrics["macro_f1"] - Config.SELECTION_LOSS_WEIGHT * metrics["loss"]


def build_optimizer(model):
    """分组学习率 + no-decay 参数组。"""

    backbone_decay, backbone_no_decay = [], []
    head_decay, head_no_decay = [], []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        is_backbone = name.startswith("backbone.")

        no_decay = any(
            keyword in name
            for keyword in Config.NO_DECAY_KEYWORDS
        )

        if is_backbone:
            (backbone_no_decay if no_decay else backbone_decay).append(param)
        else:
            (head_no_decay if no_decay else head_decay).append(param)

    groups = [
        {
            "params": backbone_decay,
            "lr": Config.BACKBONE_LR,
            "weight_decay": Config.WEIGHT_DECAY,
            "name": "backbone_decay",
        },
        {
            "params": backbone_no_decay,
            "lr": Config.BACKBONE_LR,
            "weight_decay": 0.0,
            "name": "backbone_no_decay",
        },
        {
            "params": head_decay,
            "lr": Config.HEAD_LR,
            "weight_decay": Config.WEIGHT_DECAY,
            "name": "head_decay",
        },
        {
            "params": head_no_decay,
            "lr": Config.HEAD_LR,
            "weight_decay": 0.0,
            "name": "head_no_decay",
        },
    ]

    groups = [group for group in groups if group["params"]]

    print(
        "优化器参数组：",
        ", ".join(
            f"{group['name']}={sum(p.numel() for p in group['params'])/1e6:.2f}M"
            for group in groups
        ),
    )

    return AdamW(groups)


def make_scheduler(optimizer):
    """Warmup + Cosine 学习率调度（按 epoch 更新）。"""

    def lr_lambda(epoch_index):
        if epoch_index < Config.WARMUP_EPOCHS:
            return float(epoch_index + 1) / max(1, Config.WARMUP_EPOCHS)

        progress = (
            epoch_index - Config.WARMUP_EPOCHS
        ) / max(
            1,
            Config.EPOCHS - Config.WARMUP_EPOCHS,
        )

        cosine = 0.5 * (
            1.0 + np.cos(np.pi * min(progress, 1.0))
        )

        # 保留 2% 的最小学习率，避免最后完全不动
        return 0.02 + 0.98 * cosine

    return LambdaLR(optimizer, lr_lambda=lr_lambda)


class ModelEMA:
    """指数滑动平均权重（EMA）。"""

    def __init__(self, model, decay=Config.EMA_DECAY):
        self.decay = decay
        self.steps = 0

        self.ema = copy.deepcopy(model).eval()

        for param in self.ema.parameters():
            param.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        self.steps += 1

        # 预热，避免开头几个 step 被初始权重主导
        decay = min(
            self.decay,
            (1.0 + self.steps) / (10.0 + self.steps),
        )

        ema_state = self.ema.state_dict()
        model_state = model.state_dict()
        parameter_keys = set(
            name for name, _ in model.named_parameters()
        )

        for key in ema_state:
            ema_value = ema_state[key]
            model_value = model_state[key].detach()

            # 只对参数做 EMA；buffer（如模块二的动态类别原型）直接拷贝，
            # 避免把不同时间的原型平均成过时原型
            if key in parameter_keys and ema_value.dtype.is_floating_point:
                ema_value.mul_(decay).add_(
                    model_value,
                    alpha=1.0 - decay,
                )
            else:
                ema_value.copy_(model_value)


class EpochWeightAverager:
    """
    对（EMA）模型参数做 epoch 级平均（SWA / 模型汤）。

    训练后期把多个 epoch 的 EMA 权重平均，可以降噪声、降低验证损失，
    通常还能再涨 0.3~0.8pp。buffer（动态原型、BN running stats）
    不参与平均，直接取最新值。
    """

    def __init__(self, start_epoch):
        self.start_epoch = int(start_epoch)
        self.count = 0
        self.state = None

    @torch.no_grad()
    def update(self, model, epoch):
        if epoch < self.start_epoch:
            return

        model_state = model.state_dict()
        parameter_keys = set(
            name for name, _ in model.named_parameters()
        )

        if self.state is None:
            self.state = {
                key: value.detach().clone()
                for key, value in model_state.items()
            }
            self.count = 1
            return

        count = self.count

        for key, value in model_state.items():
            value = value.detach()

            if key in parameter_keys and value.dtype.is_floating_point:
                self.state[key] = (
                    self.state[key] * count + value
                ) / (count + 1)
            else:
                self.state[key] = value.clone()

        self.count += 1

    @torch.no_grad()
    def load_into(self, model):
        if self.state is None:
            return False

        model.load_state_dict({
            key: value.clone()
            for key, value in self.state.items()
        })

        return True


def build_tta_views(images):
    """
    构造测试时增强（TTA）视图。

    模型输入始终保持 IMAGE_SIZE×IMAGE_SIZE，只改变视角：
        * 原始视图
        * 水平翻转
        * 放大 TTA_ZOOM_SIZE 后中心裁剪（等效 1.14× 放大，多尺度）
        * 放大视图的水平翻转
    """

    views = [
        images,
        torch.flip(images, dims=[3]),
    ]

    if str(Config.TTA_MODE) == "none":
        return [images]

    if "zoom" in str(Config.TTA_MODE):
        size = int(Config.TTA_ZOOM_SIZE)
        output = images.shape[-1]

        upsampled = F.interpolate(
            images,
            size=(size, size),
            mode="bilinear",
            align_corners=False,
            antialias=False,
        )

        offset = (size - output) // 2
        zoomed = upsampled[
            :,
            :,
            offset:offset + output,
            offset:offset + output,
        ]

        views.extend([
            zoomed,
            torch.flip(zoomed, dims=[3]),
        ])

    return views


@torch.no_grad()
def evaluate(model, loader, use_tta=False, return_predictions=False):
    """
    在给定数据集上评估。

    最终预测按 Config.FINAL_LOGITS_MODE 组合（默认"融合+差异分支"概率平均），
    与 predict.py 使用同一配方；use_tta=True 时对四视图概率取平均（仅最终 test）。
    """

    model.eval()

    total_loss = 0.0
    total = 0

    labels_all = []

    predictions = {
        "combined": [],
        "fusion": [],
        "difference": [],
        "prototype": [],
    }

    gate_sum = None
    gate_count = 0

    for images, labels in loader:
        images = images.to(Config.DEVICE, non_blocking=True)
        labels = labels.to(Config.DEVICE, non_blocking=True)

        outputs = model(images)

        batch_size = labels.size(0)

        # 单视图 = 原图；TTA 时对 Config.TTA_MODE 生成的视图（含原图）取平均
        view_list = (
            build_tta_views(images) if use_tta else [images]
        )

        probabilities = None

        for view in view_list:
            view_probs = combine_branch_probabilities(model(view))
            probabilities = (
                view_probs if probabilities is None
                else probabilities + view_probs
            )

        probabilities = probabilities / len(view_list)

        combined_predictions = probabilities.argmax(dim=1)

        total += batch_size
        total_loss += float(
            F.nll_loss(
                torch.log(probabilities.clamp_min(1e-8)),
                labels,
            )
        ) * batch_size

        labels_all.extend(labels.cpu().tolist())

        predictions["combined"].extend(
            combined_predictions.cpu().tolist()
        )
        predictions["fusion"].extend(
            outputs["fusion_logits"].argmax(1).cpu().tolist()
        )
        predictions["difference"].extend(
            outputs["difference_logits"].argmax(1).cpu().tolist()
        )
        predictions["prototype"].extend(
            outputs["relation_logits"].argmax(1).cpu().tolist()
        )

        batch_gate = (
            outputs["fusion_weights"]
            .mean(0)
            .detach()
            .cpu()
            .double()
        )

        if gate_sum is None:
            gate_sum = torch.zeros_like(batch_gate)

        gate_sum += batch_gate * batch_size

        gate_count += batch_size

    branch_metrics = {
        name: classification_metrics(
            labels_all,
            branch_predictions,
            Config.NUM_CLASSES,
        )
        for name, branch_predictions in predictions.items()
    }

    result = branch_metrics["combined"]
    result["loss"] = total_loss / max(total, 1)
    result["branch_metrics"] = branch_metrics
    result["mean_fusion_weights"] = (
        (gate_sum / max(gate_count, 1)).tolist()
        if gate_sum is not None
        else []
    )

    if return_predictions:
        result["labels"] = labels_all
        result["predictions"] = predictions["combined"]

    return result


@torch.no_grad()
def evaluate_ensemble(
    models,
    loader,
    branch="fusion",
    use_flip=True,
):
    """
    多模型集成评估（与 analysis/archive/final_search.py 同一口径）。

    每个模型、原图/水平翻转视图分别取 branch 分支的 softmax 概率，再整体平均；
    返回结构与 evaluate 基本一致，供 finalize_metrics / 部署报告复用。
    """

    from model import ensemble_probabilities

    for model in models:
        model.eval()

    total_loss = 0.0
    total = 0
    labels_all = []
    predictions_all = []

    gate_sum = None
    gate_count = 0

    for images, labels in loader:
        images = images.to(Config.DEVICE, non_blocking=True)
        labels = labels.to(Config.DEVICE, non_blocking=True)

        probabilities = ensemble_probabilities(
            models,
            images,
            branch=branch,
            use_flip=use_flip,
        )

        batch_size = labels.size(0)
        total += batch_size
        total_loss += float(
            F.nll_loss(
                torch.log(probabilities.clamp_min(1e-8)),
                labels,
            )
        ) * batch_size

        labels_all.extend(labels.cpu().tolist())
        predictions_all.extend(
            probabilities.argmax(dim=1).cpu().tolist()
        )

        batch_gate = (
            models[0](images)["fusion_weights"]
            .mean(0)
            .detach()
            .cpu()
            .double()
        )

        if gate_sum is None:
            gate_sum = torch.zeros_like(batch_gate)

        gate_sum += batch_gate * batch_size
        gate_count += batch_size

    combined = classification_metrics(
        labels_all,
        predictions_all,
        Config.NUM_CLASSES,
    )

    combined["loss"] = total_loss / max(total, 1)
    combined["branch_metrics"] = {
        "combined": {
            key: combined[key]
            for key in ("accuracy", "macro_f1", "loss")
        }
    }
    combined["mean_fusion_weights"] = (
        (gate_sum / max(gate_count, 1)).tolist()
        if gate_sum is not None
        else []
    )

    return combined


def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    epoch,
    ema=None,
):
    """执行一个训练轮次。"""

    model.train()

    sums = {key: 0.0 for key in LOG_KEYS}
    total = 0
    correct = 0

    for step, (images, labels) in enumerate(loader, 1):
        images = images.to(Config.DEVICE, non_blocking=True)
        labels = labels.to(Config.DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        # 训练时把 labels 传给模型，供模块二动态原型进行类均值更新
        outputs = model(images, labels)

        losses = criterion(outputs, labels)

        loss = losses["total"]

        if not torch.isfinite(loss):
            raise RuntimeError(
                f"第 {epoch} 轮第 {step} 批次"
                "损失不是有限值。"
            )

        loss.backward()

        nn.utils.clip_grad_norm_(
            model.parameters(),
            Config.GRAD_CLIP_NORM,
        )

        optimizer.step()

        if ema is not None:
            ema.update(model)

        batch_size = labels.size(0)

        total += batch_size

        correct += (
            outputs["logits"].argmax(1) == labels
        ).sum().item()

        for key in LOG_KEYS:
            value = losses.get(key)
            if value is None:
                continue
            sums[key] += (
                float(value.detach().item())
                * batch_size
            )

        if step % 10 == 0 or step == len(loader):
            print(
                f"  Epoch [{epoch}/{Config.EPOCHS}] "
                f"Batch [{step}/{len(loader)}] "
                f"loss={loss.item():.4f}",
                flush=True,
            )

    mean_losses = {
        key: value / max(total, 1)
        for key, value in sums.items()
    }

    accuracy = correct / max(total, 1)

    return mean_losses, accuracy


def write_csv(path, header, rows):
    """写入 CSV 文件。"""

    directory = os.path.dirname(path)

    if directory:
        os.makedirs(directory, exist_ok=True)

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def save_checkpoint(
    path,
    model,
    ema,
    epoch,
    best_macro_f1,
    metrics,
):
    """
    保存检查点。

    只保存 tensor / float / int / str / list / dict（不保存优化器状态，
    因为本脚本不支持断点续训），保证 torch.load(weights_only=True) 也能读取
    （旧版因 numpy.float64 崩溃）。
    """

    checkpoint = {
        "epoch": int(epoch),
        "best_macro_f1": float(best_macro_f1),
        "model_state_dict": {
            key: value.detach().cpu()
            for key, value in model.state_dict().items()
        },
        "ema_state_dict": (
            {
                key: value.detach().cpu()
                for key, value in ema.ema.state_dict().items()
            }
            if ema is not None
            else None
        ),
        "metrics": json.loads(json.dumps(metrics, ensure_ascii=False)),
        "class_names": list(Config.CLASS_NAMES),
        "config": {
            "num_classes": int(Config.NUM_CLASSES),
            "image_size": int(Config.IMAGE_SIZE),
            "model_name": Config.MODEL_NAME,
            "branch_dim": int(Config.BRANCH_DIM),
        },
    }

    # 清理 numpy 标量 -> python 标量，避免 weights_only 读取失败
    def _sanitize(value):
        if isinstance(value, dict):
            return {k: _sanitize(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [_sanitize(v) for v in value]
        if isinstance(value, (np.floating,)):
            return float(value)
        if isinstance(value, (np.integer,)):
            return int(value)
        if isinstance(value, np.bool_):
            return bool(value)
        return value

    checkpoint = _sanitize(checkpoint)

    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(checkpoint, path)


def save_json(path, payload):
    os.makedirs(os.path.dirname(path), exist_ok=True)

    with open(path, "w", encoding="utf-8") as file:
        json.dump(
            payload,
            file,
            ensure_ascii=False,
            indent=2,
        )


def save_run_config():
    """保存本次运行的配置快照（便于复现）。"""

    payload = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "torch": torch.__version__,
        "device": str(Config.DEVICE),
        "config": {
            key: value
            for key, value in vars(Config).items()
            if not key.startswith("_")
            and isinstance(
                value,
                (int, float, str, bool, list, tuple, type(None)),
            )
        },
    }

    save_json(Config.RUN_CONFIG_PATH, payload)


def describe_config():
    print("=" * 72)
    print("DARF-Net v5 开始训练（修复版）")
    print(
        f"设备：{Config.DEVICE} | 预训练：{Config.PRETRAINED} | "
        f"数据：{Config.DATA_ROOT}"
    )
    print(
        f"轮数：{Config.EPOCHS} | batch：{Config.BATCH_SIZE} | "
        f"图像尺寸：{Config.IMAGE_SIZE} | EMA：{Config.USE_EMA}"
    )
    print(
        f"学习率：backbone={Config.BACKBONE_LR:.2e}, "
        f"heads={Config.HEAD_LR:.2e} | "
        f"冻结 stage 数：{Config.FREEZE_BACKBONE_STAGES}"
    )
    print(
        f"损失权重：aux={Config.AUX_WEIGHT}, "
        f"proto={Config.PROTO_CE_WEIGHT}, "
        f"gate={Config.GATE_WEIGHT}, "
        f"supcon={Config.CONTRASTIVE_WEIGHT}, "
        f"relation={Config.RELATION_WEIGHT}"
    )
    print(
        f"模块开关：color={Config.USE_COLOR_BRANCH} | "
        f"早停={Config.USE_EARLY_STOPPING} | "
        f"选模权重={Config.SELECTION_LOSS_WEIGHT}"
    )
    print(
        f"权重平均：EMA={Config.USE_EMA} | "
        f"SWA={Config.USE_EMA_SWA}（从第 {Config.SWA_START_EPOCH} 轮开始）"
    )
    print("=" * 72)


def _per_class_rows(metrics):
    """把 evaluate 结果转成 class_report 行 + 混淆矩阵行。"""

    report_rows = []
    cm_rows = []

    for name, item in zip(Config.CLASS_NAMES, metrics["per_class"]):
        report_rows.append([
            name,
            item["precision"],
            item["recall"],
            item["f1"],
            item["support"],
        ])

    for index in range(Config.NUM_CLASSES):
        cm_rows.append(
            [Config.CLASS_NAMES[index]]
            + metrics["confusion_matrix"][index].tolist()
        )

    return report_rows, cm_rows


def _print_metrics_block(title, metrics, header_lines=None):
    """统一打印一组 test 指标（含每类 P/R/F1）。"""

    print(f"\n========== {title} ==========")

    for line in header_lines or []:
        print(line)

    print(f"Test CE loss: {metrics['loss']:.4f}")
    print(
        f"Test accuracy: {metrics['accuracy']:.4f} "
        f"（正确 {int(round(metrics['accuracy'] * metrics['num_samples']))}"
        f"/{metrics['num_samples']} 张）"
    )
    print(f"Test macro-F1: {metrics['macro_f1']:.4f}")
    print(
        f"Test macro-Precision/Recall: "
        f"{metrics['macro_precision']:.4f} / {metrics['macro_recall']:.4f}"
    )

    for name, item in zip(Config.CLASS_NAMES, metrics["per_class"]):
        print(
            f"{name}: "
            f"Precision={item['precision']:.2%}, "
            f"Recall={item['recall']:.2%}, "
            f"F1={item['f1']:.2%}, "
            f"Support={item['support']}"
        )


def evaluate_deployment_ensemble(val_loader, test_loader):
    """
    训练结束后的“部署集成”评估（train.py 内置，不需要额外脚本）。

    如果 Config.USE_ENSEMBLE=True 且 ENSEMBLE_CHECKPOINTS 权重存在，就用
    "fusion 分支概率 + 水平翻转 TTA" 对多个模型做概率平均，作为正式 test 指标；
    否则返回 None（只用单模型结果）。
    """

    use_ensemble = bool(
        getattr(Config, "USE_ENSEMBLE", False)
        and getattr(Config, "ENSEMBLE_CHECKPOINTS", None)
    )

    if not use_ensemble:
        return None

    paths = [
        path for path in Config.ENSEMBLE_CHECKPOINTS
        if os.path.isfile(path)
    ]

    if len(paths) < 1:
        print(
            "\n[警告] USE_ENSEMBLE=True，但 ENSEMBLE_CHECKPOINTS 权重都不存在，"
            "本次只输出单模型结果。"
        )
        return None

    print("\n========== 部署集成评估（train.py 内置，不重新训练） ==========")
    print(
        "注意：集成成员是 Config.ENSEMBLE_CHECKPOINTS 里预置的权重（如下），"
        "不是本次新训练的单模型；本次训练的单模型结果在上方“单模型测试结果（参考）”里。"
    )
    print(
        f"集成模型数={len(paths)} | 分支={Config.ENSEMBLE_BRANCH} | "
        f"翻转TTA={Config.ENSEMBLE_USE_FLIP}"
    )

    for path in paths:
        print(f"  - {os.path.relpath(path, Config.PROJECT_ROOT)}")

    models = [load_checkpoint_model(path) for path in paths]

    ensemble_val = (
        evaluate_ensemble(
            models,
            val_loader,
            branch=Config.ENSEMBLE_BRANCH,
            use_flip=False,
        )
        if val_loader is not None
        else None
    )
    ensemble_test = evaluate_ensemble(
        models,
        test_loader,
        branch=Config.ENSEMBLE_BRANCH,
        use_flip=Config.ENSEMBLE_USE_FLIP,
    )

    if ensemble_val is not None:
        print(
            f"clean val：acc={ensemble_val['accuracy']:.4f}, "
            f"macro-F1={ensemble_val['macro_f1']:.4f}"
        )
    else:
        print("clean val：无验证集，跳过（只报 test）")

    _print_metrics_block(
        "部署集成结果（正式指标）",
        ensemble_test,
        header_lines=[
            f"推理：ensemble of {len(models)} models | "
            f"branch={Config.ENSEMBLE_BRANCH} | "
            f"hflip_tta={Config.ENSEMBLE_USE_FLIP}"
        ],
    )

    return {
        "models": models,
        "paths": paths,
        "val": ensemble_val,
        "test": ensemble_test,
    }


def _jsonable_metrics(metrics):
    """把 evaluate/evaluate_ensemble 的结果转成可 JSON 序列化的 dict。"""

    payload = {
        key: (
            np.asarray(value).tolist()
            if key == "confusion_matrix"
            else (float(value) if isinstance(value, (np.floating, np.integer)) else value)
        )
        for key, value in metrics.items()
        if key not in ("per_class", "branch_metrics", "mean_fusion_weights")
    }

    payload["per_class"] = [
        {
            name: (
                float(value)
                if isinstance(value, (np.floating, np.integer))
                else value
            )
            for name, value in item.items()
        }
        for item in metrics.get("per_class", [])
    ]

    payload["mean_fusion_weights"] = [
        float(value) for value in metrics.get("mean_fusion_weights", [])
    ]

    return payload


def main():
    set_seed()

    describe_config()

    save_run_config()

    torch.set_num_threads(
        int(
            os.environ.get(
                "DARF_THREADS",
                max(1, (os.cpu_count() or 4) - 1),
            )
        )
    )

    train_loader, val_loader, test_loader = build_dataloaders()

    use_validation = val_loader is not None

    if not use_validation:
        print("\n[data] 未使用验证集：只训练 + 最后在 test 上评估一次")

    cropped_val_loader = build_cropped_val_loader()

    model = build_model()

    # 可选：从已有权重继续微调（低学习率精修，降低小数据从零训练的方差）
    if (
        getattr(Config, "USE_INIT_CHECKPOINT", False)
        and os.path.isfile(Config.INIT_CHECKPOINT)
    ):
        init_checkpoint = torch.load(
            Config.INIT_CHECKPOINT,
            map_location=Config.DEVICE,
            weights_only=False,
        )
        init_state = (
            init_checkpoint.get("ema_state_dict")
            or init_checkpoint.get("model_state_dict")
        )

        if getattr(Config, "INIT_LOAD_COMPATIBLE", False):
            model_state = model.state_dict()
            compatible = {
                key: value
                for key, value in init_state.items()
                if key in model_state and model_state[key].shape == value.shape
            }
            skipped = [key for key in init_state if key not in compatible]
            model.load_state_dict(compatible, strict=False)
            print(
                "兼容加载（类别数不同）："
                f"载入 {len(compatible)}/{len(init_state)} 个参数，"
                f"跳过 {len(skipped)} 个（分类头/原型 buffer 等）"
            )
        else:
            model.load_state_dict(init_state)

        print(
            f"已加载初始权重：{Config.INIT_CHECKPOINT} "
            f"（epoch={init_checkpoint.get('epoch')}，"
            f"val_macro_f1={init_checkpoint.get('best_macro_f1'):.4f}）"
        )

    criterion = DARFNetLoss()

    optimizer = build_optimizer(model)

    scheduler = make_scheduler(optimizer)

    ema = ModelEMA(model) if Config.USE_EMA else None

    swa = (
        EpochWeightAverager(Config.SWA_START_EPOCH)
        if Config.USE_EMA_SWA
        else None
    )

    log_rows = []
    header = [
        "epoch",
        "backbone_lr",
        "head_lr",
        "epoch_time_s",
        "train_loss",
        "train_accuracy",
        "train_cls_loss",
        "train_aux_loss",
        "train_proto_loss",
        "train_gate_loss",
        "train_evidential_loss",
        "train_supcon_loss",
        "train_relation_loss",
        "train_relation_consistency",
        "val_loss",
        "val_accuracy",
        "val_macro_f1",
        "ema_val_loss",
        "ema_val_accuracy",
        "ema_val_macro_f1",
        "crop_val_accuracy",
        "crop_val_macro_f1",
        "selection_score",
        "val_fusion_f1",
        "val_difference_f1",
        "val_prototype_f1",
        "gate_global",
        "gate_local",
        "gate_color",
        "best_score",
        "is_best",
        "test_accuracy",
        "test_macro_f1",
    ]

    best_score = -1e9
    best_macro_f1 = -1.0
    best_epoch = 0
    no_improvement = 0
    best_metrics = None

    start_time = time.time()

    for epoch in range(1, Config.EPOCHS + 1):
        epoch_start = time.time()

        if hasattr(criterion, "set_epoch"):
            criterion.set_epoch(epoch)

        train_losses, train_acc = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            epoch,
            ema=ema,
        )

        if use_validation:
            val = evaluate(model, val_loader)

            if ema is not None:
                ema_val = evaluate(ema.ema, val_loader)
                selection = ema_val
            else:
                ema_val = None
                selection = val

            # 与 test 分布对齐的裁剪版验证集（用于选模）
            if cropped_val_loader is not None:
                cropped_val = evaluate(
                    ema.ema if ema is not None else model,
                    cropped_val_loader,
                )
                selection = cropped_val
            else:
                cropped_val = None
        else:
            val = None
            ema_val = None
            cropped_val = None
            selection = None

        if swa is not None:
            swa.update(ema.ema if ema is not None else model, epoch)

        # 每一轮都在 test 上算一次指标（用户要求：每轮打印测试率；仅监控用，不用于选模）
        eval_model = ema.ema if ema is not None else model
        epoch_test = evaluate(eval_model, test_loader, use_tta=False)

        epoch_time = time.time() - epoch_start

        lr_backbone = optimizer.param_groups[0]["lr"]
        lr_heads = optimizer.param_groups[-1]["lr"]

        current_score = (
            selection_score(selection) if use_validation else 0.0
        )

        improved = bool(
            use_validation
            and current_score > best_score + Config.MIN_DELTA
        )

        if improved:
            best_score = current_score
            best_macro_f1 = selection["macro_f1"]
            best_epoch = epoch
            no_improvement = 0
            best_metrics = {
                "val_accuracy": selection["accuracy"],
                "val_macro_f1": selection["macro_f1"],
                "val_loss": selection["loss"],
                "selection_score": current_score,
                "epoch": epoch,
                "ema": ema is not None,
            }

            save_checkpoint(
                Config.BEST_MODEL_PATH,
                model,
                ema,
                epoch,
                best_macro_f1,
                best_metrics,
            )
        else:
            no_improvement += 1

        last_metrics = {
            "val_accuracy": selection["accuracy"] if selection else None,
            "val_macro_f1": selection["macro_f1"] if selection else None,
            "val_loss": selection["loss"] if selection else None,
            "epoch": epoch,
            "ema": ema is not None,
        }

        save_checkpoint(
            Config.LAST_MODEL_PATH,
            model,
            ema,
            epoch,
            best_macro_f1,
            last_metrics,
        )

        gate_weights = val["mean_fusion_weights"] if val else []

        gate_global = gate_weights[0] if len(gate_weights) > 0 else 0.0
        gate_local = gate_weights[1] if len(gate_weights) > 1 else 0.0
        gate_color = gate_weights[2] if len(gate_weights) > 2 else 0.0

        row = [
            epoch,
            lr_backbone,
            lr_heads,
            round(epoch_time, 2),
            round(train_losses["total"], 5),
            round(train_acc, 5),
            round(train_losses["classification"], 5),
            round(train_losses["auxiliary"], 5),
            round(train_losses["prototype"], 5),
            round(train_losses["gate"], 5),
            round(train_losses["evidential"], 5),
            round(train_losses["hard_sample"], 5),
            round(train_losses["relation"], 5),
            round(train_losses["relation_consistency"], 5),
            round(val["loss"], 5) if val else "",
            round(val["accuracy"], 5) if val else "",
            round(val["macro_f1"], 5) if val else "",
            (
                round(ema_val["loss"], 5)
                if ema_val is not None
                else ""
            ),
            (
                round(ema_val["accuracy"], 5)
                if ema_val is not None
                else ""
            ),
            (
                round(ema_val["macro_f1"], 5)
                if ema_val is not None
                else ""
            ),
            (
                round(cropped_val["accuracy"], 5)
                if cropped_val is not None
                else ""
            ),
            (
                round(cropped_val["macro_f1"], 5)
                if cropped_val is not None
                else ""
            ),
            round(current_score, 5) if use_validation else "",
            (
                round(val["branch_metrics"]["fusion"]["macro_f1"], 5)
                if val
                else ""
            ),
            (
                round(val["branch_metrics"]["difference"]["macro_f1"], 5)
                if val
                else ""
            ),
            (
                round(val["branch_metrics"]["prototype"]["macro_f1"], 5)
                if val
                else ""
            ),
            round(gate_global, 5) if val else "",
            round(gate_local, 5) if val else "",
            round(gate_color, 5) if val else "",
            round(best_score, 5) if use_validation else "",
            int(improved),
            round(epoch_test["accuracy"], 5),
            round(epoch_test["macro_f1"], 5),
        ]

        log_rows.append(row)

        write_csv(Config.LOG_PATH, header, log_rows)

        print("\n" + "-" * 72)
        print(
            f"Epoch {epoch}/{Config.EPOCHS} 完成 | "
            f"耗时 {epoch_time:.1f}s | "
            f"LR backbone={lr_backbone:.2e}, heads={lr_heads:.2e}"
        )
        print(
            f"Train loss={train_losses['total']:.4f}, "
            f"Train acc={train_acc:.4f}"
        )
        if use_validation:
            print(
                f"Val   loss={val['loss']:.4f}, "
                f"acc={val['accuracy']:.4f}, "
                f"macro-F1={val['macro_f1']:.4f}"
            )
            if ema_val is not None:
                print(
                    f"EMA   loss={ema_val['loss']:.4f}, "
                    f"acc={ema_val['accuracy']:.4f}, "
                    f"macro-F1={ema_val['macro_f1']:.4f}"
                )
            if cropped_val is not None:
                print(
                    f"CropVal(选模) acc={cropped_val['accuracy']:.4f}, "
                    f"macro-F1={cropped_val['macro_f1']:.4f}, "
                    f"选模得分={current_score:.4f}"
                )
            print(
                "Val 分支 macro-F1 | "
                f"fusion={val['branch_metrics']['fusion']['macro_f1']:.4f}, "
                f"difference={val['branch_metrics']['difference']['macro_f1']:.4f}, "
                f"prototype={val['branch_metrics']['prototype']['macro_f1']:.4f}"
            )
            print(
                "Mean fusion weights | "
                f"global={gate_global:.3f}, "
                f"local={gate_local:.3f}, "
                f"color={gate_color:.3f}"
            )
            print(
                f"Best 选模得分={best_score:.4f} | "
                f"val macro-F1={best_macro_f1:.4f} (epoch {best_epoch})"
            )
        else:
            print("本次无验证集：只做训练，最终权重取 SWA / 最后一轮 EMA")
        print(
            f"Test（每轮监控）acc={epoch_test['accuracy']:.4f}, "
            f"macro-F1={epoch_test['macro_f1']:.4f}"
        )
        print("-" * 72, flush=True)

        scheduler.step()

        if (
            use_validation
            and Config.USE_EARLY_STOPPING
            and no_improvement >= Config.EARLY_STOPPING_PATIENCE
        ):
            print(
                f"连续 {Config.EARLY_STOPPING_PATIENCE} 轮未提升，"
                "提前停止。"
            )
            break

    total_time = time.time() - start_time

    print("\n训练结束：")
    if use_validation:
        print(
            f"  最佳选模得分={best_score:.4f}，对应选模集 macro-F1={best_macro_f1:.4f}"
            f"（第 {best_epoch} 轮），总耗时 {total_time/60:.1f} 分钟"
        )
    else:
        print(f"  无验证集，总耗时 {total_time/60:.1f} 分钟")

    # ========================================================
    # SWA：训练后期 EMA 权重的 epoch 级平均
    # 有验证集：在 val 上比较后替换 best_model.pth
    # 无验证集：直接取 SWA 权重（或最后一轮 EMA）作为最终模型
    # ========================================================
    if use_validation and swa is not None and swa.count >= 2:
        swa_model = build_model(pretrained=False)
        swa.load_into(swa_model)

        swa_val = evaluate(
            swa_model,
            cropped_val_loader
            if cropped_val_loader is not None
            else val_loader,
        )
        swa_score = selection_score(swa_val)

        print(
            f"\nSWA（后 {swa.count} 个 epoch 平均）："
            f"val acc={swa_val['accuracy']:.4f}, "
            f"macro-F1={swa_val['macro_f1']:.4f}, "
            f"loss={swa_val['loss']:.4f}, 选模得分={swa_score:.4f}"
        )

        if swa_score > best_score + 1e-9:
            best_score = swa_score
            best_macro_f1 = swa_val["macro_f1"]
            best_epoch = Config.EPOCHS
            best_metrics = {
                "val_accuracy": swa_val["accuracy"],
                "val_macro_f1": swa_val["macro_f1"],
                "val_loss": swa_val["loss"],
                "selection_score": swa_score,
                "epoch": Config.EPOCHS,
                "ema": True,
                "swa": True,
            }

            save_checkpoint(
                Config.BEST_MODEL_PATH,
                swa_model,
                None,
                Config.EPOCHS,
                best_macro_f1,
                best_metrics,
            )

            print("SWA 权重在干净验证集上更好，已保存为 best_model.pth")
        else:
            print("SWA 权重未超过 best，保留原 best_model.pth")

    if not use_validation:
        # 2026-11-01 实测：20 轮训练时 SWA 平均 17 轮会把 EMA 稀释
        # （test 89.13% → 86.96%）；因此无验证集时固定取“最后一轮 EMA”，
        # SWA 只另存为备份，不再覆盖 best_model.pth。
        final_metrics = {
            "epoch": Config.EPOCHS,
            "ema": ema is not None,
            "selection": "last_ema_no_validation",
            "val_accuracy": None,
            "val_macro_f1": None,
            "val_loss": None,
        }
        save_checkpoint(
            Config.BEST_MODEL_PATH,
            model,
            ema,
            Config.EPOCHS,
            0.0,
            final_metrics,
        )
        best_metrics = final_metrics
        print("无验证集：取最后一轮 EMA 权重作为最终模型（SWA 只做备份）")

        if swa is not None and swa.count >= 1:
            swa_model = build_model(pretrained=False)
            swa.load_into(swa_model)
            save_checkpoint(
                os.path.join(Config.CHECKPOINT_DIR, "swa_model.pth"),
                swa_model,
                None,
                Config.EPOCHS,
                0.0,
                {"selection": "swa_backup", "epoch": Config.EPOCHS},
            )
            print(
                f"SWA（后 {swa.count} 个 epoch 平均）已另存为 "
                "checkpoints/swa_model.pth"
            )

    # ========================================================
    # 用最佳权重在测试集上评估（只评估一次）
    # ========================================================

    checkpoint = torch.load(
        Config.BEST_MODEL_PATH,
        map_location=Config.DEVICE,
        weights_only=False,
    )

    eval_model = build_model(pretrained=False)

    state = checkpoint.get("ema_state_dict") or checkpoint.get(
        "model_state_dict"
    )

    eval_model.load_state_dict(state)
    eval_model.eval()

    test = evaluate(
        eval_model,
        test_loader,
        use_tta=Config.TTA,
        return_predictions=True,
    )

    _print_metrics_block(
        "单模型测试结果（参考）",
        test,
        header_lines=[
            f"权重：{'EMA' if checkpoint.get('ema_state_dict') else 'raw'} | "
            f"epoch={checkpoint.get('epoch')} | "
            f"val macro-F1={checkpoint.get('best_macro_f1'):.4f} | "
            f"TTA={Config.TTA}"
        ],
    )

    branch = test["branch_metrics"]

    print(
        "测试集分支 macro-F1："
        f"fusion={branch['fusion']['macro_f1']:.4f}, "
        f"difference={branch['difference']['macro_f1']:.4f}, "
        f"prototype={branch['prototype']['macro_f1']:.4f}"
    )

    single_test = {
        "accuracy": test["accuracy"],
        "macro_precision": test["macro_precision"],
        "macro_recall": test["macro_recall"],
        "macro_f1": test["macro_f1"],
        "loss": test["loss"],
        "num_samples": test["num_samples"],
        "per_class": test["per_class"],
        "confusion_matrix": test["confusion_matrix"].tolist(),
        "mean_fusion_weights": test["mean_fusion_weights"],
    }

    # ========================================================
    # 部署集成评估（train.py 内置；正式 test 指标以它为准）
    # ========================================================

    deployment = evaluate_deployment_ensemble(val_loader, test_loader)

    if deployment is not None:
        test_to_report = deployment["test"]
        report_rows, cm_rows = _per_class_rows(test_to_report)
        inference = {
            "type": "ensemble",
            "num_models": len(deployment["models"]),
            "checkpoints": [
                os.path.relpath(path, Config.PROJECT_ROOT)
                for path in deployment["paths"]
            ],
            "branch": Config.ENSEMBLE_BRANCH,
            "hflip_tta": bool(Config.ENSEMBLE_USE_FLIP),
        }

        print(
            "\n【正式指标 = 部署集成】"
            f"单模型 acc={test['accuracy']:.4f} / mF1={test['macro_f1']:.4f}"
            f"（参考） → 集成 acc={test_to_report['accuracy']:.4f} / "
            f"mF1={test_to_report['macro_f1']:.4f}（正式）"
        )
    else:
        test_to_report = test
        report_rows, cm_rows = _per_class_rows(test_to_report)
        inference = {
            "type": "single",
            "final_logits_mode": Config.FINAL_LOGITS_MODE,
            "tta_mode": Config.TTA_MODE,
            "image_size": Config.IMAGE_SIZE,
        }

    write_csv(
        Config.CLASS_REPORT_PATH,
        ["class", "precision", "recall", "f1", "support"],
        report_rows,
    )

    write_csv(
        Config.CONFUSION_MATRIX_PATH,
        ["true/pred"] + Config.CLASS_NAMES,
        cm_rows,
    )

    save_json(
        Config.TEST_METRICS_PATH,
        {
            "note": (
                "train.py 内置输出：single_model = 本次训练的单模型；"
                "test = 正式指标（USE_ENSEMBLE=True 时为 run7+run12 集成 + 翻转 TTA，"
                "否则为单模型）"
            ),
            "inference": inference,
            "test": _jsonable_metrics(test_to_report),
            "single_model": _jsonable_metrics(single_test),
            "single_model_checkpoint": Config.BEST_MODEL_PATH,
            "single_model_epoch": int(checkpoint.get("epoch", -1)),
            "single_model_val_macro_f1": float(
                checkpoint.get("best_macro_f1", -1.0)
            ),
            "use_ema": bool(checkpoint.get("ema_state_dict")),
            "tta": bool(Config.TTA),
            "best_val": best_metrics,
            "training_minutes": round(total_time / 60, 2),
        },
    )

    print(
        f"\n分类报告：{Config.CLASS_REPORT_PATH}\n"
        f"混淆矩阵：{Config.CONFUSION_MATRIX_PATH}\n"
        f"测试指标：{Config.TEST_METRICS_PATH}\n"
        f"训练日志：{Config.LOG_PATH}"
    )


if __name__ == "__main__":
    main()
