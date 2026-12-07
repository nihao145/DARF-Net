# -*- coding: utf-8 -*-
"""
DARF-Net 损失函数（按架构图实现）

总损失：L_total = L_cls + λ_A·L_hard + λ_B·L_rel + λ_C·L_aux + λ_D·L_proto + λ_E·L_gate

- L_cls    ：最终（模块三概率级融合）分类交叉熵
- L_hard   ：模块一 差异感知困难样本关系学习（困难负样本加权对比损失）
- L_rel    ：模块二 动态类别关系建模（类内紧凑 + 类间判别，基于动态原型）
- L_aux    ：模块一 差异分支的辅助分类损失
- L_proto  ：模块二 原型分支的辅助分类损失
- L_gate   ：模块三 三分支的分类监督（门控/分支可靠性）
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from configs import Config


class HardSampleRelationLoss(nn.Module):
    """
    模块一：差异感知困难样本关系学习损失（按图公式）。

    样本困难度：
        h_i = λ·(1 - P_i(y_i)) + (1-λ)·max_{k≠y_i} s(z_i, p_k)
    负样本权重：
        w_ij = exp(h_j / τ_w) / Σ_{c∈N(i)} exp(h_c / τ_w)
    加权对比损失：
        L_hard = -1/B Σ_i log(
                    exp(s(z_i, z_p)/τ)
                  / ( exp(s(z_i, z_p)/τ)
                      + Σ_{j∈N(i)} w_ij · exp(s(z_i, z_j)/τ) )
                 )
    其中 z 为原型空间特征，p_k 为模块二的动态类别原型。
    """

    def __init__(
        self,
        temperature=None,
        weight_temperature=None,
        difficulty_lambda=None,
        mode=None,
        relation_gain=None,
        consistency_weight=None,
        warmup_epochs=None,
        eps=1e-8,
    ):
        super().__init__()

        self.temperature = (
            Config.CONTRASTIVE_TEMPERATURE
            if temperature is None
            else temperature
        )

        self.weight_temperature = (
            Config.HARD_LOSS_WEIGHT_TEMPERATURE
            if weight_temperature is None
            else weight_temperature
        )

        self.difficulty_lambda = (
            Config.HARD_LOSS_DIFFICULTY_LAMBDA
            if difficulty_lambda is None
            else difficulty_lambda
        )

        self.mode = (
            getattr(Config, "HARD_MINING_MODE", "difficulty")
            if mode is None
            else mode
        )
        self.relation_gain = (
            getattr(Config, "RELATION_GUIDE_GAIN", 1.0)
            if relation_gain is None
            else relation_gain
        )
        self.consistency_weight = (
            getattr(Config, "RELATION_CONSISTENCY_WEIGHT", 0.0)
            if consistency_weight is None
            else consistency_weight
        )
        self.warmup_epochs = (
            getattr(Config, "HARD_RELATION_WARMUP", 0)
            if warmup_epochs is None
            else warmup_epochs
        )

        # 关系一致性损失（每次 forward 更新，供 DARFNetLoss 累加）
        self.last_consistency = None

        self.eps = eps

    @torch.no_grad()
    def _difficulty(self, features, labels, prototypes, logits=None):
        num_samples = features.size(0)

        if logits is not None:
            probabilities = F.softmax(logits.detach(), dim=1)
            true_probability = probabilities.gather(
                1, labels.view(-1, 1)
            ).squeeze(1)
        else:
            true_probability = torch.full(
                (num_samples,),
                1.0 / max(features.size(0), 1),
                device=features.device,
            )

        confidence_term = (1.0 - true_probability).clamp(0.0, 1.0)

        if (
            prototypes is None
            or prototypes.numel() == 0
        ):
            return confidence_term

        normalized_proto = F.normalize(prototypes.detach(), p=2, dim=1)
        similarity_to_proto = features.detach() @ normalized_proto.t()

        one_hot = F.one_hot(
            labels,
            num_classes=normalized_proto.size(0),
        ).bool()

        max_wrong_similarity = similarity_to_proto.masked_fill(
            one_hot,
            -2.0,
        ).max(dim=1).values.clamp_min(0.0)

        return (
            self.difficulty_lambda * confidence_term
            + (1.0 - self.difficulty_lambda) * max_wrong_similarity
        )

    def forward(
        self,
        features,
        labels,
        prototypes=None,
        logits=None,
        relation_matrix=None,
        epoch=0,
    ):
        # 每轮 forward 先重置关系一致性项（避免早退分支把上一 batch 的计算图带进来）
        self.last_consistency = features.sum() * 0.0

        if features.size(0) < 2:
            return features.sum() * 0.0

        labels = labels.view(-1)

        normalized = F.normalize(features, p=2, dim=1)

        similarity = normalized @ normalized.t()

        num_samples = normalized.size(0)

        eye = torch.eye(
            num_samples,
            dtype=torch.bool,
            device=normalized.device,
        )

        same_class = labels[:, None] == labels[None, :]
        positive = same_class & (~eye)
        negative = ~same_class

        valid = positive.any(dim=1) & negative.any(dim=1)

        if not valid.any():
            return normalized.sum() * 0.0

        difficulty = self._difficulty(
            normalized,
            labels,
            prototypes,
            logits=logits,
        )

        # 负样本权重：按模式选择（random / difficulty / similarity / relation）
        with torch.no_grad():
            negative_float = negative.float()

            if self.mode == "random":
                weight = negative_float / negative_float.sum(
                    dim=1, keepdim=True
                ).clamp_min(self.eps)
            else:
                weight_logits = difficulty.unsqueeze(0).expand(
                    num_samples,
                    num_samples,
                ) / self.weight_temperature

                if self.mode == "similarity":
                    weight_logits = similarity / self.weight_temperature

                if (
                    self.mode == "relation"
                    and relation_matrix is not None
                    and epoch >= self.warmup_epochs
                ):
                    # A[y_i, y_j]：类对关系先验（模块二 EMA 原型相似度）
                    relation_prior = relation_matrix.detach()[
                        labels
                    ][:, labels]
                    weight_logits = (
                        weight_logits
                        + self.relation_gain * relation_prior
                    )

                weight_logits = weight_logits.masked_fill(
                    ~negative,
                    -1e9,
                )
                weight = torch.softmax(weight_logits, dim=1)
                weight = weight * negative_float
                weight = weight / weight.sum(
                    dim=1, keepdim=True
                ).clamp_min(self.eps)

        # 关系一致性正则：样本对 9 类的相似度分布 对齐 关系矩阵 A 的行
        if (
            self.mode == "relation"
            and relation_matrix is not None
            and prototypes is not None
            and epoch >= self.warmup_epochs
            and self.consistency_weight > 0.0
        ):
            normalized_proto = F.normalize(
                prototypes.detach(), p=2, dim=1
            )
            sample_similarity = normalized @ normalized_proto.t()
            log_source = F.log_softmax(
                sample_similarity / self.temperature, dim=1
            )
            target = F.softmax(
                relation_matrix.detach()[labels] / self.temperature,
                dim=1,
            )
            self.last_consistency = F.kl_div(
                log_source,
                target,
                reduction="batchmean",
            )
        else:
            self.last_consistency = normalized.sum() * 0.0

        scaled_similarity = similarity / self.temperature

        row_max = scaled_similarity.max(
            dim=1, keepdim=True
        ).values.detach()
        exp_similarity = torch.exp(
            scaled_similarity - row_max
        )

        positive_mass = (
            exp_similarity * positive.float()
        ).sum(dim=1)

        negative_mass = (
            weight * exp_similarity * negative.float()
        ).sum(dim=1)

        per_sample_loss = -torch.log(
            positive_mass.clamp_min(self.eps)
            / (positive_mass + negative_mass).clamp_min(self.eps)
        )

        return per_sample_loss[valid].mean()


class EvidentialLoss(nn.Module):
    """
    方向 B：证据学习损失（分支证据头用）。

    L_evi = CE(alpha/S, y) + λ_kl · KL(Dir(alpha) || Dir(1))
    """

    def __init__(self, kl_weight=None):
        super().__init__()

        self.kl_weight = (
            getattr(Config, "EVIDENTIAL_KL_WEIGHT", 0.01)
            if kl_weight is None
            else kl_weight
        )

    def forward(self, evidence, labels):
        # evidence: [B, num_branches, C] → 按分支展平成 [B*num_branches, C]
        num_branches = evidence.size(1)
        evidence = evidence.reshape(-1, evidence.size(-1))
        labels = labels.repeat_interleave(num_branches)

        alpha = evidence + 1.0
        strength = alpha.sum(dim=-1, keepdim=True)
        probabilities = alpha / strength

        ce = F.nll_loss(
            torch.log(probabilities.clamp_min(1e-8)),
            labels,
        )

        num_classes = alpha.size(-1)
        kl = (
            torch.lgamma(strength.squeeze(-1))
            - torch.lgamma(alpha).sum(dim=-1)
            - torch.lgamma(
                torch.tensor(
                    float(num_classes),
                    device=alpha.device,
                )
            )
            + (
                (alpha - 1.0)
                * (torch.digamma(alpha) - torch.digamma(strength))
            ).sum(dim=-1)
        )

        return ce + self.kl_weight * kl.mean()


class ClassRelationLoss(nn.Module):
    """
    模块二：动态类别关系约束损失（类对 margin 增强版）。

    L_intra = 1/B Σ_i ||z_i − p_{y_i}||²          （类内紧凑，到动态原型）
    L_inter = 1/B Σ_i max(0, m_{y_i,k*} − r_{y_i} + r_{k*})
              其中 k* = argmax_{k≠y_i} r_k
              m_{y,k} = RELATION_MARGIN + PAIR_MARGIN_GAIN · A_{y,k}
              （A 为原型余弦相似度矩阵：越相似的类对要求越大间隔）
    L_pair  = mean_{i<j} relu(A_ij − threshold)²    （把高相似原型对推开）
    L_rel   = L_intra + L_inter + PAIR_REPEL_WEIGHT · L_pair
    """

    def __init__(
        self,
        margin=None,
        intra_weight=1.0,
        inter_weight=1.0,
    ):
        super().__init__()

        self.margin = (
            Config.RELATION_MARGIN
            if margin is None
            else margin
        )

        self.intra_weight = intra_weight
        self.inter_weight = inter_weight

        self.use_pair_margin = bool(
            getattr(Config, "USE_PAIR_MARGIN", False)
        )
        self.pair_margin_gain = float(
            getattr(Config, "PAIR_MARGIN_GAIN", 0.0)
        )
        self.pair_repel_weight = float(
            getattr(Config, "PAIR_REPEL_WEIGHT", 0.0)
        )
        self.pair_repel_threshold = float(
            getattr(Config, "PAIR_REPEL_THRESHOLD", 0.75)
        )

    def forward(self, features, labels, prototypes):
        if (
            features.size(0) < 2
            or prototypes is None
            or prototypes.numel() == 0
        ):
            return features.sum() * 0.0

        labels = labels.view(-1)

        normalized = F.normalize(features, p=2, dim=1)
        normalized_proto = F.normalize(prototypes, p=2, dim=1)

        # 类内紧凑：||z_i - p_{y_i}||²
        target_proto = normalized_proto[labels]
        intra_loss = (
            (normalized - target_proto) ** 2
        ).sum(dim=1).mean()

        # 类间判别：真实原型相似度要比最相似错误原型高一个 margin
        similarity = normalized @ normalized_proto.t()

        true_similarity = similarity.gather(
            1, labels.view(-1, 1)
        ).squeeze(1)

        one_hot = F.one_hot(
            labels,
            num_classes=normalized_proto.size(0),
        ).bool()

        masked_similarity = similarity.masked_fill(one_hot, -2.0)

        other_similarity, hard_negative = masked_similarity.max(dim=1)

        # 原型相似度矩阵 A（类对关系）
        prototype_similarity = normalized_proto @ normalized_proto.t()

        if self.use_pair_margin:
            # 用"真实类与最难负类"的原型相似度 A_{y,k*} 放大 margin
            pair_similarity = prototype_similarity[
                labels, hard_negative
            ].detach().clamp_min(0.0)

            margins = (
                self.margin
                + self.pair_margin_gain * pair_similarity
            )
        else:
            margins = torch.full_like(true_similarity, self.margin)

        inter_loss = F.relu(
            margins - true_similarity + other_similarity
        ).mean()

        relation_loss = (
            self.intra_weight * intra_loss
            + self.inter_weight * inter_loss
        )

        # 原型排斥：高相似类对（如 African–Indian 0.68）把原型推开
        if self.pair_repel_weight > 0.0 and normalized_proto.size(0) > 1:
            upper = torch.triu(prototype_similarity, diagonal=1)
            excess = F.relu(upper - self.pair_repel_threshold)

            relation_loss = (
                relation_loss
                + self.pair_repel_weight * excess.pow(2).mean()
            )

        return relation_loss


class DARFNetLoss(nn.Module):
    """DARF-Net 组合损失函数（总损失按架构图）。"""

    def __init__(self):
        super().__init__()

        self.ce = nn.CrossEntropyLoss(
            label_smoothing=Config.LABEL_SMOOTHING,
        )

        self.hard_loss = HardSampleRelationLoss()

        self.relation_loss = ClassRelationLoss()

        self.evidential_loss = EvidentialLoss()

        self.epoch = 0

    def set_epoch(self, epoch):
        """训练脚本每轮调用，用于关系引导的 warmup。"""
        self.epoch = int(epoch)

    def forward(self, outputs, labels):
        # L_cls：模块三概率级融合后的分类损失
        loss_cls = self.ce(
            outputs["logits"],
            labels,
        )

        zero = loss_cls.new_zeros(())

        difference_enabled = outputs.get(
            "difference_enabled", True
        )
        relation_enabled = outputs.get(
            "relation_enabled", True
        )

        # L_aux：模块一 差异分支辅助分类
        if difference_enabled and "difference_logits" in outputs:
            loss_aux = self.ce(
                outputs["difference_logits"],
                labels,
            )
        else:
            loss_aux = zero

        # L_proto：模块二 原型分支辅助分类
        if relation_enabled and "relation_logits" in outputs:
            loss_proto = self.ce(
                outputs["relation_logits"],
                labels,
            )
        else:
            loss_proto = zero

        # L_gate：模块三 三分支分类监督
        # 方向 B：开启证据头时改用证据损失（CE + KL 正则）
        loss_evidential = zero

        if outputs.get("branch_evidence") is not None:
            loss_gate = self.evidential_loss(
                outputs["branch_evidence"],
                labels,
            )
            loss_evidential = loss_gate
        elif "branch_logits" in outputs:
            loss_gate = torch.stack([
                self.ce(
                    outputs["branch_logits"][:, index],
                    labels,
                )
                for index in range(outputs["branch_logits"].size(1))
            ]).mean()
        else:
            loss_gate = zero

        # L_hard：模块一 困难负样本加权对比损失（使用模块二的原型/关系矩阵）
        if (
            difference_enabled
            and relation_enabled
            and outputs.get("proto_feature") is not None
            and outputs.get("prototypes") is not None
        ):
            loss_hard = self.hard_loss(
                outputs["proto_feature"],
                labels,
                prototypes=outputs.get("prototypes"),
                logits=outputs.get("logits"),
                relation_matrix=outputs.get("relation_matrix"),
                epoch=self.epoch,
            )

            relation_consistency = (
                self.hard_loss.last_consistency
                if self.hard_loss.last_consistency is not None
                else zero
            )
        else:
            loss_hard = zero
            relation_consistency = zero

        # L_rel：模块二 类内紧凑 + 类间判别
        if (
            relation_enabled
            and outputs.get("proto_feature") is not None
            and outputs.get("prototypes") is not None
        ):
            loss_relation = self.relation_loss(
                outputs["proto_feature"],
                labels,
                outputs.get("prototypes"),
            )
        else:
            loss_relation = zero

        total = (
            loss_cls
            + Config.AUX_WEIGHT * loss_aux
            + Config.PROTO_CE_WEIGHT * loss_proto
            + Config.GATE_WEIGHT * loss_gate
            + Config.CONTRASTIVE_WEIGHT * loss_hard
            + Config.RELATION_WEIGHT * loss_relation
            + Config.RELATION_CONSISTENCY_WEIGHT * relation_consistency
        )

        return {
            "total": total,
            "classification": loss_cls,
            "auxiliary": loss_aux,
            "prototype": loss_proto,
            "gate": loss_gate,
            "evidential": loss_evidential,
            "hard_sample": loss_hard,
            "relation": loss_relation,
            "relation_consistency": relation_consistency,
        }


if __name__ == "__main__":
    batch_size = 16
    num_classes = Config.NUM_CLASSES

    outputs = {
        "logits": torch.randn(
            batch_size, num_classes, requires_grad=True
        ),
        "difference_logits": torch.randn(
            batch_size, num_classes, requires_grad=True
        ),
        "relation_logits": torch.randn(
            batch_size, num_classes, requires_grad=True
        ),
        "branch_logits": torch.randn(
            batch_size, 3, num_classes, requires_grad=True
        ),
        "proto_feature": F.normalize(
            torch.randn(
                batch_size, Config.PROTO_DIM
            ),
            p=2,
            dim=1,
        ).requires_grad_(True),
        "prototypes": F.normalize(
            torch.randn(num_classes, Config.PROTO_DIM),
            p=2,
            dim=1,
        ),
        "fused_feature": torch.randn(
            batch_size, Config.BRANCH_DIM, requires_grad=True
        ),
    }

    labels = torch.tensor([
        0, 0, 1, 1, 2, 2, 3, 3,
        4, 4, 5, 5, 6, 6, 7, 7,
    ])

    losses = DARFNetLoss()(outputs, labels)

    print({
        name: round(float(value), 4)
        for name, value in losses.items()
    })

    losses["total"].backward()

    print("损失函数反向传播测试通过")
