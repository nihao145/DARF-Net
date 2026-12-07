# -*- coding: utf-8 -*-
"""
DARF-Net 模型（三个模块 + 重写的内部特征提取）

"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
import numpy as np

from configs import Config


def combine_branch_probabilities(outputs, mode=None):


    if mode is None:
        mode = Config.FINAL_LOGITS_MODE

    mode = str(mode)

    probabilities = torch.softmax(outputs["logits"], dim=1)

    parts = [probabilities]

    if mode == "fusion_diff_proto":
        if outputs.get("difference_enabled", True):
            parts.append(
                torch.softmax(outputs["difference_logits"], dim=1)
            )
        if outputs.get("relation_enabled", True):
            parts.append(
                torch.softmax(outputs["relation_logits"], dim=1)
            )
    elif mode == "fusion_diff":
        if outputs.get("difference_enabled", True):
            parts.append(
                torch.softmax(outputs["difference_logits"], dim=1)
            )

    combined = torch.stack(parts, dim=0).mean(dim=0)

    return combined


_BRANCH_LOGIT_KEYS = {
    "fusion": "fusion_logits",
    "difference": "difference_logits",
    "prototype": "relation_logits",
}


def branch_probabilities(outputs, branch="fusion"):
  

    if str(branch) == "fusion_diff":
        # 6 类任务集成配方：单模型内 0.5*fusion + 0.5*difference，再跨模型平均
        if not outputs.get("difference_enabled", True):
            return torch.softmax(outputs["fusion_logits"], dim=1)
        return 0.5 * torch.softmax(
            outputs["fusion_logits"], dim=1
        ) + 0.5 * torch.softmax(outputs["difference_logits"], dim=1)

    key = _BRANCH_LOGIT_KEYS.get(str(branch))

    if key is None:
        raise ValueError(
            f"未知分支：{branch}，可选 {sorted(_BRANCH_LOGIT_KEYS)}"
        )

    return torch.softmax(outputs[key], dim=1)


@torch.no_grad()
def ensemble_probabilities(
    models,
    images,
    branch="fusion",
    use_flip=True,
):
    """
    多模型集成概率：各模型、各视图（原图 + 可选水平翻转）的 softmax 概率取平均。
    """

    if not models:
        raise ValueError("集成模型列表不能为空")

    views = [images]

    if use_flip:
        views.append(torch.flip(images, dims=[3]))

    probability_sum = None
    count = 0

    for model in models:
        model.eval()

        for view in views:
            probabilities = branch_probabilities(
                model(view), branch=branch
            )
            probability_sum = (
                probabilities
                if probability_sum is None
                else probability_sum + probabilities
            )
            count += 1

    return probability_sum / count


def load_checkpoint_model(checkpoint_path, device=None):
    """加载 checkpoint 中的 EMA/raw 权重并返回 eval() 模型（部署/评估共用）。"""

    device = device or Config.DEVICE

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    state_dict = (
        checkpoint.get("ema_state_dict")
        or checkpoint.get("model_state_dict")
    )

    if state_dict is None:
        raise ValueError(
            f"checkpoint 中没有 ema_state_dict/model_state_dict："
            f"{checkpoint_path}"
        )

    # 按 checkpoint 里是否有可选分支参数决定模型结构，兼容旧集成权重
    has_token_relation = any(
        key.startswith("token_relation.") for key in state_dict
    )
    has_pattern_relation = any(
        key.startswith("pattern_relation.") for key in state_dict
    )
    previous_token = getattr(Config, "USE_TOKEN_RELATION", False)
    previous_pattern = getattr(Config, "USE_PATTERN_RELATION", False)

    try:
        Config.USE_TOKEN_RELATION = has_token_relation
        Config.USE_PATTERN_RELATION = has_pattern_relation
        model = build_model(pretrained=False)
    finally:
        Config.USE_TOKEN_RELATION = previous_token
        Config.USE_PATTERN_RELATION = previous_pattern

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    return model


class ProjectionHead(nn.Module):
    """特征投影头：LayerNorm -> Linear -> GELU -> Dropout -> Linear -> LayerNorm。"""

    def __init__(self, in_dim, out_dim, dropout=None):
        super().__init__()

        if dropout is None:
            dropout = Config.DROPOUT

        self.layers = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim, out_dim),
            nn.LayerNorm(out_dim),
        )

    def forward(self, x):
        return self.layers(x)


class GeMPool(nn.Module):
    """
    广义均值池化（Generalized Mean Pooling）。

    p 可学习；p→1 退化成平均池化，p→∞ 趋近最大池化。
    细粒度任务里 GeM 通常比 avg/max 更能保留"响应强但不极端"的判别区域。
    """

    def __init__(self, p=3.0, eps=1e-6):
        super().__init__()

        self.p = nn.Parameter(torch.tensor(float(p)))
        self.eps = eps

    def forward(self, fmap):
        p = self.p.clamp(1.0, 8.0)

        pooled = F.adaptive_avg_pool2d(
            fmap.clamp_min(self.eps).pow(p),
            output_size=1,
        )

        return pooled.pow(1.0 / p).flatten(1)


class AppearanceDescriptor(nn.Module):
    """
    颜色/纹理外观描述子。

    """

    NUM_FEATURES = 39

    def __init__(self, resolution=None, eps=1e-6):
        super().__init__()

        self.resolution = int(
            resolution or Config.APPEARANCE_RESOLUTION
        )
        self.eps = eps

        self.register_buffer(
            "pixel_mean",
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "pixel_std",
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1),
        )

        sobel_x = torch.tensor(
            [
                [-1.0, 0.0, 1.0],
                [-2.0, 0.0, 2.0],
                [-1.0, 0.0, 1.0],
            ]
        ).view(1, 1, 3, 3)

        laplacian = torch.tensor(
            [
                [0.0, 1.0, 0.0],
                [1.0, -4.0, 1.0],
                [0.0, 1.0, 0.0],
            ]
        ).view(1, 1, 3, 3)

        self.register_buffer("sobel_x", sobel_x)
        self.register_buffer("sobel_y", sobel_x.transpose(-1, -2))
        self.register_buffer("laplacian", laplacian)

    @staticmethod
    def _histogram(values, weights, bins):
        """加权直方图：values ∈ [0,1)，返回 (B, bins)，每行和为 1。"""

        batch = values.shape[0]

        index = (
            values * bins
        ).long().clamp_(0, bins - 1).reshape(batch, -1)

        one_hot = F.one_hot(index, bins).to(values.dtype)

        weight = weights.reshape(batch, -1, 1)

        histogram = (one_hot * weight).sum(dim=1)

        return histogram / histogram.sum(
            dim=1, keepdim=True
        ).clamp_min(1e-6)

    def forward(self, images):
        with torch.no_grad():
            rgb = (
                images * self.pixel_std + self.pixel_mean
            ).clamp(0.0, 1.0)

            small = F.adaptive_avg_pool2d(
                rgb, output_size=self.resolution
            )

            red, green, blue = (
                small[:, 0],
                small[:, 1],
                small[:, 2],
            )

            # ---------------- 颜色 ----------------
            rgb_mean = small.mean(dim=(2, 3))
            rgb_std = small.std(dim=(2, 3), unbiased=False)

            max_channel = small.max(dim=1).values
            min_channel = small.min(dim=1).values

            delta = (max_channel - min_channel).clamp_min(self.eps)

            saturation = delta / max_channel.clamp_min(self.eps)
            value = max_channel

            hue = torch.where(
                max_channel == red,
                ((green - blue) / delta) % 6.0,
                torch.where(
                    max_channel == green,
                    (blue - red) / delta + 2.0,
                    (red - green) / delta + 4.0,
                ),
            )
            hue = (hue / 6.0).clamp(0.0, 1.0)

            angle = hue * (2.0 * torch.pi)

            saturation_mass = saturation.sum(
                dim=(1, 2)
            ).clamp_min(self.eps)

            hue_cos = (
                (torch.cos(angle) * saturation).sum(dim=(1, 2))
                / saturation_mass
            ).unsqueeze(1)

            hue_sin = (
                (torch.sin(angle) * saturation).sum(dim=(1, 2))
                / saturation_mass
            ).unsqueeze(1)

            saturation_mean = saturation.mean(
                dim=(1, 2), keepdim=False
            ).unsqueeze(1)
            saturation_std = saturation.std(
                dim=(1, 2), unbiased=False
            ).unsqueeze(1)

            value_mean = value.mean(dim=(1, 2)).unsqueeze(1)
            value_std = value.std(
                dim=(1, 2), unbiased=False
            ).unsqueeze(1)

            ones = torch.ones_like(saturation)

            hue_hist = self._histogram(hue, saturation, 8)
            saturation_hist = self._histogram(
                saturation, ones, 4
            )
            value_hist = self._histogram(value, ones, 4)

            # ---------------- 纹理 ----------------
            gray = (
                0.299 * red + 0.587 * green + 0.114 * blue
            ).unsqueeze(1)

            gradient_x = F.conv2d(
                gray, self.sobel_x, padding=1
            )
            gradient_y = F.conv2d(
                gray, self.sobel_y, padding=1
            )

            magnitude = torch.sqrt(
                gradient_x.pow(2) + gradient_y.pow(2) + self.eps
            )

            orientation = torch.atan2(
                gradient_y, gradient_x
            ) / (2.0 * torch.pi) + 0.5

            orientation_hist = self._histogram(
                orientation.reshape(
                    orientation.shape[0], -1
                ),
                magnitude.reshape(
                    magnitude.shape[0], -1
                ),
                8,
            )

            gradient_mean = magnitude.mean(
                dim=(1, 2, 3)
            ).unsqueeze(1)
            gradient_std = magnitude.std(
                dim=(1, 2, 3), unbiased=False
            ).unsqueeze(1)

            laplacian = F.conv2d(
                gray, self.laplacian, padding=1
            )

            laplacian_std = laplacian.std(
                dim=(1, 2, 3), unbiased=False
            ).unsqueeze(1)

            return torch.cat(
                [
                    rgb_mean,
                    rgb_std,
                    hue_cos,
                    hue_sin,
                    saturation_mean,
                    saturation_std,
                    value_mean,
                    value_std,
                    hue_hist,
                    saturation_hist,
                    value_hist,
                    orientation_hist,
                    gradient_mean,
                    gradient_std,
                    laplacian_std,
                ],
                dim=1,
            )


class DifferenceAwareModule(nn.Module):
    """
    模块一（特征部分）：差异感知困难样本关系学习。

    输入是两个分支已经投影好的全局/局部嵌入，显式计算
    “差异（|g-l|）”与“交互（g·l）”，输出差异感知表征；
    差异分支的分类器在 DARFNet 中提供辅助监督。
    """

    def __init__(self, branch_dim):
        super().__init__()

        self.fusion = nn.Sequential(
            nn.Linear(branch_dim * 4, branch_dim * 2),
            nn.GELU(),
            nn.Dropout(Config.DROPOUT),
            nn.Linear(branch_dim * 2, branch_dim),
            nn.LayerNorm(branch_dim),
        )

    def forward(self, global_embed, local_embed):
        g = F.normalize(global_embed, p=2, dim=1)
        l = F.normalize(local_embed, p=2, dim=1)

        difference = torch.abs(g - l)
        interaction = g * l

        combined = torch.cat(
            [g, l, difference, interaction],
            dim=1,
        )

        return F.normalize(
            self.fusion(combined),
            p=2,
            dim=1,
        )


class DynamicClassRelationModule(nn.Module):
    """
    模块二：动态类别关系建模。

    类别原型 p_k 不是固定可学习向量，而是训练过程中按类内特征均值
    动量更新（EMA）的“动态原型”；关系矩阵 A_ij 为归一化原型相似度。
    """

    def __init__(
        self,
        feature_dim,
        proto_dim,
        num_classes,
        momentum=None,
    ):
        super().__init__()

        self.momentum = (
            Config.PROTO_MOMENTUM
            if momentum is None
            else momentum
        )

        self.feature_projection = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, proto_dim),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(proto_dim, proto_dim),
        )

        # 动态原型（EMA 类均值）与是否已初始化的标记
        self.register_buffer(
            "class_embeddings",
            torch.zeros(num_classes, proto_dim),
        )
        self.register_buffer(
            "prototype_ready",
            torch.zeros(num_classes, dtype=torch.bool),
        )

        # log(10)，原型分类尺度初始约 10
        self.logit_scale = nn.Parameter(
            torch.tensor(2.30)
        )

    @torch.no_grad()
    def update_prototypes(self, projected, labels):
        """用当前 batch 的类内均值动量更新动态原型。"""

        labels = labels.view(-1)

        for class_index in range(self.class_embeddings.size(0)):
            mask = labels == class_index

            if not mask.any():
                continue

            class_mean = projected[mask].mean(dim=0)
            class_mean = F.normalize(
                class_mean.unsqueeze(0),
                p=2,
                dim=1,
            ).squeeze(0)

            if not bool(self.prototype_ready[class_index]):
                self.class_embeddings[class_index].copy_(class_mean)
                self.prototype_ready[class_index] = True
            else:
                self.class_embeddings[class_index].mul_(
                    self.momentum
                ).add_(
                    class_mean,
                    alpha=1.0 - self.momentum,
                )
                self.class_embeddings[class_index].copy_(
                    F.normalize(
                        self.class_embeddings[class_index].unsqueeze(0),
                        p=2,
                        dim=1,
                    ).squeeze(0)
                )

    def forward(self, features, labels=None):
        projected = F.normalize(
            self.feature_projection(features),
            p=2,
            dim=1,
        )

        if self.training and labels is not None:
            self.update_prototypes(projected.detach(), labels)

        prototypes = F.normalize(
            self.class_embeddings,
            p=2,
            dim=1,
        )

        scale = self.logit_scale.clamp(
            min=1.0,
            max=3.0,
        ).exp()

        relation_logits = scale * (
            projected @ prototypes.t()
        )

        relation_matrix = prototypes @ prototypes.t()

        return (
            relation_logits,
            relation_matrix,
            prototypes,
            projected,
        )


def _gaussian_kernel2d(sigma, size=7):
    coords = torch.arange(size, dtype=torch.float32) - (size - 1) / 2
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    kernel = torch.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
    kernel = kernel / kernel.sum()
    return kernel.view(1, 1, size, size)


class PatternRelationEncoder(nn.Module): """


    def __init__(
        self,
        out_dim=128,
        num_points=64,
        knn=5,
        hidden=128,
    ):
        super().__init__()

        self.num_points = num_points
        self.knn = knn

        self.register_buffer(
            "kernel_fine", _gaussian_kernel2d(1.0)
        )
        self.register_buffer(
            "kernel_coarse", _gaussian_kernel2d(2.5)
        )

        # 19 维图统计特征（见 _graph_features）
        self.mlp = nn.Sequential(
            nn.Linear(19, hidden),
            nn.GELU(),
            nn.Linear(hidden, out_dim),
            nn.LayerNorm(out_dim),
        )

    def _graph_features(self, coords, values, height, width):
        feature = np.zeros(19, dtype=np.float32)
        count = coords.size(0)

        if count == 0:
            return torch.from_numpy(feature)

        points = coords.cpu().numpy().astype(np.float32)
        xy = points[:, ::-1]  # (x, y)

        feature[0] = count / self.num_points

        if count >= 2:
            differences = xy[:, None, :] - xy[None, :, :]
            distances = np.sqrt(
                (differences ** 2).sum(axis=-1)
            )
            np.fill_diagonal(distances, np.inf)

            k = min(self.knn, count - 1)
            knn_distances = np.sort(distances, axis=1)[:, :k]

            feature[1] = knn_distances.mean() / height
            feature[2] = knn_distances.std() / height
            feature[3] = knn_distances.min() / height
            feature[4] = knn_distances.max() / height

            finite = np.isfinite(distances)
            all_distances = distances[finite]

            feature[5] = all_distances.mean() / height
            feature[6] = all_distances.std() / height

            nearest = np.argmin(distances, axis=1)
            delta = xy[nearest] - xy
            angles = np.arctan2(delta[:, 1], delta[:, 0])
            histogram, _ = np.histogram(
                angles, bins=8, range=(-np.pi, np.pi)
            )
            feature[7:15] = histogram / max(count, 1)

        feature[15] = count / (height * width) * 1000.0

        responses = values[
            coords[:, 0], coords[:, 1]
        ].cpu().numpy()
        feature[16] = responses.mean()
        feature[17] = responses.std()
        feature[18] = responses.max()

        return torch.from_numpy(feature)

    def forward(self, images):
        gray = (
            images[:, 0:1] * 0.299
            + images[:, 1:2] * 0.587
            + images[:, 2:3] * 0.114
        )

        padding_fine = self.kernel_fine.size(-1) // 2
        padding_coarse = self.kernel_coarse.size(-1) // 2

        fine = F.conv2d(
            gray, self.kernel_fine, padding=padding_fine
        )
        coarse = F.conv2d(
            gray, self.kernel_coarse, padding=padding_coarse
        )

        response = (fine - coarse).abs()

        local_max = F.max_pool2d(
            response, kernel_size=5, stride=1, padding=2
        )
        mask = (response >= local_max) & (response > 0.0)

        height, width = response.shape[-2:]
        batch_features = []

        for index in range(images.size(0)):
            coordinates = mask[index, 0].nonzero(
                as_tuple=False
            )
            values = response[index, 0]

            if coordinates.size(0) > self.num_points:
                scores = values[
                    coordinates[:, 0], coordinates[:, 1]
                ]
                keep = torch.topk(
                    scores, self.num_points
                ).indices
                coordinates = coordinates[keep]

            batch_features.append(
                self._graph_features(
                    coordinates, values, height, width
                )
            )

        features = torch.stack(batch_features).to(images.device)
        return self.mlp(features)


class LocalTokenRelation(nn.Module):
  

    def __init__(
        self,
        in_dim,
        out_dim,
        token_dim=256,
        num_heads=4,
        num_layers=2,
        dropout=0.15,
    ):
        super().__init__()

        self.token_dim = token_dim

        self.proj = nn.Sequential(
            nn.Conv2d(in_dim, token_dim, kernel_size=1),
            nn.GELU(),
        )

        # 位置编码：256 输入时 stage3 为 16×16
        self.pos_embed = nn.Parameter(
            torch.zeros(1, 16 * 16, token_dim)
        )
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=token_dim,
            nhead=num_heads,
            dim_feedforward=token_dim * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=num_layers
        )

        self.norm = nn.LayerNorm(token_dim)

        self.pool = nn.Sequential(
            nn.Linear(token_dim, token_dim // 8),
            nn.GELU(),
            nn.Linear(token_dim // 8, 1),
        )

        self.out = nn.Sequential(
            nn.Linear(token_dim * 2, out_dim),
            nn.LayerNorm(out_dim),
        )

    def forward(self, fmap):
        tokens = self.proj(fmap)
        batch, _, height, width = tokens.shape
        tokens = tokens.flatten(2).transpose(1, 2)

        if tokens.size(1) != self.pos_embed.size(1):
            position = F.interpolate(
                self.pos_embed.transpose(1, 2).reshape(
                    1, self.token_dim, 16, 16
                ),
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            ).flatten(2).transpose(1, 2)
        else:
            position = self.pos_embed

        tokens = self.encoder(tokens + position)
        tokens = self.norm(tokens)

        weights = torch.softmax(self.pool(tokens), dim=1)
        pooled = (tokens * weights).sum(dim=1)
        maxed = tokens.max(dim=1).values

        return self.out(torch.cat([pooled, maxed], dim=1))


class AdaptiveMultiBranchFusion(nn.Module):
    """
    模块三：实例级自适应多分支融合。

    """

    def __init__(
        self,
        global_dim,
        local_dim,
        branch_dim,
        num_classes,
        color_dim=0,
        num_branches=3,
        use_gate=True,
    ):
        super().__init__()

        self.use_color = (
            bool(Config.USE_COLOR_BRANCH)
            and num_branches == 3
            and color_dim > 0
        )
        self.num_branches = 3 if self.use_color else 2
        self.gate_prior = float(Config.GATE_PRIOR)
        self.use_gate = bool(use_gate)

        self.global_branch = ProjectionHead(
            global_dim,
            branch_dim,
            dropout=Config.DROPOUT,
        )

        self.local_branch = ProjectionHead(
            local_dim,
            branch_dim,
            dropout=Config.DROPOUT,
        )

        if self.use_color:
            self.color_branch = nn.Sequential(
                nn.LayerNorm(color_dim),
                nn.Linear(color_dim, branch_dim),
                nn.GELU(),
                nn.Dropout(Config.DROPOUT),
                nn.Linear(branch_dim, branch_dim),
                nn.LayerNorm(branch_dim),
            )

        # 每个分支一个轻量分类头（用于得到分支预测概率）
        self.branch_heads = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(branch_dim),
                nn.Dropout(0.10),
                nn.Linear(branch_dim, num_classes),
            )
            for _ in range(self.num_branches)
        ])

        # 门控输入：分支嵌入 + 每个分支的置信度/不确定性（2 个标量）
        gate_input_dim = (
            branch_dim * self.num_branches
            + 2 * self.num_branches
        )

        self.gate = (
            nn.Sequential(
                nn.Linear(gate_input_dim, branch_dim),
                nn.GELU(),
                nn.Dropout(Config.GATE_DROPOUT),
                nn.Linear(branch_dim, self.num_branches),
            )
            if self.use_gate
            else None
        )

    def forward(
        self,
        global_feature,
        local_feature,
        color_feature=None,
    ):
        g = F.normalize(
            self.global_branch(global_feature),
            p=2,
            dim=1,
        )

        l = F.normalize(
            self.local_branch(local_feature),
            p=2,
            dim=1,
        )

        embeddings = [g, l]

        if self.use_color:
            c = F.normalize(
                self.color_branch(color_feature),
                p=2,
                dim=1,
            )
            embeddings.append(c)
        else:
            c = None

        # [B, K, D]
        branches = torch.stack(embeddings, dim=1)

        batch_size, num_branches, branch_dim = branches.shape

        # 各分支分类概率 [B, K, C]
        branch_logits = torch.stack(
            [
                head(branches[:, index])
                for index, head in enumerate(self.branch_heads)
            ],
            dim=1,
        )

        self.last_branch_evidence = None
        self.last_uncertainty = None

        if bool(getattr(Config, "USE_EVIDENTIAL", False)):
            # 方向 B：Dirichlet 证据头
            evidence = F.softplus(branch_logits)
            alpha = evidence + 1.0
            strength = alpha.sum(dim=-1, keepdim=True)
            branch_probs = alpha / strength

            confidence = branch_probs.max(dim=-1).values.detach()
            # 证据不确定性 u = K / S（越大越不确定）
            uncertainty = (
                branch_probs.size(-1) / strength.squeeze(-1)
            ).detach()

            self.last_branch_evidence = evidence
            self.last_uncertainty = uncertainty
        else:
            branch_probs = F.softmax(branch_logits, dim=-1)

            # 质量评估：置信度（最大概率）与不确定性（归一化熵）
            confidence = branch_probs.max(dim=-1).values.detach()
            entropy = -(
                branch_probs
                * branch_probs.clamp_min(1e-8).log()
            ).sum(dim=-1) / torch.log(
                torch.tensor(
                    float(branch_probs.size(-1)),
                    device=branch_probs.device,
                )
            )
            uncertainty = entropy.detach()

        # 门控权重（实例级）
        gate_input = torch.cat(
            [
                branches.reshape(batch_size, -1),
                confidence,
                uncertainty,
            ],
            dim=1,
        )

        if self.use_gate:
            learned = F.softmax(self.gate(gate_input), dim=1)

            # 均匀先验：防止门控在早期退化到单一分支
            weights = (
                (1.0 - self.gate_prior) * learned
                + self.gate_prior / self.num_branches
            )
        else:
            # 消融：不使用门控时退化为等权平均
            weights = torch.full(
                (batch_size, self.num_branches),
                1.0 / self.num_branches,
                device=branches.device,
            )

        # 概率级加权融合 [B, C]
        fused_probs = (
            branch_probs * weights.unsqueeze(-1)
        ).sum(dim=1)

        logits = torch.log(fused_probs.clamp_min(1e-8))

        # 融合嵌入（保留给可选分析/正则使用）
        fused_embedding = torch.sum(
            branches * weights.unsqueeze(-1),
            dim=1,
        )

        return (
            logits,
            F.normalize(fused_embedding, p=2, dim=1),
            weights,
            g,
            l,
            c,
            branch_logits,
        )


class DARFNet(nn.Module):
    """DARF-Net 豹亚种分类网络（三个模块 + 多层级特征提取）。"""

    def __init__(self, pretrained=None):
        super().__init__()

        if pretrained is None:
            pretrained = Config.PRETRAINED

        # Swin-Tiny 主干网络
        self.backbone = timm.create_model(
            Config.MODEL_NAME,
            pretrained=pretrained,
            num_classes=0,
            global_pool="",
            drop_path_rate=Config.DROP_PATH,
            img_size=Config.IMAGE_SIZE,
        )

        global_dim = Config.GLOBAL_DIM          # stage4 GeM + 注意力：1536
        local_dim = Config.LOCAL_DIM             # stage3 attn+max：768

        self.global_gem = GeMPool(p=3.0)

        attention_hidden = max(Config.FEATURE_DIM // 8, 32)

        self.global_attention = nn.Sequential(
            nn.Conv2d(
                Config.FEATURE_DIM,
                attention_hidden,
                kernel_size=1,
            ),
            nn.GELU(),
            nn.Conv2d(attention_hidden, 1, kernel_size=1),
        )

        local_hidden = max(Config.STAGE3_DIM // 8, 32)

        self.local_attention = nn.Sequential(
            nn.Conv2d(
                Config.STAGE3_DIM,
                local_hidden,
                kernel_size=1,
            ),
            nn.GELU(),
            nn.Conv2d(local_hidden, 1, kernel_size=1),
        )

        self.local_max_pool = nn.AdaptiveMaxPool2d(1)

   


        self.token_relation = (
            LocalTokenRelation(
                Config.STAGE3_DIM,
                Config.LOCAL_DIM,
                token_dim=Config.TOKEN_REL_DIM,
                num_heads=Config.TOKEN_REL_HEADS,
                num_layers=Config.TOKEN_REL_LAYERS,
                dropout=Config.TOKEN_REL_DROPOUT,
            )
            if Config.USE_TOKEN_RELATION
            else None
        )

        # 斑纹空间关系（斑纹图）分支：默认关闭
        self.pattern_relation = (
            PatternRelationEncoder(
                out_dim=Config.PATTERN_REL_DIM,
                num_points=Config.PATTERN_POINTS,
                knn=Config.PATTERN_KNN,
            )
            if Config.USE_PATTERN_RELATION
            else None
        )

        self.pattern_projection = (
            nn.Linear(Config.PATTERN_REL_DIM, Config.LOCAL_DIM)
            if Config.USE_PATTERN_RELATION
            else None
        )

        if Config.USE_COLOR_BRANCH:
            self.appearance_normalizer = nn.BatchNorm1d(
                Config.COLOR_DIM
            )

        # 外观颜色/纹理描述子（39 维，无可学习参数）
        self.appearance_descriptor = (
            AppearanceDescriptor()
            if Config.USE_COLOR_BRANCH
            else None
        )

        # 消融开关（默认全部启用）
        self.use_difference = bool(Config.USE_DIFFERENCE)
        self.use_relation = bool(Config.USE_RELATION)
        self.use_gate = bool(Config.USE_GATE)

        # 模块三：多分支自适应融合（全局 / 局部 / 外观）
        self.fusion_module = AdaptiveMultiBranchFusion(
            global_dim=global_dim,
            local_dim=local_dim,
            branch_dim=Config.BRANCH_DIM,
            num_classes=Config.NUM_CLASSES,
            color_dim=Config.COLOR_DIM,
            num_branches=Config.NUM_BRANCHES,
            use_gate=self.use_gate,
        )

        # 模块一：差异感知分支
        if self.use_difference:
            self.difference_module = DifferenceAwareModule(
                Config.BRANCH_DIM
            )

            self.difference_classifier = nn.Sequential(
                nn.LayerNorm(Config.BRANCH_DIM),
                nn.Dropout(Config.DROPOUT),
                nn.Linear(Config.BRANCH_DIM, Config.NUM_CLASSES),
            )
        else:
            self.difference_module = None
            self.difference_classifier = None

        # 模块二：动态类别关系建模（输入为三分支嵌入拼接）
        if self.use_relation:
            relation_dim = (
                Config.BRANCH_DIM * 3
                if self.fusion_module.use_color
                else Config.BRANCH_DIM * 2
            )

            self.relation_module = DynamicClassRelationModule(
                relation_dim,
                Config.PROTO_DIM,
                Config.NUM_CLASSES,
            )
        else:
            self.relation_module = None

    # ------------------------------------------------------------------
    # 特征提取
    # ------------------------------------------------------------------

    @staticmethod
    def _attention_pool(fmap, attention):
        weights = attention(fmap).flatten(2).softmax(dim=-1)

        return torch.bmm(
            weights,
            fmap.flatten(2).transpose(1, 2),
        ).squeeze(1)

    def extract_features(self, images):
        """
        返回 (全局特征 1536, 局部特征 768)。

        全局流：stage4（7×7）GeM 池化与注意力池化拼接；
        局部流：stage3（14×14）注意力池化与最大值池化拼接，再做逐通道标准化。
        """

        final, intermediates = self.backbone.forward_intermediates(
            images,
            indices=[2],          # 只取 stage3，stage4 用最终输出
            output_fmt="NCHW",
        )

        stage4 = final
        if stage4.ndim == 4 and stage4.shape[-1] == Config.FEATURE_DIM:
            stage4 = stage4.permute(0, 3, 1, 2).contiguous()

        if stage4.ndim != 4 or stage4.shape[1] != Config.FEATURE_DIM:
            raise RuntimeError(
                "无法识别的 Swin stage4 特征图形状："
                f"{tuple(stage4.shape)}"
            )

        if not intermediates:
            raise RuntimeError("未取到 Swin stage3 中间层特征")

        stage3 = intermediates[0]

        if stage3.shape[1] != Config.STAGE3_DIM:
            raise RuntimeError(
                "无法识别的 Swin stage3 特征图形状："
                f"{tuple(stage3.shape)}"
            )

        global_feature = torch.cat(
            [
                self.global_gem(stage4),
                self._attention_pool(stage4, self.global_attention),
            ],
            dim=1,
        )

        if self.token_relation is not None:
            # 方向 C：token 间关系建模后池化
            local_feature = self.local_normalizer(
                self.token_relation(stage3)
            )
        else:
            local_feature = self.local_normalizer(
                torch.cat(
                    [
                        self._attention_pool(
                            stage3, self.local_attention
                        ),
                        self.local_max_pool(stage3).flatten(1),
                    ],
                    dim=1,
                )
            )

        # 斑纹空间关系：残差注入局部特征（默认关闭）
        if self.pattern_relation is not None:
            local_feature = local_feature + self.pattern_projection(
                self.pattern_relation(images)
            )

        return global_feature, local_feature

    def extract_color_feature(self, images):
        """外观颜色/纹理描述子（39 维，已逐通道标准化）。"""

        if self.appearance_descriptor is None:
            return None

        return self.appearance_normalizer(
            self.appearance_descriptor(images)
        )

    def forward(self, images, labels=None):
        global_feature, local_feature = self.extract_features(
            images
        )

        color_feature = self.extract_color_feature(images)

        (
            fusion_logits,
            fused_feature,
            fusion_weights,
            global_embed,
            local_embed,
            color_embed,
            branch_logits,
        ) = self.fusion_module(
            global_feature,
            local_feature,
            color_feature,
        )

        # 模块一：差异感知分支（辅助分类）
        if self.use_difference:
            difference_feature = self.difference_module(
                global_embed,
                local_embed,
            )

            difference_logits = self.difference_classifier(
                difference_feature
            )
        else:
            difference_feature = None
            difference_logits = torch.zeros(
                images.size(0),
                Config.NUM_CLASSES,
                device=images.device,
            )

        # 模块二：动态原型 + 关系矩阵（labels 仅训练时用于原型更新）
        if self.use_relation:
            relation_inputs = [global_embed, local_embed]

            if color_embed is not None:
                relation_inputs.append(color_embed)

            (
                relation_logits,
                relation_matrix,
                prototypes,
                proto_feature,
            ) = self.relation_module(
                torch.cat(relation_inputs, dim=1),
                labels,
            )
        else:
            relation_logits = torch.zeros(
                images.size(0),
                Config.NUM_CLASSES,
                device=images.device,
            )
            relation_matrix = None
            prototypes = None
            proto_feature = None

        # 模块三：概率级融合结果作为最终分类
        logits = fusion_logits

        return {
            "logits": logits,
            "fusion_logits": fusion_logits,
            "difference_logits": difference_logits,
            "relation_logits": relation_logits,
            "difference_enabled": self.use_difference,
            "relation_enabled": self.use_relation,
            "branch_logits": branch_logits,
            "difference_feature": difference_feature,
            "fused_feature": fused_feature,
            "global_feature": global_feature,
            "local_feature": local_feature,
            "proto_feature": proto_feature,
            "color_feature": color_feature,
            "fusion_weights": fusion_weights,
            "branch_uncertainty": getattr(
                self.fusion_module, "last_uncertainty", None
            ),
            "branch_evidence": getattr(
                self.fusion_module, "last_branch_evidence", None
            ),
            "relation_matrix": relation_matrix,
            "prototypes": prototypes,
        }


def freeze_backbone_stages(model, num_stages):
    """冻结主干 patch_embed 与前 num_stages 个 stage。"""

    if num_stages <= 0:
        return 0, sum(
            p.numel() for p in model.parameters() if p.requires_grad
        )

    frozen = 0

    for name, param in model.backbone.named_parameters():
        should_freeze = (
            name.startswith("patch_embed")
            or any(
                name.startswith(f"layers.{index}.")
                for index in range(num_stages)
            )
        )

        if should_freeze:
            param.requires_grad = False
            frozen += param.numel()

    trainable = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )

    return frozen, trainable


def build_model(pretrained=None):
    """构建模型（按配置冻结主干前几个 stage）。"""

    model = DARFNet(pretrained=pretrained)

    frozen, trainable = freeze_backbone_stages(
        model,
        Config.FREEZE_BACKBONE_STAGES,
    )

    print(
        f"模型：{Config.MODEL_NAME} | "
        f"总参数 {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M | "
        f"冻结 {frozen / 1e6:.2f}M | "
        f"可训练 {trainable / 1e6:.2f}M"
    )

    return model.to(Config.DEVICE)


if __name__ == "__main__":
    model = build_model(pretrained=False).eval()

    dummy = torch.randn(
        2, 3, Config.IMAGE_SIZE, Config.IMAGE_SIZE
    ).to(Config.DEVICE)

    with torch.no_grad():
        outputs = model(dummy, torch.tensor([0, 1]))

    print("DARF-Net 前向传播测试成功")

    for name, value in outputs.items():
        if torch.is_tensor(value):
            print(name, tuple(value.shape))

    print("融合权重：", outputs["fusion_weights"])
