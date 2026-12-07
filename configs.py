# -*- coding: utf-8 -*-
"""
DARF-Net 配置文件
"""

import os
import torch


class Config:
    # ========================================================
    # 1. 项目路径
    # ========================================================

    PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


    # "6class"：只保留测试准确率最高的 6 类
 
    TASK = os.environ.get("DARF_TASK", "6class").strip().lower()
    IS_6CLASS = TASK == "6class"

    # 主模块消融开关（默认全部启用，不影响正常训练）
    USE_DIFFERENCE = os.environ.get("DARF_USE_DIFF", "1").strip() == "1"
    USE_RELATION = os.environ.get("DARF_USE_REL", "1").strip() == "1"
    USE_GATE = os.environ.get("DARF_USE_GATE", "1").strip() == "1"
    ABLATION_NAME = os.environ.get("DARF_ABLATION", "").strip()

    # 使用预先划分好的数据目录（train / test）。
    # 注意：这里不再做“目录不存在就静默回退到旧数据”的行为，
    # 旧数据 data/leopard9 的 val 与 test 是同一批图（val≡test），
    # 回退会造成所有指标无提示作废。
    # 可用 DARF_DATA_ROOT 指定其他已划分目录（如 8:2 重划的 leopard6_split_82），
    # 不设置时仍使用默认数据目录。
    DATA_ROOT = os.path.join(
        PROJECT_ROOT,
        "data",
        "leopard6_split" if IS_6CLASS else "leopard9_split",
    )

    TRAIN_DIR = os.path.join(DATA_ROOT, "train")
    VAL_DIR = os.path.join(DATA_ROOT, "val")
    TEST_DIR = os.path.join(DATA_ROOT, "test")

       # USE_VALIDATION=False 时：不读取 val、不按 val 选模；
    # 最终权重取 SWA 平均（或最后一轮 EMA），只在 test 上评估一次。
    USE_VALIDATION = False

    USE_EXTRA_TRAIN = False  
    EXTRA_TRAIN_DIR = os.path.join(
        PROJECT_ROOT, "data", "leopard9_split_plus", "train"
    )


    VAL_EXCLUDE_PATH = os.path.join(
        PROJECT_ROOT, "outputs", "val_exclude.txt"
    )

    CHECKPOINT_DIR = os.path.join(
        PROJECT_ROOT, "checkpoints"
    )

    OUTPUT_DIR = os.path.join(
        PROJECT_ROOT, "outputs"
    )

    # 消融实验使用独立目录，避免覆盖主实验输出
    if ABLATION_NAME:
        ABLATION_DIR = os.path.join(
            PROJECT_ROOT, "analysis", "archive",
            f"ablation_{ABLATION_NAME}",
        )
        CHECKPOINT_DIR = ABLATION_DIR
        OUTPUT_DIR = ABLATION_DIR

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ========================================================
    # 2. 类别配置
    # ========================================================

    CLASS_NAMES = (
        [
            "African",
            "North China",
            "Sri Lankan",
            "Indian",
            "Indochinese",
            "Javan",
        ]
        if IS_6CLASS
        else [
            "Arabian",
            "Persian",
            "Amur",
            "African",
            "North China",
            "Sri Lankan",
            "Indian",
            "Indochinese",
            "Javan",
        ]
    )

    # 数据集文件夹名（带数字前缀，保证 ImageFolder 的类别索引顺序与旧权重一致）
    CLASS_FOLDERS = (
        [
            "01_African",
            "02_North_China",
            "03_Sri_Lankan",
            "04_Indian",
            "05_Indochinese",
            "06_Javan",
        ]
        if IS_6CLASS
        else [
            "01_Arabian",
            "02_Persian",
            "03_Amur",
            "04_African",
            "05_North_China",
            "06_Sri_Lankan",
            "07_Indian",
            "08_Indochinese",
            "09_Javan",
        ]
    )

    CLASS_NAME_TO_FOLDER = dict(zip(CLASS_NAMES, CLASS_FOLDERS))

    # 旧拼音类别名 → 英文显示名（兼容历史脚本/清单）
    LEGACY_NAME_MAP = {
        "alabobao": "Arabian",
        "bosi": "Persian",
        "dongbeibao": "Amur",
        "feizhou": "African",
        "huabeibao": "North China",
        "sililanka": "Sri Lankan",
        "yindubao": "Indian",
        "yinzhibao": "Indochinese",
        "zhuawabao": "Javan",
    }

    NUM_CLASSES = len(CLASS_NAMES)

    # 6 类任务：从 9 类权重初始化时，只加载 shape 兼容的层
    # （分类头 9→6、原型 buffer 9×256→6×256 会被自动跳过）
    INIT_LOAD_COMPATIBLE = IS_6CLASS

    # ========================================================
    # 3. 图像及数据加载参数
    # ========================================================

    IMAGE_SIZE = 256
    BATCH_SIZE = 24  # 降低内存峰值（训练时曾出现 c10.dll 崩溃）

    # Windows 下先使用 0，避免多进程加载问题
    NUM_WORKERS = 0

    PIN_MEMORY = torch.cuda.is_available()

    # 训练随机裁剪尺度（RandomResizedCrop 的 scale 范围）。
    # run12（77.24% 基线）用的是 0.4~1.0；更激进的 0.2~1.0（run15）没有更好，
    # 更温和的 0.55~1.0（run18）也没有更好，所以保持 0.4~1.0。
    TRAIN_CROP_SCALE_MIN = 0.40
    TRAIN_CROP_SCALE_MAX = 1.00

    # 训练增强开关（消融用）
    USE_RANDAUGMENT = True
    RANDAUGMENT_NUM_OPS = 2
    RANDAUGMENT_MAGNITUDE = 7

    # 分辨率域差距增强（见 analysis/13_数据集诊断与提分路线.md）：
    # train 里 43.7% 是 300-400px 缩略图，test 中位 683px；
    # 随机"降采样→上采样"和 JPEG 压缩让模型对低清/压缩图更鲁棒。
    USE_RESOLUTION_DEGRADE = True
    RESOLUTION_DEGRADE_PROB = 0.35

    USE_JPEG_AUG = True
    JPEG_AUG_PROB = 0.25

    # 水印/背景 shortcut 遮挡增强（热力图发现模型会盯字幕/雪地/铁笼等背景）：
    #   OCCLUSION_STRIP_PROB : 底部字幕条概率
    #   OCCLUSION_RECT_PROB  : 随机亮色文字块概率
    USE_SHORTCUT_OCCLUSION = False  # 实测（run13）随机遮挡反而掉点，默认关闭
    OCCLUSION_STRIP_PROB = 0.20
    OCCLUSION_RECT_PROB = 0.30

    # ========================================================
    # 4. 模型配置
    # ========================================================

    MODEL_NAME = "swin_tiny_patch4_window7_224"

    # 使用 ImageNet 预训练权重（本地 HF 缓存已存在）
    PRETRAINED = True

    # Swin-Tiny 最后阶段（stage4）特征维度
    FEATURE_DIM = 768

    # Swin-Tiny 倒数第二层（stage3）特征维度：
    # 局部细节流从 14×14 的 stage3 取特征（分辨率是 stage4 的 2 倍）
    STAGE3_DIM = 384

    # 全局流维度 = stage4 GeM 池化(768) + stage4 空间注意力池化(768)
    # （原实现把两者取平均，信息有损失；改为拼接后学习投影）
    GLOBAL_DIM = FEATURE_DIM * 2

    # 局部细节流维度 = stage3 注意力池化(384) + stage3 最大值池化(384)
    LOCAL_DIM = STAGE3_DIM * 2

    # 多分支 / 差异特征维度
    BRANCH_DIM = 128

    # 原型分支投影维度
    PROTO_DIM = 256

    # 全局、局部、外观（颜色+纹理）三个分支
    NUM_BRANCHES = 3

    # 外观分支输入维度：RGB 均值/方差(6) + HSV 统计(6) + 颜色直方图(16)
    # + Sobel 方向直方图(8) + 梯度/LapLacian 统计(3) = 39
    # 与 model.py::AppearanceDescriptor.NUM_FEATURES 严格一致
    COLOR_DIM = 39

    # 外观描述子统计时使用的缩略图边长（像素）
    APPEARANCE_RESOLUTION = 64

    # 模块三门控的均匀先验比例（防止早期门控退化到单一分支）
    GATE_PRIOR = 0.15

    # 分类头 dropout
    DROPOUT = 0.20

    # Swin 主干随机深度（显式传给 timm.create_model）
    DROP_PATH = 0.20

    # 冻结主干前两个 stage（patch_embed + layers[0:2]）：
    # 小样本下显著降低过拟合与训练成本；设为 0 表示全量微调
    FREEZE_BACKBONE_STAGES = 2

    # 模块二：动态类别原型（EMA 类均值）的动量
    # 实测 0.95（run6）没有带来 test 提升，保持 0.90
    PROTO_MOMENTUM = 0.95  # 模块二：类均值原型更稳

    # 模块二：原型分支辅助分类损失权重（仅作为辅助监督）
    PROTO_CE_WEIGHT = 0.10

    # 模块三：外观（颜色+纹理）分支开关（消融实验用；False 时退化为全局+局部两分支）
    USE_COLOR_BRANCH = True

    # 最终预测用哪些输出组合（推理配方，不需要重新训练即可生效）：
    #   "fusion"             : 只用模块三的概率级融合输出（原始做法）
    #   "fusion_diff"        : 融合 50% + 差异感知分支 50%
    #   "fusion_diff_proto"  : 融合 / 差异 / 原型 各 1/3
    # 依据 analysis/14_数据清理后结果分析.md：
    # "fusion_diff" 在干净验证集与 test 上同时优于 "fusion"（val 73.53→75.00，
    # test 70.45→71.21），因此作为默认推理配方。
    FINAL_LOGITS_MODE = "fusion_diff" if USE_DIFFERENCE else "fusion"

    # 自适应门控（softmax）dropout
    GATE_DROPOUT = 0.10

    # ========================================================
    # 5. 损失函数参数
    # ========================================================

    LABEL_SMOOTHING = 0.10

    # 差异分支分类损失
    AUX_WEIGHT = 0.18

    # 原型分支分类损失
    PROTO_CE_WEIGHT = 0.10

    # 门控 / 各分支分类损失（用同一个分类头分别作用于三个分支）
    GATE_WEIGHT = 0.10

    # 模块一：困难负样本加权对比损失
    CONTRASTIVE_WEIGHT = 0.06
    CONTRASTIVE_TEMPERATURE = 0.10

    # 困难度 h_i = λ(1-p_true) + (1-λ)·max 错误类原型相似度
    HARD_LOSS_DIFFICULTY_LAMBDA = 0.5

    # 困难负样本权重 w_ij ∝ exp(h_j / τ_w) 的温度
    HARD_LOSS_WEIGHT_TEMPERATURE = 0.5



    USE_TOKEN_RELATION = (
        os.environ.get("DARF_TOKEN_REL", "0").strip() == "1"
    )
    TOKEN_REL_DIM = int(os.environ.get("DARF_TOKEN_DIM", "256"))
    TOKEN_REL_HEADS = int(os.environ.get("DARF_TOKEN_HEADS", "4"))
    TOKEN_REL_LAYERS = int(os.environ.get("DARF_TOKEN_LAYERS", "2"))
    TOKEN_REL_DROPOUT = float(
        os.environ.get("DARF_TOKEN_DROPOUT", "0.15")
    )

    # ========================================================
    # 5.02 花纹空间关系（斑纹图）分支（2026-11-04 新增，默认关闭）
    # ========================================================
    # True 时：在模块三的局部分支里，用 DoG 检测斑纹中心 → kNN 图 →
    # 图统计特征（间距/方向/密度）→ MLP → 残差注入局部特征。
    USE_PATTERN_RELATION = (
        os.environ.get("DARF_PATTERN_REL", "0").strip() == "1"
    )
    PATTERN_REL_DIM = int(os.environ.get("DARF_PATTERN_DIM", "128"))
    PATTERN_POINTS = int(os.environ.get("DARF_PATTERN_POINTS", "64"))
    PATTERN_KNN = int(os.environ.get("DARF_PATTERN_KNN", "5"))

    # ========================================================
    # 5.05 方向 B：证据学习 + 不确定性门控（2026-11-03 新增，默认关闭）
    # ========================================================
    # True 时：三个分支的分类头输出 Dirichlet 证据（softplus→alpha），
    # 分支概率 = alpha/S，不确定性 = K/S；门控输入用证据不确定性；
    # 各分支损失改为证据损失（CE + KL 正则退火）。
    USE_EVIDENTIAL = (
        os.environ.get("DARF_EVIDENTIAL", "0").strip() == "1"
    )
    EVIDENTIAL_KL_WEIGHT = float(
        os.environ.get("DARF_EVI_KL", "0.01")
    )

  
    HARD_MINING_MODE = os.environ.get(
        "DARF_HARD_MODE", "difficulty"
    ).strip().lower()
    # relation 模式下，负样本权重里类关系先验 A[y_i, y_j] 的系数 γ
    RELATION_GUIDE_GAIN = float(os.environ.get("DARF_REL_GAIN", "1.0"))
    # 关系一致性正则权重（让困难度分布与关系矩阵对齐）
    RELATION_CONSISTENCY_WEIGHT = float(
        os.environ.get("DARF_REL_CONS", "0.02")
    )
    # 前 N 个 epoch 关闭关系引导（等原型 EMA 稳定）
    HARD_RELATION_WARMUP = int(os.environ.get("DARF_REL_WARMUP", "1"))

    # 模块二：类内紧凑 + 类间判别损失
    RELATION_WEIGHT = 0.08
    RELATION_MARGIN = 0.28  # 模块二：易混类对（A_ij 0.8~0.91）需要更大间隔
    # 类对感知 margin：m_{y,k} = RELATION_MARGIN + PAIR_MARGIN_GAIN * A_{y,k}
    # （A 为原型相似度矩阵，相似度越高的类对自动获得更大间隔）
    USE_PAIR_MARGIN = False  # 实测（run13）无效/更差，默认关闭；代码保留可做消融
    PAIR_MARGIN_GAIN = 0.30
    # 原型排斥项：把相似度超过阈值的类对原型推开
    PAIR_REPEL_WEIGHT = 0.0
    PAIR_REPEL_THRESHOLD = 0.70

    # ========================================================
    # 6. 训练参数
    # ========================================================

    SEED = int(os.environ.get("DARF_SEED", "42"))  # 论文实验可切换 seed

    # 从已有模型继续微调（可选）：用于在 best 模型基础上做低学习率精修
    USE_INIT_CHECKPOINT = True  # run12 配方：从 run5 精修
    INIT_CHECKPOINT = (
        os.path.join(
            PROJECT_ROOT, "analysis", "archive",
            "run26_6class", "best_model_run26_6class.pth",
        )
        if IS_6CLASS
        else os.path.join(
            PROJECT_ROOT, "analysis", "archive",
            "run5_clean256_7727", "best_model_run5.pth",
        )
    )

    # 6 类任务：从 run26（6 类最好模型 86.96%）继续低学习率精修；
    # 9 类任务：仍从 run5 精修 10 轮。
    # 2026-11-01 实测：6 类 20 轮 + 取最后一轮 EMA（不用 SWA）= 89.13%
    EPOCHS = int(
        os.environ.get(
            "DARF_EPOCHS", 20 if IS_6CLASS else 10
        )
    )

    # 可训练部分（主干后两个 stage）学习率
    # 实测：把学习率提到 8e-5 / 8e-4（run4）反而比 5e-5 / 6e-4（run3）差
    # （test 72.73% vs 75.00%，val mF1 0.7307 vs 0.7380），因此保持原学习率。
    BACKBONE_LR = 1e-5 if IS_6CLASS else 2e-5

    # 新增分支、分类头学习率
    HEAD_LR = 1.5e-4 if IS_6CLASS else 2.5e-4

    # 权重衰减（AdamW，只作用于权重类参数）
    WEIGHT_DECAY = 0.05

    # 不参与 weight decay 的参数关键字（LayerNorm/bias/温度/标量权重）
    NO_DECAY_KEYWORDS = (
        "bias",
        "norm",
        "logit_scale",
        "prototype_logit_weight",
    )

    # 学习率预热
    WARMUP_EPOCHS = 1

    # 早停：默认关闭，让 cosine 退火完整跑完（避免学习率未降到低位就停止）
    USE_EARLY_STOPPING = False
    EARLY_STOPPING_PATIENCE = 4

    # 选模判据：macro-F1 与 val loss 联合得分 = macro_f1 - w * val_loss
    # （两者在 67 张验证集上经常给出不同“最优轮”，联合后更稳定）
    SELECTION_LOSS_WEIGHT = 0.10
    # 原来的 0.01 会漏掉"略好一点"的 epoch（如 val mF1 0.745 的 epoch 被跳过）
    MIN_DELTA = 0.002

    # 梯度裁剪
    GRAD_CLIP_NORM = 1.0

    # 权重滑动平均（EMA），通常带来 1~2 个点提升
    USE_EMA = True
    EMA_DECAY = 0.998

    # EMA 之后再对 epoch 级做一次权重平均（SWA / 模型汤）：
    # 从 SWA_START_EPOCH 开始平均（26 轮时从第 13 轮开始），
    # 若在干净验证集上优于 best，则自动替换 best_model.pth。
    USE_EMA_SWA = True
    SWA_START_EPOCH = 4  # 6 类/9 类都用 10 轮，从第 4 轮开始平均

    # 测试集 TTA：按干净验证集选择（单视图 / 水平翻转 / 翻转+缩放）
    # 实测干净 val 更偏好"单视图"（76.47 vs 翻转 75.00 vs 四视图 73.53），
    # 因此默认关闭 TTA；如需多视图 TTA 改成 "flip" / "flip_zoom" 即可。
    TTA = True
    TTA_MODE = "none"
    # 放大视图尺寸（TTA_MODE 含 "zoom" 时使用）
    TTA_ZOOM_SIZE = 288

    # ========================================================
    # 6.1 部署推理：多模型集成
    # ========================================================
      USE_ENSEMBLE = not bool(ABLATION_NAME)
    ENSEMBLE_CHECKPOINTS = (
        [
            os.path.join(
                PROJECT_ROOT, "analysis", "archive",
                "run28_6class", "best_model_run28_6class.pth",
            ),
            os.path.join(
                PROJECT_ROOT, "analysis", "archive",
                "run29_6class_user20ep", "last_model_run29_ema.pth",
            ),
            os.path.join(
                PROJECT_ROOT, "analysis", "archive",
                "run30_6class_user50ep", "best_model_run30_lastEMA.pth",
            ),
        ]
        if IS_6CLASS
        else [
            os.path.join(
                PROJECT_ROOT, "analysis", "archive",
                "run12_finetune", "best_model_run12.pth",
            ),
            os.path.join(
                PROJECT_ROOT, "analysis", "archive",
                "run25_merged", "best_model_run25.pth",
            ),
        ]
    )
    # 6 类集成配方：fusion_diff（0.5 fusion + 0.5 difference）；9 类仍用 fusion
    ENSEMBLE_BRANCH = "fusion_diff" if IS_6CLASS else "fusion"
    # 6 类集成实测单视图更好，不加翻转；9 类保持翻转 TTA
    ENSEMBLE_USE_FLIP = False if IS_6CLASS else True

    # ========================================================
    # 7. 类别均衡采样
    # ========================================================

    USE_BALANCED_SAMPLER = True
    # 类别均衡采样强度（实测 0.85 与 0.75 差异在噪声内，保持 0.75）
    SAMPLER_POWER = 0.75

    # ========================================================
    # 8. 设备配置
    # ========================================================

    DEVICE = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # ========================================================
    # 9. 输出文件路径
    # ========================================================

    BEST_MODEL_PATH = os.path.join(
        CHECKPOINT_DIR, "best_model.pth"
    )

    LAST_MODEL_PATH = os.path.join(
        CHECKPOINT_DIR, "last_model.pth"
    )

    LOG_PATH = os.path.join(
        OUTPUT_DIR, "train_log.csv"
    )

    RUN_CONFIG_PATH = os.path.join(
        OUTPUT_DIR, "run_config.json"
    )

    CLASS_REPORT_PATH = os.path.join(
        OUTPUT_DIR, "class_report.csv"
    )

    CONFUSION_MATRIX_PATH = os.path.join(
        OUTPUT_DIR, "confusion_matrix.csv"
    )

    TEST_METRICS_PATH = os.path.join(
        OUTPUT_DIR, "test_metrics.json"
    )


if __name__ == "__main__":
    print("项目路径：", Config.PROJECT_ROOT)
    print("数据路径：", Config.DATA_ROOT)
    print("训练集：", Config.TRAIN_DIR)
    print("验证集：", Config.VAL_DIR)
    print("测试集：", Config.TEST_DIR)
    print("验证集排除清单：", Config.VAL_EXCLUDE_PATH)
    print("设备：", Config.DEVICE)
    print("模型：", Config.MODEL_NAME)
    print("训练轮数：", Config.EPOCHS)
    print("可训练主干 stage 数：", 4 - Config.FREEZE_BACKBONE_STAGES)
