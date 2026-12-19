# Adapted for FRUDet training. See NOTICE.md.
"""FRUDet RPN adapter. The tensor operations live in fu_core.py."""
import torch
import torch.nn as nn
from detectron2.modeling.proposal_generator import RPN, PROPOSAL_GENERATOR_REGISTRY
from detectron2.utils.events import get_event_storage


from .fu_core import UncertaintyConfig, UncertaintyFeatureEncoder, compute_kl_loss_weight


@PROPOSAL_GENERATOR_REGISTRY.register()
class UncertaintyRPN(RPN):
    """
    继承 detectron2 标准 RPN，在特征编码阶段加入不确定性建模。

    工作流程：
        1. Backbone 特征提取
        2. 【创新点】特征 → (μ, σ) → 概率特征（不确定性编码）
        3. RPN Head → proposals

    训练总损失 = RPN 原始损失 + KL 损失（带 warmup / 渐进权重）。
    开关关闭时完全退化为标准 RPN。
    """

    def __init__(self, cfg, input_shape):
        super(UncertaintyRPN, self).__init__(cfg, input_shape)

        self.config = UncertaintyConfig(cfg)
        self.use_uncertainty = cfg.MODEL.PROPOSAL_GENERATOR.USE_UNCERTAINTY

        if self.use_uncertainty:
            in_channels_list = [
                input_shape[f].channels for f in self.in_features
            ]
            assert len(set(in_channels_list)) == 1, (
                "UncertaintyRPN requires all features to have the same "
                "channel count, got {}".format(in_channels_list)
            )
            self.encoder = UncertaintyFeatureEncoder(
                in_channels_list[0], self.config
            )

    def forward(self, images, features, gt_instances=None):
        # 开关关闭：完全退化为标准 RPN，零副作用
        if not self.use_uncertainty:
            return super(UncertaintyRPN, self).forward(
                images, features, gt_instances
            )

        # ---- 开关打开：特征不确定性编码 ----
        feat_list = [features[f] for f in self.in_features]
        encoded_features, kl_loss = self.encoder.apply_to_features(
            feat_list, training=self.training
        )

        anchors = self.anchor_generator(encoded_features)
        pred_objectness_logits, pred_anchor_deltas = self.rpn_head(
            encoded_features
        )

        # 转置到标准 RPN 期望的形状
        pred_objectness_logits = [
            score.permute(0, 2, 3, 1).flatten(1)
            for score in pred_objectness_logits
        ]
        pred_anchor_deltas = [
            x.view(
                x.shape[0],
                -1,
                self.anchor_generator.box_dim,
                x.shape[-2],
                x.shape[-1],
            )
            .permute(0, 3, 4, 1, 2)
            .flatten(1, -2)
            for x in pred_anchor_deltas
        ]

        if self.training:
            assert gt_instances is not None
            gt_labels, gt_boxes = self.label_and_sample_anchors(
                anchors, gt_instances
            )
            losses = self.losses(
                anchors,
                pred_objectness_logits,
                gt_labels,
                pred_anchor_deltas,
                gt_boxes,
            )

            # 【创新点】叠加 KL 损失：warmup + 渐进权重
            iter_num = get_event_storage().iteration
            w = compute_kl_loss_weight(iter_num, self.config)
            losses["loss_rpn_kl"] = kl_loss * w
        else:
            losses = {}

        proposals = self.predict_proposals(
            anchors,
            pred_objectness_logits,
            pred_anchor_deltas,
            images.image_sizes,
        )
        return proposals, losses
