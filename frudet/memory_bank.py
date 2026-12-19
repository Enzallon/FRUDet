# Adapted for FRUDet training. See NOTICE.md.
"""Separate base and novel FIFO regions for cross-iteration RoI learning."""

import torch
from torch.nn import functional as F


def ReservoirConfig(cfg):
    return cfg.MODEL.ROI_HEADS.MEMORY_BANK


class CrossIterationReservoir:
    """Keep one local reservoir per training process."""

    def __init__(self, bank_size, feat_dim, device, novel_class_ids, base_reserved_ratio):
        self.base_size = int(bank_size * base_reserved_ratio)
        if not 0 < self.base_size < bank_size:
            raise ValueError("Both reservoir partitions must have positive capacity")
        self.keys = torch.zeros(bank_size, feat_dim, device=device)
        self.labels = torch.full((bank_size,), -1, dtype=torch.long, device=device)
        self.novel_ids = torch.as_tensor(novel_class_ids, device=device)
        self.base_ptr = self.novel_ptr = 0

    def novel_history(self):
        labels = self.labels[self.base_size:]
        valid = labels >= 0
        # Boolean indexing copies the history before the next queue write.
        return self.keys[self.base_size:][valid], labels[valid]

    @torch.no_grad()
    def enqueue(self, keys, labels):
        novel = (labels[:, None] == self.novel_ids).any(dim=1)
        for mask, start, stop, pointer in (
            (~novel, 0, self.base_size, "base_ptr"),
            (novel, self.base_size, len(self.labels), "novel_ptr"),
        ):
            capacity = stop - start
            group = labels[mask]
            count = len(group)
            if not count:
                continue
            ptr = getattr(self, pointer)
            # If a batch wraps twice, only its last capacity entries survive.
            keep = min(capacity, count)
            offset = torch.arange(count - keep, count, device=labels.device)
            slots = start + (ptr + offset) % capacity
            self.keys[slots] = F.normalize(keys[mask][-keep:], dim=1)
            self.labels[slots] = group[-keep:]
            setattr(self, pointer, (ptr + count) % capacity)


@torch.no_grad()
def update_momentum_encoder(online_head, momentum_head, moco_momentum):
    for online, key in zip(online_head.parameters(), momentum_head.parameters()):
        key.mul_(moco_momentum).add_(online, alpha=1.0 - moco_momentum)


def contrastive_training_step(
    *, iter_num, config, reservoir, momentum_box_head, pooled_features,
    online_features, gt_classes, num_classes,
    pred_class_logits, iou_scores,
):
    """Form candidates from paired keys and historical novel keys, then enqueue."""
    c = config
    loss = online_features.sum() * 0.0
    elapsed = iter_num - c.CONTRASTIVE_WARMUP_ITERS
    if elapsed <= 0:
        return loss

    foreground = (gt_classes >= 0) & (gt_classes < num_classes)
    with torch.no_grad():
        targets = gt_classes.clamp(0, num_classes)
        confidence = pred_class_logits.softmax(1).gather(1, targets[:, None]).squeeze(1)
        keep = foreground & (confidence >= c.CONF_THRESH) & (iou_scores >= c.IOU_THRESH)
        if not keep.any():
            return loss
        labels = gt_classes[keep]
        keys = F.normalize(momentum_box_head(pooled_features[keep]), dim=1)
        novel = (labels[:, None] == reservoir.novel_ids).any(dim=1)
        history, historical_labels = reservoir.novel_history()

    if novel.any():
        query = F.normalize(online_features[keep][novel], dim=1)
        paired = (query * keys[novel]).sum(1, keepdim=True)
        logits = torch.cat((paired, query @ history.T), dim=1) / c.TEMPERATURE
        same_class = labels[novel, None] == historical_labels[None, :]
        positive = torch.cat((torch.ones_like(paired, dtype=torch.bool), same_class), dim=1)
        log_prob = F.log_softmax(logits, dim=1)
        loss = -((log_prob * positive).sum(1) / positive.sum(1)).mean()

    reservoir.enqueue(keys, labels)
    ramp = min(1.0, elapsed / max(1, c.CONTRASTIVE_RAMP_ITERS))
    return loss * ramp * c.CONTRASTIVE_MAX_WEIGHT * c.NOVEL_SAMPLE_WEIGHT
