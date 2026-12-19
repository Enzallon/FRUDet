"""Settings for DiGeo pretraining and FRUDet fine tuning."""

from detectron2.config import CfgNode as CN, get_cfg

# GC10-DET base class instance counts in train split (approx 80% of full)
GC10_BASE_CNT = {
    1: [455, 707, 278, 68, 59, 114],   # 5_youban, 6_siban, 7_yiwu, 8_yahen, 9_zhehen, 10_yaozhe
    2: [263, 410, 212, 283, 59, 114],   # 1_chongkong, 2_hanfeng, 3_yueyawan, 4_shuiban, 9_zhehen, 10_yaozhe
    3: [410, 212, 283, 455, 278, 68],   # 2_hanfeng, 3_yueyawan, 4_shuiban, 5_youban, 7_yiwu, 8_yahen
}
# NEU-DET base class instance counts in train split (approx 80% of full)
NEU_BASE_CNT = {
    1: [705, 346, 502, 438],   # patches, pitted_surface, rolled-in_scale, scratches
    2: [551, 809, 502, 438],   # crazing, inclusion, rolled-in_scale, scratches
}


def training_config(args, dataset_names, num_classes, output, weights):
    cfg = get_cfg()
    fine = args.stage == "finetune"
    cfg.SEED = args.seed
    cfg.OUTPUT_DIR = str(output)
    cfg.DATASETS.TRAIN = dataset_names
    cfg.DATASETS.TEST = ()
    cfg.INPUT.MIN_SIZE_TRAIN = tuple(range(480, 801, 32))
    if not fine:
        cfg.DATALOADER.SAMPLER_TRAIN = "RepeatFactorTrainingSampler"
        cfg.DATALOADER.REPEAT_THRESHOLD = 0.01

    model = cfg.MODEL
    model.WEIGHTS = str(weights)
    model.BACKBONE.NAME = "build_resnet_fpn_backbone"
    model.BACKBONE.FREEZE = fine
    model.RESNETS.DEPTH = 101
    model.RESNETS.OUT_FEATURES = ["res2", "res3", "res4", "res5"]
    model.FPN.IN_FEATURES = list(model.RESNETS.OUT_FEATURES)
    model.ANCHOR_GENERATOR.SIZES = [[32], [64], [128], [256], [512]]
    model.RPN.IN_FEATURES = ["p2", "p3", "p4", "p5", "p6"]
    model.RPN.PRE_NMS_TOPK_TRAIN = 2000
    model.RPN.POST_NMS_TOPK_TRAIN = 1000
    model.RPN.PRE_NMS_TOPK_TEST = 1000
    model.RPN.POST_NMS_TOPK_TEST = 1000

    proposal = model.PROPOSAL_GENERATOR
    proposal.FREEZE = fine
    proposal.USE_UNCERTAINTY = fine
    proposal.UNCERTAINTY = CN(dict(
        LOGVAR_CLAMP_MIN=-10.0, LOGVAR_CLAMP_MAX=2.0, RESIDUAL_RATIO=0.7,
        KL_WEIGHT=0.1, WARMUP_ITERS=100, RAMP_ITERS=400,
    ))

    heads = model.ROI_HEADS
    heads.NUM_CLASSES = num_classes
    heads.NAME = "DistillMarginROIHeads" if fine else "StandardROIHeads"
    heads.IN_FEATURES = ["p2", "p3", "p4", "p5"]
    heads.OUTPUT_LAYER = "FastRCNNOutputETFLayers"
    heads.FREEZE_FEAT = False
    heads.CLS_DROPOUT = False
    heads.DROPOUT_RATIO = 0.8
    heads.COSINE_SCALE = 20.0
    heads.USE_MEMORY_BANK = fine
    heads.MEMORY_BANK = CN(dict(
        BANK_SIZE=args.bank_size, BASE_RESERVED_RATIO=0.3,
        MOCO_MOMENTUM=0.999, TEMPERATURE=0.7, CONF_THRESH=0.5, IOU_THRESH=0.4,
        CONTRASTIVE_WARMUP_ITERS=100, CONTRASTIVE_RAMP_ITERS=400,
        CONTRASTIVE_MAX_WEIGHT=0.1, NOVEL_SAMPLE_WEIGHT=1.5,
    ))
    model.ROI_BOX_HEAD.NAME = "FastRCNNConvFCHead"
    model.ROI_BOX_HEAD.NUM_FC = 2
    model.ROI_BOX_HEAD.POOLER_RESOLUTION = 7
    model.ETF = CN(dict(RESIDUAL=True, BACKGROUND=1))

    # The inherited logit adjustment uses class frequencies in base-first order.
    base_counts = (GC10_BASE_CNT if args.dataset == "gc10" else NEU_BASE_CNT)[args.split]
    counts = base_counts + [args.shot] * (num_classes - len(base_counts))
    cfg.LOSS = CN(dict(TERM="adjustment", ADJUST_TAU=1.0, ADJUST_MODE="multiply",
                       CLASS_COUNTS=counts + [1000 if fine else 10000]))

    solver = cfg.SOLVER
    solver.BASE_LR = 0.02
    solver.MOMENTUM = 0.9
    solver.WEIGHT_DECAY = 1e-4
    solver.IMS_PER_BATCH = args.batch_size
    solver.MAX_ITER = 1000 if fine else 10000
    solver.WARMUP_ITERS = 100 if fine else 200
    solver.WARMUP_METHOD = "linear"
    solver.STEPS = (600, 800) if fine else (6000, 8000)
    solver.GAMMA = 0.1
    cfg.freeze()
    return cfg
