"""Train FRUDet on a steel defect dataset."""

import argparse
import inspect
import os
from pathlib import Path


def initialize_student(model, path):
    import torch

    options = {"weights_only": True} if "weights_only" in inspect.signature(torch.load).parameters else {}
    state = torch.load(path, map_location="cpu", **options)["model"]
    missing, extra = model.load_state_dict(state, strict=False)
    unexpected = [k for k in missing if not k.startswith(
        ("proposal_generator.encoder.", "roi_heads.momentum_box_head."))]
    if unexpected or extra:
        raise ValueError(f"Incompatible student weights. Missing {unexpected}, extra {extra}")
    heads = model.roi_heads
    heads.momentum_box_head.load_state_dict(heads.student_box_head.state_dict())


def train(args):
    import torch
    from detectron2.checkpoint import DetectionCheckpointer
    from detectron2.data import build_detection_train_loader
    from detectron2.engine import SimpleTrainer, hooks
    from detectron2.solver import build_lr_scheduler, build_optimizer
    from detectron2.utils import comm
    from detectron2.utils.env import seed_all_rng
    from detectron2.utils.events import CommonMetricPrinter
    from detectron2.utils.logger import setup_logger

    from frudet.config import training_config
    from frudet.data import register_training_data
    from frudet.rcnn import GeneralizedRCNN

    setup_logger(distributed_rank=comm.get_rank())
    seed_all_rng(args.seed + comm.get_rank())
    train_names, class_count = register_training_data(args)
    cfg = training_config(args, train_names, class_count, args.dest, args.initial)
    model = GeneralizedRCNN(cfg)
    if args.stage == "pretrain":
        DetectionCheckpointer(model).load(cfg.MODEL.WEIGHTS)
    else:
        initialize_student(model, cfg.MODEL.WEIGHTS)

    optimizer = build_optimizer(cfg, model)
    scheduler = build_lr_scheduler(cfg, optimizer)
    network = model
    if comm.get_world_size() > 1:
        network = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[comm.get_local_rank()], broadcast_buffers=False,
            find_unused_parameters=True)
    trainer = SimpleTrainer(network, build_detection_train_loader(cfg), optimizer)
    trainer.register_hooks([hooks.IterationTimer(), hooks.LRScheduler(optimizer, scheduler)])
    if comm.is_main_process():
        trainer.register_hooks([hooks.PeriodicWriter(
            [CommonMetricPrinter(cfg.SOLVER.MAX_ITER)], period=20)])
    trainer.train(0, cfg.SOLVER.MAX_ITER)

    if comm.is_main_process():
        state = dict(model.state_dict())
        if args.stage == "pretrain":
            for key, value in list(state.items()):
                if key.startswith(("roi_heads.box_head.", "roi_heads.box_predictor.")):
                    state[key.replace("roi_heads.", "roi_heads.student_", 1)] = value.clone()
        torch.save({"model": state}, args.checkpoint)
        print(f"Saved {args.checkpoint}")
    comm.synchronize()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["pretrain", "finetune"], required=True)
    parser.add_argument("--dataset", choices=["gc10", "neu"], required=True)
    parser.add_argument("--data", type=Path, required=True, help="VOC dataset root")
    parser.add_argument("--split", type=int, default=1)
    parser.add_argument("--shot", type=int, choices=[5, 10, 30], default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--bank-size", type=int, help="Reservoir capacity per GPU")
    parser.add_argument("--init", type=Path, help="Trusted student weights for fine tuning")
    parser.add_argument("--output-root", type=Path, default=Path("outputs"))
    parser.add_argument("--gpus", default="0", help="Comma-separated physical GPU indices")
    args = parser.parse_args()
    ids = args.gpus.split(",")
    if not all(i.isdigit() for i in ids) or len(set(ids)) != len(ids):
        parser.error("Use distinct GPU indices, for example --gpus 6,5")
    if args.batch_size < 1 or args.batch_size % len(ids):
        parser.error("The global batch size must be positive and divisible by the GPU count")
    if args.seed < 0 or not 1 <= args.split <= (3 if args.dataset == "gc10" else 2):
        parser.error("Check the dataset split and seed")
    if args.bank_size is None:
        args.bank_size = 2048 if args.shot == 30 else 512
    if args.bank_size < 4:
        parser.error("Reservoir capacity must allow both partitions")
    if not (args.data / "ImageSets/Main/train.txt").is_file():
        parser.error("The dataset must contain ImageSets/Main/train.txt")

    root = args.output_root / args.dataset / f"split{args.split}" / f"{args.shot}shot_seed{args.seed}"
    student = root / "pretrain" / "model_clean_student.pth"
    if args.stage == "pretrain":
        if args.init:
            parser.error("--init is only used with --stage finetune")
        args.initial = "detectron2://ImageNetPretrained/MSRA/R-101.pkl"
        args.checkpoint = student
    else:
        args.initial = args.init or student
        if not args.initial.is_file():
            parser.error(f"Missing student weights at {args.initial}")
        args.checkpoint = root / f"finetune_K{args.bank_size}" / "model_final.pth"
    args.dest = args.checkpoint.parent
    if args.checkpoint.exists():
        parser.error("The checkpoint already exists. Choose a different --output-root.")
    args.dest.mkdir(parents=True, exist_ok=True)

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus
    from detectron2.engine import launch
    launch(train, len(ids), dist_url="auto", args=(args,))


if __name__ == "__main__":
    main()
