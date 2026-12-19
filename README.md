# FRUDet

**Feature Reservoir and Uncertainty Encoding for Generalized Few-Shot Surface Defect Detection**

![Overall framework of FRUDet](assets/frudet_framework.png)

FRUDet models local feature uncertainty before region proposal generation. During fine tuning, a momentum encoder provides screened RoI features for a partitioned reservoir. Novel RoIs learn from paired keys and historical examples through supervised contrastive learning.

## Quick start

Use a Linux environment with PyTorch, torchvision and Detectron2 (0.6 API). Set `DATA` to a VOC dataset directory containing `JPEGImages/`, `Annotations/` and `ImageSets/Main/train.txt`.

~~~bash
python -m pip install -r requirements.txt
DATA=/path/to/GC10-DET
python train.py --stage pretrain --dataset gc10 --data "$DATA" --split 1 --shot 5 --gpus 6,5
python train.py --stage finetune --dataset gc10 --data "$DATA" --split 1 --shot 5 --gpus 6,5
~~~

Replace the GPU IDs with your own. Fine tuning loads the student checkpoint automatically. Use `--init PATH` for existing student weights. Checkpoints are saved under `outputs/`.

## Model settings

Choose `gc10` (splits 1–3) or `neu` (splits 1–2). The training entry uses ResNet-101 with FPN. The default reservoir capacity per GPU is 512 for 5-shot and 10-shot, and 2048 for 30-shot.

## Source guide

[Training](train.py) · [FU](frudet/fu_core.py) · [FR](frudet/memory_bank.py) · [Configuration](frudet/config.py) · [Credits](NOTICE.md)
