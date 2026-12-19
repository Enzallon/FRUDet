# Source and changes

FRUDet builds on [DiGeo](https://github.com/Phoenix-V/DiGeo), [FsDet](https://github.com/ucbdrive/few-shot-object-detection) and [Detectron2](https://github.com/facebookresearch/detectron2). The upstream copyright notice and Apache 2.0 terms are retained in [LICENSE](LICENSE).

This training package adapts the FRUDet detector, combines the steel dataset settings, and uses a single launcher for pretraining and fine tuning. The FU implementation uses the same log variance for sampling and the elementwise KL loss. FR reads historical novel keys before writing screened keys to the two FIFO regions. Training uses the class frequency constants inherited from the steel detector configurations.
