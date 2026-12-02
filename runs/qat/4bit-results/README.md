# 4-bit checkpoints

Each `best.pt` is a PyTorch model state dictionary. `kd` means knowledge distillation, `ce` means cross-entropy alone, and `s0`, `s1`, and `s2` identify training seeds.

| Run | Uniform weights | SGMP weights |
| --- | --- | --- |
| Distillation, seed 0 | [best.pt](../u4_s0/best.pt) | [best.pt](../sgmp4_s0/best.pt) |
| Distillation, seed 1 | [best.pt](uniform_kd_s1/best.pt) | [best.pt](sgmp_kd_s1/best.pt) |
| Distillation, seed 2 | [best.pt](uniform_kd_s2/best.pt) | [best.pt](sgmp_kd_s2/best.pt) |
| Cross-entropy only, seed 0 | [best.pt](uniform_ce_s0/best.pt) | Checkpoint unavailable. [Evaluation](sgmp_ce_s0/final.json) |

For the reported uniform cross-entropy result (86.46%), use `uniform_ce_s0/best.pt`. The [18:01 UTC](uniform_ce_s0_20261128T180128Z/best.pt) and [22:03 UTC](uniform_ce_s0_20261128T220332Z/best.pt) checkpoints are best-so-far weights from earlier November 28 attempts with that same seed.

The [three-seed results](4bit-three-seed-runs.csv) contain the distillation metrics for all six runs.
