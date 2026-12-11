# Results

All numbers: ModelNet40 test set (2,468 shapes), 1024 points, XYZ only, seed 0, Colab Tesla T4.
They come from the saved outputs of [`../notebooks/pointNet.ipynb`](../notebooks/pointNet.ipynb), where the
full model has the paper's layers (64, 64 | feature transform | 64, 128, 1024).

## Classification (paper Table 1 / Table 5)

| Model | Paper OA | Ours OA (last epoch) | Last 10 epochs | Paper mAcc | Ours mAcc | Train time |
|---|---|---|---|---|---|---|
| Vanilla | 87.1 | **86.5** | 86.7 ± 0.1 | – | **83.9** | 0.6 h (9 s/epoch) |
| Full (T-Nets) | 89.2 | **87.0** | 87.1 ± 0.1 | 86.2 | **83.8** | 1.6 h (23 s/epoch) |

OA = overall accuracy, mAcc = average per-class accuracy (%). Best epoch (selected on the test set, optimistic):
vanilla 87.1 % at epoch 96, full 87.6 % at epoch 94.

## Robustness tests (Track 3D-1, mandatory)

Overall accuracy (%), mean ± std over 3 random seeds. Both models were trained with random Y-axis rotations only.

| Model | Clean | Permuted (same prediction) | Y-rotation | SO(3) | 768 pts | 512 pts | 256 pts | 128 pts |
|---|---|---|---|---|---|---|---|---|
| Vanilla (no T-Net) | 86.5 | 100.0 % | 86.1 ± 0.2 | 11.4 ± 0.4 | 85.4 ± 0.1 | 83.0 ± 0.3 | 73.5 ± 0.1 | 56.2 ± 0.3 |
| Full (T-Net) | 87.0 | 100.0 % | 87.0 ± 0.1 | 11.3 ± 0.3 | 86.5 ± 0.2 | 83.5 ± 0.3 | 72.2 ± 0.4 | 53.7 ± 0.5 |

Permutation: the largest logit difference after shuffling the points is exactly 0 for both models.

## Feature-transform orthogonality (full model, test set)

| Matrix | mean ‖I − AAᵀ‖_F (max) | singular values (min / median / max) |
|---|---|---|
| A2 (64×64, regularized) | 0.94 (3.07) | 0.26 / 1.00 / 1.71 |
| A1 (3×3, not regularized) | 51.5 (430.9) | 2.77 / 4.52 / 18.6 |

## Cost (batch 32, 1024 points, T4)

| Model | Params | Paper FLOPs | Train ms/batch | Train peak VRAM | Inference ms/shape | Inference peak VRAM |
|---|---|---|---|---|---|---|
| Vanilla | 0.82M | 148M | 22.8 | 749 MiB | 0.248 | 408 MiB |
| Full | 3.48M | 440M | 65.6 | 1391 MiB | 0.717 | 430 MiB |

## Error analysis (full model)

320 of 2,468 test shapes are misclassified. Worst classes: flower_pot (25 %), cup (60 %), stool (60 %),
night_stand (63 %), dresser (64 %). Most frequent confusions: plant → flower_pot (14), night_stand → dresser (12),
flower_pot → plant (10), night_stand → table (10), dresser → night_stand (9).

## Files

- `figures/`: the plots saved in the notebook (learning curves, rotation, dropout, A2 singular values,
  example predictions, misclassified shapes, per-class accuracy, confusion matrix, critical points).
- `logs/train_*.log`: per-epoch training logs. The full log is the notebook output; the vanilla log is rebuilt
  from `vanilla_seed0_history.json`, because the notebook output starts at epoch 154 (resumed after a Colab
  disconnection).
- `vanilla_seed0_history.json`: complete per-epoch history of the vanilla run, including per-class test accuracy.
- `logs/robustness_and_benchmark_output.txt`: raw outputs of the robustness and benchmark cells, with the environment.
