# Results

All numbers: ModelNet40 test set (2,468 shapes), 1024 points, XYZ only, seed 0, Colab Tesla T4.
They come from the saved outputs of [`../notebooks/pointnet_modelnet40.ipynb`](../notebooks/pointnet_modelnet40.ipynb)
(full model and robustness tests) and [`../notebooks/run1_regularizer_bug.ipynb`](../notebooks/run1_regularizer_bug.ipynb)
(vanilla model and the first full-model run).

## Classification (paper Table 1 / Table 5)

| Model | Paper OA | Ours OA (last epoch) | Last 10 epochs | Paper mAcc | Ours mAcc | Train time |
|---|---|---|---|---|---|---|
| Vanilla | 87.1 | **86.6** | 86.6 ± 0.1 | – | **83.7** | 0.6 h |
| Full (T-Nets) | 89.2 | **87.5** | 87.6 ± 0.1 | 86.2 | **84.2** | 1.6 h |
| Full, first run (regularizer at half weight, bug) | 89.2 | 86.8 | 87.0 ± 0.2 | 86.2 | 83.3 | 1.5 h |

OA = overall accuracy, mAcc = average per-class accuracy (%).

## Robustness tests (Track 3D-1, mandatory)

Overall accuracy (%), mean ± std over 3 random seeds. Both models were trained with random Y-axis rotations only.

| Model | Clean | Permuted (same prediction) | Y-rotation | SO(3) | 512 pts | 256 pts | 128 pts |
|---|---|---|---|---|---|---|---|
| Vanilla (no T-Net) | 86.6 | 100.0 % | 86.6 ± 0.3 | 11.5 ± 0.2 | 83.1 ± 0.3 | 73.9 ± 0.4 | 56.4 ± 0.7 |
| Full (T-Net) | 87.5 | 100.0 % | 87.6 ± 0.2 | 10.6 ± 0.4 | 85.9 ± 0.2 | 77.2 ± 0.5 | 58.6 ± 0.2 |

Permutation: the largest logit difference after shuffling the points is exactly 0 for both models.

## Feature-transform orthogonality (full model, test set)

| Matrix | mean ‖I − AAᵀ‖_F | singular values (min / median / max) |
|---|---|---|
| A2 (64×64, regularized) | 0.83 | 0.59 / 1.00 / 1.58 |
| A2, first run (half weight) | 1.76 | 0.13 / 0.996 / 2.25 |
| A1 (3×3, not regularized) | 66.8 | 3.0 / 5.6 / 13.6 |

## Cost (batch 32, 1024 points, T4)

| Model | Params | Paper FLOPs | Train ms/batch | Train peak VRAM | Inference ms/shape | Inference peak VRAM |
|---|---|---|---|---|---|---|
| Vanilla | 0.82M | 148M | 23.1 | 686 MiB | 0.253 | 345 MiB |
| Full | 3.48M | 440M | 66.0 | 1312 MiB | 0.730 | 367 MiB |

Peak VRAM varied between Colab sessions for the same model (2129 MiB for the full model in the first session).

## Files

- `figures/`: all plots used in the report, plus extra visualizations
  (`random_examples.png`, `misclassified.png`, `per_class_accuracy.png`, `point_functions.png`, `tsne.png`).
  The per-class, confusion-matrix, critical-point, point-function and t-SNE figures are for the **vanilla** model.
- `logs/train_*.log`: full per-epoch training logs.
- `logs/train_full_seed0_run1_regularizer_bug.log`: **error log** of the first full-model run, with the
  doubled-loss bug (`loss += loss + reg`); its training loss is about twice the vanilla one.
- `logs/robustness_and_benchmark_output.txt`: raw outputs of the robustness and benchmark cells, with the environment.
