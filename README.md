# PointNet reproduction: ModelNet40 classification and robustness

Reproduction of **PointNet: Deep Learning on Point Sets for 3D Classification and Segmentation**
(Qi, Su, Mo, Guibas, CVPR 2017) in PyTorch, on a free Google Colab GPU.

**Track:** 3D-1, Point Clouds (PointNet). ModelNet40 classification with 1024 points, plus the mandatory
robustness tests: permutation invariance, random Y-axis and SO(3) rotation with and without T-Net, and
point dropout from 1024 to 128 points.

## Results

| Model | Paper overall acc. | Ours | Paper avg. class acc. | Ours |
|---|---|---|---|---|
| PointNet vanilla | 87.1 | **86.5** | – | **83.9** |
| PointNet (T-Nets) | 89.2 | **87.0** | 86.2 | **83.8** |

| Robustness (full model) | Clean | Permuted | Y-rotation | SO(3) | 512 pts | 128 pts |
|---|---|---|---|---|---|---|
| Overall acc. (%) | 87.0 | 100 % same predictions | 87.0 | 11.3 | 83.5 | 53.7 |

All tables, logs and figures are in [`results/`](results/README.md); the analysis is in the report.

## Repository

```
├── README.md
├── requirements.txt
├── notebooks/pointNet.ipynb          # all code, with saved outputs
├── results/                           # tables, figures, training logs, error log
└── report.pdf                         # reproducibility report
```

All code is in the notebook; there is no separate `src/`.

## Environment

- Google Colab, NVIDIA Tesla T4 (15 GB), Python 3.13.18, PyTorch 2.14.1 + CUDA 13.0, cuDNN 9.29.
- Package versions: [`requirements.txt`](requirements.txt).
- The notebook stores data and checkpoints on Google Drive under `MyDrive/pointNet/` so that training
  resumes after a Colab disconnection.

## How to reproduce

1. Open `notebooks/pointNet.ipynb` in Colab and select a GPU runtime.
2. Run the setup cell: it mounts Google Drive and selects the GPU.
3. Run the **Download Data** cell. It downloads the pre-sampled HDF5 release of ModelNet40
   (415 MB, from a Hugging Face mirror) into `MyDrive/pointNet/data/`:
   ```
   wget -c https://huggingface.co/datasets/zhangtao-whu/point_cloud_datasets/resolve/main/pcm/modelnet40_ply_hdf5_2048.zip -O data/modelnet40_ply_hdf5_2048.zip
   unzip -q data/modelnet40_ply_hdf5_2048.zip -d data/
   ```
   If the data is already there, skip this cell (`unzip` would wait for an overwrite confirmation).
4. Run the data, model, training and evaluation cells in order.
5. **Train the vanilla model:** run the experiment cell with `config["model"] = "vanilla"`
   (seed 0, 250 epochs, batch 32; about 40 min on a T4).
6. **Train the full model:** run the experiment cell with `config["model"] = "full"` (about 1.6 h).
   Checkpoints `vanilla_seed0.pt` / `full_seed0.pt` and `*_history.json` are written to
   `MyDrive/pointNet/checkpoints/`; an interrupted run resumes from the last epoch.
   An existing checkpoint with the same name is resumed, not retrained: delete it or change `run_name`
   to train again.
7. Run the **Robustness test** cells (about 1-2 min): permutation, rotation, dropout, orthogonality of
   the feature transform, cost benchmark. Results are saved to `checkpoints/robustness_results.json`.
8. Run the **Visualizing results** cells (`VIS_RUN` selects the model): example predictions, per-class
   accuracy, confusion matrix, and the paper's Fig. 7 (critical points and upper-bound shapes).

Training hyperparameters (from the paper, completed with the official code): Adam lr 0.001 (β₁ = 0.9),
batch 32, lr halved every 20 epochs down to 1e-5, batch-norm momentum 0.5 → 0.01, dropout 0.3,
random up-axis rotation + Gaussian jitter σ = 0.02, regularizer weight 0.001 on ‖I − AAᵀ‖²_F
(batch mean), 250 epochs, last epoch reported.

## Known deviations from the paper

- **Regularizer scale.** We use the loss as written in the paper (weight 0.001, averaged over the batch).
  The official code uses `0.001 * tf.nn.l2_loss(AAᵀ − I)`, which sums over the batch and halves:
  an effective weight 16 times larger. See the report.
- Training set: the HDF5 release has 9,840 training shapes (the paper says 9,843).

## Trained weights

Checkpoints are not stored in this repository (size limit).
- Vanilla: (https://drive.google.com/file/d/1B13IZdL-KBFNyacUlIsiL-jw4vgKtOyy/view?usp=drive_link)
- Full: (https://drive.google.com/file/d/1r1Z93eiEU5iBhcfRp78C5L738h_u_RhZ/view?usp=drive_link)

## Reference

C. R. Qi, H. Su, K. Mo, L. J. Guibas. *PointNet: Deep Learning on Point Sets for 3D Classification and
Segmentation.* CVPR 2017. Official code: https://github.com/charlesq34/pointnet
