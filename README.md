# Photometric Confounding

Code for the paper *Photometric Confounding in Self-Supervised Endoscopic Depth and Pose: Analysis and Systematic Evaluation from Ex-Vivo to Clinical Endoscopy* (A. Aich, K. Moe, Y. Lee; submitted to the Journal of Medical Imaging).

The code trains the three arms of the paper on SCARED, evaluates depth on SCARED and Hamlyn, predicts camera trajectories on the clinical sinus recordings, and regenerates the tables and figures.

| Arm | Depth backbone | Photometric correction |
|---|---|---|
| A | Depth Anything V1 + DV-LoRA (EndoDAC) | appearance flow (pairwise) |
| B | Depth Anything V2 + DV-LoRA | appearance flow (pairwise) |
| D | Depth Anything V2 + DV-LoRA | illumination-adaptive transformer (per frame) |

## 1. Third-party code

This repository contains only code written for this paper. The EndoDAC model code and the IAT model code are downloaded from their own repositories at fixed commits and patched in place:

```bash
./setup_third_party.sh
```

The script clones

- EndoDAC, https://github.com/BeileiCui/EndoDAC, commit `22ec911`
- Illumination-Adaptive-Transformer, https://github.com/cuiziteng/Illumination-Adaptive-Transformer, commit `c764722`

into `third_party/`, copies their model, dataset and utility files into `src/pipeline_core_modules/`, and applies the patches in `third_party/patches/`. These files remain under the terms of their original authors (see Section 7).

## 2. Environment

Python 3.10 or later with a CUDA build of PyTorch. Install the packages in `requirements.txt`:

```bash
pip install -r requirements.txt
```

## 3. Pretrained weights

| File | Source |
|---|---|
| `pretrained/depth/depth_anything_vitb14.pth` | Depth Anything V1 ViT-B, as linked in the EndoDAC README |
| `pretrained/depth/depth_anything_v2_vitb.pth` | Depth Anything V2 ViT-B, https://github.com/DepthAnything/Depth-Anything-V2 |
| `pretrained/iat/best_Epoch_exposure.pth` | IAT exposure-correction checkpoint, from the IAT repository |

## 4. Data

- **SCARED**: request access from the MICCAI 2019 EndoVis SCARED challenge organisers (https://endovissub2019-scared.grand-challenge.org/) and prepare it with the AF-SfMLearner split, as described in the EndoDAC README.
- **Hamlyn (rectified)**: download from https://davidrecasens.github.io/EndoDepthAndMotion/. Build the zero-shot split with `python evaluation/make_hamlyn_zero_shot_splits.py --data_path <hamlyn root>`.
- **Clinical sinus endoscopy**: not public (University of Rochester IRB STUDY9047; see the paper's data availability statement). The trajectory scripts are included so that the procedure is fully specified.

## 5. Training

Each arm is trained with seeds 314, 271 and 1618:

```bash
python -m src.train experiment=arm_A seed=314 path.data=<SCARED root>
python -m src.train experiment=arm_B seed=314 path.data=<SCARED root>
python -m src.train experiment=arm_D seed=314 path.data=<SCARED root>
```

Settings follow EndoDAC's public configuration except batch size 16, disparity smoothness 1e-2 and DV-LoRA warm-up of 10,000 steps (`conf/experiment/arm_*.yaml`). Logging uses Weights & Biases by default; add `logger=tensorboard` to log locally. Weights are written to `logs/runs/<run>/weights/weights_last`.

## 6. Evaluation, tables and figures

The evaluation scripts read the final weights from `weights/` (or the folder in the environment variable `PC_WEIGHTS`), one folder per run named

```
seed_study_<dav1|dav2>_<appearance_flow|iat>_seed<seed>_dvlora_wu10000_smooth1e-2_b16_e20_sched10/weights/weights_last
```

| Step | Command | Output |
|---|---|---|
| SCARED depth | `python evaluation/evaluate_depth_scared.py --data_path <SCARED root>` | `per_frame_metrics_scared.csv` |
| Hamlyn depth | `python evaluation/evaluate_depth_hamlyn.py --data_path <Hamlyn root>` | `per_frame_metrics_hamlyn.csv` |
| Clinical ground truth | `python evaluation/despike_trajectories.py` | cleaned EM trajectories |
| Clinical trajectories | `python evaluation/predict_trajectories.py --load_weights_folder <run>/weights/weights_last` | `predicted_trajectories/<run>/segment_NN.csv` |

Each script in `paper/` regenerates one table or figure from these files; copy the inputs listed at the top of each script into its folder and run it from there, for example `python paper/tables/table_01_scared/table_01_scared.py`.

## 7. License

The code in this repository is released under the MIT License (`LICENSE`). Code fetched by `setup_third_party.sh` is not covered by this license: EndoDAC is distributed by its authors without a stated license, and its model code builds on Monodepth2 (non-commercial license, Niantic), AF-SfMLearner (MIT) and DINOv2 (Apache-2.0); IAT is released under Apache-2.0. Parts of `src/pipeline/` and `evaluation/` adapt the training and evaluation loops of EndoDAC and Monodepth2.

## 8. Citation

If you use this code, please cite the paper (citation to be updated on publication).
