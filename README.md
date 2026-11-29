# MSASG

Multi-Scale Auxiliary Spectral-Guided Spectral Super-Resolution

MSASG reconstructs a 31-band hyperspectral image from RGB, using a patch from an independent hyperspectral scene as auxiliary spectral guidance. This repository contains the PyTorch model, CAVE training entry point, and evaluation scripts for auxiliary selection and zero-input controls.

## Environment

Set up a Python environment with a CUDA-enabled PyTorch build compatible with your GPU and driver, then install the remaining dependencies:

```bash
python -m pip install -r requirements.txt
```

Training uses CUDA. Record the Python, PyTorch, CUDA, NumPy, and SciPy versions alongside reported results.

## CAVE data and splits

Prepare the CAVE scenes as one `.mat` file per hyperspectral cube. The training code recognizes keys such as `HSI`, `hsi`, `ref`, `rad`, `cube`, and `data`. Use 31 bands in wavelength order. Target RGB is synthesized from the normalized HSI with the camera response defined in the scripts.

```text
dataset/CAVE/
  train/     target scenes used for supervised training
  valida/    target scenes used for validation
  test/      held-out target scenes
  auxdata/   independent auxiliary scenes
```

The manuscript CAVE protocol comprises 20 training, 5 validation, 5 test, and 2 auxiliary scenes. Exact reproduction requires the original scene identities in each folder. Keep the sets disjoint and use the same target split for every baseline. See [split documentation](splits/README.md) for the manifest format and repository-defined CAVE, Harvard, and NTIRE 2022 partitions, including the auxiliary scene lists.

## Train MSASG

From the repository root, run:

```bash
python my_train.py --dataset CAVE \
  --train_data_path dataset/CAVE/train \
  --val_data_path dataset/CAVE/valida \
  --test_data_path dataset/CAVE/test \
  --aux_data_path dataset/CAVE/auxdata \
  --epoch 1000 --batch_size 32 --patch_size 64 --stride 32 \
  --init_lr 0.0001 --seed 42 --gpu_id 0
```

The loader samples one auxiliary patch each time it retrieves an RGB training patch. Training uses Adam, an L1 reconstruction loss, and cosine annealing. Validation runs every 50 epochs and at the end of training. The final checkpoint is saved as `save_model/CAVE/net_1000epoch.pth`. Validation checkpoints are saved in the metric-specific subdirectories. Use a separate `--out_path` for each run.

## Evaluate auxiliary selection

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 python eval_aux_seed_robustness.py \
  --checkpoint save_model/CAVE/net_1000epoch.pth \
  --test_data_path dataset/CAVE/test \
  --test_manifest splits/cave_test.txt \
  --aux_data_path dataset/CAVE/auxdata \
  --output_dir results/CAVE_real \
  --expected_test_count 5 --aux_mode real --seeds 42 43 44 45 46 --gpu_id 0
```

The evaluator samples one auxiliary patch per target scene and reuses it for every RGB window of that scene. A fixed seed reproduces the assignments for the same ordered test set and auxiliary patch pool. The script saves the evaluated filenames and parameters in `configuration.json`, the per-scene scores and patch assignments in each seed folder, and the test-set means and between-seed sample standard deviations in `aggregate.csv`.

If the test directory contains more scenes, pass `--test_manifest path/to/test.txt` with the five exact test filenames, one per line. For the zero-input control, keep the same checkpoint and test settings, use `--aux_mode zero --seeds 42`, and choose a separate output directory. For a cross-dataset control, change `--aux_data_path` and the output directory while retaining the target settings. Verify wavelength compatibility before interpreting the result.
