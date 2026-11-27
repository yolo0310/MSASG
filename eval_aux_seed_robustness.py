"""Evaluate sensitivity to random auxiliary-HSI selection without retraining.

For every evaluation seed, this script:
  1. loads the same trained checkpoint;
  2. selects exactly one auxiliary HSI patch for each target image;
  3. reuses that patch for every overlapping RGB patch of the target image;
  4. reports per-image and dataset-level PSNR, RMSE, SAM, and UIQI;
  5. aggregates the dataset-level results as mean +/- sample standard deviation.

Example (run from the repository root):

    python MSASG/eval_aux_seed_robustness.py ^
      --checkpoint path/to/net_200epoch.pth ^
      --test_data_path path/to/test ^
      --aux_data_path path/to/auxdata ^
      --output_dir robustness_results/CAVE ^
      --seeds 42 43 44 45 46 ^
      --gpu_id 0

Use --test_manifest when the test directory contains files that were not part of
the split used for the paper. The manifest must contain one .mat filename per
line (absolute paths are also accepted).
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import inspect
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

# Required by torch deterministic mode for CUDA >= 10.2. This must be set
# before PyTorch initializes CUDA/cuBLAS, so keep it above ``import torch``.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

import metrics
import my_net as my_net_module
import h5py
from scipy.io import loadmat


@dataclass(frozen=True)
class AuxiliaryPatch:
    patch: np.ndarray  # C x patch_size x patch_size
    filename: str
    row: int
    col: int


def create_f2() -> np.ndarray:
    """Camera spectral response used by the existing MSASG training code."""
    return np.asarray(
        [
            [
                0.02353544, 0.02918394, 0.03389103, 0.04048095, 0.04330520,
                0.04707087, 0.04940559, 0.04850183, 0.04518804, 0.03859812,
                0.03155631, 0.02402497, 0.01788693, 0.01223843, 0.00970037,
                0.00658992, 0.00470709, 0.00282425, 0.00235354, 0.00188283,
                0.00169455, 0.00141589, 0.00094142, 0.00141213, 0.00188283,
                0.00282425, 0.00470709, 0.00564850, 0.00625101, 0.00625101,
                0.00625101,
            ],
            [
                0.00424014, 0.00376567, 0.00329873, 0.00329496, 0.00329496,
                0.00376567, 0.00564850, 0.01739739, 0.03200819, 0.04993278,
                0.05930930, 0.06446827, 0.06684064, 0.06919795, 0.06919795,
                0.06823394, 0.06636993, 0.06356451, 0.05790094, 0.05271938,
                0.04189684, 0.03106678, 0.02447685, 0.01882835, 0.01506268,
                0.01317984, 0.01317984, 0.01430955, 0.01694551, 0.02165260,
                0.02495133,
            ],
            [
                0.00470709, 0.00424014, 0.00329873, 0.00235354, 0.00188283,
                0.00164936, 0.00143095, 0.00143095, 0.00164936, 0.00188283,
                0.00235354, 0.00282425, 0.00376567, 0.00470709, 0.00424014,
                0.00329873, 0.00329873, 0.01084513, 0.03483245, 0.06166661,
                0.07390504, 0.07531340, 0.07410838, 0.07388244, 0.07343056,
                0.07248915, 0.07108078, 0.06853519, 0.06307497, 0.05930930,
                0.05930930,
            ],
        ],
        dtype=np.float32,
    )


def set_deterministic(seed: int) -> None:
    """Fix all random sources; auxiliary selection uses a separate RNG below."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


# ------------------ 辅助函数 ------------------
def is_mat_v73(file_path):
    """检查mat文件是否是v7.3格式"""
    try:
        with open(file_path, 'rb') as f:
            # 读取文件头，v7.3文件通常以"MATLAB 7.3"开头
            # 或者可以通过检查特定字节来判断
            header = f.read(512) # 读取足够的字节来检查
            if b'HDF5' in header: # HDF5是v7.3文件底层格式
                return True
    except Exception:
        pass
    return False

def load_mat_file(file_path):
    """通用加载mat文件，返回数据和格式类型"""
    if file_path.endswith('.mat'):
        if is_mat_v73(file_path):
            try:
                # 使用h5py加载v7.3文件
                mat_data = h5py.File(file_path, 'r')
                return mat_data, 'h5py'
            except Exception as e:
                print(f"尝试使用h5py加载 {file_path} 失败: {e}")
                # 如果h5py失败，尝试hdf5storage
                try:
                    import hdf5storage
                    mat_data = hdf5storage.loadmat(file_path)
                    return mat_data, 'hdf5storage'
                except Exception as e_hdf5:
                    print(f"尝试使用hdf5storage加载 {file_path} 失败: {e_hdf5}")
                    raise ValueError(f"无法加载v7.3 .mat文件 {file_path}，请确保文件未损坏且已安装h5py和hdf5storage。")
        else:
            # 使用scipy.io.loadmat加载旧版文件
            try:
                mat_data = loadmat(file_path)
                return mat_data, 'scipy'
            except Exception as e:
                print(f"尝试使用scipy.io.loadmat加载 {file_path} 失败: {e}")
                raise ValueError(f"无法加载旧版 .mat文件 {file_path}。")
    else:
        raise ValueError(f"无法识别的文件格式: {file_path}")


def extract_hsi_data(mat_data, data_format, filename):
    """从mat文件中提取HSI"""
    img = None
    # 针对PaviaU数据集的特定键
    if "PaviaU" in filename and "_gt" not in filename:
        specific_keys = ['paviaU']
    elif "PaviaU_gt" in filename:
        specific_keys = ['paviaU_gt']
    else:
        specific_keys = []

    # 优先尝试特定键
    if data_format == 'scipy':
        for key in specific_keys + ['HSI', 'hsi', 'ref', 'rad', 'cube', 'data', 'hyper', 'b']:
            if key in mat_data:
                img = mat_data[key]
                break
    elif data_format == 'h5py':
        for key in specific_keys + ['HSI', 'hsi', 'ref', 'rad', 'cube', 'data', 'hyper', 'b']:
            if key in mat_data:
                img = np.array(mat_data[key])
                break
    elif data_format == 'hdf5storage':
        for key in specific_keys + ['HSI', 'hsi', 'ref', 'rad', 'cube', 'data', 'hyper', 'b']:
            if key in mat_data:
                img = mat_data[key]
                break

    if img is None:
        print(f"文件 {filename} 中未找到HSI数据，尝试打印所有键: {mat_data.keys()}")
    return img


def close_mat_data(mat_data, data_format):
    """根据数据格式关闭mat文件"""
    if data_format == 'h5py':
        mat_data.close()


def load_hsi_hwc(path: Path, channels: int) -> np.ndarray:
    """Load and independently max-normalize an HSI as H x W x C."""
    mat_data, data_format = load_mat_file(str(path))
    try:
        image = extract_hsi_data(mat_data, data_format, path.name)
        if image is None:
            raise KeyError(f"No HSI array found in {path}")
        image = np.asarray(image, dtype=np.float32).squeeze()
    finally:
        close_mat_data(mat_data, data_format)

    if image.ndim != 3:
        raise ValueError(f"Expected a 3-D HSI in {path}, got shape {image.shape}")
    if image.shape[-1] == channels:
        hwc = image
    elif image.shape[0] == channels:
        hwc = np.transpose(image, (1, 2, 0))
    else:
        raise ValueError(
            f"Cannot locate the {channels}-band axis in {path}; got {image.shape}"
        )

    maximum = float(np.max(hwc))
    if not np.isfinite(maximum) or maximum <= 0:
        raise ValueError(f"Invalid maximum value {maximum} in {path}")
    return np.clip(hwc / (maximum + 1e-8), 0.0, 1.0).astype(np.float32)


def sliding_positions(length: int, patch_size: int, stride: int) -> list[int]:
    if length < patch_size:
        raise ValueError(
            f"Image dimension {length} is smaller than patch size {patch_size}"
        )
    positions = list(range(0, length - patch_size + 1, stride))
    last = length - patch_size
    if not positions or positions[-1] != last:
        positions.append(last)
    return positions


def build_auxiliary_pool(
    aux_dir: Path,
    patch_size: int,
    stride: int,
    channels: int,
    max_files: int,
) -> list[AuxiliaryPatch]:
    files = sorted(aux_dir.glob("*.mat"))
    if max_files > 0:
        files = files[:max_files]
    if not files:
        raise FileNotFoundError(f"No .mat auxiliary files found in {aux_dir}")

    pool: list[AuxiliaryPatch] = []
    for path in files:
        hsi = np.transpose(load_hsi_hwc(path, channels), (2, 0, 1))
        rows = sliding_positions(hsi.shape[1], patch_size, stride)
        cols = sliding_positions(hsi.shape[2], patch_size, stride)
        for row in rows:
            for col in cols:
                patch = np.ascontiguousarray(
                    hsi[:, row : row + patch_size, col : col + patch_size]
                )
                pool.append(AuxiliaryPatch(patch, path.name, row, col))

    if not pool:
        raise RuntimeError(f"No auxiliary patches could be built from {aux_dir}")
    return pool


def read_test_files(test_dir: Path, manifest: Path | None) -> list[Path]:
    if manifest is None:
        files = sorted(test_dir.glob("*.mat"))
    else:
        files = []
        for raw_line in manifest.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            candidate = Path(line)
            if not candidate.is_absolute():
                candidate = test_dir / candidate
            files.append(candidate)
    missing = [str(path) for path in files if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Test files do not exist: {missing}")
    if not files:
        raise FileNotFoundError("The selected test split contains no .mat files")
    return files


def load_checkpoint(
    model: torch.nn.Module,
    checkpoint_path: Path,
    device: torch.device,
) -> None:
    checkpoint = torch.load(str(checkpoint_path), map_location=device)
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state = checkpoint["state_dict"]
    elif isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state = checkpoint["model_state_dict"]
    elif isinstance(checkpoint, dict):
        state = checkpoint
    else:
        raise TypeError(f"Unsupported checkpoint object: {type(checkpoint)!r}")

    if state and all(key.startswith("module.") for key in state):
        state = {key.removeprefix("module."): value for key, value in state.items()}
    model.load_state_dict(state, strict=True)


def build_model(args: argparse.Namespace, device: torch.device) -> torch.nn.Module:
    """Build whichever UDoubleTransformerCP3 is provided by the local my_net.py.

    The original server model has no ``hsi_in_c`` constructor argument, whereas
    a later MSASG variant does. Inspecting the imported class keeps evaluation
    compatible with both versions without weakening strict checkpoint loading.
    """
    model_module = my_net_module
    if args.model_file is not None:
        model_path = args.model_file.resolve()
        if not model_path.is_file():
            raise FileNotFoundError(f"Model definition not found: {model_path}")
        spec = importlib.util.spec_from_file_location("msasg_selected_my_net", model_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot import model definition from {model_path}")
        model_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(model_module)

    model_class = model_module.UDoubleTransformerCP3
    parameters = inspect.signature(model_class.__init__).parameters
    kwargs = {
        "c_in": 3,
        "w_in": args.patch_size,
        "h_in": args.patch_size,
        "cp_in_c": args.cp_channels,
        "c_out": args.hsi_channels,
        "heads_num": args.heads,
        "stage": args.stage,
        "rtgb_num": args.rtgb_num,
    }
    if "hsi_in_c" in parameters:
        kwargs["hsi_in_c"] = args.hsi_channels

    source = Path(inspect.getfile(model_class)).resolve()
    print(f"Using model definition: {source}")
    print(f"UDoubleTransformerCP3 arguments: {kwargs}")
    return model_class(**kwargs).to(device)


def reconstruct_image(
    model: torch.nn.Module,
    rgb_chw: np.ndarray,
    auxiliary: AuxiliaryPatch,
    patch_size: int,
    stride: int,
    output_channels: int,
    device: torch.device,
) -> np.ndarray:
    """Reconstruct one image while holding its selected auxiliary patch fixed."""
    _, height, width = rgb_chw.shape
    rows = sliding_positions(height, patch_size, stride)
    cols = sliding_positions(width, patch_size, stride)

    accumulator = torch.zeros(
        (output_channels, height, width), dtype=torch.float32, device=device
    )
    counts = torch.zeros((height, width), dtype=torch.float32, device=device)
    rgb = torch.from_numpy(np.ascontiguousarray(rgb_chw)).unsqueeze(0).to(device)
    aux = torch.from_numpy(auxiliary.patch).unsqueeze(0).to(device)

    model.eval()
    with torch.inference_mode():
        for row in rows:
            for col in cols:
                rgb_patch = rgb[
                    :, :, row : row + patch_size, col : col + patch_size
                ]
                prediction = torch.clamp(model(rgb_patch, aux).squeeze(0), 0.0, 1.0)
                accumulator[
                    :, row : row + patch_size, col : col + patch_size
                ] += prediction
                counts[
                    row : row + patch_size, col : col + patch_size
                ] += 1.0

    prediction_chw = accumulator / counts.unsqueeze(0).clamp_min(1.0)
    return prediction_chw.cpu().numpy()


def evaluate_image(prediction_chw: np.ndarray, target_chw: np.ndarray) -> dict[str, float]:
    """Use the same PSNR/RMSE convention as the existing MSASG validation."""
    rmse_value, psnr_value = metrics.rmse1(prediction_chw, target_chw)
    prediction_hwc = np.transpose(prediction_chw, (1, 2, 0))
    target_hwc = np.transpose(target_chw, (1, 2, 0))
    sam_degrees = float(np.degrees(metrics.sam(prediction_hwc, target_hwc)))
    uiqi_value = float(metrics.qindex(prediction_hwc, target_hwc, block_size=8))
    return {
        "PSNR": float(psnr_value),
        "RMSE": float(rmse_value),
        "SAM": sam_degrees,
        "UIQI": uiqi_value,
    }


def mean_metrics(rows: Sequence[dict[str, object]]) -> dict[str, float]:
    names = ("PSNR", "RMSE", "SAM", "UIQI")
    return {
        name: float(np.mean([float(row[name]) for row in rows])) for name in names
    }


def write_csv(path: Path, rows: Iterable[dict[str, object]], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Five-seed auxiliary-selection robustness evaluation for MSASG"
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--model_file",
        type=Path,
        default=None,
        help=(
            "Exact my_net.py used to train the checkpoint. If omitted, the "
            "my_net.py imported next to this evaluation script is used."
        ),
    )
    parser.add_argument("--test_data_path", type=Path, required=True)
    parser.add_argument("--aux_data_path", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--test_manifest", type=Path, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument(
        "--aux_mode", choices=("real", "zero"), default="real",
        help="Use sampled real patches or a zero tensor with the same shape.",
    )
    parser.add_argument("--patch_size", type=int, default=64)
    parser.add_argument("--stride", type=int, default=32)
    parser.add_argument("--aux_stride", type=int, default=32)
    parser.add_argument("--aux_max_files", type=int, default=0)
    parser.add_argument("--hsi_channels", type=int, default=31)
    parser.add_argument("--cp_channels", type=int, default=32)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--stage", type=int, default=1)
    parser.add_argument("--rtgb_num", type=int, default=3)
    parser.add_argument("--gpu_id", type=str, default="0")
    parser.add_argument(
        "--expected_test_count",
        type=int,
        default=0,
        help="Fail if the selected split has a different size; 0 disables the check.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.aux_mode == "real" and len(args.seeds) < 3:
        raise ValueError("Use at least three seeds; five seeds are recommended")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_files = read_test_files(args.test_data_path, args.test_manifest)
    if args.expected_test_count and len(test_files) != args.expected_test_count:
        raise ValueError(
            f"Expected {args.expected_test_count} test files, found {len(test_files)}. "
            "Check the paper split or pass the correct --test_manifest."
        )

    auxiliary_pool = build_auxiliary_pool(
        args.aux_data_path,
        args.patch_size,
        args.aux_stride,
        args.hsi_channels,
        args.aux_max_files,
    )
    if args.aux_mode == "zero":
        auxiliary_pool = [
            AuxiliaryPatch(np.zeros_like(auxiliary_pool[0].patch), "zero_tensor", 0, 0)
        ]
    response = create_f2()
    if response.shape[1] != args.hsi_channels:
        raise ValueError(
            f"The built-in CSRF has {response.shape[1]} bands, but "
            f"--hsi_channels={args.hsi_channels}"
        )

    model = build_model(args, device)
    load_checkpoint(model, args.checkpoint, device)
    model.eval()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    configuration = {
        "checkpoint": str(args.checkpoint.resolve()),
        "model_file": str(args.model_file.resolve()) if args.model_file else None,
        "test_data_path": str(args.test_data_path.resolve()),
        "aux_data_path": str(args.aux_data_path.resolve()),
        "test_manifest": str(args.test_manifest.resolve()) if args.test_manifest else None,
        "test_files": [path.name for path in test_files],
        "seeds": args.seeds,
        "aux_mode": args.aux_mode,
        "patch_size": args.patch_size,
        "stride": args.stride,
        "aux_stride": args.aux_stride,
        "auxiliary_patch_count": len(auxiliary_pool),
        "device": str(device),
    }
    (args.output_dir / "configuration.json").write_text(
        json.dumps(configuration, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    seed_summaries: list[dict[str, object]] = []
    for seed in args.seeds:
        print(f"\n=== Auxiliary seed {seed} ===")
        set_deterministic(seed)
        auxiliary_rng = random.Random(seed)
        seed_dir = args.output_dir / f"seed_{seed}"
        per_image: list[dict[str, object]] = []

        for image_index, target_path in enumerate(test_files, start=1):
            selected = auxiliary_rng.choice(auxiliary_pool)
            target_hwc = load_hsi_hwc(target_path, args.hsi_channels)
            target_chw = np.transpose(target_hwc, (2, 0, 1))
            rgb_chw = np.tensordot(response, target_chw, axes=([1], [0])).astype(
                np.float32
            )
            prediction = reconstruct_image(
                model,
                rgb_chw,
                selected,
                args.patch_size,
                args.stride,
                args.hsi_channels,
                device,
            )
            values = evaluate_image(prediction, target_chw)
            row: dict[str, object] = {
                "seed": seed,
                "target_file": target_path.name,
                "aux_file": selected.filename,
                "aux_row": selected.row,
                "aux_col": selected.col,
                **values,
            }
            per_image.append(row)
            print(
                f"[{image_index:03d}/{len(test_files):03d}] {target_path.name}: "
                f"aux={selected.filename}@({selected.row},{selected.col}), "
                f"PSNR={values['PSNR']:.4f}, RMSE={values['RMSE']:.4f}, "
                f"SAM={values['SAM']:.4f}, UIQI={values['UIQI']:.6f}"
            )

        fields = (
            "seed", "target_file", "aux_file", "aux_row", "aux_col",
            "PSNR", "RMSE", "SAM", "UIQI",
        )
        write_csv(seed_dir / "metrics_per_image.csv", per_image, fields)
        assignments = [
            {name: row[name] for name in fields[:5]} for row in per_image
        ]
        write_csv(
            seed_dir / "auxiliary_assignments.csv", assignments, fields[:5]
        )

        summary: dict[str, object] = {"seed": seed, **mean_metrics(per_image)}
        seed_summaries.append(summary)
        (seed_dir / "summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        print(
            "Seed summary: "
            + ", ".join(
                f"{name}={float(summary[name]):.6f}"
                for name in ("PSNR", "RMSE", "SAM", "UIQI")
            )
        )

    metric_names = ("PSNR", "RMSE", "SAM", "UIQI")
    mean_row: dict[str, object] = {"seed": "mean"}
    std_row: dict[str, object] = {"seed": "std"}
    min_row: dict[str, object] = {"seed": "min"}
    max_row: dict[str, object] = {"seed": "max"}
    for name in metric_names:
        values = np.asarray([float(row[name]) for row in seed_summaries])
        mean_row[name] = float(np.mean(values))
        std_row[name] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        min_row[name] = float(np.min(values))
        max_row[name] = float(np.max(values))

    aggregate_rows = seed_summaries + [mean_row, std_row, min_row, max_row]
    write_csv(
        args.output_dir / "aggregate.csv",
        aggregate_rows,
        ("seed", *metric_names),
    )
    aggregate_stats = {
        name: {
            "mean": mean_row[name],
            "sample_std": std_row[name],
            "min": min_row[name],
            "max": max_row[name],
            "range": float(max_row[name]) - float(min_row[name]),
        }
        for name in metric_names
    }
    (args.output_dir / "aggregate_stats.json").write_text(
        json.dumps(aggregate_stats, indent=2), encoding="utf-8"
    )

    print("\n=== Aggregate (mean and sample standard deviation) ===")
    for name in metric_names:
        deviation = std_row[name]
        suffix = f" +/- {deviation:.6f}" if deviation is not None else ""
        print(f"{name}: {float(mean_row[name]):.6f}{suffix}")
    print(f"Results written to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
