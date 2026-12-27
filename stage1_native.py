#!/usr/bin/env python3
"""Native-geometry inference for the released DAGG Stage 1 checkpoint."""

from __future__ import annotations

import argparse
import importlib.metadata
import itertools
import json
import math
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy.ndimage import affine_transform
import torch
from torch import nn


SAVED_DHW_TO_NATIVE = np.asarray(
    ((0, 1, 0, 0), (0, 0, 1, 0), (1, 0, 0, 0), (0, 0, 0, 1)),
    dtype=np.float64,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="Native 3-D CT NIfTI in HU")
    parser.add_argument("--checkpoint", type=Path, help="Released stage1/model.pth")
    parser.add_argument("--output", type=Path, help="Output binary native-grid NIfTI")
    parser.add_argument(
        "--config", type=Path, default=Path("configs/stage1.json"),
        help="Stage 1 JSON configuration (default: configs/stage1.json)",
    )
    parser.add_argument(
        "--device", default="cuda", help="Torch device, normally cuda (default: cuda)"
    )
    parser.add_argument(
        "--geometry-check", action="store_true",
        help="Run a CPU synthetic preprocess/restore check and exit",
    )
    return parser.parse_args()


def load_config(path: Path) -> dict:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("schema") != "dagg.stage1.native_inference.v1":
        raise ValueError("Unsupported Stage 1 configuration schema")
    return config


def orientation(affine: np.ndarray) -> tuple[str, str, str]:
    codes = nib.aff2axcodes(affine)
    if any(code is None for code in codes):
        raise ValueError("Could not determine input orientation")
    return tuple(str(code) for code in codes)


def target_grid(
    source_shape: tuple[int, int, int], source_affine: np.ndarray,
    spacing_zyx: tuple[float, float, float], expected_orientation: tuple[str, str, str],
) -> dict:
    source_affine = np.asarray(source_affine, dtype=np.float64)
    if source_affine.shape != (4, 4) or np.linalg.matrix_rank(source_affine[:3, :3]) != 3:
        raise ValueError("Input affine must be a nonsingular 4x4 matrix")
    observed_orientation = orientation(source_affine)
    if observed_orientation != expected_orientation:
        raise ValueError(
            f"Input orientation {observed_orientation} is unsupported; expected "
            f"{expected_orientation}. The native pipeline does not silently reorient CTs."
        )

    source_spacing = nib.affines.voxel_sizes(source_affine).astype(np.float64)
    io = nib.orientations.io_orientation(source_affine)
    world_axes = tuple(int(value) for value in io[:, 0])
    if sorted(world_axes) != [0, 1, 2]:
        raise ValueError("Input affine does not map uniquely to three world axes")
    target_world_xyz = np.asarray(
        (spacing_zyx[2], spacing_zyx[1], spacing_zyx[0]), dtype=np.float64
    )
    target_spacing_native = np.asarray(
        [target_world_xyz[axis] for axis in world_axes], dtype=np.float64
    )
    directions = source_affine[:3, :3] / source_spacing[np.newaxis, :]
    target_linear = directions * target_spacing_native[np.newaxis, :]
    target_shape = np.maximum(
        1,
        np.rint(np.asarray(source_shape) * source_spacing / target_spacing_native).astype(int),
    )

    source_center_index = (np.asarray(source_shape, dtype=np.float64) - 1) / 2
    target_center_index = (target_shape.astype(np.float64) - 1) / 2
    source_center_world = nib.affines.apply_affine(source_affine, source_center_index)
    target_affine_native = np.eye(4, dtype=np.float64)
    target_affine_native[:3, :3] = target_linear
    target_affine_native[:3, 3] = source_center_world - target_linear @ target_center_index
    saved_affine = target_affine_native @ SAVED_DHW_TO_NATIVE
    saved_shape = (int(target_shape[2]), int(target_shape[0]), int(target_shape[1]))
    return {
        "source_shape": tuple(int(value) for value in source_shape),
        "source_affine": source_affine,
        "saved_shape": saved_shape,
        "saved_affine": saved_affine,
        "source_from_saved": np.linalg.inv(source_affine) @ saved_affine,
        "saved_from_source": np.linalg.inv(saved_affine) @ source_affine,
    }


def preprocess_ct(source_hu: np.ndarray, grid: dict, config: dict) -> np.ndarray:
    preprocessing = config["preprocessing"]
    image = np.empty(grid["saved_shape"], dtype=np.float32)
    transform = grid["source_from_saved"]
    affine_transform(
        np.asarray(source_hu), matrix=transform[:3, :3], offset=transform[:3, 3],
        output_shape=grid["saved_shape"], output=image,
        order=int(preprocessing["ct_interpolation_order"]), mode="constant",
        cval=float(preprocessing["padding_hu"]), prefilter=False,
    )
    lower, upper = (float(value) for value in preprocessing["clip_hu"])
    np.clip(image, lower, upper, out=image)
    image -= np.float32(preprocessing["normalization_mean_hu"])
    image /= np.float32(preprocessing["normalization_std_hu"])
    if not np.isfinite(image).all():
        raise ValueError("Preprocessed CT contains non-finite values")
    return image


def restore_prediction(prediction_dhw: np.ndarray, grid: dict) -> np.ndarray:
    prediction = np.asarray(prediction_dhw)
    if prediction.shape != grid["saved_shape"] or not np.issubdtype(prediction.dtype, np.integer):
        raise ValueError("Prediction must be an integer saved-grid D/H/W array")
    output = np.empty(grid["source_shape"], dtype=np.uint8)
    transform = grid["saved_from_source"]
    affine_transform(
        prediction, matrix=transform[:3, :3], offset=transform[:3, 3],
        output_shape=grid["source_shape"], output=output, order=0,
        mode="constant", cval=0, prefilter=False,
    )
    return output


class VisionDecoderStage(nn.Module):
    def __init__(self, encoder, stage: int, num_convs: int) -> None:
        super().__init__()
        from dynamic_network_architectures.building_blocks.helper import get_matching_convtransp
        from dynamic_network_architectures.building_blocks.simple_conv_blocks import StackedConvBlocks

        input_below = encoder.output_channels[-stage]
        output_channels = encoder.output_channels[-(stage + 1)]
        stride = encoder.strides[-stage]
        transpconv = get_matching_convtransp(conv_op=encoder.conv_op)
        self.upsample = transpconv(
            input_below, output_channels, stride, stride, bias=encoder.conv_bias
        )
        self.convolutions = StackedConvBlocks(
            num_convs, encoder.conv_op, 2 * output_channels, output_channels,
            encoder.kernel_sizes[-(stage + 1)], 1, encoder.conv_bias,
            encoder.norm_op, encoder.norm_op_kwargs, encoder.dropout_op,
            encoder.dropout_op_kwargs, encoder.nonlin, encoder.nonlin_kwargs,
        )

    def forward(self, lower: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        value = self.upsample(lower)
        if value.shape[2:] != skip.shape[2:]:
            raise ValueError("Decoder and skip shapes differ")
        return self.convolutions(torch.cat((value, skip), dim=1))


class Stage1Model(nn.Module):
    def __init__(self, config: dict) -> None:
        super().__init__()
        required_version = config["dependencies"]["dynamic_network_architectures"]
        observed_version = importlib.metadata.version("dynamic-network-architectures")
        if observed_version != required_version:
            raise RuntimeError(
                f"dynamic-network-architectures=={required_version} is required; "
                f"found {observed_version}"
            )
        from dynamic_network_architectures.building_blocks.residual_encoders import ResidualEncoder

        model = config["model"]
        features = tuple(int(value) for value in model["features"])
        blocks = tuple(int(value) for value in model["encoder_blocks"])
        strides = tuple(tuple(int(item) for item in value) for value in model["strides_dhw"])
        self.encoder = ResidualEncoder(
            input_channels=1, n_stages=len(features), features_per_stage=features,
            conv_op=nn.Conv3d, kernel_sizes=((3, 3, 3),) * len(features),
            strides=strides, n_blocks_per_stage=blocks, conv_bias=True,
            norm_op=nn.InstanceNorm3d, norm_op_kwargs={"eps": 1e-5, "affine": True},
            dropout_op=None, dropout_op_kwargs=None, nonlin=nn.LeakyReLU,
            nonlin_kwargs={"inplace": True}, return_skips=True,
        )
        decoder_convs = tuple(int(value) for value in model["decoder_convs"])
        self.decoder_stages = nn.ModuleList([
            VisionDecoderStage(self.encoder, stage, decoder_convs[stage - 1])
            for stage in range(1, len(features))
        ])
        self.segmentation_heads = nn.ModuleDict({
            str(len(features) - 2): nn.Conv3d(features[0], 1, 1)
        })

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        skips = list(self.encoder(image))
        value = skips[-1]
        for index, stage in enumerate(self.decoder_stages):
            value = stage(value, skips[-(index + 2)])
        return self.segmentation_heads[str(len(self.decoder_stages) - 1)](value)


def load_model(checkpoint_path: Path, config: dict, device: torch.device) -> nn.Module:
    with torch.device("meta"):
        model = Stage1Model(config)
    model.to_empty(device=device)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
    if checkpoint.get("architecture_identity") != config["model"]["architecture"]:
        raise ValueError("Checkpoint architecture identity does not match the config")
    state = checkpoint.get("model")
    if not isinstance(state, dict):
        raise ValueError("Checkpoint does not contain a model state dictionary")
    incompatible = model.load_state_dict(state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"Strict checkpoint loading failed: {incompatible}")
    model.eval()
    return model


def axis_starts(length: int, patch: int, overlap: float) -> tuple[int, ...]:
    if length <= patch:
        return (0,)
    step = max(1, int(math.floor(patch * (1 - overlap))))
    starts = list(range(0, length - patch + 1, step))
    final = length - patch
    if starts[-1] != final:
        starts.append(final)
    return tuple(starts)


def gaussian_importance_map(shape: tuple[int, int, int], sigma_scale: float) -> np.ndarray:
    result = np.ones(shape, dtype=np.float32)
    for axis, length in enumerate(shape):
        coordinate = np.arange(length, dtype=np.float32)
        weight = np.exp(-0.5 * ((coordinate - (length - 1) / 2) / (length * sigma_scale)) ** 2)
        view = [1, 1, 1]
        view[axis] = length
        result *= weight.reshape(view)
    result /= float(result.max())
    np.maximum(result, np.float32(1e-6), out=result)
    return result


def infer(model: nn.Module, image: np.ndarray, config: dict, device: torch.device) -> np.ndarray:
    inference = config["inference"]
    patch = tuple(int(value) for value in inference["patch_size_dhw"])
    before = tuple(max(0, (p - s) // 2) for s, p in zip(image.shape, patch))
    after = tuple(max(0, p - s - b) for s, p, b in zip(image.shape, patch, before))
    fill = (
        float(config["preprocessing"]["padding_hu"])
        - float(config["preprocessing"]["normalization_mean_hu"])
    ) / float(config["preprocessing"]["normalization_std_hu"])
    padded = np.pad(image, tuple(zip(before, after)), mode="constant", constant_values=fill)
    axes = [axis_starts(s, p, float(inference["overlap"])) for s, p in zip(padded.shape, patch)]
    origins = tuple(itertools.product(*axes))
    weights = gaussian_importance_map(patch, float(inference["gaussian_sigma_scale"]))
    probability_sum = np.zeros(padded.shape, dtype=np.float32)
    normalization = np.zeros(padded.shape, dtype=np.float32)
    batch_size = int(inference["sliding_window_batch_size"])

    with torch.inference_mode():
        for start in range(0, len(origins), batch_size):
            batch_origins = origins[start:start + batch_size]
            windows = np.stack([
                np.ascontiguousarray(padded[tuple(slice(o, o + p) for o, p in zip(origin, patch))])
                for origin in batch_origins
            ])
            tensor = torch.from_numpy(windows[:, None]).to(device)
            with torch.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
            ):
                logits = model(tensor)
            probabilities = torch.sigmoid(logits.float())[:, 0].cpu().numpy()
            for probability, origin in zip(probabilities, batch_origins):
                key = tuple(slice(o, o + p) for o, p in zip(origin, patch))
                probability_sum[key] += probability * weights
                normalization[key] += weights
    if np.any(normalization <= 0):
        raise RuntimeError("Sliding windows did not cover the volume")
    probability_sum /= normalization
    crop = tuple(slice(b, b + s) for b, s in zip(before, image.shape))
    return probability_sum[crop]


def save_native(path: Path, prediction: np.ndarray, source: nib.spatialimages.SpatialImage) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = source.header.copy()
    header.set_data_dtype(np.uint8)
    result = nib.Nifti1Image(np.asarray(prediction, dtype=np.uint8), source.affine, header)
    qform, qcode = source.get_qform(coded=True)
    sform, scode = source.get_sform(coded=True)
    result.set_qform(source.affine if qform is None else qform, int(qcode) if qcode else 1)
    result.set_sform(source.affine if sform is None else sform, int(scode) if scode else 1)
    nib.save(result, path)


def geometry_check(config: dict) -> None:
    shape = (9, 11, 13)
    affine = np.diag((-0.8, -0.9, 1.5, 1.0))
    affine[:3, 3] = (100, 120, -40)
    grid = target_grid(
        shape, affine, tuple(config["preprocessing"]["target_spacing_world_zyx_mm"]),
        tuple(config["input"]["required_orientation"]),
    )
    source = np.linspace(-1200, 500, np.prod(shape), dtype=np.float32).reshape(shape)
    saved = preprocess_ct(source, grid, config)
    restored = restore_prediction((saved > 0).astype(np.uint8), grid)
    assert saved.shape == grid["saved_shape"] and restored.shape == shape
    assert saved.dtype == np.float32 and restored.dtype == np.uint8
    print(json.dumps({
        "status": "PASS", "source_shape_hwd": list(shape),
        "saved_shape_dhw": list(saved.shape), "restored_shape_hwd": list(restored.shape),
        "source_orientation": list(orientation(affine)),
    }, indent=2))


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.geometry_check:
        geometry_check(config)
        return
    if args.input is None or args.checkpoint is None or args.output is None:
        raise SystemExit("--input, --checkpoint, and --output are required for inference")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    source = nib.load(args.input, mmap="r")
    if source.ndim != 3:
        raise ValueError("Input must be a three-dimensional CT NIfTI")
    grid = target_grid(
        tuple(int(value) for value in source.shape), source.affine,
        tuple(config["preprocessing"]["target_spacing_world_zyx_mm"]),
        tuple(config["input"]["required_orientation"]),
    )
    image = preprocess_ct(np.asanyarray(source.dataobj), grid, config)
    model = load_model(args.checkpoint, config, device)
    probability = infer(model, image, config, device)
    saved_binary = (probability >= float(config["inference"]["probability_threshold"])).astype(np.uint8)
    native = restore_prediction(saved_binary, grid)
    save_native(args.output, native, source)
    print(json.dumps({
        "status": "complete", "input": str(args.input), "output": str(args.output),
        "source_shape_hwd": list(source.shape), "saved_shape_dhw": list(image.shape),
        "output_shape_hwd": list(native.shape), "output_dtype": str(native.dtype),
        "positive_voxels": int(np.count_nonzero(native)),
    }, indent=2))


if __name__ == "__main__":
    main()
