#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


REPO_HYPER = Path(__file__).resolve().parents[1]
if str(REPO_HYPER) not in sys.path:
    sys.path.insert(0, str(REPO_HYPER))

from compressai_nano import get_model, infer_model_variant_from_checkpoint
from decode_hyper_ms_npz import load_checkpoint, load_package


def batched(items: Sequence[Any], batch_size: int) -> Iterable[list[Any]]:
    for start in range(0, len(items), batch_size):
        yield list(items[start : start + batch_size])


def load_config(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def find_manifest(input_path: Path) -> tuple[Path, dict[str, Any]]:
    candidates = [input_path / "manifest.json"] if input_path.is_dir() else []
    if input_path.is_dir():
        candidates.extend(sorted(input_path.rglob("manifest.json")))
    else:
        candidates.append(input_path)
    for candidate in candidates:
        if candidate.exists() and candidate.name == "manifest.json":
            return candidate.parent, json.loads(candidate.read_text(encoding="utf-8"))
    raise FileNotFoundError(f"manifest.json not found under {input_path}")


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def now_synced(device: torch.device) -> float:
    sync_device(device)
    return time.perf_counter()


def make_autocast(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.float16)
    return nullcontext()


def load_model(config: dict[str, Any], device: torch.device) -> torch.nn.Module:
    checkpoint = Path(config["checkpoint"]).resolve()
    raw = torch.load(checkpoint, map_location="cpu")
    model_variant = infer_model_variant_from_checkpoint(raw)
    model = get_model(model_variant=model_variant).to(device).eval()
    if getattr(model, "supports_cnz_v4", False):
        raise RuntimeError(f"{model_variant} is not a hyperprior model")

    if config.get("channels_last", True) and device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    if config.get("half", True):
        if device.type != "cuda":
            raise RuntimeError("half decode requires CUDA")
        model = model.half()

    load_checkpoint(model, checkpoint)
    return model


def pil_resampling(name: str) -> Any:
    return getattr(getattr(Image, "Resampling", Image), name.upper())


def tensor_to_pil_tile(tensor: torch.Tensor, tile_h: int, tile_w: int, resize_mode: str) -> Image.Image:
    tensor = tensor.squeeze(0).detach().cpu().clamp(0, 1)
    tensor = (tensor * 255.0).round().to(torch.uint8)
    tensor = tensor.permute(1, 2, 0).contiguous()
    height, width = tensor.shape[:2]
    image = Image.frombytes("RGB", (width, height), tensor.numpy().tobytes())
    if (width, height) != (tile_w, tile_h):
        image = image.resize((tile_w, tile_h), pil_resampling(resize_mode))
    return image


def make_feather_mask(
    tile_h: int,
    tile_w: int,
    x: int,
    y: int,
    image_w: int,
    image_h: int,
    feather: int,
    profile: str = "cosine",
    edge_trim: int = 0,
) -> np.ndarray:
    feather = max(0, int(feather))
    edge_trim = max(0, int(edge_trim))
    if feather <= 0:
        return np.ones((tile_h, tile_w), dtype=np.float32)

    wx = np.ones((tile_w,), dtype=np.float32)
    wy = np.ones((tile_h,), dtype=np.float32)
    eps = 1.0e-3

    def ramp_up(span: int) -> np.ndarray:
        if span <= 1:
            return np.ones((span,), dtype=np.float32)
        t = np.linspace(0.0, 1.0, span, dtype=np.float32)
        if profile == "cosine":
            t = 0.5 - 0.5 * np.cos(np.pi * t)
        elif profile == "smoothstep":
            t = t * t * (3.0 - 2.0 * t)
        return eps + (1.0 - eps) * t

    if x > 0:
        span = min(feather, tile_w)
        trim = min(edge_trim, max(0, span // 2))
        if trim > 0:
            wx[:trim] = 0.0
        ramp_span = span - trim
        if ramp_span > 0:
            wx[trim:span] = np.minimum(wx[trim:span], ramp_up(ramp_span))

    if x + tile_w < image_w:
        span = min(feather, tile_w)
        trim = min(edge_trim, max(0, span // 2))
        if trim > 0:
            wx[-trim:] = 0.0
        ramp_span = span - trim
        if ramp_span > 0:
            start = tile_w - span
            end = tile_w - trim if trim > 0 else tile_w
            wx[start:end] = np.minimum(wx[start:end], ramp_up(ramp_span)[::-1])

    if y > 0:
        span = min(feather, tile_h)
        trim = min(edge_trim, max(0, span // 2))
        if trim > 0:
            wy[:trim] = 0.0
        ramp_span = span - trim
        if ramp_span > 0:
            wy[trim:span] = np.minimum(wy[trim:span], ramp_up(ramp_span))

    if y + tile_h < image_h:
        span = min(feather, tile_h)
        trim = min(edge_trim, max(0, span // 2))
        if trim > 0:
            wy[-trim:] = 0.0
        ramp_span = span - trim
        if ramp_span > 0:
            start = tile_h - span
            end = tile_h - trim if trim > 0 else tile_h
            wy[start:end] = np.minimum(wy[start:end], ramp_up(ramp_span)[::-1])

    return wy[:, None] * wx[None, :]


def blend_tile(
    accum: np.ndarray,
    weights: np.ndarray,
    tile_image: Image.Image,
    record: dict[str, Any],
    feather: int,
    profile: str,
    edge_trim: int,
) -> None:
    x, y = int(record["tile_x"]), int(record["tile_y"])
    tile_w, tile_h = int(record["tile_w"]), int(record["tile_h"])
    tile_f = np.asarray(tile_image, dtype=np.float32)
    mask = make_feather_mask(tile_h, tile_w, x, y, accum.shape[1], accum.shape[0], feather, profile, edge_trim)
    accum[y : y + tile_h, x : x + tile_w, :] += tile_f * mask[:, :, None]
    weights[y : y + tile_h, x : x + tile_w] += mask


def finalize_blend(accum: np.ndarray, weights: np.ndarray) -> Image.Image:
    safe_weights = np.maximum(weights, 1.0e-6)
    image = accum / safe_weights[:, :, None]
    image = np.clip(np.round(image), 0, 255).astype(np.uint8)
    return Image.fromarray(image, mode="RGB")


def decode_tile_batch(
    package_root: Path,
    records: Sequence[dict[str, Any]],
    model: torch.nn.Module,
    device: torch.device,
    config: dict[str, Any],
) -> list[tuple[dict[str, Any], Image.Image]]:
    use_half = bool(config.get("half", True))
    channels_last = bool(config.get("channels_last", True))
    resize_mode = str(config.get("resize_mode", "bicubic"))

    y_batch = []
    z_batch = []
    for record in records:
        hms_path = package_root / str(record.get("hms") or record.get("cnz"))
        y_symbols, z_symbols, _metadata = load_package(hms_path)
        y_batch.append(y_symbols)
        z_batch.append(z_symbols)

    y_symbols = torch.cat(y_batch, dim=0).to(device=device)
    z_symbols = torch.cat(z_batch, dim=0).to(device=device)

    with torch.inference_mode():
        z_hat = model.entropy_bottleneck_z.dequantize(
            z_symbols,
            dtype=torch.float16 if use_half else torch.float32,
            device=device,
        )
        if device.type == "cuda" and channels_last:
            z_hat = z_hat.contiguous(memory_format=torch.channels_last)
        with make_autocast(device, use_half):
            hyper = model.hyper_decoder(z_hat)
            if not isinstance(hyper, tuple) or len(hyper) != 2:
                raise RuntimeError("expected hyper_decoder(z_hat) -> (scales_y, means_y)")
            _scales_y, means_y = hyper
            y_hat = model.conditional_entropy_y.dequantize(
                y_symbols,
                means_y=means_y,
                dtype=torch.float16 if use_half else torch.float32,
                device=device,
            )
            if device.type == "cuda" and channels_last:
                y_hat = y_hat.contiguous(memory_format=torch.channels_last)
            x_hat_batch = model.decoder(y_hat)

    images: list[tuple[dict[str, Any], Image.Image]] = []
    for index, record in enumerate(records):
        tile_h = int(record["tile_h"])
        tile_w = int(record["tile_w"])
        images.append((record, tensor_to_pil_tile(x_hat_batch[index : index + 1], tile_h, tile_w, resize_mode)))
    return images


def output_path_for_image(output_dir: Path, image_info: dict[str, Any], image_format: str) -> Path:
    source = Path(str(image_info.get("source", "")))
    stem = source.stem or f"image_{int(image_info['image_id']):06d}"
    return output_dir / f"{stem}.{image_format}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Decode and stitch RK3588 tiled hyperprior HMS packages.")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()

    config = load_config(args.config)
    input_path = Path(config["input"]).resolve()
    output_dir = Path(config.get("output_dir", "restored_hyper")).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    package_root, manifest = find_manifest(input_path)
    image_format = str(config.get("image_format", "png"))
    batch_size = max(1, int(config.get("batch_size", 8)))
    device_name = str(config.get("device", "auto"))
    if device_name == "auto":
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    print(f"Loading hyper model to {device}...")
    model = load_model(config, device)

    images = sorted(manifest["images"], key=lambda item: int(item["image_id"]))
    frames = sorted(manifest["frames"], key=lambda item: int(item["index"]))
    frames_by_image: dict[int, list[dict[str, Any]]] = {}
    for frame in frames:
        frames_by_image.setdefault(int(frame["image_id"]), []).append(frame)

    manifest_feather = int(manifest.get("tile_overlap") or 0)
    feather = manifest_feather if config.get("feather") is None else int(config["feather"])
    feather_edge_trim = min(64, max(0, feather // 4)) if config.get("feather_edge_trim") is None else int(config["feather_edge_trim"])
    feather_profile = str(config.get("feather_profile", "cosine"))

    run_t0 = now_synced(device)
    for image_info in images:
        image_id = int(image_info["image_id"])
        image_frames = sorted(frames_by_image.get(image_id, []), key=lambda item: int(item["tile_index"]))
        width, height = int(image_info["source_w"]), int(image_info["source_h"])
        print(f"Decoding image {image_id} ({width}x{height}) with {len(image_frames)} HMS tiles...")

        canvas = Image.new("RGB", (width, height)) if feather <= 0 else None
        accum = np.zeros((height, width, 3), dtype=np.float32) if feather > 0 else None
        weights = np.zeros((height, width), dtype=np.float32) if feather > 0 else None

        for batch in batched(image_frames, batch_size):
            decoded_tiles = decode_tile_batch(package_root, batch, model, device, config)
            for record, tile_image in decoded_tiles:
                if feather > 0:
                    blend_tile(accum, weights, tile_image, record, feather, feather_profile, feather_edge_trim)
                else:
                    canvas.paste(tile_image, (int(record["tile_x"]), int(record["tile_y"])))

        if feather > 0:
            canvas = finalize_blend(accum, weights)

        output_path = output_path_for_image(output_dir, image_info, image_format)
        canvas.save(output_path)
        print(f"Saved {output_path}")

    total_sec = now_synced(device) - run_t0
    print(f"Done! Processed {len(images)} large image(s) in {total_sec:.3f}s")


if __name__ == "__main__":
    main()
