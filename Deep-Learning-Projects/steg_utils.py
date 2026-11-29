"""Shared utilities for Deep Learning Image & Video Steganography."""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image
from skimage.util.shape import view_as_blocks

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
MODELS_DIR = PROJECT_DIR / "models"
OUTPUTS_DIR = PROJECT_DIR / "outputs"


def ensure_dirs() -> None:
    """Create local project directories if they do not exist."""
    for d in (
        DATA_DIR / "cover_image" / "samples",
        DATA_DIR / "cover_image_val" / "samples",
        DATA_DIR / "secret_image" / "samples",
        DATA_DIR / "secret_image_val" / "samples",
        MODELS_DIR,
        OUTPUTS_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


def normalize_batch(imgs: np.ndarray) -> np.ndarray:
    """Perform channel-wise ImageNet z-score normalization."""
    return (imgs - IMAGENET_MEAN) / IMAGENET_STD


def denormalize_batch(imgs: np.ndarray, should_clip: bool = True) -> np.ndarray:
    """Invert channel-wise ImageNet normalization."""
    out = (imgs * IMAGENET_STD) + IMAGENET_MEAN
    if should_clip:
        out = np.clip(out, 0.0, 1.0)
    return out


def shuffle(im: np.ndarray, inverse: bool = False) -> np.ndarray:
    """Perform 4x4 block shuffling (56x56 blocks on a 224x224x3 image)."""
    blk_size = 56
    rows = int(im.shape[0] // blk_size)
    cols = int(im.shape[1] // blk_size)

    img_blks = view_as_blocks(im, block_shape=(blk_size, blk_size, 3)).squeeze()
    img_shuff = np.zeros((im.shape[0], im.shape[1], 3), dtype=im.dtype)

    blk_map = {0: 2, 1: 0, 2: 3, 3: 1}
    inv_map = {v: k for k, v in blk_map.items()}
    active_map = inv_map if inverse else blk_map

    for i in range(rows):
        for j in range(cols):
            x, y = i * blk_size, j * blk_size
            img_shuff[x : x + blk_size, y : y + blk_size] = img_blks[
                active_map[i], active_map[j]
            ]

    return img_shuff


def update_progress(current_frame: int, total_frames: int) -> None:
    """Print an inline progress bar for video processing."""
    if total_frames <= 0:
        return
    progress = min(100, math.ceil((current_frame / total_frames) * 100))
    sys.stdout.write(
        "\rProgress: [{0:<10}] {1}%".format(">" * math.ceil(progress / 10), progress)
    )
    sys.stdout.flush()


def _make_synthetic_image(seed: int, size: int = 224, pattern: str = "gradient") -> np.ndarray:
    """Generate a deterministic 224x224x3 uint8 RGB sample image."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:size, 0:size].astype(np.float32) / size
    if pattern == "gradient":
        c1 = rng.uniform(0.2, 0.9, size=3)
        c2 = rng.uniform(0.1, 0.8, size=3)
        img = (
            x[..., None] * c1
            + y[..., None] * c2
            + 0.15 * np.sin(8 * np.pi * x[..., None] + seed)
        )
    else:
        cx, cy = rng.uniform(0.25, 0.75, size=2)
        dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
        ring = 0.5 + 0.5 * np.cos(12 * np.pi * dist)
        base = rng.uniform(0.2, 0.9, size=3)
        img = ring[..., None] * base + (1.0 - y[..., None]) * 0.25
    return np.clip(img * 255.0, 0, 255).astype(np.uint8)


def _write_sample_video(path: Path, num_frames: int = 15, seed: int = 0) -> None:
    """Create a short 224x224 MP4 sample video."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 15.0, (224, 224))
    for f_idx in range(num_frames):
        rgb = _make_synthetic_image(
            seed + f_idx, pattern="gradient" if seed % 2 == 0 else "rings"
        )
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        writer.write(bgr)
    writer.release()


def ensure_sample_data(
    train_count: int = 8,
    val_count: int = 4,
    test_count: int = 4,
) -> None:
    """Populate local data/ with sample images, npz arrays, and videos if missing."""
    ensure_dirs()

    folder_specs = [
        (DATA_DIR / "cover_image" / "samples", train_count, 100, "gradient"),
        (DATA_DIR / "cover_image_val" / "samples", val_count, 200, "gradient"),
        (DATA_DIR / "secret_image" / "samples", train_count, 300, "rings"),
        (DATA_DIR / "secret_image_val" / "samples", val_count, 400, "rings"),
    ]
    for folder, count, seed_base, pattern in folder_specs:
        existing = list(folder.glob("*.png")) + list(folder.glob("*.jpg"))
        if not existing:
            for idx in range(count):
                arr = _make_synthetic_image(seed_base + idx, pattern=pattern)
                Image.fromarray(arr).save(folder / f"sample_{idx:03d}.png")

    cover_npz = DATA_DIR / "cover_test.npz"
    secret_npz = DATA_DIR / "secret_test.npz"
    if not cover_npz.exists():
        covers = np.stack(
            [_make_synthetic_image(500 + i, pattern="gradient") for i in range(test_count)]
        ).astype(np.float32) / 255.0
        np.savez(cover_npz, covers)
    if not secret_npz.exists():
        secrets = np.stack(
            [_make_synthetic_image(600 + i, pattern="rings") for i in range(test_count)]
        ).astype(np.float32) / 255.0
        np.savez(secret_npz, secrets)

    sample_secret = DATA_DIR / "sample_secret.png"
    sample_cover = DATA_DIR / "sample_cover.jpg"
    if not sample_secret.exists():
        Image.fromarray(_make_synthetic_image(701, pattern="rings")).save(sample_secret)
    if not sample_cover.exists():
        Image.fromarray(_make_synthetic_image(702, pattern="gradient")).save(sample_cover)

    cover_vid = DATA_DIR / "cover_video.mp4"
    secret_vid = DATA_DIR / "secret_video.mp4"
    if not cover_vid.exists():
        _write_sample_video(cover_vid, num_frames=15, seed=800)
    if not secret_vid.exists():
        _write_sample_video(secret_vid, num_frames=15, seed=901)


def custom_loss_1(secret, secret_pred):
    """MSE loss for the revealed secret image."""
    import keras

    return keras.ops.mean(keras.ops.square(secret - secret_pred), axis=-1)


def custom_loss_2(cover, cover_pred):
    """MSE loss for the container/cover image."""
    import keras

    return keras.ops.mean(keras.ops.square(cover - cover_pred), axis=-1)


def build_steg_model(
    pretrain: bool = False,
    pretrained_path: Optional[str | os.PathLike] = None,
):
    """Build or load the full Prepare + Hide + Noise + Reveal steganography model."""
    from keras.layers import Conv2D, GaussianNoise, Input, concatenate
    from keras.models import Model, load_model

    if pretrain:
        if not pretrained_path or not Path(pretrained_path).exists():
            raise FileNotFoundError(
                f"Pretrained model not found at {pretrained_path!r}"
            )
        return load_model(
            str(pretrained_path),
            custom_objects={
                "custom_loss_1": custom_loss_1,
                "custom_loss_2": custom_loss_2,
            },
        )

    secret = Input(shape=(224, 224, 3), name="secret")
    cover = Input(shape=(224, 224, 3), name="cover")

    # Prepare network
    pconv_3x3 = Conv2D(50, kernel_size=3, padding="same", activation="relu", name="prep_conv3x3_1")(secret)
    pconv_3x3 = Conv2D(50, kernel_size=3, padding="same", activation="relu", name="prep_conv3x3_2")(pconv_3x3)
    pconv_3x3 = Conv2D(50, kernel_size=3, padding="same", activation="relu", name="prep_conv3x3_3")(pconv_3x3)
    pconv_3x3 = Conv2D(50, kernel_size=3, padding="same", activation="relu", name="prep_conv3x3_4")(pconv_3x3)

    pconv_4x4 = Conv2D(50, kernel_size=4, padding="same", activation="relu", name="prep_conv4x4_1")(secret)
    pconv_4x4 = Conv2D(50, kernel_size=4, padding="same", activation="relu", name="prep_conv4x4_2")(pconv_4x4)
    pconv_4x4 = Conv2D(50, kernel_size=4, padding="same", activation="relu", name="prep_conv4x4_3")(pconv_4x4)
    pconv_4x4 = Conv2D(50, kernel_size=4, padding="same", activation="relu", name="prep_conv4x4_4")(pconv_4x4)

    pconv_5x5 = Conv2D(50, kernel_size=5, padding="same", activation="relu", name="prep_conv5x5_1")(secret)
    pconv_5x5 = Conv2D(50, kernel_size=5, padding="same", activation="relu", name="prep_conv5x5_2")(pconv_5x5)
    pconv_5x5 = Conv2D(50, kernel_size=5, padding="same", activation="relu", name="prep_conv5x5_3")(pconv_5x5)
    pconv_5x5 = Conv2D(50, kernel_size=5, padding="same", activation="relu", name="prep_conv5x5_4")(pconv_5x5)

    pconcat_1 = concatenate([pconv_3x3, pconv_4x4, pconv_5x5], axis=3, name="prep_concat_1")

    pconv_5x5 = Conv2D(50, kernel_size=5, padding="same", activation="relu", name="prep_conv5x5_f")(pconcat_1)
    pconv_4x4 = Conv2D(50, kernel_size=4, padding="same", activation="relu", name="prep_conv4x4_f")(pconcat_1)
    pconv_3x3 = Conv2D(50, kernel_size=3, padding="same", activation="relu", name="prep_conv3x3_f")(pconcat_1)

    pconcat_f1 = concatenate([pconv_5x5, pconv_4x4, pconv_3x3], axis=3, name="prep_concat_2")

    # Hiding network
    hconcat_h = concatenate([cover, pconcat_f1], axis=3, name="hide_concat_1")

    hconv_3x3 = Conv2D(50, kernel_size=3, padding="same", activation="relu", name="hide_conv3x3_1")(hconcat_h)
    hconv_3x3 = Conv2D(50, kernel_size=3, padding="same", activation="relu", name="hide_conv3x3_2")(hconv_3x3)
    hconv_3x3 = Conv2D(50, kernel_size=3, padding="same", activation="relu", name="hide_conv3x3_3")(hconv_3x3)
    hconv_3x3 = Conv2D(50, kernel_size=3, padding="same", activation="relu", name="hide_conv3x3_4")(hconv_3x3)

    hconv_4x4 = Conv2D(50, kernel_size=4, padding="same", activation="relu", name="hide_conv4x4_1")(hconcat_h)
    hconv_4x4 = Conv2D(50, kernel_size=4, padding="same", activation="relu", name="hide_conv4x4_2")(hconv_4x4)
    hconv_4x4 = Conv2D(50, kernel_size=4, padding="same", activation="relu", name="hide_conv4x4_3")(hconv_4x4)
    hconv_4x4 = Conv2D(50, kernel_size=4, padding="same", activation="relu", name="hide_conv4x4_4")(hconv_4x4)

    hconv_5x5 = Conv2D(50, kernel_size=5, padding="same", activation="relu", name="hide_conv5x5_1")(hconcat_h)
    hconv_5x5 = Conv2D(50, kernel_size=5, padding="same", activation="relu", name="hide_conv5x5_2")(hconv_5x5)
    hconv_5x5 = Conv2D(50, kernel_size=5, padding="same", activation="relu", name="hide_conv5x5_3")(hconv_5x5)
    hconv_5x5 = Conv2D(50, kernel_size=5, padding="same", activation="relu", name="hide_conv5x5_4")(hconv_5x5)

    hconcat_1 = concatenate([hconv_3x3, hconv_4x4, hconv_5x5], axis=3, name="hide_concat_2")

    hconv_5x5 = Conv2D(50, kernel_size=5, padding="same", activation="relu", name="hide_conv5x5_f")(hconcat_1)
    hconv_4x4 = Conv2D(50, kernel_size=4, padding="same", activation="relu", name="hide_conv4x4_f")(hconcat_1)
    hconv_3x3 = Conv2D(50, kernel_size=3, padding="same", activation="relu", name="hide_conv3x3_f")(hconcat_1)

    hconcat_f1 = concatenate([hconv_5x5, hconv_4x4, hconv_3x3], axis=3, name="hide_concat_3")

    cover_pred = Conv2D(3, kernel_size=1, padding="same", name="hide_conv_f")(hconcat_f1)

    # Noise layer
    noise_ip = GaussianNoise(0.1)(cover_pred)

    # Reveal network
    rconv_3x3 = Conv2D(50, kernel_size=3, padding="same", activation="relu", name="revl_conv3x3_1")(noise_ip)
    rconv_3x3 = Conv2D(50, kernel_size=3, padding="same", activation="relu", name="revl_conv3x3_2")(rconv_3x3)
    rconv_3x3 = Conv2D(50, kernel_size=3, padding="same", activation="relu", name="revl_conv3x3_3")(rconv_3x3)
    rconv_3x3 = Conv2D(50, kernel_size=3, padding="same", activation="relu", name="revl_conv3x3_4")(rconv_3x3)

    rconv_4x4 = Conv2D(50, kernel_size=4, padding="same", activation="relu", name="revl_conv4x4_1")(noise_ip)
    rconv_4x4 = Conv2D(50, kernel_size=4, padding="same", activation="relu", name="revl_conv4x4_2")(rconv_4x4)
    rconv_4x4 = Conv2D(50, kernel_size=4, padding="same", activation="relu", name="revl_conv4x4_3")(rconv_4x4)
    rconv_4x4 = Conv2D(50, kernel_size=4, padding="same", activation="relu", name="revl_conv4x4_4")(rconv_4x4)

    rconv_5x5 = Conv2D(50, kernel_size=5, padding="same", activation="relu", name="revl_conv5x5_1")(noise_ip)
    rconv_5x5 = Conv2D(50, kernel_size=5, padding="same", activation="relu", name="revl_conv5x5_2")(rconv_5x5)
    rconv_5x5 = Conv2D(50, kernel_size=5, padding="same", activation="relu", name="revl_conv5x5_3")(rconv_5x5)
    rconv_5x5 = Conv2D(50, kernel_size=5, padding="same", activation="relu", name="revl_conv5x5_4")(rconv_5x5)

    rconcat_1 = concatenate([rconv_3x3, rconv_4x4, rconv_5x5], axis=3, name="revl_concat_1")

    rconv_5x5 = Conv2D(50, kernel_size=5, padding="same", activation="relu", name="revl_conv5x5_f")(rconcat_1)
    rconv_4x4 = Conv2D(50, kernel_size=4, padding="same", activation="relu", name="revl_conv4x4_f")(rconcat_1)
    rconv_3x3 = Conv2D(50, kernel_size=3, padding="same", activation="relu", name="revl_conv3x3_f")(rconcat_1)

    rconcat_f1 = concatenate([rconv_5x5, rconv_4x4, rconv_3x3], axis=3, name="revl_concat_2")

    secret_pred = Conv2D(3, kernel_size=1, padding="same", name="revl_conv_f")(rconcat_f1)

    model = Model(inputs=[secret, cover], outputs=[cover_pred, secret_pred])
    model.compile(
        optimizer="adam",
        loss={"hide_conv_f": custom_loss_2, "revl_conv_f": custom_loss_1},
        loss_weights={"hide_conv_f": 1.0, "revl_conv_f": 0.75},
    )
    return model
