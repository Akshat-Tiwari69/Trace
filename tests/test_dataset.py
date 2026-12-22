"""Unit tests for RoadTileDataset + augmentation (task A4).

Needs albumentations + opencv; skipped cleanly if albumentations is absent.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("albumentations")
pytest.importorskip("cv2")

import cv2  # noqa: E402

from src.pipeline.p1_segment.dataset import (  # noqa: E402
    RoadTileDataset,
    build_train_transform,
    build_val_transform,
    pair_deepglobe,
)


def _make_pair(root, name="1", size=80):
    img = (np.random.rand(size, size, 3) * 255).astype(np.uint8)
    mask = (np.random.rand(size, size) > 0.5).astype(np.uint8) * 255  # DeepGlobe 0/255
    cv2.imwrite(str(root / f"{name}_sat.jpg"), img)
    cv2.imwrite(str(root / f"{name}_mask.png"), mask)


def test_pair_deepglobe_finds_pairs(tmp_path):
    _make_pair(tmp_path, "1")
    _make_pair(tmp_path, "2")
    (tmp_path / "3_sat.jpg").write_bytes(b"")  # unpaired image → ignored
    pairs = pair_deepglobe(tmp_path)
    assert len(pairs) == 2


def _augmented_stream(pairs, seed):
    import torch
    from torch.utils.data import DataLoader

    ds = RoadTileDataset(pairs, build_train_transform(64, occlusion=True, grayscale_p=0.5))
    loader = DataLoader(ds, batch_size=1, num_workers=2,
                        generator=torch.Generator().manual_seed(seed))
    return [image for image, _ in loader]


def test_augmentation_is_reproducible_and_distinct_per_worker(tmp_path):
    # A51: Albumentations 2.x Compose RNGs were OS-seeded and pickled identically
    # into every worker — unreproducible runs, and every worker drew the same stream.
    _make_pair(tmp_path, "1")
    pairs = pair_deepglobe(tmp_path) * 4      # one tile: differences come only from augmentation
    first, again = _augmented_stream(pairs, 7), _augmented_stream(pairs, 7)
    assert all(np.array_equal(a, b) for a, b in zip(first, again))     # same seed -> same run
    assert not np.array_equal(first[0], first[1])   # items 0/1 come from workers 0/1


def test_train_item_shapes_and_binary_mask(tmp_path):
    _make_pair(tmp_path, "1")
    ds = RoadTileDataset(pair_deepglobe(tmp_path), build_train_transform(64, occlusion=True))
    image, mask = ds[0]
    assert image.shape == (3, 64, 64)
    assert mask.shape == (1, 64, 64)
    assert set(mask.unique().tolist()).issubset({0.0, 1.0})


def test_val_transform_is_deterministic_size(tmp_path):
    _make_pair(tmp_path, "1", size=120)
    ds = RoadTileDataset(pair_deepglobe(tmp_path), build_val_transform(64))
    image, mask = ds[0]
    assert image.shape == (3, 64, 64) and mask.shape == (1, 64, 64)


def test_empty_pairs_raises(tmp_path):
    with pytest.raises(ValueError):
        RoadTileDataset([], build_val_transform(64))


def test_grayscale_stack_adds_radiometric_aug(tmp_path):
    """A24: grayscale_p>0 wires in both ToGray and RandomGamma (radiometric)."""
    names = {type(t).__name__ for t in build_train_transform(64, grayscale_p=0.5).transforms}
    assert "ToGray" in names and "RandomGamma" in names
    # off by default (A4/DeepGlobe baseline path unchanged)
    assert "ToGray" not in {type(t).__name__ for t in build_train_transform(64).transforms}


def test_val_transform_grayscale_flag_wires_togray(tmp_path):
    """A24 PAN-proxy: build_val_transform(grayscale=True) inserts ToGray; off by default."""
    assert "ToGray" in {type(t).__name__ for t in build_val_transform(64, grayscale=True).transforms}
    assert "ToGray" not in {type(t).__name__ for t in build_val_transform(64).transforms}


def test_crops_per_image_multiplies_length(tmp_path):
    _make_pair(tmp_path, "1")
    _make_pair(tmp_path, "2")
    ds = RoadTileDataset(pair_deepglobe(tmp_path), build_train_transform(64), crops_per_image=4)
    assert len(ds) == 2 * 4
    # indices beyond the number of pairs still wrap to a valid item
    image, mask = ds[7]
    assert image.shape == (3, 64, 64) and mask.shape == (1, 64, 64)


def test_rotate_zoom_keeps_image_and_mask_aligned_without_black_corners():
    import albumentations as A

    mask = np.zeros((200, 200), np.uint8)
    mask[:, 90:110] = 1
    image = np.where(mask[..., None] > 0, 200, 100).astype(np.uint8).repeat(3, axis=2)
    warp = next(t for t in build_train_transform(128, rotate_zoom=True).transforms if isinstance(t, A.Affine))
    stream = A.Compose([warp, A.RandomCrop(128, 128)], seed=3)
    changed = 0
    for _ in range(20):
        out = stream(image=image, mask=mask)
        assert out["image"].min() >= 99                                  # mirrored, not filled with black
        assert ((out["image"][..., 0] > 150) == (out["mask"] > 0)).mean() > 0.98
        changed += len(np.unique(out["mask"], axis=0)) > 1               # no longer a straight vertical road
    assert 0 < changed < 20
    assert not any(isinstance(t, A.Affine) for t in build_train_transform(128).transforms)
