"""A6 step 3: fine-tune the released checkpoint on domain-matched pairs.

Starts from `a4-roadseg-v1` (never from scratch, per Tracker §2) and adapts it to the
Indian OSM pairs from `build_finetune_data.py` (`data/finetune/`) **without
forgetting DeepGlobe**. The first naive run (full-model fine-tune, small anchor)
adapted to India (+0.13 IoU) but regressed DeepGlobe (−0.07) — fine-tuning the
encoder on weak OSM labels corrupted its general features. So this harness:

- **freezes the encoder by default** (`encoder_lr_scale=0`), adapting only the
  decoder — preserving SegFormer's general road features;
- mixes a **large clean DeepGlobe anchor** with the oversampled Indian pairs;
- **validates on held-out DeepGlobe *and* Indian each epoch**, and saves the
  checkpoint that **maximises Indian IoU subject to not regressing DeepGlobe**
  (the actual release criterion) — so a saved `v2` is releasable by construction.

Reuses `RoadTileDataset` + occlusion aug, `ComboLoss`, and `train.train_one_epoch`.
Training is a GPU step; the orchestration + selection logic are CPU-tested.

Example (local 3070 Ti)::

    python -m src.pipeline.p1_segment.finetune \
        --init models/deepglobe_mit_b3_scse_512px_best.pt \
        --finetune-dir data/finetune --deepglobe-dir data/raw/deepglobe/train \
        --deepglobe-subset 2000 --epochs 12 --device cuda --out models/road_v2.pt
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import random
import re
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.pipeline.p1_segment.dataset import (
    RoadTileDataset,
    build_train_transform,
    pair_deepglobe,
)
from src.pipeline.p1_segment.losses import ComboLoss
from src.pipeline.p1_segment.model import (
    VALIDATION_INFERENCE_PROTOCOL,
    load_checkpoint,
    load_train_state,
    predict_large_prob,
    save_checkpoint,
)
from src.pipeline.p1_segment.train import train_one_epoch


@dataclasses.dataclass
class FineTuneConfig:
    init_checkpoint: str | Path          # the v1 checkpoint to start from
    finetune_dir: str | Path | None = None   # data/finetune (DeepGlobe-format Indian pairs)
    finetune_pairs: list | None = None   # explicit (sat,mask) pairs — overrides finetune_dir (A23: SpaceNet train split)
    extra_train_pairs: list | None = None    # A50: train-only pairs (Mumbai grid corpus) — never validated/selected on
    grayscale_p: float = 0.0             # A24: random desaturation for Cartosat-PAN robustness
    deepglobe_dir: str | Path | None = None   # mix in DeepGlobe to avoid forgetting
    deepglobe_subset: int = 2000         # clean DeepGlobe anchor size
    deepglobe_val: int = 40              # held-out DeepGlobe tiles (forget-check)
    out_path: str | Path = "models/road_v2.pt"
    image_size: int = 512
    batch_size: int = 2
    lr: float = 1.0e-4                   # decoder LR (encoder frozen by default)
    encoder_lr_scale: float = 0.0        # 0 = freeze encoder; >0 = discriminative
    epochs: int = 12
    finetune_oversample: int = 3
    crops_per_image: int = 1
    foreground_bias: float = 0.0         # P(road-containing crop); 0 = uniform
    occlusion: bool | str = True         # "heavy" = stronger occlusion aug (A8)
    cldice_weight: float = 0.1           # soft-clDice weight; 0 avoids its 8 GB skeletonize OOM (A12)
    sdt_bce_weight: float = 0.0          # A41 SDT-weighted BCE topology proxy; 0 = off
    rotate_zoom: bool = False            # A52: free rotation + 0.8-1.25x zoom before the crop
    edge_ignore_px: int = 0              # A52: loss skips pixels this close to a label edge; 0 = off
    num_workers: int = 0                 # DataLoader workers (0 = safe on low RAM, per A12)
    cosine: bool = False                 # A51: warm-up + cosine LR decay to 3% (False = constant LR)
    warmup_epochs: int = 0               # A51: linear warm-up length when cosine=True
    max_grad_norm: float = 0.0           # A51: >0 clips gradients (from-ImageNet runs)
    save_every_epoch: bool = False       # A51: also write <out>.epNN.pt for every DeepGlobe-keeping epoch
    extra_train_groups: dict | None = None   # A51: {city: pairs}, train-only, a fresh draw every epoch...
    extra_per_group: int = 0             # ...of this many pairs per city (smaller cities repeat), so
                                         # every city counts equally and the epoch size stays fixed
    val_fraction: float = 0.15
    deepglobe_iou_tolerance: float = 0.005   # max allowed DeepGlobe drop vs v1
    device: str = "cpu"
    seed: int = 2026
    resume: str | Path | None = None     # A19: resume from a rolling `.last` checkpoint
    selection_thresholds: tuple[float, ...] = (0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65)


def gather_pairs(cfg: FineTuneConfig) -> tuple[list, list, list]:
    """Build train/validation sets, keeping sibling SpaceNet tiles together."""
    rng = random.Random(cfg.seed)
    indian = list(cfg.finetune_pairs) if cfg.finetune_pairs is not None else pair_deepglobe(cfg.finetune_dir)
    if not indian:
        raise SystemExit(f"no DeepGlobe-format pairs in {cfg.finetune_dir} — run build_finetune_data first.")
    groups: dict[str, list] = {}
    for pair in indian:
        name = Path(pair[0]).name
        match = re.search(r"(chip\d+)", name)
        group = match.group(1) if match else Path(name).stem.removesuffix("_sat")
        groups.setdefault(group, []).append(pair)
    group_ids = sorted(groups)
    rng.shuffle(group_ids)
    n_val_groups = max(1, round(len(group_ids) * cfg.val_fraction))
    val_groups = set(group_ids[:n_val_groups])
    indian_val = [pair for group in group_ids if group in val_groups for pair in groups[group]]
    indian_train = [pair for group in group_ids if group not in val_groups for pair in groups[group]]
    train = indian_train * cfg.finetune_oversample + list(cfg.extra_train_pairs or [])

    deepglobe_val: list = []
    if cfg.deepglobe_dir:
        dg = pair_deepglobe(cfg.deepglobe_dir)
        rng.shuffle(dg)
        deepglobe_val = dg[: cfg.deepglobe_val]                      # held-out forget-check
        train += dg[cfg.deepglobe_val : cfg.deepglobe_val + cfg.deepglobe_subset]  # anchor (disjoint)
    rng.shuffle(train)
    return train, indian_val, deepglobe_val


def _build_optimizer(model: torch.nn.Module, cfg: FineTuneConfig) -> torch.optim.Optimizer:
    """Freeze the encoder (default) or give it a low discriminative LR."""
    enc = [p for n, p in model.named_parameters() if n.startswith("encoder.")]
    dec = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    groups = [{"params": dec, "lr": cfg.lr}]
    if cfg.encoder_lr_scale <= 0.0:
        for p in enc:
            p.requires_grad_(False)                                  # freeze
    else:
        groups.append({"params": enc, "lr": cfg.lr * cfg.encoder_lr_scale})
    return torch.optim.AdamW(groups, weight_decay=1.0e-4)


@functools.lru_cache(maxsize=2048)
def _read_val_pair_cached(sat_path: str, mask_path: str, sat_mtime: float, mask_mtime: float):
    """Decode a (sat RGB, gt-bool) val pair once and cache it (A28).

    The held-out val images are identical every epoch, yet ``_iou_on_pairs`` runs
    ~3× per epoch — this turns 3×epochs disk re-reads/pair into a single read.
    Keyed on ``(path, mtime)`` so tiles regenerated at the same path are re-read
    instead of served stale. It is bounded so a long-lived run cannot silently
    pin old arrays or grow memory without limit on a huge validation set.
    Callers must treat the returned arrays
    as read-only (they're shared)."""
    del sat_mtime, mask_mtime  # participate in the cache key only
    from src.pipeline.p1_segment.raster_io import imread_gray, imread_rgb

    return imread_rgb(sat_path), imread_gray(mask_path) > 127


def _read_val_pair(sat_path: str, mask_path: str):
    """mtime-aware wrapper around the cached reader (keeps the A28 call sites)."""
    import os

    return _read_val_pair_cached(
        sat_path, mask_path, os.path.getmtime(sat_path), os.path.getmtime(mask_path)
    )


@torch.no_grad()
def _iou_scores_on_pairs(model, pairs, tile_size, device, thr) -> list[float]:
    """Per-tile IoU from the Hann-blended probabilities used for calibration
    (DeepGlobe forget-check: the paired bootstrap needs per-tile scores)."""
    if not pairs:
        return []
    scores = []
    for sat_path, mask_path in pairs:
        img, gt = _read_val_pair(str(sat_path), str(mask_path))
        probability = predict_large_prob(model, img, tile_size=tile_size, device=device)
        pred = probability >= thr
        inter = np.logical_and(pred, gt).sum()
        union = np.logical_or(pred, gt).sum()
        scores.append(float(inter / max(union, 1)))
    return scores


def _iou_on_pairs(model, pairs, tile_size, device, thr, grayscale: bool = False) -> float:
    """Pooled Indian-validation IoU at one threshold (see ``_select_threshold``)."""
    return _select_threshold(model, pairs, tile_size, device, (thr,), grayscale)[1]


@torch.no_grad()
def _select_threshold(model, pairs, tile_size, device, thresholds,
                      grayscale: bool = False) -> tuple[float, float]:
    """Calibrate the candidate threshold on Indian validation in one inference pass.

    Pooled IoU (sum of intersections / sum of unions), so road-free validation tiles
    count through their false positives — a per-tile mean scores every road-free
    tile 0 whatever is predicted, which hides invented roads (A51)."""
    import cv2

    if not pairs:
        return float(thresholds[0]), float("nan")
    inter = np.zeros(len(thresholds), dtype=float)
    union = np.zeros(len(thresholds), dtype=float)
    for sat_path, mask_path in pairs:
        image, gt = _read_val_pair(str(sat_path), str(mask_path))
        if grayscale:
            image = cv2.cvtColor(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), cv2.COLOR_GRAY2RGB)
        probability = predict_large_prob(model, image, tile_size=tile_size, device=device)
        for index, threshold in enumerate(thresholds):
            pred = probability >= threshold
            inter[index] += np.logical_and(pred, gt).sum()
            union[index] += np.logical_or(pred, gt).sum()
    ious = inter / np.maximum(union, 1)
    best = int(np.argmax(ious))
    # Plain floats, not numpy float64 — these land in the .last.pt train_state,
    # which must stay weights_only=True-loadable (see model.py).
    return float(thresholds[best]), float(ious[best])


def _cosine_scheduler(optimizer, cfg: FineTuneConfig, steps_per_epoch: int, start_epoch: int = 1):
    """Per-batch linear warm-up then cosine decay to 3% (the v1 ImageNet recipe's shape).

    Bases are the configured decoder/encoder LRs, so a resumed run lands on the
    same point of the curve instead of restarting it."""
    import math

    steps = max(1, steps_per_epoch)
    total, warm = steps * cfg.epochs, steps * cfg.warmup_epochs

    def factor(step: int) -> float:
        if step < warm:
            return (step + 1) / warm
        phase = min(1.0, (step - warm) / max(1, total - warm))
        return 0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * phase))

    for group, base in zip(optimizer.param_groups, (cfg.lr, cfg.lr * cfg.encoder_lr_scale)):
        group["initial_lr"] = base
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor, last_epoch=(start_epoch - 1) * steps - 1)


class _PerGroupEpochSampler(torch.utils.data.Sampler):
    """Each epoch: every base index once, plus a fresh draw of ``per_group`` indices
    from each group's contiguous range (a group smaller than ``per_group`` is repeated
    whole, plus a random remainder), all shuffled together; with no groups, a plain
    shuffle. Each epoch's draw depends only on ``(seed, epoch)`` (``set_epoch``, as in
    ``DistributedSampler``), not on a generator the DataLoader also consumes, so a
    resumed run replays exactly the uninterrupted run's subsets and order."""

    def __init__(self, n_base: int, group_sizes: list[int], per_group: int, seed: int):
        self.n_base, self.group_sizes, self.per_group, self.seed = n_base, group_sizes, per_group, seed
        self.epoch = 1

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return self.n_base + self.per_group * len(self.group_sizes)

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed * 100_003 + self.epoch)
        picks, start = [torch.arange(self.n_base)], self.n_base
        for size in self.group_sizes:
            reps, rest = divmod(self.per_group, size)
            picks += [torch.arange(size) + start] * reps
            picks.append(torch.randperm(size, generator=generator)[:rest] + start)
            start += size
        order = torch.cat(picks)
        yield from order[torch.randperm(len(order), generator=generator)].tolist()


def _last_path(out_path: str | Path) -> Path:
    """Rolling full-state checkpoint path beside the best model (A19).

    ``models/road_v2.pt`` → ``models/road_v2.last.pt`` — the file ``--resume`` reads.
    """
    out = Path(out_path)
    return out.with_name(f"{out.stem}.last{out.suffix}")


def finetune(cfg: FineTuneConfig) -> dict:
    """Fine-tune from v1; save the checkpoint that best adapts to India while
    preserving DeepGlobe. Returns a summary dict.

    ``cfg.resume`` (A19) restarts from a rolling ``.last`` checkpoint — restoring
    the optimizer/scaler/epoch/best/history — instead of from ``init_checkpoint``
    at epoch 1, so an interrupted run continues rather than warm-restarting.
    """
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
    init_from = cfg.resume if cfg.resume else cfg.init_checkpoint
    model, meta = load_checkpoint(init_from, map_location=cfg.device)
    model = model.to(cfg.device)
    thr = float(meta.get("threshold", 0.5))

    train_pairs, indian_val, deepglobe_val = gather_pairs(cfg)
    if not deepglobe_val:
        raise ValueError(
            "DeepGlobe anchor/forget-check is required; provide deepglobe_dir "
            "instead of allowing the release gate to pass open")
    resume_state = load_train_state(cfg.resume, map_location=cfg.device) if cfg.resume else None
    if resume_state:  # keep the v1 anchor (keep_floor) fixed — model here is already fine-tuned
        if resume_state.get("validation_inference_protocol") != VALIDATION_INFERENCE_PROTOCOL:
            raise ValueError(
                "resume checkpoint uses an incompatible validation inference protocol; "
                "restart from init"
            )
        base_dg, base_ind = resume_state["v1_deepglobe"], resume_state["v1_indian"]
        if "v1_deepglobe_scores" not in resume_state:
            raise ValueError(
                "resume checkpoint predates the paired DeepGlobe gate; restart from init"
            )
        base_dg_scores = list(resume_state["v1_deepglobe_scores"])
    else:
        base_dg_scores = _iou_scores_on_pairs(
            model, deepglobe_val, cfg.image_size, cfg.device, thr
        )
        base_dg = float(np.mean(base_dg_scores))
        base_ind = _iou_on_pairs(model, indian_val, cfg.image_size, cfg.device, thr)
    frozen = cfg.encoder_lr_scale <= 0.0
    print(f"v1 baseline | DeepGlobe IoU {base_dg:.4f} | Indian IoU {base_ind:.4f} | "
          f"encoder {'FROZEN' if frozen else f'lr×{cfg.encoder_lr_scale}'} | "
          f"train {len(train_pairs)} (anchor incl.) | val dg {len(deepglobe_val)}/ind {len(indian_val)} | "
          f"inference {VALIDATION_INFERENCE_PROTOCOL}")

    loader_generator = torch.Generator()
    loader_generator.manual_seed(cfg.seed)
    if resume_state and resume_state.get("loader_rng_state") is not None:
        loader_generator.set_state(resume_state["loader_rng_state"].cpu())
    groups = [list(pairs) for pairs in (cfg.extra_train_groups or {}).values()]
    if groups and (cfg.extra_per_group <= 0 or not all(groups) or cfg.crops_per_image != 1):
        raise ValueError("extra_train_groups needs extra_per_group > 0, non-empty groups and crops_per_image=1")
    train_ds = RoadTileDataset(train_pairs + [pair for group in groups for pair in group],
                               build_train_transform(cfg.image_size, occlusion=cfg.occlusion,
                                                     grayscale_p=cfg.grayscale_p,
                                                     rotate_zoom=cfg.rotate_zoom),
                               crops_per_image=cfg.crops_per_image,
                               foreground_bias=cfg.foreground_bias)
    # Sampling (and per-city draws) comes from (seed, epoch) alone: a resume replays it exactly.
    sampler = _PerGroupEpochSampler(len(train_ds) - sum(len(g) for g in groups), [len(g) for g in groups],
                                    cfg.extra_per_group if groups else 0, cfg.seed)
    if groups:
        print(f"per-epoch draw: {cfg.extra_per_group} pairs from each of {len(groups)} groups "
              f"(sizes {[len(g) for g in groups]}) + {len(train_pairs)} base = {len(sampler)} per epoch")
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, sampler=sampler, drop_last=True,
                              num_workers=cfg.num_workers, generator=loader_generator,
                              persistent_workers=cfg.num_workers > 0,
                              pin_memory=cfg.device != "cpu")
    loss_fn = ComboLoss(bce_weight=0.4, dice_weight=0.4, lovasz_weight=0.2, cldice_weight=cfg.cldice_weight,
                       sdt_bce_weight=cfg.sdt_bce_weight, edge_ignore_px=cfg.edge_ignore_px)
    optimizer = _build_optimizer(model, cfg)
    scaler = torch.amp.GradScaler("cuda", enabled=(cfg.device != "cpu"))

    out = Path(cfg.out_path)
    last = _last_path(out)
    best_score, best_row, history, start_epoch = -1e9, None, [], 1
    if resume_state:  # A19: restore full training state and continue past the saved epoch
        optimizer.load_state_dict(resume_state["optimizer"])
        scaler.load_state_dict(resume_state["scaler"])
        best_score, best_row = resume_state["best_score"], resume_state["best_row"]
        history = list(resume_state["history"])
        torch.set_rng_state(resume_state["rng_state"].cpu())
        if resume_state.get("python_rng_state") is not None:
            py_state = resume_state["python_rng_state"]
            random.setstate((int(py_state[0]), tuple(py_state[1]), py_state[2]))
        if resume_state.get("numpy_rng_state") is not None:
            np_state = resume_state["numpy_rng_state"]
            np.random.set_state((
                np_state["name"],
                np.asarray(np_state["keys"], dtype=np.uint32),
                int(np_state["pos"]),
                int(np_state["has_gauss"]),
                float(np_state["cached_gaussian"]),
            ))
        if torch.cuda.is_available() and resume_state.get("cuda_rng_states") is not None:
            # map_location="cuda" moved these to the GPU; set_rng_state_all needs CPU ByteTensors.
            torch.cuda.set_rng_state_all([s.cpu() for s in resume_state["cuda_rng_states"]])
        start_epoch = resume_state["epoch"] + 1
        print(f"resumed from {cfg.resume} @ epoch {resume_state['epoch']} -> starting epoch {start_epoch}",
              flush=True)
    scheduler = _cosine_scheduler(optimizer, cfg, len(train_loader), start_epoch) if cfg.cosine else None
    if scheduler is not None and resume_state and resume_state.get("scheduler"):
        # The saved position, not epoch x batches: AMP-skipped steps do not advance the curve.
        scheduler.load_state_dict(resume_state["scheduler"])
    for epoch in range(start_epoch, cfg.epochs + 1):
        sampler.set_epoch(epoch)
        train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn, cfg.device, scaler,
                                     scheduler=scheduler, max_grad_norm=cfg.max_grad_norm)
        selected_thr, ind_iou = _select_threshold(
            model, indian_val, cfg.image_size, cfg.device, cfg.selection_thresholds
        )
        dg_scores = _iou_scores_on_pairs(
            model, deepglobe_val, cfg.image_size, cfg.device, selected_thr
        )
        dg_iou = float(np.mean(dg_scores))
        # A24: track the Cartosat-PAN (grayscale) gap on the Indian val each epoch.
        gray_iou = (_iou_on_pairs(model, indian_val, cfg.image_size, cfg.device, selected_thr, grayscale=True)
                    if cfg.grayscale_p > 0 else float("nan"))
        from src.pipeline.p1_segment.stats import paired_bootstrap_ci

        dg_ci = paired_bootstrap_ci(base_dg_scores, dg_scores, seed=cfg.seed + epoch)
        keeps_dg = dg_ci.ci_low >= -cfg.deepglobe_iou_tolerance
        score = ind_iou if keeps_dg else -1e9
        row = {"epoch": epoch, "train_loss": train_loss, "threshold": selected_thr,
               "indian_iou": ind_iou,
               "deepglobe_iou": dg_iou, "deepglobe_delta_ci_low": dg_ci.ci_low,
               "deepglobe_delta_ci_high": dg_ci.ci_high,
               "indian_gray_iou": gray_iou, "keeps_deepglobe": keeps_dg}
        history.append(row)
        gap = (f" | grey {gray_iou:.4f} ({(gray_iou-ind_iou)/(ind_iou or 1.0)*100:+.0f}%)"
               if cfg.grayscale_p > 0 else "")  # `or 1.0`: ind_iou can be 0.0 early — don't crash the run
        print(f"epoch {epoch:02d} | loss {train_loss:.4f} | Indian {ind_iou:.4f} @ {selected_thr:.2f} "
              f"(v1 {base_ind:.4f}) | DeepGlobe {dg_iou:.4f} (v1 {base_dg:.4f}){gap} | "
              f"DG delta CI [{dg_ci.ci_low:+.4f},{dg_ci.ci_high:+.4f}] | "
              f"{'KEEPS dg' if keeps_dg else 'regresses dg'}")
        epoch_meta = {
            **{k: meta.get(k) for k in ("encoder", "arch", "decoder_attention_type", "image_size")},
            "threshold": selected_thr,
            "finetuned_from": str(cfg.init_checkpoint), "encoder_frozen": frozen,
            "indian_val_iou": float(ind_iou), "deepglobe_val_iou": float(dg_iou),
            "indian_gray_val_iou": float(gray_iou),  # A24: Cartosat-PAN proxy
            "v1_indian_val_iou": float(base_ind), "v1_deepglobe_val_iou": float(base_dg),
            "deepglobe_delta_ci_low": dg_ci.ci_low,
            "deepglobe_delta_ci_high": dg_ci.ci_high,
            "validation_inference_protocol": VALIDATION_INFERENCE_PROTOCOL,
            "epoch": epoch,
        }
        if cfg.save_every_epoch and keeps_dg:  # A51: candidates for routing-APLS selection
            save_checkpoint(model, out.with_name(f"{out.stem}.ep{epoch:02d}{out.suffix}"), meta=epoch_meta)
        if score > best_score:
            best_score, best_row = score, row
            save_checkpoint(model, out, meta=epoch_meta)
            print(f"  saved new best -> {out} (Indian {ind_iou:.4f}, DeepGlobe {dg_iou:.4f})")
        # A19: rolling full-state checkpoint so a kill mid-run can --resume from here.
        save_checkpoint(model, last, meta={
            **{k: meta.get(k) for k in ("encoder", "arch", "decoder_attention_type", "image_size")},
            "threshold": selected_thr, "epoch": epoch,
            "validation_inference_protocol": VALIDATION_INFERENCE_PROTOCOL,
        }, train_state={
            "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(), "epoch": epoch,
            "best_score": best_score, "best_row": best_row, "history": history,
            "rng_state": torch.get_rng_state(), "v1_deepglobe": base_dg, "v1_indian": base_ind,
            "v1_deepglobe_scores": base_dg_scores,
            "validation_inference_protocol": VALIDATION_INFERENCE_PROTOCOL,
            "loader_rng_state": loader_generator.get_state(),
            "python_rng_state": list(random.getstate()),
            "numpy_rng_state": {
                "name": np.random.get_state()[0],
                "keys": np.random.get_state()[1].tolist(),
                "pos": int(np.random.get_state()[2]),
                "has_gauss": int(np.random.get_state()[3]),
                "cached_gaussian": float(np.random.get_state()[4]),
            },
            "cuda_rng_states": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
        })

    if best_row is None:
        print("\nNo epoch preserved DeepGlobe within tolerance — nothing saved. Loosen the "
              "anchor/epochs or raise --deepglobe-tol.")
    else:
        print(f"\nbest: epoch {best_row['epoch']} | Indian {best_row['indian_iou']:.4f} "
              f"(v1 {base_ind:.4f}, {best_row['indian_iou']-base_ind:+.4f}) | "
              f"DeepGlobe {best_row['deepglobe_iou']:.4f} (v1 {base_dg:.4f}, "
              f"{best_row['deepglobe_iou']-base_dg:+.4f}) -> {out}")
    # A51: an epoch can "win" while every epoch is worse than the starting checkpoint.
    beats_init = best_row is not None and best_row["indian_iou"] > base_ind
    if best_row is not None and not beats_init:
        print(f"WARNING: no epoch beat the starting checkpoint on Indian val ({base_ind:.4f}); "
              f"keep {cfg.init_checkpoint} as a candidate.")
    return {"best": best_row, "beats_init": beats_init,
            "v1_deepglobe": base_dg, "v1_indian": base_ind, "history": history,
            "n_train": len(train_pairs), "start_epoch": start_epoch, "resumed": bool(cfg.resume),
            "validation_inference_protocol": VALIDATION_INFERENCE_PROTOCOL}


def main() -> None:
    p = argparse.ArgumentParser(description="A6: fine-tune v1 on Indian pairs without forgetting DeepGlobe.")
    p.add_argument("--init", required=True, help="v1 checkpoint to start from")
    p.add_argument("--finetune-dir", default="data/finetune", help="DeepGlobe-format Indian pairs")
    p.add_argument("--deepglobe-dir", default=None, help="DeepGlobe train dir (anchor + forget-check)")
    p.add_argument("--deepglobe-subset", type=int, default=2000, help="clean DeepGlobe anchor size")
    p.add_argument("--deepglobe-val", type=int, default=40, help="held-out DeepGlobe tiles for the forget-check")
    p.add_argument("--out", default="models/road_v2.pt")
    p.add_argument("--image-size", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--lr", type=float, default=1.0e-4)
    p.add_argument("--encoder-lr-scale", type=float, default=0.0, help="0 = freeze encoder; >0 = discriminative")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--oversample", type=int, default=3)
    p.add_argument("--crops-per-image", type=int, default=1)
    p.add_argument("--foreground-bias", type=float, default=0.0,
                   help="probability a train crop must contain road pixels (0 = uniform)")
    p.add_argument("--occlusion", choices=["standard", "heavy", "none"], default="standard",
                   help="occlusion augmentation strength (A8: 'heavy')")
    p.add_argument("--deepglobe-tol", type=float, default=0.005, help="max allowed DeepGlobe IoU drop vs v1")
    p.add_argument("--selection-thresholds", type=float, nargs="+",
                   default=list(FineTuneConfig.selection_thresholds),
                   help="candidate thresholds calibrated on Indian validation each epoch")
    p.add_argument("--grayscale-p", type=float, default=0.0, help="A24: random desaturation for Cartosat-PAN robustness")
    p.add_argument("--cldice-weight", type=float, default=0.1, help="0 avoids the 8 GB clDice OOM (A12)")
    p.add_argument("--sdt-bce", type=float, default=0.0,
                   help="A41 SDT-weighted BCE topology proxy strength (w0); 0 = off")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--spacenet-corpus", default=None,
                   help="A23: SpaceNet dg_format dir — train on the NON-held-out chips (frozen A17 split)")
    p.add_argument("--extra-train-dirs", nargs="*", default=[],
                   help="A50: DeepGlobe-format dirs added to TRAINING only (e.g. data/raw/mumbai_grid/dg_format)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--resume", default=None,
                   help="A19: resume from a rolling `<out>.last.pt` checkpoint (restores optimizer/epoch/best)")
    args = p.parse_args()
    occlusion = {"standard": True, "heavy": "heavy", "none": False}[args.occlusion]

    extra_pairs = []
    for d in args.extra_train_dirs:            # a typo'd dir must not silently train without it
        found = pair_deepglobe(d)
        if not found:
            raise SystemExit(f"--extra-train-dirs {d}: no DeepGlobe-format pairs found")
        extra_pairs += found
    finetune_pairs, finetune_dir = None, args.finetune_dir
    if args.spacenet_corpus:  # A23 reproducible mode: SpaceNet train split, held-out reserved
        from src.pipeline.p1_segment.eval_spacenet import (
            DEFAULT_MANIFEST, chip_of, load_or_make_heldout, train_pairs)
        corpus = Path(args.spacenet_corpus)
        chips = sorted({chip_of(p.name) for p in corpus.glob("*_sat.jpg")})
        held = load_or_make_heldout(chips, DEFAULT_MANIFEST)
        finetune_pairs, finetune_dir = train_pairs(corpus, held), None
        print(f"A23 SpaceNet mode: {len(finetune_pairs)} train pairs (held-out {len(held)} chips reserved)", flush=True)

    finetune(FineTuneConfig(
        init_checkpoint=args.init, finetune_dir=finetune_dir, finetune_pairs=finetune_pairs,
        extra_train_pairs=extra_pairs,
        deepglobe_dir=args.deepglobe_dir, deepglobe_subset=args.deepglobe_subset,
        deepglobe_val=args.deepglobe_val, out_path=args.out,
        image_size=args.image_size, batch_size=args.batch_size, lr=args.lr,
        encoder_lr_scale=args.encoder_lr_scale, epochs=args.epochs, finetune_oversample=args.oversample,
        crops_per_image=args.crops_per_image, foreground_bias=args.foreground_bias,
        occlusion=occlusion, grayscale_p=args.grayscale_p,
        cldice_weight=args.cldice_weight, sdt_bce_weight=args.sdt_bce, num_workers=args.num_workers,
        deepglobe_iou_tolerance=args.deepglobe_tol, device=args.device, resume=args.resume,
        selection_thresholds=tuple(args.selection_thresholds),
    ))


if __name__ == "__main__":
    main()
