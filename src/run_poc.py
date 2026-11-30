#!/usr/bin/env python3
"""Day 16 Track A PoC: Targeted mining of small-person false negatives.

Strict anti-leakage architecture:
  Stage 0 (build_manifest): License filtering, SHA-256 & dHash audit -> data_manifest.csv
  Stage 1 (run_inference_all): Label-free model inference on CPU (cached in outputs/inference_cache.json)
  Stage 2a (analyze_dev): Dev-only slice recall & failure seed extraction (dev labels only)
  Stage 2b (select_pool_candidates): Strict label-free pool scoring & ranking (never touches pool labels)
  Stage 3 (evaluate_and_export): Post-lock verification against pool GT, ablations, charts & overlays
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import time
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image
import torch
from torchvision import models, ops, transforms
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_V2_Weights,
    SSDLite320_MobileNet_V3_Large_Weights,
    fasterrcnn_resnet50_fpn_v2,
    ssdlite320_mobilenet_v3_large,
)


ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATA_SOURCE = Path(
    "/Users/phatvo/Documents/lab AI/DAY10/K5-L23-DAY10-NHOMVINT023-Release/data_source"
)
CACHE_PATH = ROOT_DIR / "outputs" / "inference_cache.json"
SUMMARY_PATH = ROOT_DIR / "outputs" / "summary.json"
MANIFEST_PATH = ROOT_DIR / "data_manifest.csv"
SUBMISSION_PATH = ROOT_DIR / "submission.json"
EVIDENCE_DIR = ROOT_DIR / "evidence"
CHARTS_DIR = EVIDENCE_DIR / "charts"
OVERLAYS_DIR = EVIDENCE_DIR / "overlays"

# Protocol constants locked BEFORE reading pool labels
GROUP_ID = "NHOMVINT023"
SEED = 16
TOP_K = 20
CONF_THRESH_PRIMARY = 0.30
IOU_THRESH = 0.50
SMALL_HEIGHT_PX = 64.0
SAHI_CONF_THRESH = 0.25
TEACHER_CONF_THRESH = 0.25
UNC_MIN_CONF = 0.05
DIVERSITY_COS_THRESH = 0.92
DIVERSITY_DHASH_THRESH = 6
ACCESS_DATE = "2026-11-30"
RIGHTS_CHECKED_BY = "DinhThanhVinh"

# COCO license IDs: ND licenses (3, 6) are blocked because overlays/derivatives are redistributed
ALLOWED_LICENSE_IDS = {1, 2, 4, 5, 7, 8}
LICENSE_REFS = {
    1: "CC BY-NC-SA 2.0 (https://creativecommons.org/licenses/by-nc-sa/2.0/)",
    2: "CC BY-NC 2.0 (https://creativecommons.org/licenses/by-nc/2.0/)",
    3: "CC BY-NC-ND 2.0 (https://creativecommons.org/licenses/by-nc-nd/2.0/)",
    4: "CC BY 2.0 (https://creativecommons.org/licenses/by/2.0/)",
    5: "CC BY-SA 2.0 (https://creativecommons.org/licenses/by-sa/2.0/)",
    6: "CC BY-ND 2.0 (https://creativecommons.org/licenses/by-nd/2.0/)",
    7: "No known copyright restrictions (http://flickr.com/commons/usage/)",
    8: "United States Government Work (http://www.usa.gov/copyright.shtml)",
}

MANIFEST_COLUMNS = [
    "sample_id",
    "source_name",
    "source_url",
    "source_version",
    "source_item_id",
    "access_date",
    "license_ref",
    "rights_status",
    "approved_use",
    "rights_checked_on",
    "rights_checked_by",
    "share_allowed",
    "transformations",
    "checksum",
    "role",
    "group_id",
]


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_dhash64(path: Path) -> str:
    """8x8 horizontal-gradient difference hash encoded as 16-char hex."""
    with Image.open(path) as img:
        gray = img.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
        arr = np.asarray(gray, dtype=np.int16)
    bits = (arr[:, 1:] > arr[:, :-1]).flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return f"{val:016x}"


def dhash_hamming(h1: str, h2: str) -> int:
    return (int(h1, 16) ^ int(h2, 16)).bit_count()


def box_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between (M, 4) and (N, 4) xyxy boxes."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(0.0, boxes_a[:, 3] - boxes_a[:, 1])
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(0.0, boxes_b[:, 3] - boxes_b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / union, 0.0).astype(np.float32)


def greedy_match(
    gt_boxes: np.ndarray,
    pred_boxes: np.ndarray,
    pred_scores: np.ndarray,
    iou_thresh: float = IOU_THRESH,
) -> tuple[list[bool], list[bool]]:
    """Greedy 1-to-1 matching sorted by descending prediction confidence."""
    n_gt = len(gt_boxes)
    n_pred = len(pred_boxes)
    gt_matched = [False] * n_gt
    pred_matched = [False] * n_pred
    if n_gt == 0 or n_pred == 0:
        return gt_matched, pred_matched

    order = np.argsort(-pred_scores)
    iou_mat = box_iou_matrix(pred_boxes, gt_boxes)
    for pi in order:
        best_gi = -1
        best_iou = iou_thresh
        for gi in range(n_gt):
            if gt_matched[gi]:
                continue
            if iou_mat[pi, gi] >= best_iou:
                best_iou = float(iou_mat[pi, gi])
                best_gi = gi
        if best_gi >= 0:
            gt_matched[best_gi] = True
            pred_matched[int(pi)] = True
    return gt_matched, pred_matched


def load_instances_json(data_source: Path) -> dict[str, Any]:
    zip_path = data_source / "cache" / "annotations_trainval2017.zip"
    if zip_path.exists():
        with zipfile.ZipFile(zip_path) as zf:
            return json.loads(zf.read("annotations/instances_val2017.json"))
    raw_json = data_source / "annotations" / "instances_val2017.json"
    if raw_json.exists():
        return json.loads(raw_json.read_text(encoding="utf-8"))
    raise FileNotFoundError(
        f"Could not find COCO instances_val2017.json under {data_source}/cache or annotations."
    )


def ensure_image_local(img_path: Path, coco_url: str) -> None:
    if img_path.exists():
        return
    img_path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(coco_url, str(img_path))


def build_manifest(data_source: Path) -> tuple[list[dict[str, Any]], dict[int, Path]]:
    """Stage 0: Audit licenses, deduplicate, and write data_manifest.csv."""
    dev_meta = json.loads((data_source / "coco_panoptic250_calib" / "panoptic.json").read_text())
    pool_meta = json.loads((data_source / "coco_panoptic250" / "panoptic.json").read_text())
    inst = load_instances_json(data_source)
    inst_imgs = {im["id"]: im for im in inst["images"]}

    records: list[dict[str, Any]] = []
    image_paths: dict[int, Path] = {}
    seen_sha: dict[str, str] = {}
    dhash_map: dict[str, str] = {}

    split_specs = [
        ("dev", data_source / "coco_panoptic250_calib" / "images", dev_meta["images"]),
        ("pool", data_source / "coco_panoptic250" / "images", pool_meta["images"]),
    ]

    for split_role, img_dir, img_list in split_specs:
        for im in sorted(img_list, key=lambda x: x["id"]):
            cid = int(im["id"])
            inst_im = inst_imgs[cid]
            lic_id = int(inst_im["license"])
            assert lic_id == int(im["license"]), f"License mismatch for {cid}"
            item_str = f"{cid:012d}"
            sample_id = f"coco-{item_str}"
            img_path = img_dir / im["file_name"]
            ensure_image_local(img_path, im["coco_url"])
            sha = compute_sha256(img_path)

            if lic_id in ALLOWED_LICENSE_IDS:
                role = split_role
                rights_status = "allowed"
                approved_use = "lab"
                share_allowed = "yes"
                if sha in seen_sha:
                    raise RuntimeError(f"Exact duplicate detected: {sample_id} == {seen_sha[sha]}")
                seen_sha[sha] = sample_id
                dhash_map[sample_id] = compute_dhash64(img_path)
                image_paths[cid] = img_path
            else:
                role = "excluded"
                rights_status = "blocked"
                approved_use = "none"
                share_allowed = "no"

            records.append(
                {
                    "sample_id": sample_id,
                    "source_name": "COCO-2017-val",
                    "source_url": im["coco_url"],
                    "source_version": "val2017",
                    "source_item_id": item_str,
                    "access_date": ACCESS_DATE,
                    "license_ref": LICENSE_REFS[lic_id],
                    "rights_status": rights_status,
                    "approved_use": approved_use,
                    "rights_checked_on": ACCESS_DATE,
                    "rights_checked_by": RIGHTS_CHECKED_BY,
                    "share_allowed": share_allowed,
                    "transformations": "none",
                    "checksum": sha,
                    "role": role,
                    "group_id": f"coco-photo-{item_str}",
                    "_coco_id": cid,
                    "_license_id": lic_id,
                    "_flickr_url": im.get("flickr_url", ""),
                    "_width": int(im["width"]),
                    "_height": int(im["height"]),
                    "_dhash": dhash_map.get(sample_id, ""),
                }
            )

    # Check near-duplicates across all active (dev + pool) images
    active_ids = sorted(dhash_map.keys())
    near_dupes = []
    for i in range(len(active_ids)):
        for j in range(i + 1, len(active_ids)):
            dist = dhash_hamming(dhash_map[active_ids[i]], dhash_map[active_ids[j]])
            if dist <= DIVERSITY_DHASH_THRESH:
                near_dupes.append((active_ids[i], active_ids[j], dist))
    if near_dupes:
        raise RuntimeError(f"Unexpected near-duplicates across dev+pool: {near_dupes}")

    with MANIFEST_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for r in records:
            writer.writerow({k: r[k] for k in MANIFEST_COLUMNS})

    return records, image_paths


def extract_person_preds(
    output: dict[str, torch.Tensor], min_score: float
) -> list[dict[str, Any]]:
    boxes = output["boxes"].detach().cpu().numpy()
    labels = output["labels"].detach().cpu().numpy()
    scores = output["scores"].detach().cpu().numpy()
    res = []
    for box, lbl, sc in zip(boxes, labels, scores):
        if int(lbl) == 1 and float(sc) >= min_score:
            res.append(
                {
                    "box": [round(float(v), 2) for v in box.tolist()],
                    "score": round(float(sc), 5),
                }
            )
    return res


def run_sahi_2x2(
    img_tensor: torch.Tensor,
    ssd_model: torch.nn.Module,
    width: int,
    height: int,
) -> list[dict[str, Any]]:
    """2x2 overlapping tiles (20% overlap) fed into primary SSDlite320."""
    slice_w = max(64, int(round(width * 0.60)))
    slice_h = max(64, int(round(height * 0.60)))
    xs = [0, max(0, width - slice_w)]
    ys = [0, max(0, height - slice_h)]

    tile_boxes: list[list[float]] = []
    tile_scores: list[float] = []

    with torch.no_grad():
        for y0 in ys:
            for x0 in xs:
                x1 = min(width, x0 + slice_w)
                y1 = min(height, y0 + slice_h)
                crop = img_tensor[:, y0:y1, x0:x1]
                out = ssd_model([crop])[0]
                boxes = out["boxes"].detach().cpu().numpy()
                labels = out["labels"].detach().cpu().numpy()
                scores = out["scores"].detach().cpu().numpy()
                for b, lbl, sc in zip(boxes, labels, scores):
                    if int(lbl) == 1 and float(sc) >= SAHI_CONF_THRESH:
                        tile_boxes.append(
                            [
                                float(b[0] + x0),
                                float(b[1] + y0),
                                float(b[2] + x0),
                                float(b[3] + y0),
                            ]
                        )
                        tile_scores.append(float(sc))

    if not tile_boxes:
        return []
    tb_t = torch.tensor(tile_boxes, dtype=torch.float32)
    ts_t = torch.tensor(tile_scores, dtype=torch.float32)
    keep = ops.nms(tb_t, ts_t, iou_threshold=IOU_THRESH).tolist()
    return [
        {
            "box": [round(v, 2) for v in tile_boxes[idx]],
            "score": round(tile_scores[idx], 5),
        }
        for idx in keep
    ]


def run_inference_all(
    records: list[dict[str, Any]],
    image_paths: dict[int, Path],
    use_cache: bool = True,
) -> dict[str, Any]:
    """Stage 1: Label-free inference on CPU for all active (dev + pool) images."""
    active_recs = [r for r in records if r["role"] in ("dev", "pool")]
    active_sids = {r["sample_id"] for r in active_recs}

    if use_cache and CACHE_PATH.exists():
        cached = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        if active_sids.issubset(set(cached.get("images", {}).keys())):
            print(f"[Stage 1] Loaded cached model outputs for {len(active_recs)} images from {CACHE_PATH}")
            return cached

    print(f"[Stage 1] Running CPU inference on {len(active_recs)} active images (SSDlite320, SAHI-2x2, FasterRCNN-FPN-v2, ResNet18)...")
    t0 = time.time()
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 4)))

    ssd = ssdlite320_mobilenet_v3_large(
        weights=SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
    ).eval()
    fpn = fasterrcnn_resnet50_fpn_v2(
        weights=FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
    ).eval()
    res_weights = models.ResNet18_Weights.IMAGENET1K_V1
    res_tf = res_weights.transforms()
    resnet = models.resnet18(weights=res_weights).eval()
    resnet_backbone = torch.nn.Sequential(*list(resnet.children())[:-1]).eval()
    to_tensor = transforms.ToTensor()

    items_out: dict[str, Any] = {}
    with torch.no_grad():
        for idx, rec in enumerate(active_recs, start=1):
            sid = rec["sample_id"]
            cid = rec["_coco_id"]
            img_path = image_paths[cid]
            with Image.open(img_path) as pil_img:
                rgb = pil_img.convert("RGB")
                w, h = rgb.size
                img_t = to_tensor(rgb)
                res_in = res_tf(rgb).unsqueeze(0)

            ssd_out = ssd([img_t])[0]
            ssd_preds = extract_person_preds(ssd_out, UNC_MIN_CONF)
            sahi_preds = run_sahi_2x2(img_t, ssd, w, h)
            fpn_out = fpn([img_t])[0]
            fpn_preds = extract_person_preds(fpn_out, TEACHER_CONF_THRESH)

            feat = resnet_backbone(res_in).flatten().numpy()
            norm = float(np.linalg.norm(feat))
            if norm > 0:
                feat = feat / norm

            items_out[sid] = {
                "coco_id": cid,
                "width": w,
                "height": h,
                "ssd_person": ssd_preds,
                "sahi_person": sahi_preds,
                "fpn_person": fpn_preds,
                "resnet18_emb": [round(float(x), 6) for x in feat.tolist()],
            }

            if idx % 20 == 0 or idx == len(active_recs):
                elapsed = time.time() - t0
                print(f"  Processed {idx}/{len(active_recs)} images ({elapsed:.1f}s)")

    payload = {
        "schema": "day16-trackA-cache-v1",
        "models": {
            "primary_detector": "torchvision.ssdlite320_mobilenet_v3_large(COCO_V1)",
            "teacher_detector": "torchvision.fasterrcnn_resnet50_fpn_v2(COCO_V1)",
            "embedding": "torchvision.resnet18(IMAGENET1K_V1)",
        },
        "images": items_out,
    }
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(json.dumps(payload), encoding="utf-8")
    print(f"[Stage 1] Saved inference cache to {CACHE_PATH} ({time.time() - t0:.1f}s total)")
    return payload


def load_person_gt_for_ids(
    inst: dict[str, Any], target_coco_ids: set[int]
) -> dict[int, dict[str, list[list[float]]]]:
    """Load person GT ONLY for the explicitly requested image IDs (enforces split isolation)."""
    gt: dict[int, dict[str, list[list[float]]]] = {
        cid: {"non_crowd": [], "crowd": []} for cid in target_coco_ids
    }
    for ann in inst["annotations"]:
        cid = int(ann["image_id"])
        if cid not in target_coco_ids or int(ann["category_id"]) != 1:
            continue
        x, y, w, h = [float(v) for v in ann["bbox"]]
        box = [x, y, x + w, y + h]
        if int(ann.get("iscrowd", 0)) == 1:
            gt[cid]["crowd"].append(box)
        else:
            gt[cid]["non_crowd"].append(box)
    return gt


def evaluate_image_fn(
    gt_non_crowd: list[list[float]],
    ssd_preds: list[dict[str, Any]],
    small_height_px: float = SMALL_HEIGHT_PX,
) -> dict[str, Any]:
    """Evaluate primary detector against GT non-crowd person boxes."""
    prim = [p for p in ssd_preds if p["score"] >= CONF_THRESH_PRIMARY]
    gt_arr = np.array(gt_non_crowd, dtype=np.float32).reshape(-1, 4)
    pred_arr = np.array([p["box"] for p in prim], dtype=np.float32).reshape(-1, 4)
    pred_scores = np.array([p["score"] for p in prim], dtype=np.float32)

    gt_matched, _ = greedy_match(gt_arr, pred_arr, pred_scores, IOU_THRESH)
    small_indices = [
        i for i, b in enumerate(gt_non_crowd) if (b[3] - b[1]) < small_height_px
    ]
    missed_small_boxes = [
        gt_non_crowd[i] for i in small_indices if not gt_matched[i]
    ]
    matched_boxes = [gt_non_crowd[i] for i, m in enumerate(gt_matched) if m]
    missed_large_boxes = [
        gt_non_crowd[i]
        for i, m in enumerate(gt_matched)
        if not m and (gt_non_crowd[i][3] - gt_non_crowd[i][1]) >= small_height_px
    ]
    return {
        "n_gt_total": len(gt_non_crowd),
        "n_gt_matched": sum(1 for m in gt_matched if m),
        "n_gt_small": len(small_indices),
        "n_fn_small": len(missed_small_boxes),
        "has_small_fn": len(missed_small_boxes) > 0,
        "missed_small_boxes": missed_small_boxes,
        "matched_boxes": matched_boxes,
        "missed_large_boxes": missed_large_boxes,
        "gt_matched_flags": gt_matched,
    }


def compute_unlabeled_signals(
    item: dict[str, Any],
    dev_seed_embs: np.ndarray,
) -> dict[str, float]:
    """Compute all label-free mining signals for a single image (zero label access)."""
    ssd_all = item["ssd_person"]
    prim = [p for p in ssd_all if p["score"] >= CONF_THRESH_PRIMARY]
    prim_arr = np.array([p["box"] for p in prim], dtype=np.float32).reshape(-1, 4)

    # 1. ResNet18 embedding similarity to dev failure seeds
    emb = np.array(item["resnet18_emb"], dtype=np.float32)
    if len(dev_seed_embs) > 0:
        s_emb = float(np.max(dev_seed_embs @ emb))
    else:
        s_emb = 0.0

    # Helper: max confidence of unmatched small candidate boxes
    def max_unmatched_small_conf(cands: list[dict[str, Any]], max_conf_cap: float | None = None) -> float:
        best = 0.0
        for p in cands:
            sc = float(p["score"])
            if max_conf_cap is not None and sc >= max_conf_cap:
                continue
            bx = np.array([p["box"]], dtype=np.float32)
            bh = float(bx[0, 3] - bx[0, 1])
            if bh >= SMALL_HEIGHT_PX:
                continue
            if len(prim_arr) > 0:
                max_iou = float(np.max(box_iou_matrix(bx, prim_arr)))
                if max_iou >= IOU_THRESH:
                    continue
            if sc > best:
                best = sc
        return best

    # 2. Low-confidence small person uncertainty signal (0.05 <= conf < 0.30)
    raw_unc = max_unmatched_small_conf(ssd_all, max_conf_cap=CONF_THRESH_PRIMARY)
    s_unc = min(1.0, raw_unc / CONF_THRESH_PRIMARY) if raw_unc > 0 else 0.0

    # 3. SAHI 2x2 tiled SSDlite320 disagreement
    s_sahi = max_unmatched_small_conf(item["sahi_person"])

    # 4. Faster R-CNN FPN cross-model disagreement
    s_fpn = max_unmatched_small_conf(item["fpn_person"])

    # 5. Pre-committed Proposed Hybrid score
    s_hybrid = (
        0.50 * s_fpn
        + 0.25 * s_sahi
        + 0.15 * s_unc
        + 0.10 * max(0.0, s_emb)
    )

    return {
        "s_emb": round(s_emb, 6),
        "s_unc": round(s_unc, 6),
        "s_sahi": round(s_sahi, 6),
        "s_fpn": round(s_fpn, 6),
        "s_hybrid": round(s_hybrid, 6),
    }


def compute_ap_and_auroc(y_true: list[int], y_score: list[float]) -> tuple[float, float]:
    """Compute Average Precision (stepwise) and ROC-AUC using pure NumPy."""
    yt = np.asarray(y_true, dtype=np.int32)
    ys = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(yt == 1))
    n_neg = int(np.sum(yt == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.0, 0.5

    order = np.argsort(-ys, kind="mergesort")
    yt_sorted = yt[order]
    tp = np.cumsum(yt_sorted == 1)
    fp = np.cumsum(yt_sorted == 0)
    precision = tp / (tp + fp)
    ap = float(np.sum(precision[yt_sorted == 1]) / n_pos)

    # Mann-Whitney U for ROC-AUC with tie handling
    ranks = np.argsort(np.argsort(ys)) + 1.0
    # Average ranks for ties
    uniq_vals, inv, counts = np.unique(ys, return_inverse=True, return_counts=True)
    if np.any(counts > 1):
        avg_ranks = np.zeros_like(ranks)
        for idx_u in range(len(uniq_vals)):
            mask = inv == idx_u
            avg_ranks[mask] = np.mean(ranks[mask])
        ranks = avg_ranks
    sum_pos_ranks = float(np.sum(ranks[yt == 1]))
    auroc = (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return round(ap, 4), round(float(auroc), 4)


def analyze_dev(
    records: list[dict[str, Any]],
    inst: dict[str, Any],
    cache: dict[str, Any],
) -> tuple[list[str], np.ndarray, list[dict[str, Any]]]:
    """Stage 2a: Dev-set slice recall analysis & seed extraction (dev labels ONLY)."""
    dev_recs = [r for r in records if r["role"] == "dev"]
    dev_coco_ids = {r["_coco_id"] for r in dev_recs}
    dev_gt = load_person_gt_for_ids(inst, dev_coco_ids)

    buckets = [
        ("lt_32", "< 32 px", 0.0, 32.0),
        ("32_64", "32–64 px", 32.0, 64.0),
        ("64_128", "64–128 px", 64.0, 128.0),
        ("ge_128", ">= 128 px", 128.0, 1e9),
    ]
    bucket_counts = {b[0]: {"total": 0, "matched": 0, "missed": 0} for b in buckets}

    dev_seed_ids: list[str] = []
    dev_seed_embs: list[list[float]] = []
    dev_eval_rows: list[dict[str, Any]] = []

    for r in dev_recs:
        sid = r["sample_id"]
        cid = r["_coco_id"]
        gt_nc = dev_gt[cid]["non_crowd"]
        item = cache["images"][sid]
        ev = evaluate_image_fn(gt_nc, item["ssd_person"], SMALL_HEIGHT_PX)

        for box, matched in zip(gt_nc, ev["gt_matched_flags"]):
            bh = box[3] - box[1]
            for b_id, _, lo, hi in buckets:
                if lo <= bh < hi:
                    bucket_counts[b_id]["total"] += 1
                    if matched:
                        bucket_counts[b_id]["matched"] += 1
                    else:
                        bucket_counts[b_id]["missed"] += 1
                    break

        if ev["has_small_fn"]:
            dev_seed_ids.append(sid)
            dev_seed_embs.append(item["resnet18_emb"])

        dev_eval_rows.append({"sample_id": sid, "has_small_fn": int(ev["has_small_fn"])})

    slice_rows = []
    for b_id, label, _, _ in buckets:
        tot = bucket_counts[b_id]["total"]
        mat = bucket_counts[b_id]["matched"]
        mis = bucket_counts[b_id]["missed"]
        rec_pct = (mat / tot * 100.0) if tot > 0 else 0.0
        slice_rows.append(
            {
                "slice_id": b_id,
                "height_range": label,
                "gt_persons": tot,
                "matched": mat,
                "missed_fn": mis,
                "recall_pct": round(rec_pct, 2),
            }
        )

    # Also record combined <64px slice
    lt64_tot = bucket_counts["lt_32"]["total"] + bucket_counts["32_64"]["total"]
    lt64_mat = bucket_counts["lt_32"]["matched"] + bucket_counts["32_64"]["matched"]
    lt64_mis = bucket_counts["lt_32"]["missed"] + bucket_counts["32_64"]["missed"]
    slice_rows.append(
        {
            "slice_id": "target_lt_64",
            "height_range": "< 64 px (Target)",
            "gt_persons": lt64_tot,
            "matched": lt64_mat,
            "missed_fn": lt64_mis,
            "recall_pct": round((lt64_mat / lt64_tot * 100.0) if lt64_tot else 0.0, 2),
        }
    )

    slice_csv = EVIDENCE_DIR / "dev_slice_metrics.csv"
    with slice_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["slice_id", "height_range", "gt_persons", "matched", "missed_fn", "recall_pct"],
        )
        w.writeheader()
        w.writerows(slice_rows)

    seed_mat = np.array(dev_seed_embs, dtype=np.float32) if dev_seed_embs else np.zeros((0, 512), dtype=np.float32)

    # Dev-only leave-one-out sanity check of signals (never touches pool)
    dev_scores_by_sig = defaultdict(list)
    dev_y = [row["has_small_fn"] for row in dev_eval_rows]
    seed_idx_by_sid = {sid: idx for idx, sid in enumerate(dev_seed_ids)}
    for row in dev_eval_rows:
        sid = row["sample_id"]
        if sid in seed_idx_by_sid and len(seed_mat) > 1:
            mask = np.ones(len(seed_mat), dtype=bool)
            mask[seed_idx_by_sid[sid]] = False
            loo_seed_mat = seed_mat[mask]
        elif sid in seed_idx_by_sid:
            loo_seed_mat = np.zeros((0, 512), dtype=np.float32)
        else:
            loo_seed_mat = seed_mat
        sig = compute_unlabeled_signals(cache["images"][sid], loo_seed_mat)
        for k, v in sig.items():
            dev_scores_by_sig[k].append(v)

    print(f"[Stage 2a] Dev slice recall (N={len(dev_recs)} images, {len(dev_seed_ids)} small-person FN seeds):")
    for sr in slice_rows:
        print(f"  {sr['height_range']:18s}: {sr['matched']}/{sr['gt_persons']} ({sr['recall_pct']:.1f}%)")
    for k in ["s_emb", "s_unc", "s_sahi", "s_fpn", "s_hybrid"]:
        ap, auc = compute_ap_and_auroc(dev_y, dev_scores_by_sig[k])
        print(f"  Dev sanity {k:8s}: AP={ap:.3f}, AUROC={auc:.3f}")

    plot_dev_slices(slice_rows[:4], len(dev_recs), len(dev_seed_ids))
    return dev_seed_ids, seed_mat, slice_rows


def plot_dev_slices(
    buckets_rows: list[dict[str, Any]], n_dev_imgs: int, n_dev_seeds: int
) -> None:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.6, 4.4), dpi=180)
    labels = [f"{r['height_range']}\n(n={r['gt_persons']})" for r in buckets_rows]
    recalls = [r["recall_pct"] for r in buckets_rows]
    colors = ["#c0392b", "#d95f02", "#2b6cb0", "#1f4e79"]
    bars = ax.bar(labels, recalls, color=colors, width=0.56, edgecolor="#1a202c", linewidth=0.6)

    for bar, r in zip(bars, buckets_rows):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 2.2,
            f"{r['recall_pct']:.1f}%\n({r['matched']}/{r['gt_persons']})",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
            color="#1a202c",
        )

    ax.set_ylim(0, 114)
    ax.set_ylabel("Person Recall (%) @ IoU 0.50, conf >= 0.30", fontsize=10)
    ax.set_title(
        f"SSDlite320 Recall by Ground-Truth Person Height on Dev Set\n(N={n_dev_imgs} images, {n_dev_seeds} small-person FN seed images)",
        fontsize=10.5,
        fontweight="bold",
        pad=10,
    )
    ax.axvspan(-0.45, 1.45, color="#fdecea", alpha=0.55, zorder=0, label="Target failure slice (height < 64 px)")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", frameon=True, fontsize=9)
    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "dev_error_analysis.png")
    plt.close(fig)


def greedy_select_with_diversity(
    scored_ids: list[tuple[str, float]],
    cache_images: dict[str, Any],
    dhash_by_sid: dict[str, str],
    k: int,
    apply_diversity: bool,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Select top-K sample_ids; optionally skip near-duplicates (cos>=0.92 or dHash<=6)."""
    selected: list[str] = []
    selected_embs: list[np.ndarray] = []
    skipped_dupes: list[dict[str, Any]] = []

    for sid, sc in scored_ids:
        if len(selected) >= k:
            break
        emb = np.array(cache_images[sid]["resnet18_emb"], dtype=np.float32)
        if apply_diversity and selected:
            max_cos = max(float(np.dot(emb, prev)) for prev in selected_embs)
            min_dh = min(dhash_hamming(dhash_by_sid[sid], dhash_by_sid[p]) for p in selected)
            if max_cos >= DIVERSITY_COS_THRESH or min_dh <= DIVERSITY_DHASH_THRESH:
                skipped_dupes.append({"sample_id": sid, "score": sc, "max_cos": max_cos, "min_dhash": min_dh})
                continue
        selected.append(sid)
        selected_embs.append(emb)

    # Fallback fill if diversity filter left < k
    if len(selected) < k:
        for sid, _ in scored_ids:
            if sid not in selected:
                selected.append(sid)
                if len(selected) >= k:
                    break
    return selected, skipped_dupes


def select_pool_candidates(
    records: list[dict[str, Any]],
    cache: dict[str, Any],
    dev_seed_embs: np.ndarray,
) -> dict[str, Any]:
    """Stage 2b: Strict label-free scoring and selection on pool (zero GT access)."""
    pool_recs = sorted([r for r in records if r["role"] == "pool"], key=lambda x: x["sample_id"])
    pool_sids = [r["sample_id"] for r in pool_recs]
    dhash_by_sid = {r["sample_id"]: r["_dhash"] for r in pool_recs}

    # Compute unlabeled signals for every pool image
    signals_by_sid: dict[str, dict[str, float]] = {}
    for sid in pool_sids:
        signals_by_sid[sid] = compute_unlabeled_signals(cache["images"][sid], dev_seed_embs)

    # Baseline: uniform random sampling with seed=16
    rng = random.Random(SEED)
    baseline_k = rng.sample(pool_sids, TOP_K)

    # 100-seed random baselines for statistical power
    multi_seed_lists: dict[int, list[str]] = {
        s: random.Random(s).sample(pool_sids, TOP_K) for s in range(100)
    }

    # Define candidate ranking methods (all strictly label-free)
    def rank_by_expr(expr_fn) -> list[tuple[str, float]]:
        pairs = [(sid, float(expr_fn(signals_by_sid[sid]))) for sid in pool_sids]
        pairs.sort(key=lambda x: (-x[1], x[0]))
        return pairs

    method_specs = [
        ("M1_resnet18_emb_sim", "ResNet18 Seed Similarity", lambda s: s["s_emb"], False),
        ("M2_low_conf_small", "Low-Conf Small Person (SSDlite)", lambda s: s["s_unc"], False),
        ("M3_sahi_tiled", "SAHI 2x2 Tiled SSDlite", lambda s: s["s_sahi"], False),
        ("M4_fpn_disagreement", "FasterRCNN-FPN Disagreement", lambda s: s["s_fpn"], False),
        ("Ablation_no_FPN", "Hybrid without FPN", lambda s: 0.25 * s["s_sahi"] + 0.15 * s["s_unc"] + 0.10 * max(0.0, s["s_emb"]), True),
        ("Ablation_no_SAHI", "Hybrid without SAHI", lambda s: 0.50 * s["s_fpn"] + 0.15 * s["s_unc"] + 0.10 * max(0.0, s["s_emb"]), True),
        ("Ablation_no_Unc", "Hybrid without Low-Conf", lambda s: 0.50 * s["s_fpn"] + 0.25 * s["s_sahi"] + 0.10 * max(0.0, s["s_emb"]), True),
        ("Ablation_no_Emb", "Hybrid without EmbSim", lambda s: 0.50 * s["s_fpn"] + 0.25 * s["s_sahi"] + 0.15 * s["s_unc"], True),
        ("Ablation_no_Div", "Hybrid without Diversity Guard", lambda s: s["s_hybrid"], False),
        ("proposed", "Hybrid (FPN+SAHI+Unc+Emb) + Div", lambda s: s["s_hybrid"], True),
    ]

    ranked_methods: dict[str, list[str]] = {}
    full_rankings: dict[str, list[tuple[str, float]]] = {}
    diversity_skips: dict[str, list[dict[str, Any]]] = {}

    for m_id, _, fn, use_div in method_specs:
        ranked_all = rank_by_expr(fn)
        full_rankings[m_id] = ranked_all
        top_30, skips = greedy_select_with_diversity(
            ranked_all, cache["images"], dhash_by_sid, k=30, apply_diversity=use_div
        )
        ranked_methods[m_id] = top_30
        diversity_skips[m_id] = skips

    # Also compute full ranking for baseline random permutation (for precision@K up to K=40)
    baseline_full = list(pool_sids)
    random.Random(SEED).shuffle(baseline_full)
    # Note: random.sample(pool, 20) vs shuffle first 20 are different RNG draws; keep exact baseline_k for K=20!

    return {
        "pool_sids": pool_sids,
        "signals_by_sid": signals_by_sid,
        "baseline_k": baseline_k,
        "multi_seed_lists": multi_seed_lists,
        "ranked_methods": ranked_methods,
        "full_rankings": full_rankings,
        "diversity_skips": diversity_skips,
    }


def evaluate_and_export(
    records: list[dict[str, Any]],
    image_paths: dict[int, Path],
    inst: dict[str, Any],
    cache: dict[str, Any],
    dev_seed_ids: list[str],
    dev_slice_rows: list[dict[str, Any]],
    selection_pkg: dict[str, Any],
    skip_visuals: bool = False,
) -> dict[str, Any]:
    """Stage 3: Post-lock verification against pool GT + CSV/chart/overlay exports."""
    rec_by_sid = {r["sample_id"]: r for r in records}
    pool_recs = [r for r in records if r["role"] == "pool"]
    pool_coco_ids = {r["_coco_id"] for r in pool_recs}

    # ONLY NOW load pool ground-truth annotations
    pool_gt = load_person_gt_for_ids(inst, pool_coco_ids)

    pool_eval: dict[str, dict[str, Any]] = {}
    pool_eval_32: dict[str, bool] = {}
    for r in pool_recs:
        sid = r["sample_id"]
        cid = r["_coco_id"]
        item = cache["images"][sid]
        gt_nc = pool_gt[cid]["non_crowd"]
        pool_eval[sid] = evaluate_image_fn(gt_nc, item["ssd_person"], SMALL_HEIGHT_PX)
        pool_eval_32[sid] = evaluate_image_fn(gt_nc, item["ssd_person"], 32.0)["has_small_fn"]

    pool_sids = selection_pkg["pool_sids"]
    total_pool = len(pool_sids)
    total_pool_fn = sum(1 for sid in pool_sids if pool_eval[sid]["has_small_fn"])
    total_pool_fn_32 = sum(1 for sid in pool_sids if pool_eval_32[sid])

    # Verify baseline (seed=16) and proposed (K=20)
    baseline_k = selection_pkg["baseline_k"]
    proposed_k = selection_pkg["ranked_methods"]["proposed"][:TOP_K]
    signals_by_sid = selection_pkg["signals_by_sid"]

    # Cross-split max cosine similarity audit (dev vs pool)
    dev_embs = np.array(
        [cache["images"][r["sample_id"]]["resnet18_emb"] for r in records if r["role"] == "dev"],
        dtype=np.float32,
    )
    pool_embs = np.array(
        [cache["images"][sid]["resnet18_emb"] for sid in pool_sids],
        dtype=np.float32,
    )
    max_cross_split_cos = float(np.max(dev_embs @ pool_embs.T))

    # Render annotated overlays first so selected.csv can link directly to them
    overlay_records: list[dict[str, Any]] = []
    if not skip_visuals:
        overlay_records = render_overlays(
            baseline_k=baseline_k,
            proposed_k=proposed_k,
            pool_sids=pool_sids,
            pool_eval=pool_eval,
            signals_by_sid=signals_by_sid,
            rec_by_sid=rec_by_sid,
            image_paths=image_paths,
            cache=cache,
        )
    overlay_ref_by_sid: dict[str, str] = {ov["sample_id"]: ov["file"] for ov in overlay_records}
    if skip_visuals and OVERLAYS_DIR.exists():
        for png in sorted(OVERLAYS_DIR.glob("*.png")):
            for sid in set(baseline_k) | set(proposed_k):
                if sid in png.name:
                    overlay_ref_by_sid[sid] = f"evidence/overlays/{png.name}"

    # Write evidence/selected.csv (exact template schema)
    selected_csv = EVIDENCE_DIR / "selected.csv"
    selected_rows_out = []
    details_rows_out = []

    for method_name, sid_list in [("baseline", baseline_k), ("proposed", proposed_k)]:
        for rank, sid in enumerate(sid_list, start=1):
            ev = pool_eval[sid]
            sig = signals_by_sid[sid]
            verified_str = "true" if ev["has_small_fn"] else "false"
            ref_path = overlay_ref_by_sid.get(sid, "evidence/verification_details.csv")
            selected_rows_out.append(
                {
                    "method": method_name,
                    "rank": rank,
                    "sample_id": sid,
                    "verified": verified_str,
                    "reference": ref_path,
                }
            )
            heights_missed = [round(b[3] - b[1], 1) for b in ev["missed_small_boxes"]]
            details_rows_out.append(
                {
                    "method": method_name,
                    "rank": rank,
                    "sample_id": sid,
                    "coco_id": rec_by_sid[sid]["source_item_id"],
                    "license_ref": rec_by_sid[sid]["license_ref"],
                    "verified": verified_str,
                    "n_gt_person": ev["n_gt_total"],
                    "n_gt_small_lt64": ev["n_gt_small"],
                    "n_fn_small_lt64": ev["n_fn_small"],
                    "missed_small_heights_px": "|".join(str(h) for h in heights_missed) if heights_missed else "",
                    "s_hybrid": sig["s_hybrid"],
                    "s_fpn": sig["s_fpn"],
                    "s_sahi": sig["s_sahi"],
                    "s_unc": sig["s_unc"],
                    "s_emb": sig["s_emb"],
                }
            )

    with selected_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["method", "rank", "sample_id", "verified", "reference"])
        w.writeheader()
        w.writerows(selected_rows_out)

    details_csv = EVIDENCE_DIR / "verification_details.csv"
    with details_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(details_rows_out[0].keys()))
        w.writeheader()
        w.writerows(details_rows_out)

    # Multi-seed baseline evaluation (seeds 0..99)
    seed_rows = []
    seed_hits_20 = []
    for s, s_list in selection_pkg["multi_seed_lists"].items():
        hits = sum(1 for sid in s_list if pool_eval[sid]["has_small_fn"])
        seed_hits_20.append(hits)
        seed_rows.append(
            {
                "seed": s,
                "k": TOP_K,
                "hits": hits,
                "precision_pct": round(hits / TOP_K * 100.0, 2),
                "is_primary_baseline": "true" if s == SEED else "false",
            }
        )
    with (EVIDENCE_DIR / "multi_seed_baseline.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["seed", "k", "hits", "precision_pct", "is_primary_baseline"])
        w.writeheader()
        w.writerows(seed_rows)

    base_hits = sum(1 for sid in baseline_k if pool_eval[sid]["has_small_fn"])
    prop_hits = sum(1 for sid in proposed_k if pool_eval[sid]["has_small_fn"])
    base_pct = base_hits / TOP_K * 100.0
    prop_pct = prop_hits / TOP_K * 100.0
    diff_pp = prop_pct - base_pct
    lift = (prop_pct / base_pct) if base_pct > 0 else None

    # Exact Monte Carlo / permutation p-value over 100 random seeds & hypergeometric
    p_mc = sum(1 for h in seed_hits_20 if h >= prop_hits) / len(seed_hits_20)
    # Exact hypergeometric p-value P(X >= prop_hits) for drawing TOP_K from total_pool with total_pool_fn successes
    hyper_p = sum(
        math.comb(total_pool_fn, x) * math.comb(total_pool - total_pool_fn, TOP_K - x)
        for x in range(prop_hits, min(TOP_K, total_pool_fn) + 1)
    ) / math.comb(total_pool, TOP_K)

    # Ablation & Multi-Method table (+15 bonus)
    y_pool = [1 if pool_eval[sid]["has_small_fn"] else 0 for sid in pool_sids]
    ablation_rows = []

    # Baseline row
    ablation_rows.append(
        {
            "method_id": "baseline_seed16",
            "method_name": "Random Baseline (seed=16)",
            "hit_at_10": sum(1 for sid in baseline_k[:10] if pool_eval[sid]["has_small_fn"]),
            "prec_at_10_pct": round(sum(1 for sid in baseline_k[:10] if pool_eval[sid]["has_small_fn"]) / 10 * 100, 1),
            "hit_at_15": sum(1 for sid in baseline_k[:15] if pool_eval[sid]["has_small_fn"]),
            "prec_at_15_pct": round(sum(1 for sid in baseline_k[:15] if pool_eval[sid]["has_small_fn"]) / 15 * 100, 1),
            "hit_at_20": base_hits,
            "prec_at_20_pct": round(base_pct, 1),
            "hit_at_30": "",
            "prec_at_30_pct": "",
            "pool_ap": round(total_pool_fn / total_pool, 4),
            "pool_auroc": 0.5000,
            "diversity_skipped": 0,
        }
    )

    method_labels = {
        "M1_resnet18_emb_sim": ("ResNet18 Seed Embedding Sim", "s_emb"),
        "M2_low_conf_small": ("Low-Conf Small Person (SSDlite)", "s_unc"),
        "M3_sahi_tiled": ("SAHI 2x2 Tiled SSDlite", "s_sahi"),
        "M4_fpn_disagreement": ("FasterRCNN-FPN Disagreement", "s_fpn"),
        "Ablation_no_FPN": ("Ablation: Hybrid - FPN", None),
        "Ablation_no_SAHI": ("Ablation: Hybrid - SAHI", None),
        "Ablation_no_Unc": ("Ablation: Hybrid - LowConf", None),
        "Ablation_no_Emb": ("Ablation: Hybrid - EmbSim", None),
        "Ablation_no_Div": ("Ablation: Hybrid - DivGuard", "s_hybrid"),
        "proposed": ("Proposed: Hybrid + DivGuard", "s_hybrid"),
    }

    for m_id, (m_label, _) in method_labels.items():
        top30 = selection_pkg["ranked_methods"][m_id]
        ranked_all = selection_pkg["full_rankings"][m_id]
        score_map = dict(ranked_all)
        scores_pool = [score_map[sid] for sid in pool_sids]
        ap, auroc = compute_ap_and_auroc(y_pool, scores_pool)

        h10 = sum(1 for sid in top30[:10] if pool_eval[sid]["has_small_fn"])
        h15 = sum(1 for sid in top30[:15] if pool_eval[sid]["has_small_fn"])
        h20 = sum(1 for sid in top30[:20] if pool_eval[sid]["has_small_fn"])
        h30 = sum(1 for sid in top30[:30] if pool_eval[sid]["has_small_fn"])
        ablation_rows.append(
            {
                "method_id": m_id,
                "method_name": m_label,
                "hit_at_10": h10,
                "prec_at_10_pct": round(h10 / 10 * 100, 1),
                "hit_at_15": h15,
                "prec_at_15_pct": round(h15 / 15 * 100, 1),
                "hit_at_20": h20,
                "prec_at_20_pct": round(h20 / 20 * 100, 1),
                "hit_at_30": h30,
                "prec_at_30_pct": round(h30 / 30 * 100, 1),
                "pool_ap": ap,
                "pool_auroc": auroc,
                "diversity_skipped": len(selection_pkg["diversity_skips"][m_id]),
            }
        )

    with (EVIDENCE_DIR / "ablation_methods.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ablation_rows[0].keys()))
        w.writeheader()
        w.writerows(ablation_rows)

    # Sensitivity check at h < 32 px
    base_hits_32 = sum(1 for sid in baseline_k if pool_eval_32[sid])
    prop_hits_32 = sum(1 for sid in proposed_k if pool_eval_32[sid])

    # Render method comparison chart
    if not skip_visuals:
        plot_method_comparison(
            ablation_rows,
            seed_hits_20,
            selection_pkg["ranked_methods"],
            pool_eval,
            total_pool_fn / total_pool * 100.0,
        )

    # Update submission.json
    submission_obj = {
        "schema": "day16-codex-v1",
        "group_id": GROUP_ID,
        "track": "A",
        "status": "completed",
        "protocol": {
            "pool": "COCO-2017-val-nonND-169 (reused from Day10 coco250, excluded 81 ND images)",
            "evaluation_unit": "image",
            "baseline": {
                "name": "Random sampling (seed=16)",
                "seed": SEED,
            },
            "proposed": {
                "name": "Hybrid Cross-Model + SAHI-2x2 + LowConf + ResNet18-Emb + DiversityGuard",
                "seed": None,
            },
            "split_rule": "Tách tập dev (31 ảnh non-ND từ coco250_calib) khỏi kho pool (169 ảnh non-ND từ coco250). Kiểm tra 0 trùng SHA-256 và 0 gần trùng dHash.",
            "verification_rule": "Chốt top K=20 cho baseline và proposed trước khi đọc instances_val2017.json. Khớp 1-1 SSDlite320 (conf>=0.30, IoU>=0.50) với nhãn person non-crowd.",
            "k": TOP_K,
            "target_failure": "Ảnh có ít nhất một nhãn person (iscrowd=0) chiều cao < 64 px (<32 px ở đầu vào 320x320) mà SSDlite320_MobileNetV3_Large (conf>=0.30, IoU>=0.50) bỏ sót.",
        },
    }
    SUBMISSION_PATH.write_text(json.dumps(submission_obj, indent=2, ensure_ascii=False), encoding="utf-8")

    summary = {
        "manifest_counts": {
            "total": len(records),
            "dev": sum(1 for r in records if r["role"] == "dev"),
            "pool": total_pool,
            "excluded": sum(1 for r in records if r["role"] == "excluded"),
        },
        "max_cross_split_cosine": round(max_cross_split_cos, 4),
        "dev_seed_count": len(dev_seed_ids),
        "dev_seed_ids": dev_seed_ids,
        "dev_slice_metrics": dev_slice_rows,
        "pool_prevalence_lt64": {
            "count": total_pool_fn,
            "total": total_pool,
            "pct": round(total_pool_fn / total_pool * 100.0, 2),
        },
        "pool_prevalence_lt32": {
            "count": total_pool_fn_32,
            "total": total_pool,
            "pct": round(total_pool_fn_32 / total_pool * 100.0, 2),
        },
        "primary_k20": {
            "baseline_hits": base_hits,
            "baseline_pct": round(base_pct, 2),
            "proposed_hits": prop_hits,
            "proposed_pct": round(prop_pct, 2),
            "delta_pp": round(diff_pp, 2),
            "lift": round(lift, 3) if lift is not None else None,
            "overlap_samples": sorted(set(baseline_k) & set(proposed_k)),
        },
        "sensitivity_lt32_k20": {
            "baseline_hits": base_hits_32,
            "baseline_pct": round(base_hits_32 / TOP_K * 100.0, 2),
            "proposed_hits": prop_hits_32,
            "proposed_pct": round(prop_hits_32 / TOP_K * 100.0, 2),
            "delta_pp": round((prop_hits_32 - base_hits_32) / TOP_K * 100.0, 2),
        },
        "multi_seed_baseline_100": {
            "mean_hits": round(float(np.mean(seed_hits_20)), 2),
            "std_hits": round(float(np.std(seed_hits_20)), 2),
            "mean_pct": round(float(np.mean(seed_hits_20)) / TOP_K * 100.0, 2),
            "min_hits": int(min(seed_hits_20)),
            "max_hits": int(max(seed_hits_20)),
            "mc_p_value": round(p_mc, 4),
            "hypergeom_p_value": float(f"{hyper_p:.3e}"),
        },
        "diversity_skips_proposed": selection_pkg["diversity_skips"]["proposed"],
        "ablation_rows": ablation_rows,
        "overlays": overlay_records,
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def plot_method_comparison(
    ablation_rows: list[dict[str, Any]],
    seed_hits_20: list[int],
    ranked_methods: dict[str, list[str]],
    pool_eval: dict[str, dict[str, Any]],
    prevalence_pct: float,
) -> None:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=180)

    # Panel 1: Precision@20 bar chart
    show_ids = [
        "baseline_seed16",
        "M1_resnet18_emb_sim",
        "M2_low_conf_small",
        "M3_sahi_tiled",
        "M4_fpn_disagreement",
        "proposed",
    ]
    short_names = [
        "Baseline\n(seed=16)",
        "M1:\nEmb Sim",
        "M2:\nLow-Conf",
        "M3:\nSAHI 2x2",
        "M4:\nFPN Disagr.",
        "Proposed:\nHybrid+Div",
    ]
    row_by_id = {r["method_id"]: r for r in ablation_rows}
    vals = [row_by_id[m]["prec_at_20_pct"] for m in show_ids]
    hits = [row_by_id[m]["hit_at_20"] for m in show_ids]
    colors = ["#718096", "#4a90d9", "#63b3ed", "#2b6cb0", "#2f855a", "#1b5e20"]

    bars = ax1.bar(short_names, vals, color=colors, width=0.58, edgecolor="#1a202c", linewidth=0.6)
    mean_100 = float(np.mean(seed_hits_20)) / TOP_K * 100.0
    ax1.axhline(mean_100, color="#c0392b", linestyle="--", linewidth=1.3, label=f"100-seed random mean ({mean_100:.1f}%)")
    for bar, pct, h in zip(bars, vals, hits):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 1.8,
            f"{pct:.0f}%\n({h}/20)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Mining Precision@20 (%)", fontsize=10)
    ax1.set_title("Small-Person FN Yield @ K=20 (Pool N=169)", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", fontsize=8.5)

    # Panel 2: Precision@K curve K=5..30
    ks = [5, 10, 15, 20, 25, 30]
    curve_specs = [
        ("proposed", "Proposed (Hybrid+Div)", "#1b5e20", "-o", 2.4),
        ("M4_fpn_disagreement", "M4: FPN Disagreement", "#2f855a", "--s", 1.8),
        ("M3_sahi_tiled", "M3: SAHI 2x2 SSDlite", "#2b6cb0", "-.^", 1.8),
        ("M2_low_conf_small", "M2: Low-Conf Small", "#63b3ed", ":d", 1.6),
        ("M1_resnet18_emb_sim", "M1: ResNet18 Emb Sim", "#4a90d9", ":v", 1.6),
    ]
    for m_id, label, col, fmt, lw in curve_specs:
        sids = ranked_methods[m_id]
        precs = [
            sum(1 for sid in sids[:k] if pool_eval[sid]["has_small_fn"]) / k * 100.0
            for k in ks
        ]
        ax2.plot(ks, precs, fmt, color=col, linewidth=lw, markersize=5.5, label=label)

    ax2.axhline(prevalence_pct, color="#c0392b", linestyle="--", linewidth=1.3, label=f"Pool prevalence ({prevalence_pct:.1f}%)")
    ax2.set_ylim(0, 108)
    ax2.set_xticks(ks)
    ax2.set_xlabel("Selection Budget K (images)", fontsize=10)
    ax2.set_ylabel("Precision@K (%)", fontsize=10)
    ax2.set_title("Precision@K Across Collection Budgets", fontsize=11, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="lower left", fontsize=8.2, frameon=True)

    fig.tight_layout()
    fig.savefig(CHARTS_DIR / "method_comparison.png")
    plt.close(fig)


def draw_single_overlay(
    out_path: Path,
    img_path: Path,
    title: str,
    subtitle: str,
    ev: dict[str, Any],
    ssd_preds: list[dict[str, Any]],
    fpn_preds: list[dict[str, Any]],
) -> None:
    with Image.open(img_path) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        arr = np.asarray(rgb)

    fig_w = 9.2
    fig_h = max(5.4, min(7.8, fig_w * h / w + 1.45))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=160)
    ax.imshow(arr)

    # Matched GT persons (cyan)
    for b in ev["matched_boxes"]:
        rect = patches.Rectangle(
            (b[0], b[1]), b[2] - b[0], b[3] - b[1],
            linewidth=1.6, edgecolor="#00bcd4", facecolor="none", linestyle="-",
        )
        ax.add_patch(rect)

    # Missed small GT persons (target FN - bright red dashed)
    for b in ev["missed_small_boxes"]:
        bh = b[3] - b[1]
        rect = patches.Rectangle(
            (b[0], b[1]), b[2] - b[0], b[3] - b[1],
            linewidth=2.4, edgecolor="#ff1744", facecolor="none", linestyle="--",
        )
        ax.add_patch(rect)
        ax.text(
            b[0], max(12, b[1] - 4),
            f"FN small (h={bh:.0f}px)",
            color="white", fontsize=8, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#d50000", edgecolor="none", alpha=0.88),
        )

    # SSDlite320 primary predictions >= 0.30 (blue)
    for p in ssd_preds:
        if p["score"] < CONF_THRESH_PRIMARY:
            continue
        b = p["box"]
        rect = patches.Rectangle(
            (b[0], b[1]), b[2] - b[0], b[3] - b[1],
            linewidth=1.5, edgecolor="#2979ff", facecolor="none", linestyle="-",
        )
        ax.add_patch(rect)
        ax.text(
            b[0], min(h - 6, b[3] + 10),
            f"SSD {p['score']:.2f}",
            color="white", fontsize=7.2,
            bbox=dict(boxstyle="round,pad=0.15", facecolor="#1565c0", edgecolor="none", alpha=0.82),
        )

    # Unmatched FPN small proposals (bright green dotted)
    prim_arr = np.array([p["box"] for p in ssd_preds if p["score"] >= CONF_THRESH_PRIMARY], dtype=np.float32).reshape(-1, 4)
    for p in fpn_preds:
        b = p["box"]
        if (b[3] - b[1]) >= SMALL_HEIGHT_PX:
            continue
        bx = np.array([b], dtype=np.float32)
        if len(prim_arr) > 0 and float(np.max(box_iou_matrix(bx, prim_arr))) >= IOU_THRESH:
            continue
        rect = patches.Rectangle(
            (b[0], b[1]), b[2] - b[0], b[3] - b[1],
            linewidth=1.9, edgecolor="#00e676", facecolor="none", linestyle=":",
        )
        ax.add_patch(rect)
        ax.text(
            b[2], max(12, b[1] + 10),
            f"FPN {p['score']:.2f}",
            color="#003300", fontsize=7.2, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="#69f0ae", edgecolor="none", alpha=0.88),
        )

    # Legend handles
    legend_items = [
        patches.Patch(edgecolor="#ff1744", facecolor="none", linestyle="--", linewidth=2.0, label="GT Missed Small Person (h<64px)"),
        patches.Patch(edgecolor="#00bcd4", facecolor="none", linestyle="-", linewidth=1.6, label="GT Matched Person"),
        patches.Patch(edgecolor="#2979ff", facecolor="none", linestyle="-", linewidth=1.5, label="SSDlite320 Pred (>=0.30)"),
        patches.Patch(edgecolor="#00e676", facecolor="none", linestyle=":", linewidth=1.9, label="Teacher FPN Small Proposal"),
    ]
    ax.legend(handles=legend_items, loc="upper right", fontsize=7.5, framealpha=0.88)
    ax.set_title(title, fontsize=9.6, fontweight="bold", pad=8)
    ax.axis("off")
    fig.text(0.5, 0.012, subtitle, ha="center", va="bottom", fontsize=7.4, color="#333333", linespacing=1.35)
    fig.tight_layout(rect=[0.01, 0.065, 0.99, 0.99])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def render_overlays(
    baseline_k: list[str],
    proposed_k: list[str],
    pool_sids: list[str],
    pool_eval: dict[str, dict[str, Any]],
    signals_by_sid: dict[str, dict[str, float]],
    rec_by_sid: dict[str, dict[str, Any]],
    image_paths: dict[int, Path],
    cache: dict[str, Any],
) -> list[dict[str, Any]]:
    """Select and render >= 6 licensed visual examples (hits, failures, contrast)."""
    # Clear old overlays if re-running
    OVERLAYS_DIR.mkdir(parents=True, exist_ok=True)
    for old_png in OVERLAYS_DIR.glob("*.png"):
        old_png.unlink()

    def pick_preferred(candidates: list[str], limit: int) -> list[str]:
        # Prefer CC BY 2.0 (id=4) / CC BY-SA 2.0 (id=5) when available, else any non-ND allowed
        ordered = sorted(
            candidates,
            key=lambda s: (0 if rec_by_sid[s]["_license_id"] in (4, 5, 7, 8) else 1),
        )
        return ordered[:limit]

    prop_hits = [s for s in proposed_k if pool_eval[s]["has_small_fn"]]
    prop_fails = [s for s in proposed_k if not pool_eval[s]["has_small_fn"]]
    base_misses = [s for s in baseline_k if not pool_eval[s]["has_small_fn"] and s not in proposed_k]
    pool_missed_fns = [s for s in pool_sids if pool_eval[s]["has_small_fn"] and s not in proposed_k]

    chosen_cases: list[tuple[str, str, str]] = []
    for idx, sid in enumerate(pick_preferred(prop_hits, 3), start=1):
        rank = proposed_k.index(sid) + 1
        chosen_cases.append((f"proposed_hit_{idx}_{sid}.png", sid, f"Proposed Hit #{idx} (rank={rank}, verified=true)"))
    for idx, sid in enumerate(pick_preferred(prop_fails, 2), start=1):
        rank = proposed_k.index(sid) + 1
        chosen_cases.append((f"proposed_fp_{idx}_{sid}.png", sid, f"Proposed False Alarm #{idx} (rank={rank}, verified=false)"))
    if base_misses:
        sid = pick_preferred(base_misses, 1)[0]
        rank = baseline_k.index(sid) + 1
        chosen_cases.append((f"baseline_miss_1_{sid}.png", sid, f"Baseline Miss (rank={rank}, verified=false)"))
    if pool_missed_fns:
        sid = pick_preferred(pool_missed_fns, 1)[0]
        chosen_cases.append((f"pool_missed_fn_1_{sid}.png", sid, "Missed Small-Person FN Outside Top-20"))

    rendered: list[dict[str, Any]] = []
    for fname, sid, tag in chosen_cases:
        rec = rec_by_sid[sid]
        assert rec["share_allowed"] == "yes", f"Refusing to render non-shareable image {sid}"
        cid = rec["_coco_id"]
        ev = pool_eval[sid]
        sig = signals_by_sid[sid]
        item = cache["images"][sid]
        title = (
            f"{tag} | {sid} | FN_small={ev['n_fn_small']}\n"
            f"hybrid={sig['s_hybrid']:.3f} (fpn={sig['s_fpn']:.2f}, sahi={sig['s_sahi']:.2f}, unc={sig['s_unc']:.2f}, emb={sig['s_emb']:.2f})"
        )
        subtitle = (
            f"Source: COCO val2017 ID {rec['source_item_id']} | {rec['source_url']}\n"
            f"License: {rec['license_ref']}"
        )
        out_path = OVERLAYS_DIR / fname
        draw_single_overlay(
            out_path=out_path,
            img_path=image_paths[cid],
            title=title,
            subtitle=subtitle,
            ev=ev,
            ssd_preds=item["ssd_person"],
            fpn_preds=item["fpn_person"],
        )
        rendered.append(
            {
                "file": f"evidence/overlays/{fname}",
                "sample_id": sid,
                "tag": tag,
                "verified": ev["has_small_fn"],
                "n_fn_small": ev["n_fn_small"],
                "signals": sig,
                "license_ref": rec["license_ref"],
            }
        )
    return rendered


def run_offline_demo_step() -> None:
    """Portable offline demo replay using tracked manifest, cache, and locked evidence.

    Runs without requiring the original Day 10 raw image folder and without
    overwriting any locked primary submission artifacts.
    """
    t_start = time.time()
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Missing manifest: {MANIFEST_PATH}")
    if not CACHE_PATH.exists():
        raise FileNotFoundError(f"Missing inference cache: {CACHE_PATH}")
    if not SUMMARY_PATH.exists():
        raise FileNotFoundError(f"Missing summary: {SUMMARY_PATH}")

    with MANIFEST_PATH.open("r", encoding="utf-8", newline="") as f:
        manifest_rows = list(csv.DictReader(f))
    if len(manifest_rows) != 300:
        raise RuntimeError(f"Expected 300 manifest rows, got {len(manifest_rows)}")

    dev_rows = [r for r in manifest_rows if r["role"] == "dev"]
    pool_rows = sorted([r for r in manifest_rows if r["role"] == "pool"], key=lambda x: x["sample_id"])
    excl_rows = [r for r in manifest_rows if r["role"] == "excluded"]

    active_shas: set[str] = set()
    for r in dev_rows + pool_rows:
        if r["rights_status"] != "allowed" or r["share_allowed"] != "yes":
            raise RuntimeError(f"Non-allowed active row detected: {r['sample_id']}")
        if "ND" in r["license_ref"] or "NoDerivs" in r["license_ref"]:
            raise RuntimeError(f"ND license leaked into active role: {r['sample_id']}")
        if r["checksum"] in active_shas:
            raise RuntimeError(f"Duplicate SHA-256 in active manifest: {r['sample_id']}")
        active_shas.add(r["checksum"])

    cache = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))

    dev_seed_ids = summary["dev_seed_ids"]
    dev_seed_embs = np.array(
        [cache["images"][sid]["resnet18_emb"] for sid in dev_seed_ids],
        dtype=np.float32,
    )
    dev_embs = np.array(
        [cache["images"][r["sample_id"]]["resnet18_emb"] for r in dev_rows],
        dtype=np.float32,
    )
    pool_sids = [r["sample_id"] for r in pool_rows]
    pool_embs = np.array(
        [cache["images"][sid]["resnet18_emb"] for sid in pool_sids],
        dtype=np.float32,
    )
    max_cross_split_cos = float(np.max(dev_embs @ pool_embs.T))

    # Stage 2b label-free replay (zero pool label access)
    signals_by_sid = {
        sid: compute_unlabeled_signals(cache["images"][sid], dev_seed_embs)
        for sid in pool_sids
    }
    baseline_k = random.Random(SEED).sample(pool_sids, TOP_K)
    ranked_proposed = sorted(
        [(sid, float(signals_by_sid[sid]["s_hybrid"])) for sid in pool_sids],
        key=lambda x: (-x[1], x[0]),
    )
    # Note: Stage 0 already verified 0 dHash<=6 pairs across dev+pool; enforce cosine guard here.
    proposed_k: list[str] = []
    selected_embs: list[np.ndarray] = []
    for sid, _ in ranked_proposed:
        if len(proposed_k) >= TOP_K:
            break
        emb = np.array(cache["images"][sid]["resnet18_emb"], dtype=np.float32)
        if selected_embs and max(float(np.dot(emb, prev)) for prev in selected_embs) >= DIVERSITY_COS_THRESH:
            continue
        proposed_k.append(sid)
        selected_embs.append(emb)

    # Verify exact rank-by-rank match against locked evidence/selected.csv
    sel_path = EVIDENCE_DIR / "selected.csv"
    with sel_path.open("r", encoding="utf-8", newline="") as f:
        sel_rows = list(csv.DictReader(f))
    locked_base = [r for r in sel_rows if r["method"] == "baseline"]
    locked_prop = [r for r in sel_rows if r["method"] == "proposed"]
    if [r["sample_id"] for r in locked_base] != baseline_k:
        raise RuntimeError("Offline replay mismatch for baseline top-K vs evidence/selected.csv")
    if [r["sample_id"] for r in locked_prop] != proposed_k:
        raise RuntimeError("Offline replay mismatch for proposed top-K vs evidence/selected.csv")

    base_hits = sum(1 for r in locked_base if r["verified"] == "true")
    prop_hits = sum(1 for r in locked_prop if r["verified"] == "true")
    k20 = summary["primary_k20"]
    ms = summary["multi_seed_baseline_100"]
    if base_hits != k20["baseline_hits"] or prop_hits != k20["proposed_hits"]:
        raise RuntimeError("Hit count mismatch between selected.csv and outputs/summary.json")

    print("\n=== DAY 16 TRACK A -- OFFLINE DEMO REPLAY VERIFIED ===")
    print(
        f"Manifest: total={len(manifest_rows)} (dev={len(dev_rows)}, pool={len(pool_rows)}, excluded={len(excl_rows)}) "
        f"| Max dev-pool ResNet18 cosine: {max_cross_split_cos:.4f}"
    )
    print(f"Dev failure seeds: {len(dev_seed_ids)} | Note: dHash<=6 check verified at Stage 0 manifest build.")
    print(f"Pool prevalence (h < 64px FN): {summary['pool_prevalence_lt64']['count']}/{summary['pool_prevalence_lt64']['total']} ({summary['pool_prevalence_lt64']['pct']:.2f}%)")
    print(f"Baseline (random seed={SEED}) @ K={TOP_K}: {base_hits}/{TOP_K} ({k20['baseline_pct']:.1f}%) [20/20 rank match]")
    print(f"Proposed (Hybrid + DivGuard) @ K={TOP_K}: {prop_hits}/{TOP_K} ({k20['proposed_pct']:.1f}%) [20/20 rank match]")
    print(f"Delta: +{k20['delta_pp']:.1f} pp (lift: {k20['lift']:.2f}x) | Overlap: {len(k20['overlap_samples'])} image(s)")
    print(
        f"100-seed random baseline @ K={TOP_K}: {ms['mean_hits']:.2f} +/- {ms['std_hits']:.2f} ({ms['mean_pct']:.1f}%), "
        f"range [{ms['min_hits']}, {ms['max_hits']}], MC p={ms['mc_p_value']:.4f}, hypergeom p={ms['hypergeom_p_value']:.3e}"
    )
    print(
        f"Sensitivity (h < 32px FN) @ K={TOP_K}: baseline {summary['sensitivity_lt32_k20']['baseline_hits']}/{TOP_K} "
        f"vs proposed {summary['sensitivity_lt32_k20']['proposed_hits']}/{TOP_K} (+{summary['sensitivity_lt32_k20']['delta_pp']:.1f} pp)"
    )
    print(f"Completed offline demo replay in {time.time() - t_start:.2f}s (zero files modified).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Day 16 Track A PoC Runner")
    parser.add_argument(
        "--data-source",
        type=Path,
        default=DEFAULT_DATA_SOURCE,
        help="Path to DAY10 data_source directory containing coco_panoptic250*, cache/",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Re-run all Torchvision CPU model inferences ignoring outputs/inference_cache.json",
    )
    parser.add_argument(
        "--demo-step",
        action="store_true",
        help="Fast live-demo verification step using cached inferences (skips re-drawing overlays).",
    )
    parser.add_argument(
        "--offline-demo",
        action="store_true",
        help="Run portable offline demo replay directly from tracked manifest, cache, and locked evidence.",
    )
    args = parser.parse_args()

    if args.offline_demo:
        run_offline_demo_step()
        return

    calib_json = args.data_source / "coco_panoptic250_calib" / "panoptic.json"
    if args.demo_step and not calib_json.exists():
        print(
            f"[Demo] Local Day10 data_source not found at {args.data_source}; "
            "running portable offline demo replay from tracked manifest & inference cache."
        )
        run_offline_demo_step()
        return

    t_start = time.time()
    records, image_paths = build_manifest(args.data_source)
    inst = load_instances_json(args.data_source)
    cache = run_inference_all(records, image_paths, use_cache=not args.no_cache)
    dev_seed_ids, dev_seed_embs, dev_slice_rows = analyze_dev(records, inst, cache)
    selection_pkg = select_pool_candidates(records, cache, dev_seed_embs)
    summary = evaluate_and_export(
        records=records,
        image_paths=image_paths,
        inst=inst,
        cache=cache,
        dev_seed_ids=dev_seed_ids,
        dev_slice_rows=dev_slice_rows,
        selection_pkg=selection_pkg,
        skip_visuals=args.demo_step,
    )

    k20 = summary["primary_k20"]
    ms = summary["multi_seed_baseline_100"]
    print("\n=== DAY 16 TRACK A — FINAL VERIFIED RESULTS ===")
    print(f"Manifest: {summary['manifest_counts']} | Max dev-pool ResNet18 cosine: {summary['max_cross_split_cosine']}")
    print(f"Pool prevalence (h < 64px FN): {summary['pool_prevalence_lt64']['count']}/{summary['pool_prevalence_lt64']['total']} ({summary['pool_prevalence_lt64']['pct']:.1f}%)")
    print(f"Baseline (random seed={SEED}) @ K={TOP_K}: {k20['baseline_hits']}/{TOP_K} ({k20['baseline_pct']:.1f}%)")
    print(f"Proposed (Hybrid + DivGuard) @ K={TOP_K}: {k20['proposed_hits']}/{TOP_K} ({k20['proposed_pct']:.1f}%)")
    lift_str = f"{k20['lift']:.2f}x" if k20["lift"] is not None else "N/A"
    print(f"Delta: +{k20['delta_pp']:.1f} pp (lift: {lift_str}) | Overlap: {len(k20['overlap_samples'])} image(s)")
    print(f"100-seed random baseline @ K={TOP_K}: {ms['mean_hits']:.2f} +/- {ms['std_hits']:.2f} ({ms['mean_pct']:.1f}%), range [{ms['min_hits']}, {ms['max_hits']}], MC p={ms['mc_p_value']:.4f}, hypergeom p={ms['hypergeom_p_value']:.3e}")
    print(f"Sensitivity (h < 32px FN) @ K={TOP_K}: baseline {summary['sensitivity_lt32_k20']['baseline_hits']}/{TOP_K} vs proposed {summary['sensitivity_lt32_k20']['proposed_hits']}/{TOP_K} (+{summary['sensitivity_lt32_k20']['delta_pp']:.1f} pp)")
    print(f"Completed in {time.time() - t_start:.2f}s.")


if __name__ == "__main__":
    main()
