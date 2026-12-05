from __future__ import annotations

import csv
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
from tqdm import tqdm

from hmr4d.utils.geo_transform import project_p2d
from hmr4d.utils.smplx_utils import make_smplx


DEFAULT_MOTION_CONSISTENCY_CONFIG = {
    "top_k": 3,
    "context_frames": 30,
    "cost_gap_thresh": 0.5,
    "relative_gap_thresh": 0.2,
    "conf_thresh": 0.2,
    "fps": 30.0,
    "batch_size": 128,
    "device": "cuda",
    "weights": {
        "reprojection_2d": 0.6,
        "motion_accel": 0.4,
    },
}


@dataclass
class MotionConsistencyResult:
    selected_keypoints: torch.Tensor
    selected_motion_path: Path
    selected_keypoint_path: Path
    choices: dict[int, int]
    scores: dict[int, dict[int, float]]
    candidate_rows: list[dict[str, object]]
    choice_rows: list[dict[str, object]]
    model: object


def _as_tensor(value) -> torch.Tensor:
    return torch.as_tensor(value).detach().cpu().float()


def _write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _topk_keypoints(refine_obj: Mapping[str, object], top_k: int) -> list[torch.Tensor]:
    if "topk_results" not in refine_obj:
        raise KeyError("refine_vitpose object is missing topk_results")
    available = len(refine_obj["topk_results"])
    if available == 0:
        raise ValueError("refine_vitpose has no TopK entries")
    effective_top_k = min(top_k, available)
    return [_as_tensor(refine_obj["topk_results"][idx]["keypoints"]) for idx in range(effective_top_k)]


def _segments(refine_obj: Mapping[str, object]) -> list[Mapping[str, object]]:
    metadata = refine_obj.get("metadata", {})
    return list(metadata.get("segment_topk", []))


def _segment_close(
    segment_item: Mapping[str, object],
    top_k: int,
    cost_gap_thresh: float,
    relative_gap_thresh: float,
) -> tuple[bool, float, float]:
    topk = list(segment_item.get("topk", []))
    if top_k < 2 or len(topk) < 2:
        return False, float("nan"), float("nan")
    rank1_cost = float(topk[0]["cost"])
    best_gap = min(float(topk[idx]["cost"]) - rank1_cost for idx in range(1, min(top_k, len(topk))))
    rel_gap = best_gap / max(abs(rank1_cost), 1e-6)
    return best_gap <= cost_gap_thresh or rel_gap <= relative_gap_thresh, float(best_gap), float(rel_gap)


def _candidate_motion_path(output_dir: Path, seg_idx: int, start: int, end: int, rank: int) -> Path:
    return output_dir / "candidates" / f"segment_{seg_idx:03d}_{start:06d}_{end:06d}_rank{rank}.pt"


def _segment_joint_indices(segment_item: Mapping[str, object]) -> list[int] | None:
    """Return the independent limb group for a segment; None preserves legacy files."""
    values = segment_item.get("joint_indices")
    if values is None:
        left = segment_item.get("left_joint_idxs")
        right = segment_item.get("right_joint_idxs")
        if left is not None and right is not None:
            values = list(left) + list(right)
    if values is None:
        return None
    indices = sorted({int(value) for value in values})
    return indices or None


def _build_segment_candidate_keypoints(
    topk_kp2d: Sequence[torch.Tensor],
    start: int,
    end: int,
    rank: int,
    joint_indices: Sequence[int] | None = None,
) -> torch.Tensor:
    selected = topk_kp2d[0].clone()
    if joint_indices is None:
        selected[start : end + 1] = topk_kp2d[rank - 1][start : end + 1]
    else:
        selected[start : end + 1, joint_indices] = topk_kp2d[rank - 1][
            start : end + 1, joint_indices
        ]
    return selected


def _build_selected_keypoints(
    topk_kp2d: Sequence[torch.Tensor],
    segments: Sequence[Mapping[str, object]],
    selected_ranks: Mapping[int, int],
) -> torch.Tensor:
    selected = topk_kp2d[0].clone()
    for seg_idx, rank in selected_ranks.items():
        if rank <= 1:
            continue
        segment_item = segments[seg_idx]
        start, end = [int(v) for v in segment_item["segment"]]
        joint_indices = _segment_joint_indices(segment_item)
        if joint_indices is None:
            selected[start : end + 1] = topk_kp2d[rank - 1][start : end + 1]
        else:
            selected[start : end + 1, joint_indices] = topk_kp2d[rank - 1][
                start : end + 1, joint_indices
            ]
    return selected


def _validate_selected_keypoints(
    selected: torch.Tensor,
    top1: torch.Tensor,
    segments: Sequence[Mapping[str, object]],
    selected_ranks: Mapping[int, int],
) -> None:
    if tuple(selected.shape) != tuple(top1.shape):
        raise ValueError(f"Selected keypoints shape {tuple(selected.shape)} != top1 {tuple(top1.shape)}")
    changed_mask = torch.zeros(selected.shape[0], dtype=torch.bool)
    for seg_idx, rank in selected_ranks.items():
        if rank <= 1:
            continue
        start, end = [int(v) for v in segments[seg_idx]["segment"]]
        changed_mask[start : end + 1] = True
    if (~changed_mask).any():
        outside_delta = torch.max(torch.abs(selected[~changed_mask] - top1[~changed_mask])).item()
        if outside_delta > 1e-6:
            raise ValueError(f"Selected keypoints changed outside selected segments: max_delta={outside_delta}")


def _context_bounds(length: int, start: int, end: int, context: int) -> tuple[int, int]:
    return max(0, start - context), min(length - 1, end + context)


def _dense_float(tensor: torch.Tensor) -> torch.Tensor:
    if getattr(tensor, "is_sparse", False):
        tensor = tensor.to_dense()
    return tensor.detach().cpu().float()


def _to_device_batch(
    params: Mapping[str, torch.Tensor], start: int, end: int, device: torch.device
) -> dict[str, torch.Tensor]:
    return {key: value[start:end].to(device).float() for key, value in params.items()}


def _load_motion_params(path: Path, length: int, frame_range: tuple[int, int] | None = None) -> dict[str, torch.Tensor]:
    pred = torch.load(path, map_location="cpu")
    if "smpl_params_incam" not in pred:
        raise KeyError(f"{path} is missing smpl_params_incam")
    params = {key: value.detach().cpu().float()[:length] for key, value in pred["smpl_params_incam"].items()}
    if frame_range is not None:
        start, end = frame_range
        params = {key: value[start : end + 1] for key, value in params.items()}
    return params


def _load_motion_k(path: Path, length: int, frame_range: tuple[int, int] | None = None) -> torch.Tensor:
    pred = torch.load(path, map_location="cpu")
    if "K_fullimg" not in pred:
        raise KeyError(f"{path} is missing K_fullimg")
    K_fullimg = pred["K_fullimg"].detach().cpu().float()[:length]
    if frame_range is not None:
        start, end = frame_range
        K_fullimg = K_fullimg[start : end + 1]
    return K_fullimg


@torch.no_grad()
def _motion_to_feature_tensors(
    path: Path,
    length: int,
    smplx,
    smplx2smpl: torch.Tensor,
    j_regressor: torch.Tensor,
    device: torch.device,
    batch_size: int,
    frame_range: tuple[int, int],
) -> tuple[torch.Tensor, torch.Tensor]:
    params = _load_motion_params(path, length=length, frame_range=frame_range)
    seq_len = next(iter(params.values())).shape[0]
    verts_chunks = []
    joints_chunks = []
    for start in tqdm(range(0, seq_len, batch_size), desc="SMPL features", leave=False):
        end = min(start + batch_size, seq_len)
        smpl_out = smplx(**_to_device_batch(params, start, end, device))
        verts_smpl = torch.stack([torch.matmul(smplx2smpl, verts_one) for verts_one in smpl_out.vertices])
        joints = torch.matmul(j_regressor, verts_smpl)
        verts_chunks.append(verts_smpl.detach().cpu())
        joints_chunks.append(joints.detach().cpu())
        del smpl_out, verts_smpl, joints
    return torch.cat(joints_chunks, dim=0), torch.cat(verts_chunks, dim=0)


def _pelvis_align_joints(joints: torch.Tensor) -> torch.Tensor:
    pelvis = joints[:, [1, 2]].mean(dim=1, keepdim=True)
    return joints - pelvis


def _motion_accel_smoothness(joints: torch.Tensor, start: int, end: int, context: int, fps: float) -> float:
    length = joints.shape[0]
    left, right = _context_bounds(length, start, end, context)
    if right - left + 1 < 3:
        return 0.0
    window = _pelvis_align_joints(joints[left : right + 1])
    accel = window[:-2] - 2 * window[1:-1] + window[2:]
    values = torch.linalg.norm(accel, dim=-1).mean(dim=-1) * float(fps) ** 2
    return float(values.mean().item()) if values.numel() else 0.0


def _project_coco17_to_2d(verts: torch.Tensor, coco17_regressor: torch.Tensor, K_fullimg: torch.Tensor) -> torch.Tensor:
    coco17_joints = torch.matmul(coco17_regressor, verts.float())
    length = min(int(coco17_joints.shape[0]), int(K_fullimg.shape[0]))
    return project_p2d(coco17_joints[:length].float(), K_fullimg[:length].float())


def _reprojection_2d_error(
    projected_2d: torch.Tensor,
    kp2d_window: torch.Tensor,
    bbx_xys_window: torch.Tensor,
    conf_thresh: float,
) -> float:
    length = min(int(projected_2d.shape[0]), int(kp2d_window.shape[0]), int(bbx_xys_window.shape[0]))
    if length <= 0:
        return float("inf")
    projected = projected_2d[:length].float()
    observed = kp2d_window[:length].float()
    scale = bbx_xys_window[:length, 2].float().clamp_min(1.0).view(length, 1)
    valid = (
        (observed[..., 2] >= conf_thresh)
        & torch.isfinite(observed[..., :2]).all(dim=-1)
        & torch.isfinite(projected).all(dim=-1)
    )
    if not valid.any():
        return float("inf")
    error = torch.linalg.norm((projected - observed[..., :2]) / scale[:, None, :], dim=-1)
    return float(error[valid].mean().item())


def _normalize_scores(rows: Sequence[dict[str, object]], weights: Mapping[str, float]) -> dict[int, float]:
    scores: dict[int, float] = {}
    for feature_key, weight in weights.items():
        values = np.asarray([float(row[feature_key]) for row in rows], dtype=np.float64)
        finite = np.isfinite(values)
        if not finite.any():
            normalized = np.zeros_like(values)
        else:
            finite_values = values[finite]
            min_v = float(finite_values.min())
            max_v = float(finite_values.max())
            if abs(max_v - min_v) < 1e-12:
                normalized = np.zeros_like(values)
            else:
                filled = values.copy()
                filled[~finite] = max_v
                normalized = (filled - min_v) / (max_v - min_v)
        for row, value in zip(rows, normalized):
            rank = int(row["rank"])
            scores[rank] = scores.get(rank, 0.0) + float(weight) * float(value)
    return scores


def _choose_rank(rows: Sequence[dict[str, object]], weights: Mapping[str, float]) -> tuple[int, dict[int, float]]:
    scores = _normalize_scores(rows, weights)
    return min(scores.keys(), key=lambda rank: (scores[rank], rank)), scores


def _ensure_prediction(cfg, kp2d: torch.Tensor, output_path: Path, model, overwrite: bool):
    from tools.demo.extract_feature import load_data_dict, predict_hmr4d

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if overwrite and output_path.exists():
        output_path.unlink()
    if output_path.exists():
        return model
    data = load_data_dict(cfg, kp2d_override=kp2d)
    with torch.no_grad():
        return predict_hmr4d(cfg, data, output_path, model=model)


def _save_selected_keypoints(
    path: Path,
    selected_keypoints: torch.Tensor,
    segments: Sequence[Mapping[str, object]],
    choices: Mapping[int, int],
    scores: Mapping[int, Mapping[int, float]],
) -> None:
    payload = {
        "selector": "motion_consistency",
        "base_rank": 1,
        "selected_keypoints": selected_keypoints,
        "segments": [
            {
                "index": int(seg_idx),
                "start": int(segments[seg_idx]["segment"][0]),
                "end": int(segments[seg_idx]["segment"][1]),
                "joint_group": str(segments[seg_idx].get("joint_group", "legacy")),
                "joint_indices": _segment_joint_indices(segments[seg_idx]),
                "selected_rank": int(rank),
            }
            for seg_idx, rank in choices.items()
        ],
        "scores": {int(k): {int(r): float(v) for r, v in value.items()} for k, value in scores.items()},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def _copy_or_predict_final(
    cfg,
    selected: torch.Tensor,
    top1: torch.Tensor,
    stage2_motion_path: Path,
    final_motion_path: Path,
    model,
    overwrite: bool,
):
    final_motion_path.parent.mkdir(parents=True, exist_ok=True)
    if overwrite and final_motion_path.exists():
        final_motion_path.unlink()
    if final_motion_path.exists():
        return model
    if torch.equal(selected, top1):
        shutil.copy2(stage2_motion_path, final_motion_path)
        return model
    return _ensure_prediction(cfg, selected, final_motion_path, model, overwrite=False)


def run_motion_consistency_topk(
    cfg,
    refine_obj: Mapping[str, object],
    stage2_motion_path: Path | str,
    final_motion_path: Path | str,
    output_dir: Path | str,
    model=None,
    *,
    top_k: int | None = None,
    context_frames: int | None = None,
    cost_gap_thresh: float | None = None,
    relative_gap_thresh: float | None = None,
    conf_thresh: float | None = None,
    fps: float | None = None,
    batch_size: int | None = None,
    device: str | torch.device | None = None,
    weights: Mapping[str, float] | None = None,
    overwrite: bool = False,
    all_segments: bool = False,
) -> MotionConsistencyResult:
    """Select close-segment TopK 2D hypotheses through no-reference 4D consistency."""
    cfg_defaults = DEFAULT_MOTION_CONSISTENCY_CONFIG
    top_k = int(top_k if top_k is not None else cfg_defaults["top_k"])
    context_frames = int(context_frames if context_frames is not None else cfg_defaults["context_frames"])
    cost_gap_thresh = float(cost_gap_thresh if cost_gap_thresh is not None else cfg_defaults["cost_gap_thresh"])
    relative_gap_thresh = float(
        relative_gap_thresh if relative_gap_thresh is not None else cfg_defaults["relative_gap_thresh"]
    )
    conf_thresh = float(conf_thresh if conf_thresh is not None else cfg_defaults["conf_thresh"])
    fps = float(fps if fps is not None else cfg_defaults["fps"])
    batch_size = int(batch_size if batch_size is not None else cfg_defaults["batch_size"])
    weights = dict(weights or cfg_defaults["weights"])
    device = torch.device(device if device is not None else cfg_defaults["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        device = torch.device("cpu")

    output_dir = Path(output_dir)
    stage2_motion_path = Path(stage2_motion_path)
    final_motion_path = Path(final_motion_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    topk_kp2d = _topk_keypoints(refine_obj, top_k)
    top_k = min(top_k, len(topk_kp2d))
    top1 = topk_kp2d[0]
    length = int(top1.shape[0])
    segments = _segments(refine_obj)
    bbx_xys = torch.load(cfg.paths.bbx, map_location="cpu")["bbx_xys"].detach().cpu().float()[:length]

    candidate_rows: list[dict[str, object]] = []
    choice_rows: list[dict[str, object]] = []
    choices: dict[int, int] = {}
    scores_by_segment: dict[int, dict[int, float]] = {}

    candidate_indices: list[int] = []
    for seg_idx, item in enumerate(segments):
        is_close, _, _ = _segment_close(item, top_k, cost_gap_thresh, relative_gap_thresh)
        if all_segments or is_close:
            candidate_indices.append(seg_idx)

    if candidate_indices:
        smplx = make_smplx("supermotion").to(device).eval()
        smplx2smpl = torch.load("hmr4d/utils/body_model/smplx2smpl_sparse.pt", map_location=device)
        j_regressor = torch.load("hmr4d/utils/body_model/smpl_neutral_J_regressor.pt", map_location=device).float()
        coco17_regressor = _dense_float(
            torch.load("hmr4d/utils/body_model/smpl_coco17_J_regressor.pt", map_location="cpu")
        )
    else:
        smplx = None
        smplx2smpl = None
        j_regressor = None
        coco17_regressor = None

    for seg_idx in candidate_indices:
        item = segments[seg_idx]
        start, end = [int(v) for v in item["segment"]]
        joint_group = str(item.get("joint_group", "legacy"))
        joint_indices = _segment_joint_indices(item)
        is_close, gap, rel_gap = _segment_close(item, top_k, cost_gap_thresh, relative_gap_thresh)
        rank_rows = []
        rank1_cost = float(item["topk"][0]["cost"])
        segment_top_k = min(top_k, len(item["topk"]))
        left, right = _context_bounds(length, start, end, context_frames)

        for rank in range(1, segment_top_k + 1):
            rank_cost = float(item["topk"][rank - 1]["cost"])
            if rank == 1:
                kp2d = top1
                motion_path = stage2_motion_path
            else:
                kp2d = _build_segment_candidate_keypoints(
                    topk_kp2d, start, end, rank, joint_indices
                )
                motion_path = _candidate_motion_path(output_dir, seg_idx, start, end, rank)
                if not motion_path.exists():
                    model = _ensure_prediction(cfg, kp2d, motion_path, model, overwrite)

            feature_joints, feature_verts = _motion_to_feature_tensors(
                motion_path,
                length,
                smplx,
                smplx2smpl,
                j_regressor,
                device,
                batch_size,
                frame_range=(left, right),
            )
            feature_start = start - left
            feature_end = end - left
            feature_K = _load_motion_k(motion_path, length=length, frame_range=(left, right))
            projected_2d = _project_coco17_to_2d(feature_verts, coco17_regressor, feature_K)
            row = {
                "segment_index": seg_idx,
                "start": start,
                "end": end,
                "joint_group": joint_group,
                "joint_indices": "" if joint_indices is None else ",".join(map(str, joint_indices)),
                "eval_window_start": left,
                "eval_window_end": right,
                "rank": rank,
                "rank_cost": rank_cost,
                "rank1_cost": rank1_cost,
                "dp_cost_gap": rank_cost - rank1_cost,
                "dp_relative_gap": (rank_cost - rank1_cost) / max(abs(rank1_cost), 1e-6),
                "close_gap": is_close,
                "best_alt_gap": gap,
                "best_alt_relative_gap": rel_gap,
                "motion_path": str(motion_path),
                "reprojection_2d": _reprojection_2d_error(
                    projected_2d,
                    kp2d[left : right + 1],
                    bbx_xys[left : right + 1],
                    conf_thresh,
                ),
                "motion_accel": _motion_accel_smoothness(
                    feature_joints, feature_start, feature_end, context_frames, fps
                ),
            }
            rank_rows.append(row)

        selected_rank, scores = _choose_rank(rank_rows, weights)
        choices[seg_idx] = int(selected_rank)
        scores_by_segment[seg_idx] = {int(rank): float(score) for rank, score in scores.items()}
        for row in rank_rows:
            rank = int(row["rank"])
            row["motion_consistency_score"] = float(scores[rank])
            row["selected_motion_consistency"] = rank == selected_rank
            candidate_rows.append(row)

    candidate_set = set(candidate_indices)
    for seg_idx, item in enumerate(segments):
        start, end = [int(v) for v in item["segment"]]
        joint_indices = _segment_joint_indices(item)
        choice_rows.append(
            {
                "segment_index": seg_idx,
                "start": start,
                "end": end,
                "joint_group": str(item.get("joint_group", "legacy")),
                "joint_indices": "" if joint_indices is None else ",".join(map(str, joint_indices)),
                "candidate_segment": seg_idx in candidate_set,
                "selected_rank": int(choices.get(seg_idx, 1)),
                "reason": "evaluated" if seg_idx in candidate_set else "not_close_skipped",
            }
        )

    selected = _build_selected_keypoints(topk_kp2d, segments, choices)
    _validate_selected_keypoints(selected, top1, segments, choices)
    selected_path = output_dir / "selected_kp2d_motion_consistency.pt"
    _save_selected_keypoints(selected_path, selected, segments, choices, scores_by_segment)
    _write_csv(output_dir / "topk_motion_candidate_features.csv", candidate_rows)
    _write_csv(output_dir / "topk_motion_segment_choices.csv", choice_rows)

    model = _copy_or_predict_final(cfg, selected, top1, stage2_motion_path, final_motion_path, model, overwrite)
    return MotionConsistencyResult(
        selected_keypoints=selected,
        selected_motion_path=final_motion_path,
        selected_keypoint_path=selected_path,
        choices=choices,
        scores=scores_by_segment,
        candidate_rows=candidate_rows,
        choice_rows=choice_rows,
        model=model,
    )
