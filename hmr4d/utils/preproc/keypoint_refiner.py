import copy
import itertools
from pathlib import Path

import numpy as np
import torch


REFINE_JOINT_PRESETS = {
    "legs": {
        "left_joint_idxs": [13, 15],
        "right_joint_idxs": [14, 16],
        "ambiguity_joint_idxs": [13, 14, 15, 16],
    },
    "arms": {
        "left_joint_idxs": [7, 9],
        "right_joint_idxs": [8, 10],
        "ambiguity_joint_idxs": [7, 8, 9, 10],
    },
    # Solve arms and legs as independent groups.  This supports arm-only or
    # leg-only swaps and avoids the exponential state growth of one 8-joint DP.
    "limbs": {
        "joint_groups": [
            {
                "name": "arms",
                "left_joint_idxs": [7, 9],
                "right_joint_idxs": [8, 10],
                "ambiguity_joint_idxs": [7, 8, 9, 10],
            },
            {
                "name": "legs",
                "left_joint_idxs": [13, 15],
                "right_joint_idxs": [14, 16],
                "ambiguity_joint_idxs": [13, 14, 15, 16],
            },
        ],
    },
}


def get_refine_joint_config(name):
    """Return an independent config override for a named COCO17 limb set."""
    if name not in REFINE_JOINT_PRESETS:
        choices = ", ".join(sorted(REFINE_JOINT_PRESETS))
        raise ValueError(f"Unknown refine joint preset: {name!r}. Expected one of: {choices}")
    return copy.deepcopy(REFINE_JOINT_PRESETS[name])


DEFAULT_REFINE_CONFIG = {
    "main_conf_thresh": 0.4,
    "sec_ambiguity_conf_thresh": 0.2,
    "segment_stable_overlap_ratio": 0.02,
    "sec_conf_thresh": 0.1,
    "top_k": 3,
    "w_vel": 2.0,
    "w_acc": 5.0,
    "w_trend": 5.0,
    "unsupported_swap_penalty": 0.005,
    "min_swap_sec_count": 1,
    **REFINE_JOINT_PRESETS["legs"],
    "joint_groups": None,
    "segment_window": 3,
    "selected_sec_conf_mode": "preserve",
    "selected_sec_conf_value": 0.6,
}


def _to_numpy(kpts):
    if hasattr(kpts, "detach"):
        return kpts.detach().cpu().numpy()
    if hasattr(kpts, "numpy"):
        return kpts.numpy()
    return np.asarray(kpts)


def _from_numpy_like(kpts_np, like):
    if hasattr(like, "new_tensor"):
        return like.new_tensor(kpts_np)
    return kpts_np


def _resolved_config(config):
    resolved = copy.deepcopy(DEFAULT_REFINE_CONFIG)
    if config:
        unknown = sorted(set(config) - set(DEFAULT_REFINE_CONFIG))
        if unknown:
            raise ValueError(f"Unknown config keys: {unknown}")
        resolved.update(copy.deepcopy(config))
    for key in ("left_joint_idxs", "right_joint_idxs", "ambiguity_joint_idxs"):
        resolved[key] = [int(v) for v in resolved[key]]
    joint_groups = resolved.get("joint_groups")
    if joint_groups is not None:
        if not isinstance(joint_groups, (list, tuple)) or not joint_groups:
            raise ValueError("joint_groups must be a non-empty list when provided")
        normalized_groups = []
        seen_joints = set()
        for index, group in enumerate(joint_groups):
            if not isinstance(group, dict):
                raise ValueError(f"joint_groups[{index}] must be a dict")
            required = ("left_joint_idxs", "right_joint_idxs", "ambiguity_joint_idxs")
            missing = [key for key in required if key not in group]
            if missing:
                raise ValueError(f"joint_groups[{index}] is missing {missing}")
            normalized = {
                "name": str(group.get("name", f"group_{index}")),
                "left_joint_idxs": [int(v) for v in group["left_joint_idxs"]],
                "right_joint_idxs": [int(v) for v in group["right_joint_idxs"]],
                "ambiguity_joint_idxs": [int(v) for v in group["ambiguity_joint_idxs"]],
            }
            if len(normalized["left_joint_idxs"]) != len(normalized["right_joint_idxs"]):
                raise ValueError(f"joint group {normalized['name']!r} has unpaired left/right joints")
            group_joints = set(normalized["left_joint_idxs"] + normalized["right_joint_idxs"])
            overlap = seen_joints.intersection(group_joints)
            if overlap:
                raise ValueError(f"joint groups overlap at COCO17 joints {sorted(overlap)}")
            seen_joints.update(group_joints)
            normalized_groups.append(normalized)
        resolved["joint_groups"] = normalized_groups
        resolved["left_joint_idxs"] = [
            joint for group in normalized_groups for joint in group["left_joint_idxs"]
        ]
        resolved["right_joint_idxs"] = [
            joint for group in normalized_groups for joint in group["right_joint_idxs"]
        ]
        resolved["ambiguity_joint_idxs"] = sorted(
            {joint for group in normalized_groups for joint in group["ambiguity_joint_idxs"]}
        )
    for key in ("top_k", "min_swap_sec_count", "segment_window"):
        resolved[key] = int(resolved[key])
    if resolved["selected_sec_conf_mode"] not in ("preserve", "lift_selected_secondary"):
        raise ValueError(
            "selected_sec_conf_mode must be one of: preserve, lift_selected_secondary"
        )
    resolved["selected_sec_conf_value"] = float(resolved["selected_sec_conf_value"])
    return resolved


def _group_configs(cfg):
    """Yield bounded DP configs; combined limbs never form one huge state."""
    groups = cfg.get("joint_groups")
    if not groups:
        single = cfg.copy()
        single["joint_group"] = "limbs"
        yield single
        return
    for group in groups:
        group_cfg = cfg.copy()
        group_cfg.update(group)
        group_cfg["joint_groups"] = None
        group_cfg["joint_group"] = group["name"]
        yield group_cfg


def _find_ambiguity_frames(main_kpts, sec_kpts, joint_indices, main_conf_thresh, sec_conf_thresh):
    frames = set()
    for t in range(main_kpts.shape[0]):
        for j_idx in joint_indices:
            if main_kpts[t, j_idx, 2] >= main_conf_thresh and sec_kpts[t, j_idx, 2] >= sec_conf_thresh:
                frames.add(t)
                break
    return sorted(frames)


def _is_frame_stable(main_kpts, sec_kpts, t, left_joint_idxs, right_joint_idxs, conf_thresh, overlap_ratio, sec_conf_thresh):
    for j_idx in left_joint_idxs + right_joint_idxs:
        if main_kpts[t, j_idx, 2] < conf_thresh:
            return False

    valid_kpts = main_kpts[t, main_kpts[t, :, 2] > 0]
    if len(valid_kpts) > 0:
        height = np.max(valid_kpts[:, 1]) - np.min(valid_kpts[:, 1])
        thresh = height * overlap_ratio
    else:
        thresh = 15.0

    for j_idx in left_joint_idxs + right_joint_idxs:
        if sec_kpts[t, j_idx, 2] >= sec_conf_thresh:
            return False

    for l_j, r_j in zip(left_joint_idxs, right_joint_idxs):
        if np.linalg.norm(main_kpts[t, l_j, :2] - main_kpts[t, r_j, :2]) < thresh:
            return False
    return True


def _build_ambiguity_segments(main_kpts, sec_kpts, cfg):
    ambiguity_frames = _find_ambiguity_frames(
        main_kpts,
        sec_kpts,
        cfg["ambiguity_joint_idxs"],
        cfg["main_conf_thresh"],
        cfg["sec_ambiguity_conf_thresh"],
    )
    if not ambiguity_frames:
        return ambiguity_frames, []

    ranges = []
    t_len = main_kpts.shape[0]
    for frame_idx in ambiguity_frames:
        ranges.append([
            max(0, frame_idx - cfg["segment_window"]),
            min(t_len - 1, frame_idx + cfg["segment_window"]),
        ])
    ranges.sort()

    merged = [ranges[0]]
    for start_f, end_f in ranges[1:]:
        if start_f <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end_f)
        else:
            merged.append([start_f, end_f])

    # Keep the full +/- segment_window ranges. Do not shrink stable boundaries:
    # the evaluated final setting uses no-shrink Stage-1 segments.
    return ambiguity_frames, [[int(start_f), int(end_f)] for start_f, end_f in merged]


def _normalize_keypoints(main_np, sec_np):
    valid_mask = main_np[..., 2] > 0
    if np.any(valid_mask):
        valid_pts = main_np[valid_mask, :2]
        center = (valid_pts.max(axis=0) + valid_pts.min(axis=0)) / 2.0
        scale = np.max(valid_pts.max(axis=0) - valid_pts.min(axis=0)) + 1e-8
    else:
        center = np.zeros(2)
        scale = 1.0
    main_norm = main_np.copy()
    sec_norm = sec_np.copy()
    main_norm[..., :2] = (main_norm[..., :2] - center) / scale
    sec_norm[..., :2] = (sec_norm[..., :2] - center) / scale
    return main_norm, sec_norm, center, scale


def _choices_for_joint(main_np, sec_np, t, idx, sec_conf_thresh):
    choices = [{"source": "main", "pos": main_np[t, idx, :2], "conf": float(main_np[t, idx, 2]), "raw_joint": int(idx)}]
    if float(sec_np[t, idx, 2]) >= sec_conf_thresh:
        choices.append({"source": "sec", "pos": sec_np[t, idx, :2], "conf": float(sec_np[t, idx, 2]), "raw_joint": int(idx)})
    return choices


def _joint_maps_for_mode(mode, left_joint_idxs, right_joint_idxs):
    if mode == "normal":
        return left_joint_idxs, right_joint_idxs
    if mode == "full_swap":
        return right_joint_idxs, left_joint_idxs
    raise ValueError(f"Unknown frame mode: {mode}")


def _flatten_positions(left_joint_idxs, right_joint_idxs, left_sel, right_sel):
    items = []
    for j_idx in left_joint_idxs:
        items.append(left_sel[j_idx]["pos"])
    for j_idx in right_joint_idxs:
        items.append(right_sel[j_idx]["pos"])
    return np.concatenate(items, axis=0)


def _swap_secondary_support_count(left_joint_idxs, right_joint_idxs, left_sel, right_sel):
    count = 0
    for j_idx in left_joint_idxs:
        choice = left_sel[j_idx]
        if choice["source"] == "sec" and int(choice["raw_joint"]) != int(j_idx):
            count += 1
    for j_idx in right_joint_idxs:
        choice = right_sel[j_idx]
        if choice["source"] == "sec" and int(choice["raw_joint"]) != int(j_idx):
            count += 1
    return count


def _build_states_for_frame(main_np, sec_np, t, left_joint_idxs, right_joint_idxs, cfg, mode):
    left_map, right_map = _joint_maps_for_mode(mode, left_joint_idxs, right_joint_idxs)
    left_choices = [_choices_for_joint(main_np, sec_np, t, j, cfg["sec_conf_thresh"]) for j in left_map]
    right_choices = [_choices_for_joint(main_np, sec_np, t, j, cfg["sec_conf_thresh"]) for j in right_map]

    states = []
    for left_combo in itertools.product(*left_choices):
        for right_combo in itertools.product(*right_choices):
            left_sel = {j: choice for j, choice in zip(left_joint_idxs, left_combo)}
            right_sel = {j: choice for j, choice in zip(right_joint_idxs, right_combo)}
            unsupported_swap = 0.0
            if mode == "full_swap":
                if _swap_secondary_support_count(left_joint_idxs, right_joint_idxs, left_sel, right_sel) < cfg["min_swap_sec_count"]:
                    unsupported_swap = float(cfg["unsupported_swap_penalty"])
            states.append({
                "left": left_sel,
                "right": right_sel,
                "frame_mode": mode,
                "pos_flat": _flatten_positions(left_joint_idxs, right_joint_idxs, left_sel, right_sel),
                "energies": {"unsupported_swap": unsupported_swap},
                "base_cost": unsupported_swap,
            })
    return states


def _transition_cost(prev_state, cur_state):
    return float(np.sum((cur_state["pos_flat"].reshape(-1, 2) - prev_state["pos_flat"].reshape(-1, 2)) ** 2))


def _acceleration_cost(pp_state, p_state, c_state):
    pp = pp_state["pos_flat"].reshape(-1, 2)
    p = p_state["pos_flat"].reshape(-1, 2)
    c = c_state["pos_flat"].reshape(-1, 2)
    return float(np.sum((c - 2 * p + pp) ** 2))


def _reference_state(ref_positions):
    return None if ref_positions is None else {"pos_flat": ref_positions}


def _boundary_cost(state, ref_positions, w_trend):
    if ref_positions is None:
        return 0.0
    return float(w_trend * np.sum((state["pos_flat"].reshape(-1, 2) - ref_positions.reshape(-1, 2)) ** 2))


def _reference_positions(main_np, frame_idx, left_joint_idxs, right_joint_idxs):
    if frame_idx is None:
        return None
    items = [main_np[frame_idx, j_idx, :2] for j_idx in left_joint_idxs]
    items.extend(main_np[frame_idx, j_idx, :2] for j_idx in right_joint_idxs)
    return np.concatenate(items, axis=0)


def _solve_segment_dp_topk(states_by_t, cfg, prev_ref=None, prev_prev_ref=None, next_ref=None, next_next_ref=None):
    t_len = len(states_by_t)
    if t_len == 0:
        return []

    prev_state = _reference_state(prev_ref)
    prev_prev_state = _reference_state(prev_prev_ref)
    next_state = _reference_state(next_ref)
    next_next_state = _reference_state(next_next_ref)

    def start_boundary_cost(state):
        cost = 0.0
        if prev_state is not None:
            cost += cfg["w_vel"] * _transition_cost(prev_state, state)
            if prev_prev_state is not None:
                cost += cfg["w_acc"] * _acceleration_cost(prev_prev_state, prev_state, state)
        return cost

    def end_boundary_cost(last_state, path_prev_state=None):
        if next_state is None:
            return 0.0
        cost = cfg["w_vel"] * _transition_cost(last_state, next_state)
        acc_prev = path_prev_state if path_prev_state is not None else prev_state
        if acc_prev is not None:
            cost += cfg["w_acc"] * _acceleration_cost(acc_prev, last_state, next_state)
        if next_next_state is not None:
            cost += cfg["w_acc"] * _acceleration_cost(last_state, next_state, next_next_state)
        return cost

    if t_len == 1:
        costs = [s["base_cost"] + start_boundary_cost(s) + end_boundary_cost(s) for s in states_by_t[0]]
        return [([states_by_t[0][idx]], costs[idx]) for idx in np.argsort(costs)[: cfg["top_k"]]]

    dp_cost = [[s["base_cost"] + start_boundary_cost(s) for s in states_by_t[0]]]
    dp_prev = [None]

    dp_1 = []
    prev_1 = []
    for curr_s in states_by_t[1]:
        c_row = []
        p_row = []
        for j, prev_s in enumerate(states_by_t[0]):
            cost = dp_cost[0][j] + curr_s["base_cost"] + cfg["w_vel"] * _transition_cost(prev_s, curr_s)
            if prev_state is not None:
                cost += cfg["w_acc"] * _acceleration_cost(prev_state, prev_s, curr_s)
            c_row.append(cost)
            p_row.append(-1)
        dp_1.append(c_row)
        prev_1.append(p_row)
    dp_cost.append(dp_1)
    dp_prev.append(prev_1)

    for t in range(2, t_len):
        dp_t = []
        prev_t = []
        for c_state in states_by_t[t]:
            c_row = []
            p_row = []
            for j, p_state in enumerate(states_by_t[t - 1]):
                best_cost = float("inf")
                best_k = -1
                for k, pp_state in enumerate(states_by_t[t - 2]):
                    total = (
                        dp_cost[t - 1][j][k]
                        + c_state["base_cost"]
                        + cfg["w_vel"] * _transition_cost(p_state, c_state)
                        + cfg["w_acc"] * _acceleration_cost(pp_state, p_state, c_state)
                    )
                    if total < best_cost:
                        best_cost = total
                        best_k = k
                c_row.append(best_cost)
                p_row.append(best_k)
            dp_t.append(c_row)
            prev_t.append(p_row)
        dp_cost.append(dp_t)
        dp_prev.append(prev_t)

    final_costs = []
    for i in range(len(states_by_t[-1])):
        for j in range(len(states_by_t[-2])):
            final_costs.append((dp_cost[-1][i][j] + end_boundary_cost(states_by_t[-1][i], states_by_t[-2][j]), i, j))
    final_costs.sort(key=lambda x: x[0])

    topk_paths = []
    for total_cost, i, j in final_costs[: cfg["top_k"]]:
        path = [states_by_t[-1][i], states_by_t[-2][j]]
        cur_i, cur_j = i, j
        for t in range(t_len - 1, 1, -1):
            nxt_j = dp_prev[t][cur_i][cur_j]
            path.append(states_by_t[t - 2][nxt_j])
            cur_i, cur_j = cur_j, nxt_j
        path.reverse()
        topk_paths.append((path, total_cost))
    return topk_paths


def _path_frame_modes(path):
    return [state.get("frame_mode", "normal") for state in path]


def _summarize_path_modes(path):
    modes = _path_frame_modes(path)
    if not modes:
        return "empty"
    if all(mode == modes[0] for mode in modes):
        return modes[0]
    return "mixed(" + ",".join(f"{mode}={modes.count(mode)}" for mode in ("normal", "full_swap") if modes.count(mode)) + ")"


def _frame_modes(start_f, path):
    return {int(start_f + i): mode for i, mode in enumerate(_path_frame_modes(path))}


def _solve_segments_topk(main_norm, sec_norm, segments, cfg):
    segment_results = []
    for start_f, end_f in segments:
        prev_prev_idx = start_f - 2 if start_f > 1 else None
        prev_idx = start_f - 1 if start_f > 0 else None
        next_idx = end_f + 1 if end_f < main_norm.shape[0] - 1 else None
        next_next_idx = end_f + 2 if end_f < main_norm.shape[0] - 2 else None

        left_idxs = cfg["left_joint_idxs"]
        right_idxs = cfg["right_joint_idxs"]
        prev_prev_ref = _reference_positions(main_norm, prev_prev_idx, left_idxs, right_idxs)
        prev_ref = _reference_positions(main_norm, prev_idx, left_idxs, right_idxs)
        next_ref = _reference_positions(main_norm, next_idx, left_idxs, right_idxs)
        next_next_ref = _reference_positions(main_norm, next_next_idx, left_idxs, right_idxs)

        states_by_t = []
        for t in range(start_f, end_f + 1):
            states = []
            for mode in ("normal", "full_swap"):
                states.extend(_build_states_for_frame(main_norm, sec_norm, t, left_idxs, right_idxs, cfg, mode))
            states_by_t.append(states)

        if prev_ref is not None and states_by_t:
            for state in states_by_t[0]:
                state["base_cost"] += _boundary_cost(state, prev_ref, cfg["w_trend"])
        if next_ref is not None and states_by_t:
            for state in states_by_t[-1]:
                state["base_cost"] += _boundary_cost(state, next_ref, cfg["w_trend"])

        topk_paths = _solve_segment_dp_topk(states_by_t, cfg, prev_ref, prev_prev_ref, next_ref, next_next_ref)
        segment_results.append({
            "segment": [int(start_f), int(end_f)],
            "joint_group": str(cfg.get("joint_group", "limbs")),
            "left_joint_idxs": [int(v) for v in left_idxs],
            "right_joint_idxs": [int(v) for v in right_idxs],
            "joint_indices": [int(v) for v in left_idxs + right_idxs],
            "topk": [
                {
                    "rank": int(rank),
                    "path": path,
                    "cost": float(cost),
                    "mode": _summarize_path_modes(path),
                    "frame_modes": _frame_modes(start_f, path),
                }
                for rank, (path, cost) in enumerate(topk_paths, start=1)
            ],
        })
    return segment_results


def _output_conf_for_choice(choice, cfg):
    conf = float(choice["conf"])
    if cfg["selected_sec_conf_mode"] == "lift_selected_secondary" and choice["source"] == "sec":
        return max(conf, float(cfg["selected_sec_conf_value"]))
    return conf


def _append_selection_trace(trace, t, output_joint, choice, frame_mode, output_conf):
    if trace is None:
        return
    original_conf = float(choice["conf"])
    trace.append({
        "frame": int(t),
        "joint": int(output_joint),
        "raw_joint": int(choice["raw_joint"]),
        "source": str(choice["source"]),
        "frame_mode": str(frame_mode),
        "original_conf": original_conf,
        "output_conf": float(output_conf),
        "confidence_lifted": bool(float(output_conf) > original_conf + 1e-12),
    })


def _apply_path(out_norm, path, start_f, left_joint_idxs, right_joint_idxs, cfg, trace=None):
    for offset, state in enumerate(path):
        t = start_f + offset
        frame_mode = state.get("frame_mode", "normal")
        for j_idx in left_joint_idxs:
            choice = state["left"][j_idx]
            output_conf = _output_conf_for_choice(choice, cfg)
            out_norm[t, j_idx, :2] = state["left"][j_idx]["pos"]
            out_norm[t, j_idx, 2] = output_conf
            _append_selection_trace(trace, t, j_idx, choice, frame_mode, output_conf)
        for j_idx in right_joint_idxs:
            choice = state["right"][j_idx]
            output_conf = _output_conf_for_choice(choice, cfg)
            out_norm[t, j_idx, :2] = state["right"][j_idx]["pos"]
            out_norm[t, j_idx, 2] = output_conf
            _append_selection_trace(trace, t, j_idx, choice, frame_mode, output_conf)


def _denormalize(kpts_norm, center, scale):
    out = kpts_norm.copy()
    out[..., :2] = out[..., :2] * scale + center
    return out


def _build_ranked_keypoints(main_norm, segment_results, cfg, center, scale, like):
    if not segment_results:
        return [{
            "rank": 1,
            "keypoints": _from_numpy_like(_denormalize(main_norm, center, scale), like),
            "cost": 0.0,
            "mode": "normal",
            "frame_modes": {},
            "selection_trace": [],
        }]

    available_topk = min(len(item["topk"]) for item in segment_results)
    ranked = []
    for rank_idx in range(available_topk):
        out_norm = main_norm.copy()
        total_cost = 0.0
        modes = []
        frame_modes = {}
        selection_trace = []
        for segment_item in segment_results:
            start_f = segment_item["segment"][0]
            ranked_segment = segment_item["topk"][rank_idx]
            left_joint_idxs = segment_item.get("left_joint_idxs", cfg["left_joint_idxs"])
            right_joint_idxs = segment_item.get("right_joint_idxs", cfg["right_joint_idxs"])
            trace_start = len(selection_trace)
            _apply_path(
                out_norm,
                ranked_segment["path"],
                start_f,
                left_joint_idxs,
                right_joint_idxs,
                cfg,
                selection_trace,
            )
            for trace_item in selection_trace[trace_start:]:
                trace_item["joint_group"] = segment_item.get("joint_group", "limbs")
            total_cost += ranked_segment["cost"]
            modes.append(f"{segment_item.get('joint_group', 'limbs')}:{ranked_segment['mode']}")
            frame_modes.update(ranked_segment["frame_modes"])
        ranked.append({
            "rank": int(rank_idx + 1),
            "keypoints": _from_numpy_like(_denormalize(out_norm, center, scale), like),
            "cost": float(total_cost),
            "mode": ";".join(modes),
            "frame_modes": frame_modes,
            "selection_trace": selection_trace,
        })
    return ranked


def _strip_paths(segment_results):
    return [
        {
            "segment": item["segment"],
            "joint_group": item.get("joint_group", "limbs"),
            "left_joint_idxs": item.get("left_joint_idxs", []),
            "right_joint_idxs": item.get("right_joint_idxs", []),
            "joint_indices": item.get("joint_indices", []),
            "topk": [
                {
                    "rank": top["rank"],
                    "cost": top["cost"],
                    "mode": top["mode"],
                    "frame_modes": top["frame_modes"],
                }
                for top in item["topk"]
            ],
        }
        for item in segment_results
    ]


def refine_2d_keypoints(main_kpts, sec_kpts, save_path=None, video_id=None, config=None):
    cfg = _resolved_config(config)
    main_np = np.asarray(_to_numpy(main_kpts)).copy()
    sec_np = np.asarray(_to_numpy(sec_kpts)).copy()

    main_norm, sec_norm, center, scale = _normalize_keypoints(main_np, sec_np)
    ambiguity_frames = set()
    segment_results = []
    for group_cfg in _group_configs(cfg):
        group_ambiguity_frames, group_segments = _build_ambiguity_segments(
            main_np, sec_np, group_cfg
        )
        ambiguity_frames.update(group_ambiguity_frames)
        segment_results.extend(
            _solve_segments_topk(main_norm, sec_norm, group_segments, group_cfg)
        )
    segment_results.sort(
        key=lambda item: (
            int(item["segment"][0]),
            int(item["segment"][1]),
            str(item.get("joint_group", "")),
        )
    )
    ambiguity_frames = sorted(ambiguity_frames)
    segments = [item["segment"] for item in segment_results]
    topk_results = _build_ranked_keypoints(main_norm, segment_results, cfg, center, scale, main_kpts)

    result = {
        "main_keypoints": main_kpts,
        "secondary_keypoints": sec_kpts,
        "optimized_keypoints": topk_results[0]["keypoints"],
        "topk_results": topk_results,
        "metadata": {
            "video_id": video_id,
            "config": cfg,
            "ambiguity_frames": [int(v) for v in ambiguity_frames],
            "segments": [[int(a), int(b)] for a, b in segments],
            "segment_topk": _strip_paths(segment_results),
        },
    }
    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(result, save_path)
    return result
