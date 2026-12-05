"""Mesh vertex coloring helpers for SMPL visualizations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Optional, Sequence, Union

import torch


SMPL_SEGMENTATION_PATH = Path(__file__).resolve().parents[1] / "body_model" / "smpl_vert_segmentation.json"

LEFT_LIMB_PARTS = (
    "leftShoulder",
    "leftArm",
    "leftForeArm",
    "leftHand",
    "leftHandIndex1",
    "leftUpLeg",
    "leftLeg",
    "leftFoot",
    "leftToeBase",
)

RIGHT_LIMB_PARTS = (
    "rightShoulder",
    "rightArm",
    "rightForeArm",
    "rightHand",
    "rightHandIndex1",
    "rightUpLeg",
    "rightLeg",
    "rightFoot",
    "rightToeBase",
)

DEFAULT_BODY_COLOR = (0.92, 0.92, 0.92)
DEFAULT_LEFT_LIMB_COLOR = (0.78, 0.90, 1.0)
DEFAULT_RIGHT_LIMB_COLOR = (0.78, 1.0, 0.84)


def normalize_rgb(color: Sequence[float]) -> torch.Tensor:
    """Convert RGB values in either 0-1 or 0-255 range to a clamped float tensor."""
    rgb = torch.tensor(color, dtype=torch.float32)
    if rgb.numel() != 3:
        raise ValueError(f"Expected RGB color with 3 values, got {tuple(color)}")
    if rgb.max() > 1.0:
        rgb = rgb / 255.0
    return rgb.clamp(0.0, 1.0)


def load_smpl_segmentation(segmentation_path: Optional[Union[str, Path]] = None) -> dict[str, list[int]]:
    path = SMPL_SEGMENTATION_PATH if segmentation_path is None else Path(segmentation_path)
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_smpl_part_vertex_colors(
    num_verts: int,
    part_colors: Mapping[str, Sequence[float]],
    default_color: Sequence[float] = DEFAULT_BODY_COLOR,
    segmentation_path: Optional[Union[str, Path]] = None,
) -> torch.Tensor:
    """Return per-vertex colors shaped as ``(num_verts, 3)`` for SMPL meshes."""
    segmentation = load_smpl_segmentation(segmentation_path)
    colors = normalize_rgb(default_color).reshape(1, 3).repeat(num_verts, 1)

    for part, color in part_colors.items():
        ids = torch.tensor(segmentation.get(part, []), dtype=torch.long)
        ids = ids[(ids >= 0) & (ids < num_verts)]
        if ids.numel() > 0:
            colors[ids] = normalize_rgb(color)
    return colors


def build_smpl_limb_vertex_colors(
    num_verts: int,
    left_color: Sequence[float] = DEFAULT_LEFT_LIMB_COLOR,
    right_color: Sequence[float] = DEFAULT_RIGHT_LIMB_COLOR,
    body_color: Sequence[float] = DEFAULT_BODY_COLOR,
    segmentation_path: Optional[Union[str, Path]] = None,
) -> torch.Tensor:
    """Color left and right limbs differently while keeping torso/head in body color."""
    part_colors = {part: left_color for part in LEFT_LIMB_PARTS}
    part_colors.update({part: right_color for part in RIGHT_LIMB_PARTS})
    return build_smpl_part_vertex_colors(
        num_verts=num_verts,
        part_colors=part_colors,
        default_color=body_color,
        segmentation_path=segmentation_path,
    )
