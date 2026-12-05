from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable, Mapping

import cv2


DEFAULT_FOLDER = Path("videos")
DEFAULT_OUTPUT_ROOT = Path("outputs/wild_batch")
DEFAULT_GPU = "0"
DEFAULT_HEARTBEAT_SECONDS = 30.0


@dataclass(frozen=True)
class VideoJob:
    name: str
    video_path: Path
    output_dir: Path
    bbox_path: Path
    bbox_cached: bool
    frame_count: int


@dataclass(frozen=True)
class ProgressSnapshot:
    completed_frames: int
    estimated_current_frames: float
    progress_percent: float
    elapsed_seconds: float
    seconds_per_frame: float | None
    eta_seconds: float | None
    success: int
    skipped: int
    failed: int


class ProgressTracker:
    def __init__(self, total_videos: int, total_frames: int, started_at: float | None = None):
        self.total_videos = total_videos
        self.total_frames = total_frames
        self.started_at = time.monotonic() if started_at is None else started_at
        self.completed_frames = 0
        self.timed_frames = 0
        self.timed_seconds = 0.0
        self.success = 0
        self.skipped = 0
        self.failed = 0

    def record_success(self, frame_count: int, duration_seconds: float) -> None:
        self.completed_frames += frame_count
        self.timed_frames += frame_count
        self.timed_seconds += duration_seconds
        self.success += 1

    def record_skipped(self, frame_count: int) -> None:
        self.completed_frames += frame_count
        self.skipped += 1

    def record_failure(self, frame_count: int) -> None:
        self.completed_frames += frame_count
        self.failed += 1

    def snapshot(
        self,
        *,
        now: float | None = None,
        current_frames: int | None = None,
        current_started_at: float | None = None,
    ) -> ProgressSnapshot:
        now = time.monotonic() if now is None else now
        seconds_per_frame = None
        if self.timed_frames > 0:
            seconds_per_frame = self.timed_seconds / self.timed_frames

        estimated_current_frames = 0.0
        if seconds_per_frame and current_frames is not None and current_started_at is not None:
            current_elapsed = max(0.0, now - current_started_at)
            estimated_current_frames = min(float(current_frames), current_elapsed / seconds_per_frame)

        estimated_done = min(float(self.total_frames), self.completed_frames + estimated_current_frames)
        progress_percent = 100.0 if self.total_frames == 0 else estimated_done / self.total_frames * 100.0
        eta_seconds = None
        if seconds_per_frame is not None:
            eta_seconds = max(0.0, self.total_frames - estimated_done) * seconds_per_frame

        return ProgressSnapshot(
            completed_frames=self.completed_frames,
            estimated_current_frames=estimated_current_frames,
            progress_percent=progress_percent,
            elapsed_seconds=max(0.0, now - self.started_at),
            seconds_per_frame=seconds_per_frame,
            eta_seconds=eta_seconds,
            success=self.success,
            skipped=self.skipped,
            failed=self.failed,
        )


def format_duration(seconds: float) -> str:
    total_seconds = max(0, int(round(seconds)))
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def get_video_frame_count(video_path: Path) -> int:
    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise ValueError(f"cannot open video: {video_path}")
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    finally:
        capture.release()
    if frame_count <= 0:
        raise ValueError(f"video has no frames: {video_path}")
    return frame_count


def _load_and_validate_bbox(bbox_path: Path, video_frame_count: int) -> None:
    if not bbox_path.is_file():
        raise ValueError(f"missing bbox: {bbox_path}")
    import torch

    bbox = torch.load(bbox_path, map_location="cpu", weights_only=True)
    if not isinstance(bbox, dict):
        raise ValueError(f"bbox must be a dict: {bbox_path}")
    for key, width in (("bbx_xyxy", 4), ("bbx_xys", 3)):
        if key not in bbox or not isinstance(bbox[key], torch.Tensor):
            raise ValueError(f"bbox is missing tensor '{key}': {bbox_path}")
        shape = tuple(bbox[key].shape)
        if shape != (video_frame_count, width):
            if shape and shape[0] != video_frame_count:
                raise ValueError(
                    f"bbox frame count {shape[0]} != video frame count {video_frame_count}: {bbox_path}"
                )
            raise ValueError(
                f"bbox tensor '{key}' has shape {shape}, expected ({video_frame_count}, {width}): {bbox_path}"
            )


def discover_jobs(
    folder: Path,
    output_root: Path,
    *,
    bbox_mode: str = "required",
    limit: int | None = None,
    frame_counter: Callable[[Path], int] = get_video_frame_count,
) -> list[VideoJob]:
    folder = Path(folder).resolve()
    output_root = Path(output_root).resolve()
    if not folder.is_dir():
        raise ValueError(f"video folder does not exist: {folder}")
    if not output_root.is_dir():
        raise ValueError(f"output root does not exist: {output_root}")
    if bbox_mode not in {"required", "auto"}:
        raise ValueError("bbox_mode must be one of: required, auto")
    if limit is not None and limit <= 0:
        raise ValueError("limit must be greater than zero")

    video_paths = sorted(
        path
        for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() == ".mp4" and "mask" not in path.name.lower()
    )
    if limit is not None:
        video_paths = video_paths[:limit]

    jobs = []
    for video_path in video_paths:
        frame_count = frame_counter(video_path)
        output_dir = output_root / video_path.stem
        bbox_path = output_dir / "preprocess" / "bbx.pt"
        bbox_cached = bbox_path.is_file()
        if bbox_cached:
            _load_and_validate_bbox(bbox_path, frame_count)
        elif bbox_mode == "required":
            raise ValueError(f"missing bbox: {bbox_path}")
        jobs.append(
            VideoJob(
                name=video_path.stem,
                video_path=video_path,
                output_dir=output_dir,
                bbox_path=bbox_path,
                bbox_cached=bbox_cached,
                frame_count=frame_count,
            )
        )
    if not jobs:
        raise ValueError(f"no .mp4 videos found in {folder}")
    return jobs


def bbox_cache_counts(jobs: list[VideoJob]) -> tuple[int, int]:
    cached = sum(job.bbox_cached for job in jobs)
    return cached, len(jobs) - cached


def completion_paths(job: VideoJob, refine_joints: str = "legs") -> tuple[Path, ...]:
    suffix = {"legs": "", "arms": "_arms", "limbs": "_limbs"}[refine_joints]
    return (
        job.output_dir / "preprocess" / f"refine_vitpose{suffix}.pt",
        job.output_dir / f"hmr4d_results_refine_stage2_top1{suffix}.pt",
        job.output_dir / f"hmr4d_results_refine{suffix}.pt",
        job.output_dir / f"topk_motion{suffix}" / "selected_kp2d_motion_consistency.pt",
        job.output_dir / f"topk_motion{suffix}" / "topk_motion_candidate_features.csv",
        job.output_dir / f"topk_motion{suffix}" / "topk_motion_segment_choices.csv",
    )


def is_job_complete(job: VideoJob, refine_joints: str = "legs") -> bool:
    return all(path.is_file() for path in completion_paths(job, refine_joints))


def build_child_command(
    python_executable: Path,
    job: VideoJob,
    output_root: Path,
    refine_joints: str = "legs",
) -> list[str]:
    return [
        str(python_executable),
        "-m",
        "tools.demo.extract_feature",
        "--video",
        str(job.video_path),
        "--output_root",
        str(output_root),
        "-s",
        "true",
        "--skip_render",
        "--refine-joints",
        refine_joints,
    ]


def build_child_env(gpu: str, base_env: Mapping[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ if base_env is None else base_env)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    return env


def _print_progress(
    label: str,
    tracker: ProgressTracker,
    *,
    job: VideoJob | None = None,
    job_index: int | None = None,
    gpu: str,
    current_started_at: float | None = None,
) -> None:
    snapshot = tracker.snapshot(
        current_frames=None if job is None else job.frame_count,
        current_started_at=current_started_at,
    )
    eta_text = "calibrating"
    finish_text = "unknown"
    if snapshot.eta_seconds is not None:
        eta_text = format_duration(snapshot.eta_seconds)
        finish_text = (datetime.now() + timedelta(seconds=snapshot.eta_seconds)).strftime("%Y-%m-%d %H:%M")

    identity = ""
    if job is not None and job_index is not None:
        identity = (
            f" video={job_index}/{tracker.total_videos} name={job.name}"
            f" frames={job.frame_count} gpu={gpu}"
        )
    print(
        f"[{label}]{identity}\n"
        f"progress={snapshot.progress_percent:.2f}% "
        f"completed_frames={snapshot.completed_frames}/{tracker.total_frames}\n"
        f"elapsed={format_duration(snapshot.elapsed_seconds)} eta={eta_text} finish_at={finish_text}\n"
        f"success={snapshot.success} skipped={snapshot.skipped} failed={snapshot.failed}",
        flush=True,
    )


def _run_job(
    job: VideoJob,
    *,
    python_executable: Path,
    output_root: Path,
    gpu: str,
    heartbeat_seconds: float,
    repo_root: Path,
    log_path: Path,
    heartbeat: Callable[[], None],
    refine_joints: str = "legs",
) -> tuple[bool, float, str]:
    command = build_child_command(
        python_executable, job, output_root, refine_joints=refine_joints
    )
    env = build_child_env(gpu)
    started_at = time.monotonic()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log_file:
        log_file.write(f"\n[{datetime.now().isoformat()}] {' '.join(command)}\n")
        log_file.flush()
        process = subprocess.Popen(
            command,
            cwd=repo_root,
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
        )
        try:
            while True:
                try:
                    return_code = process.wait(timeout=heartbeat_seconds)
                    break
                except subprocess.TimeoutExpired:
                    heartbeat()
        except KeyboardInterrupt:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            raise

    duration = time.monotonic() - started_at
    if return_code != 0:
        return False, duration, f"child exited with code {return_code}; see {log_path}"
    missing = [
        str(path)
        for path in completion_paths(job, refine_joints)
        if not path.is_file()
    ]
    if missing:
        return False, duration, f"child exited successfully but outputs are missing: {', '.join(missing)}"
    return True, duration, ""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run stable-ambiguity Top-K GVHMR on a video folder.")
    parser.add_argument("--folder", type=Path, default=DEFAULT_FOLDER)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--gpu", default=DEFAULT_GPU)
    parser.add_argument(
        "--refine-joints",
        choices=("legs", "arms", "limbs"),
        default="legs",
        help="LimbSolver joint set passed to each Stage-2/Stage-3 child process.",
    )
    parser.add_argument(
        "--bbox-mode",
        choices=("required", "auto"),
        default="required",
        help="Require cached bbox files or detect missing bbox files in child jobs.",
    )
    parser.add_argument("--heartbeat-seconds", type=float, default=DEFAULT_HEARTBEAT_SECONDS)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args(argv)
    if args.heartbeat_seconds <= 0:
        parser.error("--heartbeat-seconds must be greater than zero")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be greater than zero")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    jobs = discover_jobs(
        args.folder,
        output_root,
        bbox_mode=args.bbox_mode,
        limit=args.limit,
    )
    total_frames = sum(job.frame_count for job in jobs)
    bbox_cached, bbox_to_detect = bbox_cache_counts(jobs)
    tracker = ProgressTracker(total_videos=len(jobs), total_frames=total_frames)
    print(
        f"videos={len(jobs)} total_frames={total_frames} gpu={args.gpu} "
        f"bbox_cached={bbox_cached} bbox_to_detect={bbox_to_detect}",
        flush=True,
    )

    if args.dry_run:
        complete = sum(is_job_complete(job, args.refine_joints) for job in jobs)
        failed_markers = sum((job.output_dir / ".topk_failed").is_file() for job in jobs)
        print(
            f"[DRY-RUN] valid={len(jobs)} complete={complete} "
            f"pending={len(jobs) - complete} failed_markers={failed_markers} "
            f"bbox_cached={bbox_cached} bbox_to_detect={bbox_to_detect}",
            flush=True,
        )
        return 0

    repo_root = Path(__file__).resolve().parents[2]
    python_executable = Path(sys.executable).resolve()
    log_root = output_root / "_batch_topk_logs"
    log_root.mkdir(parents=True, exist_ok=True)

    for index, job in enumerate(jobs, start=1):
        if is_job_complete(job, args.refine_joints):
            tracker.record_skipped(job.frame_count)
            _print_progress("SKIPPED", tracker, job=job, job_index=index, gpu=args.gpu)
            continue

        failure_marker = job.output_dir / ".topk_failed"
        if failure_marker.is_file() and not args.retry_failed:
            tracker.record_failure(job.frame_count)
            _print_progress("KNOWN-FAILURE", tracker, job=job, job_index=index, gpu=args.gpu)
            continue
        if args.retry_failed:
            failure_marker.unlink(missing_ok=True)

        current_started_at = time.monotonic()
        _print_progress(
            "RUNNING",
            tracker,
            job=job,
            job_index=index,
            gpu=args.gpu,
            current_started_at=current_started_at,
        )
        success, duration, error = _run_job(
            job,
            python_executable=python_executable,
            output_root=output_root,
            gpu=args.gpu,
            heartbeat_seconds=args.heartbeat_seconds,
            repo_root=repo_root,
            log_path=log_root / f"{job.name}.log",
            refine_joints=args.refine_joints,
            heartbeat=lambda: _print_progress(
                "RUNNING",
                tracker,
                job=job,
                job_index=index,
                gpu=args.gpu,
                current_started_at=current_started_at,
            ),
        )
        if success:
            failure_marker.unlink(missing_ok=True)
            tracker.record_success(job.frame_count, duration)
            _print_progress("DONE", tracker, job=job, job_index=index, gpu=args.gpu)
        else:
            failure_marker.write_text(
                f"{datetime.now().isoformat()} {error}\n",
                encoding="utf-8",
            )
            tracker.record_failure(job.frame_count)
            print(f"[ERROR] {job.name}: {error}", file=sys.stderr, flush=True)
            _print_progress("FAILED", tracker, job=job, job_index=index, gpu=args.gpu)

    _print_progress("SUMMARY", tracker, gpu=args.gpu)
    return 1 if tracker.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
