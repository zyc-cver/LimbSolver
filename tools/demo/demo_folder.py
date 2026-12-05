import argparse
from pathlib import Path
from tqdm import tqdm
from hmr4d.utils.pylogger import Log
import subprocess
import os
import cv2


def get_video_frame_count(video_path):
    """Get the total number of frames in a video."""
    cap = cv2.VideoCapture(str(video_path))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return frame_count


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-f", "--folder", default="videos", type=str)
    parser.add_argument("-d", "--output_root", type=str, default="outputs/demo_folder")
    parser.add_argument("-s", "--static_cam", default=True, help="If true, skip DPVO")
    parser.add_argument("-p", "--preprocess_only", action="store_true", default=True, help="If set, only run preprocessing")
    args = parser.parse_args()

    folder = Path(args.folder)
    output_root = args.output_root

    # Run demo.py for each .mp4 file
    all_video_paths = sorted(list(folder.glob("*.mp4")) + list(folder.glob("*.MP4")))
    # Filter out videos with 'mask' in the name
    mp4_paths = [p for p in all_video_paths if 'mask' not in p.name]
    Log.info(f"Found {len(all_video_paths)} total .mp4 files, using {len(mp4_paths)} files after filtering out 'mask' videos")
    
    for mp4_path in tqdm(mp4_paths):
        # Check if output folder already exists
        output_folder = os.path.join(output_root, mp4_path.stem)
        if os.path.exists(output_folder):
            Log.info(f"Skipping {mp4_path.name}: output folder already exists at {output_folder}")
            continue
        
        # Check frame count and skip if > 3700 frames
        frame_count = get_video_frame_count(mp4_path)
        if frame_count > 3700:
            Log.info(f"Skipping {mp4_path.name}: video has {frame_count} frames (> 3700)")
            continue
            
        command = ["python", "tools/demo/extract_feature.py", "--video", str(mp4_path)]
        if output_root is not None:
            command += ["--output_root", output_root]
        if args.static_cam:
            command += ["-s", 'True']
        if args.preprocess_only:
            command += ["--preprocess_only"]
        Log.info(f"Running: {' '.join(command)}")
        subprocess.run(command, env=dict(os.environ), check=True)
