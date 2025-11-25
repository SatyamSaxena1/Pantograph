"""
Video Frame Extractor
Supports FFmpeg (if available) or OpenCV fallback
"""

import subprocess
import os
import shutil
from pathlib import Path
from typing import List, Optional
import cv2


def extract_frames(
    video_path: str, 
    output_dir: str, 
    frame_rate: int = 1,
    max_frames: int = None,
    use_opencv: bool = None
) -> List[str]:
    """
    Extract frames from video file.
    
    Uses FFmpeg if available, otherwise falls back to OpenCV.
    
    Args:
        video_path: Path to input video
        output_dir: Directory to save extracted frames
        frame_rate: Frames per second to extract
        max_frames: Maximum number of frames to extract
        use_opencv: Force OpenCV extraction (None = auto-detect)
        
    Returns:
        List of extracted frame paths
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Check if FFmpeg is available
    ffmpeg_available = shutil.which('ffmpeg') is not None
    
    if use_opencv is None:
        use_opencv = not ffmpeg_available
    
    if use_opencv or not ffmpeg_available:
        print("Using OpenCV for frame extraction...")
        return extract_frames_opencv(video_path, output_dir, frame_rate, max_frames)
    else:
        print("Using FFmpeg for frame extraction...")
        return extract_frames_ffmpeg(video_path, output_dir, frame_rate)


def extract_frames_ffmpeg(
    video_path: str, 
    output_dir: str, 
    frame_rate: int = 1
) -> List[str]:
    """Extract frames using FFmpeg."""
    output_pattern = os.path.join(output_dir, 'frame_%04d.png')
    
    command = [
        'ffmpeg',
        '-i', video_path,
        '-vf', f'fps={frame_rate}',
        '-q:v', '2',  # High quality
        output_pattern,
        '-y'  # Overwrite existing files
    ]
    
    try:
        subprocess.run(command, check=True, capture_output=True)
    except subprocess.CalledProcessError as e:
        print(f"FFmpeg error: {e.stderr.decode()}")
        raise
    
    # Return list of extracted frames
    frames = sorted(Path(output_dir).glob('frame_*.png'))
    return [str(f) for f in frames]


def extract_frames_opencv(
    video_path: str, 
    output_dir: str, 
    frame_rate: int = 1,
    max_frames: int = None
) -> List[str]:
    """Extract frames using OpenCV (fallback when FFmpeg not available)."""
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
    
    # Get video properties
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / video_fps if video_fps > 0 else 0
    
    print(f"Video: {video_fps:.1f} FPS, {total_frames} frames, {duration:.1f}s")
    
    # Calculate frame interval
    if frame_rate >= video_fps:
        frame_interval = 1
    else:
        frame_interval = int(video_fps / frame_rate)
    
    extracted_frames = []
    frame_idx = 0
    saved_count = 0
    
    # Calculate expected frames for progress
    expected_frames = total_frames // frame_interval
    if max_frames:
        expected_frames = min(expected_frames, max_frames)
    
    from tqdm import tqdm
    pbar = tqdm(total=expected_frames, desc="Extracting frames")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Save frame at specified interval
        if frame_idx % frame_interval == 0:
            output_path = os.path.join(output_dir, f'frame_{saved_count:04d}.png')
            cv2.imwrite(output_path, frame)
            extracted_frames.append(output_path)
            saved_count += 1
            pbar.update(1)
            
            # Check max_frames limit
            if max_frames and saved_count >= max_frames:
                break
        
        frame_idx += 1
    
    pbar.close()
    cap.release()
    
    print(f"Extracted {saved_count} frames from {frame_idx} total")
    return extracted_frames


def get_video_info(video_path: str) -> dict:
    """Get video metadata."""
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")
    
    info = {
        'fps': cap.get(cv2.CAP_PROP_FPS),
        'frame_count': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        'duration': cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
    }
    
    cap.release()
    return info


def main():
    video_path = 'path/to/your/video.mp4'
    output_dir = 'path/to/output/frames'
    extract_frames(video_path, output_dir)


if __name__ == "__main__":
    main()