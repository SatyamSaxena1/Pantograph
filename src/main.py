"""
Pantograph Tracking Pipeline
End-to-end pipeline for tracking railway pantograph contact points in 3D

Optimized for RTX 4050 Laptop GPU (6GB VRAM)
Components:
- Video Depth Anything: Sky removal & depth estimation
- YOLOv11: Pantograph detection
- SAM 2.1: Pantograph segmentation
- Open3D: 3D point cloud generation
"""

import os
import sys
import argparse
import time
from pathlib import Path
from typing import List, Optional, Tuple
import numpy as np
import cv2
from tqdm import tqdm

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config.settings import (
    DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, OUTPUTS_DIR, MODEL_DIR,
    GPU, FRAME, TRACKING, VIZ, ensure_dirs, print_config, get_device
)
from src.preprocessing.video_extractor import extract_frames
from src.preprocessing.frame_processor import process_frame, batch_process_frames
from src.detection.yolo_detector import YOLODetector, Detection
from src.depth.depth_estimator import DepthEstimator, DepthResult
from src.segmentation.sam3_segmenter import SAM2Segmenter, SegmentationResult
from src.depth.point_cloud_generator import generate_point_cloud, save_point_cloud
from src.tracking.contact_point_tracker import ContactPointTracker
from src.tracking.trajectory_analyzer import TrajectoryAnalyzer


class PantographPipeline:
    """
    Main pipeline for pantograph tracking
    
    Pipeline stages:
    1. Video extraction (FFmpeg)
    2. Depth estimation + Sky removal
    3. YOLO detection
    4. SAM segmentation
    5. Point cloud generation
    6. Contact point tracking
    7. Trajectory analysis
    """
    
    def __init__(
        self,
        video_path: str,
        output_dir: Optional[str] = None,
        batch_size: int = None,
        skip_depth: bool = False,
        skip_detection: bool = False,
        skip_segmentation: bool = False,
        visualize: bool = True
    ):
        """
        Initialize pipeline.
        
        Args:
            video_path: Path to input video
            output_dir: Output directory for results
            batch_size: Batch size for processing (default: from settings)
            skip_depth: Skip depth estimation
            skip_detection: Skip object detection
            skip_segmentation: Skip segmentation
            visualize: Generate visualizations
        """
        self.video_path = Path(video_path)
        if not self.video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")
        
        self.output_dir = Path(output_dir) if output_dir else Path(OUTPUTS_DIR)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.batch_size = batch_size or GPU.batch_size
        self.skip_depth = skip_depth
        self.skip_detection = skip_detection
        self.skip_segmentation = skip_segmentation
        self.visualize = visualize
        
        # Create output subdirectories
        self.frames_dir = self.output_dir / "frames"
        self.depth_dir = self.output_dir / "depth"
        self.masks_dir = self.output_dir / "masks"
        self.pointclouds_dir = self.output_dir / "pointclouds"
        self.viz_dir = self.output_dir / "visualizations"
        
        for d in [self.frames_dir, self.depth_dir, self.masks_dir, 
                  self.pointclouds_dir, self.viz_dir]:
            d.mkdir(exist_ok=True)
        
        # Initialize components (lazy loading)
        self._detector = None
        self._depth_estimator = None
        self._segmenter = None
        self._tracker = None
        self._analyzer = None
        
        print_config()
    
    @property
    def detector(self) -> YOLODetector:
        if self._detector is None:
            print("\nInitializing YOLO detector...")
            self._detector = YOLODetector()
        return self._detector
    
    @property
    def depth_estimator(self) -> DepthEstimator:
        if self._depth_estimator is None:
            print("\nInitializing Depth Estimator...")
            self._depth_estimator = DepthEstimator()
        return self._depth_estimator
    
    @property
    def segmenter(self) -> SAM2Segmenter:
        if self._segmenter is None:
            print("\nInitializing SAM 2.1 Segmenter...")
            self._segmenter = SAM2Segmenter()
        return self._segmenter
    
    @property
    def tracker(self) -> ContactPointTracker:
        if self._tracker is None:
            self._tracker = ContactPointTracker(max_length=TRACKING.max_history)
        return self._tracker
    
    @property
    def analyzer(self) -> TrajectoryAnalyzer:
        if self._analyzer is None:
            self._analyzer = TrajectoryAnalyzer()
        return self._analyzer
    
    def extract_video_frames(self, fps: int = None, max_frames: int = None) -> List[Path]:
        """
        Extract frames from video using FFmpeg.
        
        Args:
            fps: Frames per second to extract
            max_frames: Maximum number of frames to extract
            
        Returns:
            List of frame file paths
        """
        fps = fps or FRAME.extraction_fps
        print(f"\n{'='*60}")
        print(f"EXTRACTING FRAMES from {self.video_path.name}")
        print(f"  FPS: {fps}")
        print(f"  Max frames: {max_frames or 'all'}")
        print(f"  Output: {self.frames_dir}")
        print(f"{'='*60}")
        
        extract_frames(str(self.video_path), str(self.frames_dir), 
                      frame_rate=fps, max_frames=max_frames)
        
        # Get sorted frame paths
        frame_paths = sorted(self.frames_dir.glob("*.png"))
        print(f"Extracted {len(frame_paths)} frames")
        
        return frame_paths
    
    def load_frames(self, frame_paths: List[Path]) -> List[np.ndarray]:
        """Load frames from disk."""
        frames = []
        for fp in tqdm(frame_paths, desc="Loading frames"):
            frame = cv2.imread(str(fp))
            if frame is not None:
                frames.append(frame)
        return frames
    
    def process_frame_pipeline(
        self, 
        frame: np.ndarray,
        frame_idx: int
    ) -> dict:
        """
        Process a single frame through the pipeline.
        
        Args:
            frame: Input frame (BGR)
            frame_idx: Frame index
            
        Returns:
            Dictionary with all results
        """
        results = {
            'frame_idx': frame_idx,
            'frame': frame,
            'depth': None,
            'detections': [],
            'segmentations': [],
            'point_cloud': None,
            'contact_points': []
        }
        
        # 1. Depth estimation + Sky removal
        if not self.skip_depth:
            depth_result = self.depth_estimator.estimate(frame)
            results['depth'] = depth_result
            
            # Remove sky for cleaner detection
            frame_no_sky = self.depth_estimator.remove_sky(frame, depth_result)
            results['frame_no_sky'] = frame_no_sky
        else:
            frame_no_sky = frame
        
        # 2. Object detection
        if not self.skip_detection:
            detections = self.detector.detect(frame_no_sky)
            results['detections'] = detections
        
        # 3. Segmentation (using detection bboxes)
        if not self.skip_segmentation and results['detections']:
            segmentations = self.segmenter.segment_from_detections(
                frame, 
                results['detections']
            )
            results['segmentations'] = segmentations
        
        # 4. Point cloud generation (if depth available)
        if results['depth'] is not None:
            # Apply segmentation mask to depth
            depth_map = results['depth'].depth_map.copy()
            
            # Mask out sky
            depth_map[results['depth'].sky_mask == 1] = 0
            
            # Generate point cloud
            pcd = generate_point_cloud(depth_map, frame)
            results['point_cloud'] = pcd
        
        # 5. Extract contact points (center of top segmentation)
        for seg in results['segmentations']:
            if seg.contour is not None and len(seg.contour) > 0:
                # Find topmost point of contour (contact with wire)
                top_idx = np.argmin(seg.contour[:, 1])  # Min Y = top
                top_point = seg.contour[top_idx]
                
                # Convert to 3D using depth
                if results['depth'] is not None:
                    x, y = int(top_point[0]), int(top_point[1])
                    z = float(results['depth'].depth_map[y, x])
                    contact_3d = (float(x), float(y), z)
                    results['contact_points'].append(contact_3d)
                    self.tracker.update(contact_3d)
        
        return results
    
    def process_batch(self, frames: List[np.ndarray], start_idx: int = 0) -> List[dict]:
        """Process a batch of frames."""
        results = []
        for i, frame in enumerate(frames):
            result = self.process_frame_pipeline(frame, start_idx + i)
            results.append(result)
        return results
    
    def save_results(self, results: dict, frame_idx: int):
        """Save processing results to disk."""
        # Save depth visualization
        if results['depth'] is not None:
            depth_colored = self.depth_estimator.colorize_depth(results['depth'].depth_map)
            cv2.imwrite(
                str(self.depth_dir / f"depth_{frame_idx:04d}.png"),
                depth_colored
            )
        
        # Save segmentation masks
        for seg_idx, seg in enumerate(results['segmentations']):
            mask_path = self.masks_dir / f"mask_{frame_idx:04d}_{seg_idx}.png"
            cv2.imwrite(str(mask_path), seg.mask * 255)
        
        # Save point cloud
        if results['point_cloud'] is not None:
            pcd_path = self.pointclouds_dir / f"cloud_{frame_idx:04d}.ply"
            save_point_cloud(results['point_cloud'], str(pcd_path))
    
    def create_visualization(self, results: dict) -> np.ndarray:
        """Create combined visualization."""
        frame = results['frame'].copy()
        
        # Draw detections
        if results['detections']:
            frame = self.detector.draw_detections(frame, results['detections'])
        
        # Draw segmentations
        if results['segmentations']:
            frame = self.segmenter.draw_segmentation(frame, results['segmentations'])
        
        # Draw contact points
        for cp in results['contact_points']:
            x, y = int(cp[0]), int(cp[1])
            cv2.circle(frame, (x, y), 5, (0, 0, 255), -1)
            cv2.putText(
                frame, f"z={cp[2]:.2f}", (x + 10, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1
            )
        
        # Add depth overlay if available
        if results['depth'] is not None and VIZ.show_depth_map:
            depth_colored = self.depth_estimator.colorize_depth(results['depth'].depth_map)
            depth_small = cv2.resize(depth_colored, (frame.shape[1] // 4, frame.shape[0] // 4))
            frame[10:10 + depth_small.shape[0], 10:10 + depth_small.shape[1]] = depth_small
        
        return frame
    
    def run(self, max_frames: Optional[int] = None, save_video: bool = True, fps: int = None) -> dict:
        """
        Run the full pipeline.
        
        Args:
            max_frames: Maximum frames to process (None = all)
            save_video: Save output video
            fps: Frame extraction rate
            
        Returns:
            Pipeline results summary
        """
        print("\n" + "=" * 60)
        print("STARTING PANTOGRAPH TRACKING PIPELINE")
        print("=" * 60)
        
        ensure_dirs()
        start_time = time.time()
        
        # Extract frames (with max_frames limit)
        frame_paths = self.extract_video_frames(fps=fps, max_frames=max_frames)
        
        # Load frames
        frames = self.load_frames(frame_paths)
        
        # Initialize video writer if needed
        video_writer = None
        if save_video and self.visualize:
            h, w = frames[0].shape[:2]
            video_path = self.output_dir / "output.mp4"
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            video_writer = cv2.VideoWriter(str(video_path), fourcc, FRAME.fps, (w, h))
        
        # Process frames
        all_results = []
        print(f"\nProcessing {len(frames)} frames (batch_size={self.batch_size})...")
        
        for i in tqdm(range(0, len(frames), self.batch_size), desc="Processing"):
            batch = frames[i:i + self.batch_size]
            batch_results = self.process_batch(batch, start_idx=i)
            
            for result in batch_results:
                all_results.append(result)
                
                # Save individual results
                self.save_results(result, result['frame_idx'])
                
                # Create and save visualization
                if self.visualize:
                    viz = self.create_visualization(result)
                    cv2.imwrite(
                        str(self.viz_dir / f"viz_{result['frame_idx']:04d}.png"),
                        viz
                    )
                    if video_writer:
                        video_writer.write(viz)
        
        if video_writer:
            video_writer.release()
            print(f"\nOutput video saved: {video_path}")
        
        # Analyze trajectory
        contact_points = self.tracker.get_contact_points()
        trajectory_stats = {}
        if len(contact_points) > 0:
            trajectory_stats = self.analyzer.compute_statistics(contact_points)
        
        # Summary
        elapsed = time.time() - start_time
        summary = {
            'total_frames': len(frames),
            'processed_frames': len(all_results),
            'total_detections': sum(len(r['detections']) for r in all_results),
            'total_segmentations': sum(len(r['segmentations']) for r in all_results),
            'contact_points_tracked': len(contact_points),
            'trajectory_stats': trajectory_stats,
            'processing_time_sec': elapsed,
            'fps': len(frames) / elapsed if elapsed > 0 else 0,
            'output_dir': str(self.output_dir)
        }
        
        print("\n" + "=" * 60)
        print("PIPELINE COMPLETE")
        print("=" * 60)
        print(f"  Frames processed: {summary['processed_frames']}")
        print(f"  Total detections: {summary['total_detections']}")
        print(f"  Contact points tracked: {summary['contact_points_tracked']}")
        print(f"  Processing time: {elapsed:.1f}s ({summary['fps']:.1f} FPS)")
        print(f"  Output: {self.output_dir}")
        print("=" * 60)
        
        return summary


def main():
    parser = argparse.ArgumentParser(
        description="Pantograph Tracking Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --video path/to/video.mp4
  python main.py --video video.mp4 --max-frames 100 --no-viz
  python main.py --video video.mp4 --batch-size 2 --output ./results
        """
    )
    
    parser.add_argument(
        '--video', '-v',
        type=str,
        required=True,
        help='Path to input video file'
    )
    parser.add_argument(
        '--output', '-o',
        type=str,
        default=None,
        help='Output directory (default: data/outputs)'
    )
    parser.add_argument(
        '--max-frames', '-m',
        type=int,
        default=None,
        help='Maximum frames to process (default: all)'
    )
    parser.add_argument(
        '--batch-size', '-b',
        type=int,
        default=None,
        help='Batch size for processing (default: 4 for 6GB VRAM)'
    )
    parser.add_argument(
        '--no-depth',
        action='store_true',
        help='Skip depth estimation'
    )
    parser.add_argument(
        '--no-detection',
        action='store_true',
        help='Skip object detection'
    )
    parser.add_argument(
        '--no-segmentation',
        action='store_true',
        help='Skip segmentation'
    )
    parser.add_argument(
        '--no-viz',
        action='store_true',
        help='Disable visualization generation'
    )
    parser.add_argument(
        '--no-video',
        action='store_true',
        help='Do not save output video'
    )
    parser.add_argument(
        '--fps',
        type=int,
        default=5,
        help='Frame extraction rate (default: 5)'
    )
    
    args = parser.parse_args()
    
    # Initialize pipeline
    pipeline = PantographPipeline(
        video_path=args.video,
        output_dir=args.output,
        batch_size=args.batch_size,
        skip_depth=args.no_depth,
        skip_detection=args.no_detection,
        skip_segmentation=args.no_segmentation,
        visualize=not args.no_viz
    )
    
    # Run pipeline
    results = pipeline.run(
        max_frames=args.max_frames,
        save_video=not args.no_video,
        fps=args.fps
    )
    
    return results


if __name__ == "__main__":
    main()