"""
SAM 3 (Segment Anything Model 3) Segmenter for Pantograph Outline Extraction
Optimized for RTX 4050 Laptop GPU (6GB VRAM)

SAM 3 Features:
- Promptable Concept Segmentation (PCS): Text prompts like "pantograph"
- Image exemplar prompts: Use bounding box examples
- Video tracking with concept persistence
- ~840M parameters, ~3.4GB model size

Note: SAM 3 was released by Meta on November 20th, 2025.
Ultralytics integration is in progress - this code will use SAM 3 once available.
"""

import torch
import numpy as np
import cv2
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any, Union
from dataclasses import dataclass

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from src.config.settings import SAM2 as SAM_CONFIG, GPU, MODEL_DIR


@dataclass
class SegmentationResult:
    """Segmentation result for a single object"""
    mask: np.ndarray           # Binary mask (H, W)
    score: float               # Confidence score
    bbox: Optional[Tuple[float, float, float, float]] = None  # Source bbox
    contour: Optional[np.ndarray] = None  # Outline contour points
    class_name: Optional[str] = None  # Detected concept name


class SAM3Segmenter:
    """
    SAM 3 Segmenter - Segment Anything with Concepts
    Optimized for RTX 4050 6GB VRAM
    
    Key capabilities:
    - Text prompts: "pantograph", "overhead wire", "contact strip"
    - Bounding box exemplars from YOLO detections
    - Video tracking with temporal consistency
    
    Model sizes:
    - SAM 3: ~840M params, ~3.4GB (requires ~4GB VRAM)
    """
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        device: str = None,
        use_fp16: bool = None
    ):
        """
        Initialize SAM 3 segmenter.
        
        Args:
            model_path: Path to SAM 3 weights (auto-downloads if None)
            device: Compute device
            use_fp16: Use half precision (bfloat16)
        """
        self.model_path = model_path or "sam3.pt"
        self.device = device or GPU.device
        self.use_fp16 = use_fp16 if use_fp16 is not None else GPU.use_fp16
        
        self.model = None
        self._current_image = None
        self._use_ultralytics = False
        
        self._load_model()
    
    def _load_model(self):
        """Load SAM 3 model from Ultralytics"""
        print(f"Loading SAM 3 model...")
        
        try:
            # Try Ultralytics SAM 3 (preferred method)
            from ultralytics import SAM
            
            print(f"Loading SAM 3 from Ultralytics: {self.model_path}")
            self.model = SAM(self.model_path)
            self._use_ultralytics = True
            print("SAM 3 loaded successfully via Ultralytics!")
            
        except Exception as e:
            print(f"SAM 3 Ultralytics loading failed: {e}")
            print("\nSAM 3 Integration Status:")
            print("  - SAM 3 was released by Meta on November 20th, 2025")
            print("  - Ultralytics integration is in progress")
            print("  - Please update ultralytics: pip install -U ultralytics")
            print("\nFalling back to SAM 2 or alternative...")
            self._load_fallback()
    
    def _load_fallback(self):
        """Load SAM 2 as fallback until SAM 3 is fully integrated"""
        try:
            from ultralytics import SAM
            
            # Try SAM 2 models available in Ultralytics
            sam2_models = ["sam2.1_l.pt", "sam2_l.pt", "sam_l.pt", "mobile_sam.pt"]
            
            for model_name in sam2_models:
                try:
                    print(f"Trying fallback model: {model_name}")
                    self.model = SAM(model_name)
                    self._use_ultralytics = True
                    print(f"Loaded {model_name} as fallback")
                    return
                except:
                    continue
            
            raise RuntimeError("No SAM models available")
            
        except Exception as e:
            print(f"Fallback loading failed: {e}")
            print("\nPlease ensure ultralytics is installed:")
            print("  pip install ultralytics")
            self.model = None
    
    def segment_with_text(
        self,
        image: np.ndarray,
        prompt: str,
        confidence: float = 0.25
    ) -> List[SegmentationResult]:
        """
        Segment all instances of a concept using text prompt.
        
        SAM 3's key feature: Promptable Concept Segmentation (PCS)
        
        Args:
            image: Input image (BGR or RGB)
            prompt: Text description (e.g., "pantograph", "overhead wire")
            confidence: Minimum confidence threshold
            
        Returns:
            List of SegmentationResult for all matching instances
        """
        if self.model is None:
            print("Warning: SAM model not loaded")
            return []
        
        try:
            # SAM 3 text prompt API (Ultralytics)
            results = self.model(image, prompt=prompt, conf=confidence)
            return self._parse_results(results, prompt)
        except TypeError:
            # Fallback if text prompts not supported yet
            print(f"Text prompts not yet supported, using automatic segmentation")
            return self.segment_automatic(image)
        except Exception as e:
            print(f"Text segmentation error: {e}")
            return []
    
    def segment_with_bbox(
        self,
        image: np.ndarray,
        bboxes: List[Tuple[float, float, float, float]],
        labels: Optional[List[int]] = None
    ) -> List[SegmentationResult]:
        """
        Segment objects within bounding boxes (exemplar prompts).
        
        Args:
            image: Input image
            bboxes: List of bounding boxes [(x1,y1,x2,y2), ...]
            labels: List of labels (1=positive, 0=negative exemplar)
            
        Returns:
            List of SegmentationResult objects
        """
        if self.model is None:
            return []
        
        if labels is None:
            labels = [1] * len(bboxes)
        
        try:
            results = self.model(image, bboxes=bboxes, labels=labels)
            return self._parse_results(results)
        except Exception as e:
            print(f"Bbox segmentation error: {e}")
            return []
    
    def segment_with_points(
        self,
        image: np.ndarray,
        points: List[Tuple[int, int]],
        labels: List[int]
    ) -> List[SegmentationResult]:
        """
        Segment using point prompts (SAM 2 style, backward compatible).
        
        Args:
            image: Input image
            points: List of (x, y) coordinates
            labels: List of labels (1=foreground, 0=background)
            
        Returns:
            List of SegmentationResult objects
        """
        if self.model is None:
            return []
        
        try:
            results = self.model(image, points=points, labels=labels)
            return self._parse_results(results)
        except Exception as e:
            print(f"Point segmentation error: {e}")
            return []
    
    def segment_automatic(
        self,
        image: np.ndarray,
        points_per_side: int = 32
    ) -> List[SegmentationResult]:
        """
        Automatic mask generation (segment everything).
        
        Args:
            image: Input image
            points_per_side: Grid density for automatic prompting
            
        Returns:
            List of all detected segments
        """
        if self.model is None:
            return []
        
        try:
            results = self.model(image)
            return self._parse_results(results)
        except Exception as e:
            print(f"Automatic segmentation error: {e}")
            return []
    
    def segment_pantograph(
        self,
        image: np.ndarray,
        yolo_bbox: Optional[Tuple[float, float, float, float]] = None
    ) -> List[SegmentationResult]:
        """
        Segment pantograph using best available method.
        
        Priority:
        1. Text prompt "pantograph" (SAM 3 PCS)
        2. Bounding box exemplar (if YOLO detection provided)
        3. Automatic segmentation
        
        Args:
            image: Input image
            yolo_bbox: Optional bounding box from YOLO detector
            
        Returns:
            List of pantograph segmentation results
        """
        # Try text prompt first (SAM 3 feature)
        results = self.segment_with_text(image, "pantograph")
        
        if not results and yolo_bbox:
            # Use YOLO bbox as exemplar
            results = self.segment_with_bbox(image, [yolo_bbox], [1])
        
        if not results:
            # Try related concepts
            for concept in ["overhead wire contact", "train roof equipment", "electrical connector"]:
                results = self.segment_with_text(image, concept)
                if results:
                    break
        
        return results
    
    def segment_from_detections(
        self,
        image: np.ndarray,
        detections: List[Any],
        class_filter: Optional[List[str]] = None
    ) -> List[SegmentationResult]:
        """
        Segment all detected objects using their bounding boxes.
        
        Args:
            image: Input image
            detections: List of Detection objects from YOLO
            class_filter: Only segment these classes
            
        Returns:
            List of SegmentationResult objects
        """
        results = []
        
        for det in detections:
            if class_filter and det.class_name not in class_filter:
                continue
            
            seg_results = self.segment_with_bbox(image, [det.bbox], [1])
            for seg in seg_results:
                seg.class_name = det.class_name
            results.extend(seg_results)
        
        return results
    
    def _parse_results(
        self, 
        results, 
        concept_name: Optional[str] = None
    ) -> List[SegmentationResult]:
        """Parse Ultralytics SAM results into SegmentationResult objects"""
        parsed = []
        
        if results is None or len(results) == 0:
            return parsed
        
        result = results[0]  # First result object
        
        if result.masks is None:
            return parsed
        
        masks = result.masks.data.cpu().numpy()
        
        # Get boxes and confidence if available
        boxes = result.boxes.xyxy.cpu().numpy() if result.boxes is not None else None
        confs = result.boxes.conf.cpu().numpy() if result.boxes is not None else None
        
        for i in range(len(masks)):
            mask = masks[i].astype(np.uint8)
            
            # Extract contour
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            contour = max(contours, key=cv2.contourArea).squeeze() if contours else None
            
            # Get bbox and confidence
            bbox = tuple(boxes[i]) if boxes is not None and i < len(boxes) else None
            score = float(confs[i]) if confs is not None and i < len(confs) else 1.0
            
            parsed.append(SegmentationResult(
                mask=mask,
                score=score,
                bbox=bbox,
                contour=contour,
                class_name=concept_name
            ))
        
        return parsed
    
    def draw_segmentation(
        self,
        image: np.ndarray,
        results: List[SegmentationResult],
        alpha: float = 0.5,
        color: Tuple[int, int, int] = (0, 255, 0),
        draw_contour: bool = True,
        contour_thickness: int = 2
    ) -> np.ndarray:
        """Draw segmentation masks on image."""
        output = image.copy()
        
        for result in results:
            # Create colored mask
            mask_colored = np.zeros_like(output)
            mask_colored[result.mask > 0] = color
            
            # Blend
            output = cv2.addWeighted(output, 1.0, mask_colored, alpha, 0)
            
            # Draw contour
            if draw_contour and result.contour is not None and len(result.contour) > 0:
                contour = result.contour.reshape(-1, 1, 2)
                cv2.drawContours(output, [contour], -1, color, contour_thickness)
            
            # Draw label if available
            if result.class_name and result.bbox:
                x1, y1 = int(result.bbox[0]), int(result.bbox[1])
                label = f"{result.class_name}: {result.score:.2f}"
                cv2.putText(output, label, (x1, y1 - 10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        
        return output
    
    def get_pantograph_outline(
        self,
        image: np.ndarray,
        bbox: Optional[Tuple[float, float, float, float]] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get pantograph outline mask and contour points.
        
        Args:
            image: Input image
            bbox: Optional bounding box from YOLO
            
        Returns:
            Tuple of (binary_mask, contour_points)
        """
        results = self.segment_pantograph(image, bbox)
        
        if not results:
            h, w = image.shape[:2]
            return np.zeros((h, w), dtype=np.uint8), np.array([])
        
        best = max(results, key=lambda x: x.score)
        contour = best.contour if best.contour is not None else np.array([])
        
        return best.mask, contour


# Video predictor for SAM 3
class SAM3VideoPredictor:
    """
    SAM 3 Video Predictor for tracking concepts across video frames.
    
    Tracks all instances of a concept (e.g., "pantograph") throughout a video
    with temporal consistency.
    """
    
    def __init__(
        self,
        model_path: str = "sam3.pt",
        imgsz: int = 1024,
        conf: float = 0.25
    ):
        self.model_path = model_path
        self.imgsz = imgsz
        self.conf = conf
        self.predictor = None
        
        self._load_predictor()
    
    def _load_predictor(self):
        """Load SAM 3 video predictor"""
        try:
            from ultralytics.models.sam import SAM3VideoPredictor as UltraSAM3VP
            self.predictor = UltraSAM3VP(
                model=self.model_path,
                imgsz=self.imgsz,
                conf=self.conf
            )
            print("SAM 3 Video Predictor loaded")
        except ImportError:
            print("SAM3VideoPredictor not yet available in ultralytics")
            print("Video tracking will use frame-by-frame segmentation")
            self.predictor = None
    
    def track_concept(
        self,
        video_path: str,
        prompt: str,
        output_path: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Track all instances of a concept throughout a video.
        
        Args:
            video_path: Path to input video
            prompt: Concept to track (e.g., "pantograph")
            output_path: Optional path to save annotated video
            
        Returns:
            List of frame results with masks and tracks
        """
        if self.predictor is not None:
            return self.predictor(source=video_path, prompt=prompt)
        else:
            # Fallback: frame-by-frame
            return self._track_framewise(video_path, prompt)
    
    def _track_framewise(self, video_path: str, prompt: str) -> List[Dict]:
        """Fallback frame-by-frame tracking"""
        segmenter = SAM3Segmenter()
        cap = cv2.VideoCapture(video_path)
        results = []
        
        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            masks = segmenter.segment_with_text(frame, prompt)
            results.append({
                'frame_idx': frame_idx,
                'masks': masks
            })
            frame_idx += 1
        
        cap.release()
        return results


# Backward compatibility alias
SAM2Segmenter = SAM3Segmenter


def segment_pantograph(frame: np.ndarray, segmenter: Optional[SAM3Segmenter] = None) -> np.ndarray:
    """Backward compatible function for pantograph segmentation."""
    if segmenter is None:
        segmenter = SAM3Segmenter()
    
    results = segmenter.segment_pantograph(frame)
    
    if results:
        return results[0].mask
    return np.zeros(frame.shape[:2], dtype=np.uint8)


# Testing
if __name__ == "__main__":
    print("Testing SAM 3 Segmenter...")
    
    segmenter = SAM3Segmenter()
    
    if segmenter.model is not None:
        # Test with dummy image
        test_img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
        
        # Test text prompt
        print("\nTesting text prompt segmentation...")
        results = segmenter.segment_with_text(test_img, "object")
        print(f"Text prompt results: {len(results)} masks")
        
        # Test bbox
        print("\nTesting bbox segmentation...")
        results = segmenter.segment_with_bbox(test_img, [(100, 100, 300, 300)])
        print(f"Bbox results: {len(results)} masks")
        
        print("\nSAM 3 segmenter ready!")
    else:
        print("\nSAM 3 not available. Please update ultralytics:")
        print("  pip install -U ultralytics")