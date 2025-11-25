"""
YOLOv11 Detector for Pantograph Detection
Optimized for RTX 4050 Laptop GPU (6GB VRAM)
Uses Ultralytics YOLOv11 with torch.compile() and TensorRT export support
"""

import torch
import numpy as np
import cv2
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any, Union
from dataclasses import dataclass

try:
    from ultralytics import YOLO
except ImportError:
    raise ImportError("Please install ultralytics: pip install ultralytics")

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from src.config.settings import YOLO as YOLO_CONFIG, GPU, MODEL_DIR


@dataclass
class Detection:
    """Single detection result"""
    bbox: Tuple[float, float, float, float]  # x1, y1, x2, y2
    confidence: float
    class_id: int
    class_name: str
    mask: Optional[np.ndarray] = None  # For instance segmentation


class YOLODetector:
    """
    YOLOv11 Detector optimized for RTX 4050 6GB VRAM
    
    Features:
    - Automatic model download
    - torch.compile() optimization
    - TensorRT export and inference
    - Batch processing
    - Half precision (FP16) support
    """
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        confidence_threshold: float = None,
        nms_threshold: float = None,
        device: str = None,
        use_fp16: bool = None,
        use_compile: bool = None
    ):
        """
        Initialize YOLOv11 detector.
        
        Args:
            model_path: Path to model weights (.pt) or TensorRT engine (.engine)
            confidence_threshold: Detection confidence threshold (0-1)
            nms_threshold: Non-maximum suppression threshold (0-1)
            device: Compute device ('cuda', 'cpu', or device id)
            use_fp16: Use half precision for inference
            use_compile: Use torch.compile() for optimization
        """
        self.confidence_threshold = confidence_threshold or YOLO_CONFIG.confidence_threshold
        self.nms_threshold = nms_threshold or YOLO_CONFIG.nms_threshold
        self.device = device or GPU.device
        self.use_fp16 = use_fp16 if use_fp16 is not None else GPU.use_fp16
        self.use_compile = use_compile if use_compile is not None else GPU.use_torch_compile
        
        # Determine model path - prefer trained pantograph model
        if model_path is None:
            model_path = YOLO_CONFIG.get_model_path()
        
        self.model_path = model_path
        self._load_model()
        
    def _load_model(self):
        """Load YOLO model with optimizations"""
        print(f"Loading YOLOv11 model from: {self.model_path}")
        
        # Check if TensorRT engine exists and should be used
        tensorrt_path = Path(YOLO_CONFIG.tensorrt_path)
        if YOLO_CONFIG.use_tensorrt and tensorrt_path.exists():
            print(f"Loading TensorRT engine: {tensorrt_path}")
            self.model = YOLO(str(tensorrt_path))
        else:
            self.model = YOLO(self.model_path)
        
        # Move to device and set precision
        self.model.to(self.device)
        
        # Apply torch.compile() for PyTorch 2.0+ optimization
        if self.use_compile and hasattr(torch, 'compile') and self.device == 'cuda':
            print("Applying torch.compile() optimization...")
            try:
                # Use reduce-overhead mode for inference
                self.model.model = torch.compile(
                    self.model.model, 
                    mode="reduce-overhead",
                    backend="inductor"
                )
                print("torch.compile() applied successfully")
            except Exception as e:
                print(f"Warning: torch.compile() failed, using eager mode: {e}")
        
        # Warmup inference
        self._warmup()
        
    def _warmup(self, iterations: int = 3):
        """Warmup model for consistent inference times"""
        print("Warming up model...")
        dummy_input = np.zeros((640, 640, 3), dtype=np.uint8)
        for _ in range(iterations):
            self.model(dummy_input, verbose=False)
        print("Warmup complete")
        
    def detect(
        self, 
        frame: np.ndarray,
        classes: Optional[List[int]] = None,
        verbose: bool = False
    ) -> List[Detection]:
        """
        Detect objects in a single frame.
        
        Args:
            frame: Input image (BGR or RGB, HWC format)
            classes: Filter by class indices (None = all classes)
            verbose: Print detection info
            
        Returns:
            List of Detection objects
        """
        results = self.model(
            frame,
            conf=self.confidence_threshold,
            iou=self.nms_threshold,
            classes=classes or YOLO_CONFIG.target_classes or None,
            verbose=verbose,
            half=self.use_fp16 and self.device == 'cuda'
        )
        
        return self._parse_results(results[0])
    
    def detect_batch(
        self, 
        frames: List[np.ndarray],
        classes: Optional[List[int]] = None,
        verbose: bool = False
    ) -> List[List[Detection]]:
        """
        Detect objects in a batch of frames (optimized for GPU).
        
        Args:
            frames: List of input images
            classes: Filter by class indices
            verbose: Print detection info
            
        Returns:
            List of detection lists (one per frame)
        """
        results = self.model(
            frames,
            conf=self.confidence_threshold,
            iou=self.nms_threshold,
            classes=classes or YOLO_CONFIG.target_classes or None,
            verbose=verbose,
            half=self.use_fp16 and self.device == 'cuda',
            stream=True  # Memory efficient streaming
        )
        
        return [self._parse_results(r) for r in results]
    
    def _parse_results(self, result) -> List[Detection]:
        """Parse YOLO results into Detection objects"""
        detections = []
        
        if result.boxes is None or len(result.boxes) == 0:
            return detections
            
        boxes = result.boxes
        
        for i in range(len(boxes)):
            bbox = boxes.xyxy[i].cpu().numpy()  # x1, y1, x2, y2
            conf = float(boxes.conf[i].cpu().numpy())
            cls_id = int(boxes.cls[i].cpu().numpy())
            cls_name = result.names[cls_id]
            
            # Get mask if available (for segmentation models)
            mask = None
            if result.masks is not None and i < len(result.masks):
                mask = result.masks[i].data.cpu().numpy()
            
            detections.append(Detection(
                bbox=tuple(bbox),
                confidence=conf,
                class_id=cls_id,
                class_name=cls_name,
                mask=mask
            ))
        
        return detections
    
    def draw_detections(
        self, 
        frame: np.ndarray, 
        detections: List[Detection],
        color: Tuple[int, int, int] = (0, 255, 0),
        thickness: int = 2,
        show_labels: bool = True
    ) -> np.ndarray:
        """
        Draw detection boxes on frame.
        
        Args:
            frame: Input image
            detections: List of Detection objects
            color: Box color (BGR)
            thickness: Line thickness
            show_labels: Show class name and confidence
            
        Returns:
            Frame with drawn detections
        """
        frame = frame.copy()
        
        for det in detections:
            x1, y1, x2, y2 = map(int, det.bbox)
            
            # Draw box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
            
            if show_labels:
                label = f"{det.class_name}: {det.confidence:.2f}"
                label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                
                # Background for label
                cv2.rectangle(
                    frame, 
                    (x1, y1 - label_size[1] - 10), 
                    (x1 + label_size[0], y1),
                    color, -1
                )
                cv2.putText(
                    frame, label, (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1
                )
        
        return frame
    
    def export_tensorrt(
        self,
        output_path: Optional[str] = None,
        imgsz: Tuple[int, int] = (640, 640),
        half: bool = True,
        batch: int = 1,
        workspace: int = 4  # GB, limited for 6GB VRAM
    ) -> str:
        """
        Export model to TensorRT engine for optimized inference.
        
        Args:
            output_path: Output path for .engine file
            imgsz: Input image size
            half: Use FP16 precision
            batch: Batch size for engine
            workspace: TensorRT workspace size in GB
            
        Returns:
            Path to exported engine
        """
        output_path = output_path or YOLO_CONFIG.tensorrt_path
        
        print(f"Exporting to TensorRT: {output_path}")
        print(f"  Image size: {imgsz}")
        print(f"  FP16: {half}")
        print(f"  Batch size: {batch}")
        print(f"  Workspace: {workspace}GB")
        
        exported = self.model.export(
            format="engine",
            imgsz=imgsz,
            half=half,
            batch=batch,
            workspace=workspace,
            device=0 if self.device == 'cuda' else 'cpu'
        )
        
        print(f"TensorRT export complete: {exported}")
        return str(exported)
    
    def export_onnx(
        self,
        output_path: Optional[str] = None,
        imgsz: Tuple[int, int] = (640, 640),
        half: bool = False,
        dynamic: bool = True
    ) -> str:
        """
        Export model to ONNX format.
        
        Args:
            output_path: Output path for .onnx file
            imgsz: Input image size
            half: Use FP16 precision
            dynamic: Use dynamic axes for batch size
            
        Returns:
            Path to exported ONNX model
        """
        output_path = output_path or str(Path(MODEL_DIR) / "yolo11n.onnx")
        
        print(f"Exporting to ONNX: {output_path}")
        
        exported = self.model.export(
            format="onnx",
            imgsz=imgsz,
            half=half,
            dynamic=dynamic,
            simplify=True
        )
        
        print(f"ONNX export complete: {exported}")
        return str(exported)
    
    def train(
        self,
        data_yaml: str,
        epochs: int = 100,
        imgsz: int = 640,
        batch: int = 4,  # Limited for 6GB VRAM
        patience: int = 20,
        save_dir: Optional[str] = None,
        resume: bool = False,
        **kwargs
    ) -> Dict[str, Any]:
        """
        Train/fine-tune YOLO model on custom pantograph dataset.
        
        Args:
            data_yaml: Path to dataset YAML config
            epochs: Number of training epochs
            imgsz: Training image size
            batch: Batch size (4 recommended for 6GB VRAM)
            patience: Early stopping patience
            save_dir: Directory to save results
            resume: Resume from last checkpoint
            **kwargs: Additional training arguments
            
        Returns:
            Training results dictionary
        """
        save_dir = save_dir or str(Path(MODEL_DIR) / "training")
        
        print("=" * 60)
        print("STARTING YOLO TRAINING")
        print(f"Dataset: {data_yaml}")
        print(f"Epochs: {epochs}")
        print(f"Batch size: {batch} (optimized for 6GB VRAM)")
        print(f"Image size: {imgsz}")
        print("=" * 60)
        
        results = self.model.train(
            data=data_yaml,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            patience=patience,
            project=save_dir,
            resume=resume,
            amp=True,  # Automatic mixed precision
            cache=True,  # Cache images for faster training
            workers=4,
            device=0 if self.device == 'cuda' else 'cpu',
            **kwargs
        )
        
        return results


# Convenience function for backward compatibility
def detect_pantographs(frame: np.ndarray, detector: Optional[YOLODetector] = None) -> List[Detection]:
    """
    Detect pantographs in a frame (backward compatible function).
    
    Args:
        frame: Input image
        detector: YOLODetector instance (creates new if None)
        
    Returns:
        List of Detection objects
    """
    if detector is None:
        detector = YOLODetector()
    return detector.detect(frame)


# Example usage and testing
if __name__ == "__main__":
    import time
    
    print("Testing YOLOv11 Detector...")
    
    # Initialize detector
    detector = YOLODetector()
    
    # Test with dummy image
    test_img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
    
    # Single inference
    start = time.time()
    detections = detector.detect(test_img)
    elapsed = time.time() - start
    print(f"Single inference: {elapsed*1000:.1f}ms, {len(detections)} detections")
    
    # Batch inference (4 frames for 6GB VRAM)
    batch = [test_img.copy() for _ in range(4)]
    start = time.time()
    batch_detections = detector.detect_batch(batch)
    elapsed = time.time() - start
    print(f"Batch inference (4 frames): {elapsed*1000:.1f}ms, {elapsed/4*1000:.1f}ms per frame")
    
    print("\nYOLOv11 detector ready!")