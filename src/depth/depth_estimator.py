"""
Depth Estimation using Depth Anything V2
Optimized for RTX 4050 Laptop GPU (6GB VRAM)

Features:
- Sky removal via depth thresholding
- torch.compile() optimization
- TensorRT export support
- Batch processing
"""

import torch
import torch.nn.functional as F
import numpy as np
import cv2
from pathlib import Path
from typing import Optional, Tuple, List, Union
from dataclasses import dataclass

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from src.config.settings import DEPTH as DEPTH_CONFIG, GPU, MODEL_DIR


@dataclass
class DepthResult:
    """Depth estimation result"""
    depth_map: np.ndarray  # Normalized depth map (0-1, higher = farther)
    sky_mask: np.ndarray   # Binary mask (1 = sky, 0 = not sky)
    foreground_mask: np.ndarray  # Binary mask (1 = foreground, 0 = sky/background)
    raw_depth: np.ndarray  # Raw model output before normalization


class DepthEstimator:
    """
    Depth Anything V2 based depth estimator
    Optimized for RTX 4050 6GB VRAM
    
    Uses the 'small' encoder (ViT-S) by default for VRAM efficiency:
    - vits: ~1.5GB VRAM (recommended for 6GB)
    - vitb: ~2.5GB VRAM
    - vitl: ~4.5GB VRAM (may cause OOM with other models)
    """
    
    def __init__(
        self,
        encoder: str = None,
        device: str = None,
        use_fp16: bool = None,
        use_compile: bool = None,
        sky_threshold: float = None
    ):
        """
        Initialize Depth Anything V2 estimator.
        
        Args:
            encoder: Model encoder size ('vits', 'vitb', 'vitl')
            device: Compute device
            use_fp16: Use half precision
            use_compile: Use torch.compile()
            sky_threshold: Depth threshold for sky detection (0-1)
        """
        self.encoder = encoder or DEPTH_CONFIG.encoder
        self.device = device or GPU.device
        self.use_fp16 = use_fp16 if use_fp16 is not None else GPU.use_fp16
        self.use_compile = use_compile if use_compile is not None else GPU.use_torch_compile
        self.sky_threshold = sky_threshold or DEPTH_CONFIG.sky_threshold
        
        self.model = None
        self.transform = None
        self._load_model()
        
    def _load_model(self):
        """Load Depth Anything V2 model"""
        print(f"Loading Depth Anything V2 ({self.encoder}) model...")
        
        try:
            # Try loading from transformers (HuggingFace) - use correct public model
            from transformers import AutoImageProcessor, AutoModelForDepthEstimation
            
            # Correct public model ID (no -hf suffix)
            model_id = f"depth-anything/Depth-Anything-V2-Small-hf"  # Use Small model (public)
            
            print(f"Loading from HuggingFace: {model_id}")
            self.processor = AutoImageProcessor.from_pretrained(model_id)
            self.model = AutoModelForDepthEstimation.from_pretrained(model_id)
            self.model.to(self.device)
            
            if self.use_fp16 and self.device == 'cuda':
                self.model = self.model.half()
            
            self.model.eval()
            self._use_hf = True
            
        except ImportError:
            # Fallback to torch hub or local weights
            print("Transformers not available, trying torch hub...")
            self._load_from_torch_hub()
            self._use_hf = False
        except Exception as e:
            print(f"HuggingFace loading failed: {e}")
            print("Trying torch hub fallback...")
            self._load_from_torch_hub()
            self._use_hf = False
        
        # Apply torch.compile() optimization
        if self.use_compile and hasattr(torch, 'compile') and self.device == 'cuda':
            print("Applying torch.compile() optimization...")
            try:
                self.model = torch.compile(self.model, mode="reduce-overhead")
                print("torch.compile() applied successfully")
            except Exception as e:
                print(f"Warning: torch.compile() failed: {e}")
        
        # Warmup
        self._warmup()
        print("Depth estimator ready!")
        
    def _load_from_torch_hub(self):
        """Load model from torch hub (fallback)"""
        try:
            self.model = torch.hub.load(
                'LiheYoung/Depth-Anything',
                f'depth_anything_{self.encoder}14',
                pretrained=True
            )
            self.model.to(self.device)
            if self.use_fp16 and self.device == 'cuda':
                self.model = self.model.half()
            self.model.eval()
            self._use_hf = False
        except Exception as e:
            raise RuntimeError(
                f"Failed to load Depth Anything model: {e}\n"
                "Please install: pip install transformers\n"
                "Or download weights manually to models/ directory"
            )
    
    def _warmup(self, iterations: int = 2):
        """Warmup model for consistent inference times"""
        print("Warming up depth model...")
        dummy = np.zeros((480, 640, 3), dtype=np.uint8)
        for _ in range(iterations):
            self.estimate(dummy)
        print("Warmup complete")
    
    def _preprocess(self, image: np.ndarray) -> torch.Tensor:
        """Preprocess image for model input"""
        if self._use_hf:
            # HuggingFace preprocessing
            inputs = self.processor(images=image, return_tensors="pt")
            return inputs.pixel_values.to(self.device)
        else:
            # Manual preprocessing for torch hub model
            h, w = image.shape[:2]
            
            # Resize to model input size (must be divisible by 14 for ViT)
            input_size = DEPTH_CONFIG.input_size
            img = cv2.resize(image, input_size)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Normalize
            img = img.astype(np.float32) / 255.0
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            img = (img - mean) / std
            
            # To tensor: HWC -> CHW -> NCHW
            img = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)
            img = img.to(self.device)
            
            if self.use_fp16 and self.device == 'cuda':
                img = img.half()
            else:
                img = img.float()
                
            return img
    
    @torch.no_grad()
    def estimate(self, image: np.ndarray) -> DepthResult:
        """
        Estimate depth from a single image.
        
        Args:
            image: Input image (BGR, HWC format)
            
        Returns:
            DepthResult with depth map, sky mask, and foreground mask
        """
        h, w = image.shape[:2]
        
        # Preprocess
        inputs = self._preprocess(image)
        
        # Inference
        if self._use_hf:
            if self.use_fp16 and self.device == 'cuda':
                with torch.autocast(device_type='cuda', dtype=torch.float16):
                    outputs = self.model(inputs)
            else:
                outputs = self.model(inputs)
            depth = outputs.predicted_depth
        else:
            depth = self.model(inputs)
        
        # Resize back to original size
        depth = F.interpolate(
            depth.unsqueeze(1) if depth.dim() == 3 else depth,
            size=(h, w),
            mode='bilinear',
            align_corners=False
        ).squeeze()
        
        # Convert to numpy
        raw_depth = depth.cpu().numpy()
        
        # Normalize to 0-1 range (higher = farther)
        depth_min = raw_depth.min()
        depth_max = raw_depth.max()
        if depth_max - depth_min > 0:
            depth_normalized = (raw_depth - depth_min) / (depth_max - depth_min)
        else:
            depth_normalized = np.zeros_like(raw_depth)
        
        # Create sky mask (sky has highest depth values)
        sky_mask = (depth_normalized > self.sky_threshold).astype(np.uint8)
        
        # Foreground mask (everything that's not sky)
        foreground_mask = (1 - sky_mask).astype(np.uint8)
        
        return DepthResult(
            depth_map=depth_normalized,
            sky_mask=sky_mask,
            foreground_mask=foreground_mask,
            raw_depth=raw_depth
        )
    
    @torch.no_grad()
    def estimate_batch(self, images: List[np.ndarray]) -> List[DepthResult]:
        """
        Estimate depth for a batch of images.
        
        Args:
            images: List of input images (BGR, HWC format)
            
        Returns:
            List of DepthResult objects
        """
        results = []
        
        # Process in batches of GPU.batch_size for VRAM efficiency
        batch_size = min(GPU.batch_size, len(images))
        
        for i in range(0, len(images), batch_size):
            batch = images[i:i + batch_size]
            
            # For simplicity, process individually within batch
            # (batched inference requires same-size images)
            for img in batch:
                results.append(self.estimate(img))
        
        return results
    
    def remove_sky(
        self, 
        image: np.ndarray, 
        depth_result: Optional[DepthResult] = None,
        replacement_color: Tuple[int, int, int] = (0, 0, 0)
    ) -> np.ndarray:
        """
        Remove sky from image using depth-based masking.
        
        Args:
            image: Input image (BGR)
            depth_result: Pre-computed depth result (computes if None)
            replacement_color: Color to replace sky with (BGR)
            
        Returns:
            Image with sky removed
        """
        if depth_result is None:
            depth_result = self.estimate(image)
        
        # Apply mask
        result = image.copy()
        result[depth_result.sky_mask == 1] = replacement_color
        
        return result
    
    def get_foreground(
        self, 
        image: np.ndarray, 
        depth_result: Optional[DepthResult] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract foreground (non-sky) region.
        
        Args:
            image: Input image (BGR)
            depth_result: Pre-computed depth result
            
        Returns:
            Tuple of (masked_image, alpha_mask)
        """
        if depth_result is None:
            depth_result = self.estimate(image)
        
        # Create RGBA image
        masked = image.copy()
        masked[depth_result.sky_mask == 1] = 0
        
        # Alpha channel
        alpha = (depth_result.foreground_mask * 255).astype(np.uint8)
        
        return masked, alpha
    
    def colorize_depth(
        self, 
        depth_map: np.ndarray,
        colormap: int = cv2.COLORMAP_INFERNO
    ) -> np.ndarray:
        """
        Convert depth map to colored visualization.
        
        Args:
            depth_map: Normalized depth map (0-1)
            colormap: OpenCV colormap
            
        Returns:
            Colored depth visualization (BGR)
        """
        # Convert to 8-bit
        depth_8bit = (depth_map * 255).astype(np.uint8)
        
        # Apply colormap
        colored = cv2.applyColorMap(depth_8bit, colormap)
        
        return colored
    
    def export_onnx(
        self,
        output_path: Optional[str] = None,
        input_size: Tuple[int, int] = (518, 518)
    ) -> str:
        """
        Export model to ONNX format.
        
        Args:
            output_path: Output path for .onnx file
            input_size: Input image size
            
        Returns:
            Path to exported model
        """
        output_path = output_path or str(Path(MODEL_DIR) / f"depth_anything_{self.encoder}.onnx")
        
        print(f"Exporting to ONNX: {output_path}")
        
        # Create dummy input
        dummy_input = torch.randn(1, 3, input_size[0], input_size[1]).to(self.device)
        if self.use_fp16 and self.device == 'cuda':
            dummy_input = dummy_input.half()
        
        # Export
        torch.onnx.export(
            self.model,
            dummy_input,
            output_path,
            opset_version=17,
            input_names=['input'],
            output_names=['depth'],
            dynamic_axes={
                'input': {0: 'batch', 2: 'height', 3: 'width'},
                'depth': {0: 'batch', 2: 'height', 3: 'width'}
            }
        )
        
        print(f"ONNX export complete: {output_path}")
        return output_path


# Backward compatible functions
def estimate_depth(video_frame: np.ndarray, estimator: Optional[DepthEstimator] = None) -> np.ndarray:
    """
    Estimate depth from a video frame (backward compatible).
    
    Args:
        video_frame: Input frame (BGR)
        estimator: DepthEstimator instance (creates new if None)
        
    Returns:
        Normalized depth map
    """
    if estimator is None:
        estimator = DepthEstimator()
    result = estimator.estimate(video_frame)
    return result.depth_map


def process_depth_map(depth_map: np.ndarray) -> np.ndarray:
    """
    Process depth map with basic filtering.
    
    Args:
        depth_map: Raw depth map
        
    Returns:
        Processed depth map
    """
    # Apply median filter to reduce noise
    filtered = cv2.medianBlur((depth_map * 255).astype(np.uint8), 5)
    return filtered.astype(np.float32) / 255.0


def extract_depth_information(
    video_frames: List[np.ndarray],
    estimator: Optional[DepthEstimator] = None
) -> List[DepthResult]:
    """
    Extract depth information from a series of video frames.
    
    Args:
        video_frames: List of frames
        estimator: DepthEstimator instance
        
    Returns:
        List of DepthResult objects
    """
    if estimator is None:
        estimator = DepthEstimator()
    return estimator.estimate_batch(video_frames)


# Testing
if __name__ == "__main__":
    import time
    
    print("Testing Depth Estimator...")
    
    # Initialize
    estimator = DepthEstimator()
    
    # Test with dummy image
    test_img = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    
    # Single inference
    start = time.time()
    result = estimator.estimate(test_img)
    elapsed = time.time() - start
    print(f"Single inference: {elapsed*1000:.1f}ms")
    print(f"Depth map shape: {result.depth_map.shape}")
    print(f"Sky pixels: {result.sky_mask.sum()} / {result.sky_mask.size}")
    
    # Test sky removal
    no_sky = estimator.remove_sky(test_img, result)
    print(f"Sky removal complete, shape: {no_sky.shape}")
    
    print("\nDepth estimator ready!")