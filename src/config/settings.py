# Configuration settings for the pantograph tracking project
# Optimized for RTX 4050 Laptop GPU (6GB VRAM)

import os
from dataclasses import dataclass
from typing import Tuple, Optional
import torch

# =============================================================================
# PATH CONFIGURATION
# =============================================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DATA_DIR = os.path.join(BASE_DIR, 'data')
RAW_DATA_DIR = os.path.join(DATA_DIR, 'raw')
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, 'processed')
OUTPUTS_DIR = os.path.join(DATA_DIR, 'outputs')

MODEL_DIR = os.path.join(BASE_DIR, 'models')

VIDEO_INPUT_PATH = os.path.join(RAW_DATA_DIR, 'input_video.mp4')
VIDEO_OUTPUT_PATH = os.path.join(OUTPUTS_DIR, 'output_video.mp4')

# =============================================================================
# GPU CONFIGURATION - RTX 4050 6GB VRAM Optimized
# =============================================================================

@dataclass
class GPUConfig:
    """GPU configuration optimized for RTX 4050 Laptop (6GB VRAM)"""
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    vram_gb: float = 6.0
    batch_size: int = 4  # Conservative for 6GB VRAM
    use_fp16: bool = True  # Half precision to save VRAM
    use_torch_compile: bool = True  # Enable torch.compile() for speedup
    memory_efficient_attention: bool = True  # For SAM2
    
    def get_optimal_batch_size(self, model_vram_gb: float) -> int:
        """Calculate optimal batch size based on model VRAM usage"""
        available = self.vram_gb - model_vram_gb - 0.5  # Reserve 0.5GB headroom
        return max(1, int(available / 0.5))  # ~0.5GB per batch item estimate

GPU = GPUConfig()

# =============================================================================
# MODEL PATHS AND CONFIGURATIONS
# =============================================================================

@dataclass
class YOLOConfig:
    """YOLOv11 configuration for pantograph detection"""
    model_name: str = "yolo11n.pt"  # Nano model for 6GB VRAM (fastest, smallest)
    model_path: str = os.path.join(MODEL_DIR, "yolo11n.pt")
    custom_model_path: str = os.path.join(MODEL_DIR, "pantograph_yolo11.pt")
    confidence_threshold: float = 0.35
    nms_threshold: float = 0.4
    input_size: Tuple[int, int] = (640, 640)
    # Pantograph classes: contact_point, mast, strip
    target_classes: list = None  # None = all classes
    use_tensorrt: bool = False  # Enable after export
    tensorrt_path: str = os.path.join(MODEL_DIR, "pantograph_yolo11.engine")
    
    # Class names from trained model
    class_names: list = None

    def __post_init__(self):
        if self.class_names is None:
            self.class_names = ['contact_point', 'mast', 'strip']
        if self.target_classes is None:
            self.target_classes = []  # Empty = detect all
    
    def get_model_path(self) -> str:
        """Get best available model (trained > base)"""
        if os.path.exists(self.custom_model_path):
            return self.custom_model_path
        return self.model_name

YOLO = YOLOConfig()

@dataclass  
class DepthConfig:
    """Video Depth Anything configuration"""
    # Use 'small' model for 6GB VRAM (28.4M params, ~1.5GB VRAM)
    encoder: str = "vits"  # Options: vits (small), vitb (base), vitl (large)
    model_path: str = os.path.join(MODEL_DIR, "depth_anything_v2_vits.pth")
    input_size: Tuple[int, int] = (518, 518)  # Must be divisible by 14
    # Sky removal threshold (normalized depth, sky = highest values)
    sky_threshold: float = 0.95  # Top 5% depth values considered sky
    use_metric_depth: bool = False  # Relative depth is sufficient for sky removal
    max_depth: float = 100.0  # meters, for metric depth
    use_tensorrt: bool = False
    tensorrt_path: str = os.path.join(MODEL_DIR, "depth_anything_vits.engine")

DEPTH = DepthConfig()

@dataclass
class SAM2Config:
    """Meta SAM 2.1 configuration for pantograph segmentation"""
    # Use tiny/small model for 6GB VRAM
    model_size: str = "tiny"  # Options: tiny, small, base_plus, large
    model_cfg: str = "sam2.1_hiera_t.yaml"  # tiny config
    checkpoint: str = os.path.join(MODEL_DIR, "sam2.1_hiera_tiny.pt")
    # Segmentation settings
    points_per_side: int = 32  # For automatic mask generation
    pred_iou_thresh: float = 0.8
    stability_score_thresh: float = 0.9
    # Video prediction settings
    max_frames_in_memory: int = 6  # Limited by VRAM
    use_tensorrt: bool = False

SAM2 = SAM2Config()

@dataclass
class SkeletonConfig:
    """Pantograph skeleton tracking configuration"""
    # Keypoint definitions for pantograph structure
    keypoint_names: tuple = (
        "base_mount",      # 0: Base mounting point on train roof
        "lower_arm_pivot", # 1: Lower arm pivot joint
        "upper_arm_pivot", # 2: Upper arm pivot joint  
        "pan_head_left",   # 3: Left end of contact strip
        "pan_head_center", # 4: Center contact point (main tracking target)
        "pan_head_right",  # 5: Right end of contact strip
    )
    num_keypoints: int = 6
    # Skeleton connections (joint pairs)
    skeleton: tuple = (
        (0, 1),  # base to lower arm
        (1, 2),  # lower arm to upper arm
        (2, 3),  # upper arm to pan head left
        (2, 4),  # upper arm to pan head center
        (2, 5),  # upper arm to pan head right
        (3, 4),  # pan head left to center
        (4, 5),  # pan head center to right
    )

SKELETON = SkeletonConfig()

# =============================================================================
# FRAME PROCESSING CONFIGURATION
# =============================================================================

@dataclass
class FrameConfig:
    """Frame processing settings"""
    width: int = 640
    height: int = 480
    fps: int = 30
    extraction_fps: int = 5  # Extract 5 frames per second from video
    # Batch processing
    batch_size: int = 4  # Process 4 frames at a time for 6GB VRAM

FRAME = FrameConfig()

# =============================================================================
# TRACKING AND ANALYSIS
# =============================================================================

@dataclass
class TrackingConfig:
    """Contact point tracking settings"""
    max_history: int = 100  # Max points to keep in trajectory
    smoothing_window: int = 5  # Moving average window
    confidence_threshold: float = 0.5
    # Wire interaction detection
    contact_distance_threshold: float = 0.1  # meters
    deployment_angle_range: Tuple[float, float] = (15.0, 45.0)  # degrees

TRACKING = TrackingConfig()

# =============================================================================
# VISUALIZATION
# =============================================================================

@dataclass
class VizConfig:
    """Visualization settings"""
    show_depth_map: bool = True
    show_segmentation: bool = True
    show_skeleton: bool = True
    show_3d_pointcloud: bool = True
    pointcloud_voxel_size: float = 0.02  # Downsample for visualization
    dashboard_port: int = 5000

VIZ = VizConfig()

# =============================================================================
# UTILITY FUNCTIONS
# =============================================================================

def ensure_dirs():
    """Create all necessary directories"""
    dirs = [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, OUTPUTS_DIR, MODEL_DIR]
    for d in dirs:
        os.makedirs(d, exist_ok=True)

def get_device() -> torch.device:
    """Get the compute device"""
    return torch.device(GPU.device)

def print_config():
    """Print current configuration"""
    print("=" * 60)
    print("PANTOGRAPH TRACKER CONFIGURATION")
    print("=" * 60)
    print(f"Device: {GPU.device}")
    print(f"VRAM: {GPU.vram_gb}GB (RTX 4050 Laptop)")
    print(f"Batch Size: {GPU.batch_size}")
    print(f"FP16 Enabled: {GPU.use_fp16}")
    print(f"torch.compile(): {GPU.use_torch_compile}")
    print("-" * 60)
    print(f"YOLO Model: {YOLO.model_name}")
    print(f"Depth Model: {DEPTH.encoder}")
    print(f"SAM2 Model: {SAM2.model_size}")
    print("=" * 60)