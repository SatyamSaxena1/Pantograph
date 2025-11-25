"""
YOLOv11 Training Script for Pantograph Detection
Optimized for RTX 4050 Laptop GPU (6GB VRAM)

Dataset classes:
- contact_point: The electrical contact point on top of pantograph
- mast: Support structure/pole for overhead wire  
- strip: Carbon contact strip that touches the wire
"""

import argparse
from pathlib import Path
from ultralytics import YOLO


def train_pantograph_detector(
    model_size: str = "n",
    epochs: int = 100,
    batch_size: int = 8,
    imgsz: int = 640,
    resume: bool = False,
    export_tensorrt: bool = True
):
    """
    Train YOLOv11 on pantograph dataset.
    
    Args:
        model_size: Model size - 'n' (nano), 's' (small), 'm' (medium), 'l' (large)
        epochs: Number of training epochs
        batch_size: Batch size (8 recommended for 6GB VRAM)
        imgsz: Image size for training
        resume: Resume from last checkpoint
        export_tensorrt: Export to TensorRT after training
    """
    # Paths
    project_root = Path(__file__).parent.parent
    data_yaml = project_root / "data" / "pantograph_dataset" / "data.yaml"
    output_dir = project_root / "runs" / "train"
    
    # Model selection - use pretrained COCO weights as starting point
    model_name = f"yolo11{model_size}.pt"
    
    print("=" * 60)
    print("PANTOGRAPH YOLO TRAINING")
    print("=" * 60)
    print(f"Model: YOLOv11-{model_size.upper()}")
    print(f"Dataset: {data_yaml}")
    print(f"Epochs: {epochs}")
    print(f"Batch size: {batch_size}")
    print(f"Image size: {imgsz}")
    print("=" * 60)
    
    # Load model
    if resume:
        # Resume from last checkpoint
        last_ckpt = output_dir / "pantograph" / "weights" / "last.pt"
        if last_ckpt.exists():
            model = YOLO(str(last_ckpt))
            print(f"Resuming from: {last_ckpt}")
        else:
            print("No checkpoint found, starting fresh")
            model = YOLO(model_name)
    else:
        model = YOLO(model_name)
        print(f"Loaded pretrained: {model_name}")
    
    # Training configuration optimized for RTX 4050 6GB
    train_args = {
        "data": str(data_yaml),
        "epochs": epochs,
        "batch": batch_size,
        "imgsz": imgsz,
        "device": 0,  # Use GPU 0
        "workers": 4,
        "project": str(output_dir),
        "name": "pantograph",
        "exist_ok": True,
        
        # Optimization for 6GB VRAM
        "amp": True,  # Automatic Mixed Precision (FP16)
        "cache": "ram",  # Cache images in RAM for faster training
        
        # Data augmentation
        "hsv_h": 0.015,
        "hsv_s": 0.7,
        "hsv_v": 0.4,
        "degrees": 10,
        "translate": 0.1,
        "scale": 0.5,
        "flipud": 0.0,  # No vertical flip for railway
        "fliplr": 0.5,
        "mosaic": 1.0,
        "mixup": 0.1,
        
        # Training params
        "lr0": 0.01,
        "lrf": 0.01,
        "momentum": 0.937,
        "weight_decay": 0.0005,
        "warmup_epochs": 3,
        "warmup_momentum": 0.8,
        "warmup_bias_lr": 0.1,
        
        # Loss weights
        "box": 7.5,
        "cls": 0.5,
        "dfl": 1.5,
        
        # Validation
        "val": True,
        "plots": True,
        "save": True,
        "save_period": 10,  # Save checkpoint every 10 epochs
        
        # Early stopping
        "patience": 20,
        
        # Verbose
        "verbose": True,
    }
    
    # Train
    print("\nStarting training...")
    results = model.train(**train_args)
    
    # Best model path
    best_model = output_dir / "pantograph" / "weights" / "best.pt"
    print(f"\nBest model saved: {best_model}")
    
    # Validate on test set
    print("\nValidating on test set...")
    model = YOLO(str(best_model))
    test_results = model.val(
        data=str(data_yaml),
        split="test",
        batch=batch_size,
        imgsz=imgsz,
        device=0
    )
    
    print("\nTest Results:")
    print(f"  mAP50: {test_results.box.map50:.4f}")
    print(f"  mAP50-95: {test_results.box.map:.4f}")
    
    # Export to TensorRT
    if export_tensorrt:
        print("\nExporting to TensorRT...")
        try:
            model.export(
                format="engine",
                imgsz=imgsz,
                half=True,  # FP16
                device=0,
                simplify=True
            )
            tensorrt_path = best_model.with_suffix(".engine")
            print(f"TensorRT model saved: {tensorrt_path}")
        except Exception as e:
            print(f"TensorRT export failed: {e}")
            print("You can export later with: yolo export model=best.pt format=engine")
    
    # Copy best model to models directory
    models_dir = project_root / "models"
    models_dir.mkdir(exist_ok=True)
    
    import shutil
    final_model = models_dir / "pantograph_yolo11.pt"
    shutil.copy(best_model, final_model)
    print(f"\nFinal model copied to: {final_model}")
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE")
    print("=" * 60)
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Train YOLOv11 for Pantograph Detection")
    
    parser.add_argument(
        "--model", "-m",
        type=str,
        default="n",
        choices=["n", "s", "m", "l", "x"],
        help="Model size: n(ano), s(mall), m(edium), l(arge), x(large)"
    )
    parser.add_argument(
        "--epochs", "-e",
        type=int,
        default=100,
        help="Number of training epochs (default: 100)"
    )
    parser.add_argument(
        "--batch", "-b",
        type=int,
        default=8,
        help="Batch size (default: 8 for 6GB VRAM)"
    )
    parser.add_argument(
        "--imgsz", "-i",
        type=int,
        default=640,
        help="Image size (default: 640)"
    )
    parser.add_argument(
        "--resume", "-r",
        action="store_true",
        help="Resume training from last checkpoint"
    )
    parser.add_argument(
        "--no-tensorrt",
        action="store_true",
        help="Skip TensorRT export"
    )
    
    args = parser.parse_args()
    
    train_pantograph_detector(
        model_size=args.model,
        epochs=args.epochs,
        batch_size=args.batch,
        imgsz=args.imgsz,
        resume=args.resume,
        export_tensorrt=not args.no_tensorrt
    )


if __name__ == "__main__":
    main()
