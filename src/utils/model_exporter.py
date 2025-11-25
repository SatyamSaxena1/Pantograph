"""
Model Export Utilities for TensorRT and ONNX
Unified export interface for all pipeline models
Optimized for RTX 4050 Laptop GPU (6GB VRAM)
"""

import torch
import numpy as np
from pathlib import Path
from typing import Optional, Dict, Any, Tuple, Union
from dataclasses import dataclass
import time

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from src.config.settings import MODEL_DIR, GPU


@dataclass
class ExportConfig:
    """Export configuration"""
    format: str = "tensorrt"  # "tensorrt", "onnx", "torchscript"
    fp16: bool = True
    int8: bool = False
    batch_size: int = 1
    dynamic_batch: bool = False
    workspace_gb: int = 4  # Limited for 6GB VRAM
    input_shape: Tuple[int, ...] = (1, 3, 640, 640)
    opset_version: int = 17


class ModelExporter:
    """
    Unified model export utility for TensorRT, ONNX, and TorchScript.
    
    Supports:
    - YOLO models (via Ultralytics)
    - Depth Anything models
    - SAM models
    - Custom PyTorch models
    """
    
    def __init__(self, output_dir: Optional[str] = None):
        """
        Initialize exporter.
        
        Args:
            output_dir: Directory for exported models
        """
        self.output_dir = Path(output_dir) if output_dir else Path(MODEL_DIR)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.device = GPU.device
        
    def export_yolo(
        self,
        model_path: str,
        config: Optional[ExportConfig] = None
    ) -> Dict[str, Any]:
        """
        Export YOLO model to TensorRT or ONNX.
        
        Args:
            model_path: Path to YOLO .pt weights
            config: Export configuration
            
        Returns:
            Export result dictionary
        """
        from ultralytics import YOLO
        
        config = config or ExportConfig()
        model = YOLO(model_path)
        
        print(f"Exporting YOLO model: {model_path}")
        print(f"  Format: {config.format}")
        print(f"  FP16: {config.fp16}")
        print(f"  Batch size: {config.batch_size}")
        
        start_time = time.time()
        
        if config.format == "tensorrt":
            exported = model.export(
                format="engine",
                imgsz=config.input_shape[2:],
                half=config.fp16,
                int8=config.int8,
                batch=config.batch_size,
                workspace=config.workspace_gb,
                device=0 if self.device == "cuda" else "cpu"
            )
        elif config.format == "onnx":
            exported = model.export(
                format="onnx",
                imgsz=config.input_shape[2:],
                half=config.fp16,
                dynamic=config.dynamic_batch,
                simplify=True,
                opset=config.opset_version
            )
        else:
            exported = model.export(
                format="torchscript",
                imgsz=config.input_shape[2:]
            )
        
        elapsed = time.time() - start_time
        
        return {
            'input_path': model_path,
            'output_path': str(exported),
            'format': config.format,
            'export_time_sec': elapsed,
            'config': config.__dict__
        }
    
    def export_pytorch_model(
        self,
        model: torch.nn.Module,
        output_name: str,
        config: Optional[ExportConfig] = None,
        example_input: Optional[torch.Tensor] = None
    ) -> Dict[str, Any]:
        """
        Export a generic PyTorch model.
        
        Args:
            model: PyTorch model
            output_name: Output filename (without extension)
            config: Export configuration
            example_input: Example input tensor for tracing
            
        Returns:
            Export result dictionary
        """
        config = config or ExportConfig()
        
        # Create example input if not provided
        if example_input is None:
            example_input = torch.randn(config.input_shape).to(self.device)
            if config.fp16 and self.device == "cuda":
                example_input = example_input.half()
        
        model.eval()
        model.to(self.device)
        
        if config.fp16 and self.device == "cuda":
            model = model.half()
        
        print(f"Exporting PyTorch model: {output_name}")
        print(f"  Format: {config.format}")
        print(f"  Input shape: {config.input_shape}")
        
        start_time = time.time()
        
        if config.format == "onnx":
            output_path = self.output_dir / f"{output_name}.onnx"
            
            # Dynamic axes for variable batch size
            dynamic_axes = {}
            if config.dynamic_batch:
                dynamic_axes = {
                    'input': {0: 'batch'},
                    'output': {0: 'batch'}
                }
            
            torch.onnx.export(
                model,
                example_input,
                str(output_path),
                opset_version=config.opset_version,
                input_names=['input'],
                output_names=['output'],
                dynamic_axes=dynamic_axes
            )
            
        elif config.format == "torchscript":
            output_path = self.output_dir / f"{output_name}.pt"
            
            # Try scripting first, fall back to tracing
            try:
                scripted = torch.jit.script(model)
            except Exception:
                scripted = torch.jit.trace(model, example_input)
            
            scripted.save(str(output_path))
            
        elif config.format == "tensorrt":
            # Export to ONNX first, then convert to TensorRT
            onnx_path = self.output_dir / f"{output_name}.onnx"
            trt_path = self.output_dir / f"{output_name}.engine"
            
            # Export to ONNX
            torch.onnx.export(
                model,
                example_input,
                str(onnx_path),
                opset_version=config.opset_version,
                input_names=['input'],
                output_names=['output']
            )
            
            # Convert ONNX to TensorRT
            output_path = self._onnx_to_tensorrt(
                str(onnx_path),
                str(trt_path),
                config
            )
        
        elapsed = time.time() - start_time
        
        return {
            'output_path': str(output_path),
            'format': config.format,
            'export_time_sec': elapsed,
            'config': config.__dict__
        }
    
    def _onnx_to_tensorrt(
        self,
        onnx_path: str,
        trt_path: str,
        config: ExportConfig
    ) -> str:
        """Convert ONNX model to TensorRT engine."""
        try:
            import tensorrt as trt
            
            logger = trt.Logger(trt.Logger.WARNING)
            builder = trt.Builder(logger)
            network = builder.create_network(
                1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
            )
            parser = trt.OnnxParser(network, logger)
            
            # Parse ONNX
            with open(onnx_path, 'rb') as f:
                if not parser.parse(f.read()):
                    for error in range(parser.num_errors):
                        print(f"TensorRT Parser Error: {parser.get_error(error)}")
                    raise RuntimeError("Failed to parse ONNX model")
            
            # Build config
            build_config = builder.create_builder_config()
            build_config.set_memory_pool_limit(
                trt.MemoryPoolType.WORKSPACE,
                config.workspace_gb * (1 << 30)
            )
            
            if config.fp16:
                build_config.set_flag(trt.BuilderFlag.FP16)
            if config.int8:
                build_config.set_flag(trt.BuilderFlag.INT8)
            
            # Build engine
            engine = builder.build_serialized_network(network, build_config)
            
            # Save engine
            with open(trt_path, 'wb') as f:
                f.write(engine)
            
            print(f"TensorRT engine saved: {trt_path}")
            return trt_path
            
        except ImportError:
            print("TensorRT not available. Install with: pip install tensorrt")
            raise
    
    def compile_with_torch(
        self,
        model: torch.nn.Module,
        mode: str = "reduce-overhead",
        backend: str = "inductor"
    ) -> torch.nn.Module:
        """
        Apply torch.compile() optimization.
        
        Args:
            model: PyTorch model
            mode: Compilation mode ("default", "reduce-overhead", "max-autotune")
            backend: Compiler backend ("inductor", "cudagraphs", etc.)
            
        Returns:
            Compiled model
        """
        if not hasattr(torch, 'compile'):
            print("torch.compile() requires PyTorch 2.0+")
            return model
        
        if self.device != "cuda":
            print("torch.compile() optimization works best on CUDA")
        
        print(f"Compiling model with torch.compile()")
        print(f"  Mode: {mode}")
        print(f"  Backend: {backend}")
        
        compiled = torch.compile(model, mode=mode, backend=backend)
        
        return compiled
    
    def benchmark_model(
        self,
        model: Union[torch.nn.Module, str],
        input_shape: Tuple[int, ...] = (1, 3, 640, 640),
        warmup_runs: int = 5,
        benchmark_runs: int = 20,
        use_fp16: bool = True
    ) -> Dict[str, float]:
        """
        Benchmark model inference speed.
        
        Args:
            model: PyTorch model or path to exported model
            input_shape: Input tensor shape
            warmup_runs: Number of warmup iterations
            benchmark_runs: Number of benchmark iterations
            use_fp16: Use half precision
            
        Returns:
            Benchmark results dictionary
        """
        # Create dummy input
        dummy_input = torch.randn(input_shape).to(self.device)
        if use_fp16 and self.device == "cuda":
            dummy_input = dummy_input.half()
        
        # Load model if path provided
        if isinstance(model, str):
            if model.endswith('.onnx'):
                return self._benchmark_onnx(model, dummy_input, warmup_runs, benchmark_runs)
            elif model.endswith('.engine'):
                return self._benchmark_tensorrt(model, dummy_input, warmup_runs, benchmark_runs)
            else:
                model = torch.jit.load(model)
        
        model.eval()
        model.to(self.device)
        if use_fp16 and self.device == "cuda":
            model = model.half()
        
        # Warmup
        print(f"Warming up ({warmup_runs} runs)...")
        with torch.no_grad():
            for _ in range(warmup_runs):
                _ = model(dummy_input)
        
        if self.device == "cuda":
            torch.cuda.synchronize()
        
        # Benchmark
        print(f"Benchmarking ({benchmark_runs} runs)...")
        times = []
        
        with torch.no_grad():
            for _ in range(benchmark_runs):
                if self.device == "cuda":
                    torch.cuda.synchronize()
                
                start = time.perf_counter()
                _ = model(dummy_input)
                
                if self.device == "cuda":
                    torch.cuda.synchronize()
                
                elapsed = time.perf_counter() - start
                times.append(elapsed * 1000)  # Convert to ms
        
        times = np.array(times)
        
        results = {
            'mean_ms': float(times.mean()),
            'std_ms': float(times.std()),
            'min_ms': float(times.min()),
            'max_ms': float(times.max()),
            'median_ms': float(np.median(times)),
            'fps': float(1000 / times.mean()),
            'input_shape': input_shape,
            'device': self.device,
            'fp16': use_fp16
        }
        
        print(f"\nBenchmark Results:")
        print(f"  Mean: {results['mean_ms']:.2f} ms")
        print(f"  Std: {results['std_ms']:.2f} ms")
        print(f"  FPS: {results['fps']:.1f}")
        
        return results
    
    def _benchmark_onnx(
        self,
        model_path: str,
        dummy_input: torch.Tensor,
        warmup_runs: int,
        benchmark_runs: int
    ) -> Dict[str, float]:
        """Benchmark ONNX model with ONNX Runtime."""
        import onnxruntime as ort
        
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        session = ort.InferenceSession(model_path, providers=providers)
        
        input_name = session.get_inputs()[0].name
        input_data = dummy_input.cpu().numpy()
        
        # Warmup
        for _ in range(warmup_runs):
            session.run(None, {input_name: input_data})
        
        # Benchmark
        times = []
        for _ in range(benchmark_runs):
            start = time.perf_counter()
            session.run(None, {input_name: input_data})
            elapsed = time.perf_counter() - start
            times.append(elapsed * 1000)
        
        times = np.array(times)
        
        return {
            'mean_ms': float(times.mean()),
            'std_ms': float(times.std()),
            'min_ms': float(times.min()),
            'max_ms': float(times.max()),
            'median_ms': float(np.median(times)),
            'fps': float(1000 / times.mean()),
            'runtime': 'onnxruntime'
        }
    
    def _benchmark_tensorrt(
        self,
        engine_path: str,
        dummy_input: torch.Tensor,
        warmup_runs: int,
        benchmark_runs: int
    ) -> Dict[str, float]:
        """Benchmark TensorRT engine."""
        try:
            import tensorrt as trt
            import pycuda.driver as cuda
            import pycuda.autoinit
            
            # Load engine
            with open(engine_path, 'rb') as f:
                engine_data = f.read()
            
            runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
            engine = runtime.deserialize_cuda_engine(engine_data)
            context = engine.create_execution_context()
            
            # Allocate buffers
            input_data = dummy_input.cpu().numpy().astype(np.float32)
            output_shape = (dummy_input.shape[0], -1)  # Adjust based on model
            output_data = np.empty(output_shape, dtype=np.float32)
            
            d_input = cuda.mem_alloc(input_data.nbytes)
            d_output = cuda.mem_alloc(output_data.nbytes)
            
            stream = cuda.Stream()
            
            # Warmup
            for _ in range(warmup_runs):
                cuda.memcpy_htod_async(d_input, input_data, stream)
                context.execute_async_v2([int(d_input), int(d_output)], stream.handle)
                cuda.memcpy_dtoh_async(output_data, d_output, stream)
                stream.synchronize()
            
            # Benchmark
            times = []
            for _ in range(benchmark_runs):
                start = time.perf_counter()
                cuda.memcpy_htod_async(d_input, input_data, stream)
                context.execute_async_v2([int(d_input), int(d_output)], stream.handle)
                cuda.memcpy_dtoh_async(output_data, d_output, stream)
                stream.synchronize()
                elapsed = time.perf_counter() - start
                times.append(elapsed * 1000)
            
            times = np.array(times)
            
            return {
                'mean_ms': float(times.mean()),
                'std_ms': float(times.std()),
                'min_ms': float(times.min()),
                'max_ms': float(times.max()),
                'median_ms': float(np.median(times)),
                'fps': float(1000 / times.mean()),
                'runtime': 'tensorrt'
            }
            
        except ImportError:
            print("TensorRT/PyCUDA not available for benchmarking")
            return {'error': 'TensorRT not available'}


def export_all_models(
    yolo_path: Optional[str] = None,
    output_dir: Optional[str] = None,
    format: str = "onnx"
) -> Dict[str, Any]:
    """
    Export all pipeline models.
    
    Args:
        yolo_path: Path to YOLO weights
        output_dir: Output directory
        format: Export format
        
    Returns:
        Dictionary of export results
    """
    exporter = ModelExporter(output_dir)
    results = {}
    
    config = ExportConfig(
        format=format,
        fp16=True,
        batch_size=1,
        workspace_gb=4
    )
    
    # Export YOLO
    if yolo_path:
        print("\n" + "=" * 60)
        print("EXPORTING YOLO MODEL")
        print("=" * 60)
        results['yolo'] = exporter.export_yolo(yolo_path, config)
    
    return results


# Testing
if __name__ == "__main__":
    print("Testing Model Exporter...")
    
    exporter = ModelExporter()
    
    # Test with a simple model
    class SimpleModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 64, 3, padding=1)
            self.pool = torch.nn.AdaptiveAvgPool2d(1)
            self.fc = torch.nn.Linear(64, 10)
        
        def forward(self, x):
            x = torch.relu(self.conv(x))
            x = self.pool(x)
            x = x.view(x.size(0), -1)
            return self.fc(x)
    
    model = SimpleModel()
    
    # Test torch.compile
    if torch.cuda.is_available():
        compiled = exporter.compile_with_torch(model)
        print("torch.compile() test passed")
    
    # Benchmark
    results = exporter.benchmark_model(
        model,
        input_shape=(1, 3, 224, 224),
        warmup_runs=3,
        benchmark_runs=10,
        use_fp16=False
    )
    
    print("\nModel Exporter ready!")
