# EdgePlantAI – Model Compression Studio

> **"Optimize your machine learning models with intelligent compression techniques. Reduce model size while maintaining performance and accuracy."**

**EdgePlantAI – Model Compression Studio** is a fully independent, production-grade Machine Learning Model Compression Platform. Built from scratch with a Python/FastAPI backend and a React.js frontend, it performs genuine neural network compression using mathematical and algorithmic operations across **ONNX** and **PyTorch** models.

---

## Key Features & Capabilities

### 1. Dual Compression Levels
- **Balanced Compression (40% Target Reduction)**
  - Formula: $\text{Target Size} = \text{Original Model Size} \times 0.60$
  - Prioritizes accuracy preservation with near-zero degradation.
  - Combines IEEE 754 FP16 half-precision quantization, computational graph optimization, L1 unstructured magnitude pruning, and serialization cleanup.
- **Aggressive Compression (70% Target Reduction)**
  - Formula: $\text{Target Size} = \text{Original Model Size} \times 0.30$
  - Maximizes edge deployment efficiency.
  - Employs 8-bit integer quantization (INT8 dynamic or static with calibration), structured channel/filter pruning, teacher-student distillation, and operator fusion.

### 2. Four Core Compression Techniques (Genuine Backend Implementation)
1. **Pruning**
   - *Unstructured Pruning*: L1 magnitude weight pruning on Conv2d and Linear layers. Pruning masks are permanently fused before export.
   - *Structured Pruning*: Physically prunes convolution channels and linear feature dimensions, directly shrinking the underlying weight tensors.
2. **Quantization**
   - *FP16 Quantization*: Converts IEEE 754 32-bit floats to 16-bit half-precision across ONNX graphs and PyTorch tensors, delivering a genuine 50% baseline storage cut.
   - *INT8 Quantization*: Converts weights, matrices, and activations to 8-bit signed integers via ONNX Runtime and PyTorch dynamic/static quantizers.
3. **Knowledge Distillation**
   - An actual Teacher–Student training pipeline.
   - Automatically builds a compact Student architecture with reduced channel width.
   - Trains using temperature-scaled Softmax targets with Kullback–Leibler (KL) Divergence loss and Cross-Entropy supervision.
4. **ONNX Graph Optimization**
   - Constant folding across static subgraphs.
   - Redundant node, identity, and dead-code elimination.
   - Operator fusion (e.g., Conv + BatchNorm + ReLU).

### 3. Additional Advanced Techniques
- **Weight Sharing**: Centroid clustering (K-Means codebook) for dense weights.
- **Model Serialization Optimization**: Strips training-only metadata, optimizer buffers, and detached gradients to produce clean inference checkpoints.

### 4. Empirical Model Validation
- Validates model loadability, architecture integrity, tensor specifications, and numerical stability (no NaNs / Infs).
- Benchmarks before-and-after inference latency (ms).
- Measures empirical classification accuracy when a validation dataset is provided, or explicitly displays:  
  `"Accuracy preservation has not been verified because no labelled validation dataset was provided."`

### 5. Downloadable Inference-Ready Package
Generates a downloadable ZIP containing:
- Compressed model artifact (`.onnx` or `.pt`)
- Model metadata & configuration (`config.json` / `metadata.json`)
- Input/output tensor specifications (`io_specs.json`)
- Compression audit report (`compression_report.json`)
- Standalone runnable inference script (`infer.py`)
- Python environment dependencies (`requirements.txt`)
- Comprehensive documentation (`README.md`)

---

## Project Architecture

```
ml model compressor/
├── backend/
│   ├── app/
│   │   ├── api/
│   │   │   ├── upload.py        # Secure ZIP upload & file validation
│   │   │   ├── compress.py      # Compression execution & polling endpoints
│   │   │   ├── download.py      # Serves downloadable inference ZIP packages
│   │   │   └── samples.py       # Curated sample model library
│   │   ├── core/
│   │   │   ├── config.py        # Storage paths & security limits
│   │   │   ├── security.py      # Zip Slip, Zip Bomb, and AST audit protection
│   │   │   └── session_store.py # Ephemeral session tracking
│   │   ├── engine/
│   │   │   ├── inspector.py     # Graph shape inference & parameter detection
│   │   │   ├── selector.py      # Intelligent strategy decision engine
│   │   │   ├── validator.py     # Numerical stability, accuracy & latency benchmark
│   │   │   ├── pipeline.py      # Master compression orchestrator
│   │   │   └── pytorch_loader.py# Safe PyTorch loader
│   │   ├── techniques/
│   │   │   ├── pruning.py       # Unstructured & structured filter pruning
│   │   │   ├── quantization.py  # FP16 & INT8 (ONNX Runtime & PyTorch)
│   │   │   ├── distillation.py  # Teacher–Student training pipeline
│   │   │   ├── onnx_optimization.py # Constant folding & graph simplification
│   │   │   ├── weight_sharing.py# Codebook clustering
│   │   │   └── serialization.py # Minimal inference checkpoint packaging
│   │   ├── models/
│   │   │   └── schemas.py       # Pydantic v2 data models
│   │   └── main.py              # FastAPI app with static frontend mounting
│   └── tests/
│       ├── test_compression.py  # Full unit and pipeline test suite
│       └── test_api_endpoints.py# End-to-end API integration tests
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   │   ├── Header.jsx
│   │   │   ├── UploadSection.jsx
│   │   │   ├── ModelInspector.jsx
│   │   │   ├── CompressionOptions.jsx
│   │   │   ├── ProgressTracker.jsx
│   │   │   ├── ResultsDashboard.jsx
│   │   │   └── SampleModelsSelector.jsx
│   │   ├── api/
│   │   │   └── client.js        # Axios API client
│   │   ├── App.jsx              # Main UI workflow controller
│   │   ├── main.jsx
│   │   └── index.css            # Modern dark-mode styling
│   ├── package.json
│   └── vite.config.js
├── sample_generator/
│   ├── generate_samples.py      # Generates ONNX & PyTorch sample zoo
│   └── samples/                 # Pre-packaged benchmark models
├── run_platform.py              # Single-command launcher
├── run.bat                      # Windows launch script
└── README.md
```

---

## Quick Start & Running

### 1. Launch the Platform
Run the platform with the Python runtime:
```bash
python run_platform.py
```
Or double-click `run.bat` on Windows.

### 2. Access the Application
- **Web Interface**: [http://localhost:8000](http://localhost:8000)
- **Interactive Swagger API Docs**: [http://localhost:8000/docs](http://localhost:8000/docs)

### 3. Running Automated Tests
Run the comprehensive test suite verifying all 4 compression techniques and empirical validation:
```bash
python backend/tests/test_compression.py
```

