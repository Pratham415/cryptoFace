# CryptoFace: End-to-End Encrypted Face Recognition

Official implementation for **CryptoFace: End-to-End Encrypted Face Recognition** (CVPR 2025).

---

## 🏗️ Project Architecture

```text
CryptoFace/
├── README.md
├── LICENSE
├── requirements.txt                    ← Python dependency definitions
├── config.yaml                         ← Training & evaluation hyperparameter configuration
│
├── pytorch/                            ← Complete PyTorch Deep Learning Pipeline
│   ├── __init__.py
│   ├── train.py                        ← Training entry point
│   ├── argument.py                     ← Argparse + YAML configuration loader
│   ├── ckks.py                         ← PyTorch weight conversion to FHE text files
│   ├── datasets.py                     ← WebFace4M loader, FaceEmore evaluation & txt converter
│   ├── utils.py                        ← ROC, TPR@FPR, Accuracy & EER metrics
│   ├── helper.py                       ← Validation routines & L2 norm statistics fitting
│   │
│   └── models/                         ← Neural network architecture definitions
│       ├── __init__.py                 ← build_model() factory function
│       ├── pcnn.py                     ← PatchCNN backbone with multi-stream execution
│       ├── layers.py                   ← HerPN, HerPNConv, HerPNPool & fusion routines
│       └── head.py                     ← ArcFace loss head
│
├── fhe/                                ← Complete C++ Microsoft SEAL FHE Inference Engine
│   ├── CMakeLists.txt                  ← Modern CMake build configuration
│   ├── run/
│   │   └── run_cnn.cpp                 ← FHE CLI executable entry point
│   ├── common/                         ← Polynomial approximation utilities
│   └── cpu-ckks/                       ← CKKS single-key SEAL evaluation routines
│       └── single-key/seal-modified-3.6.6/  ← Modified Microsoft SEAL 3.6.6 library
│
└── assets/
    └── cryptoface.png                  ← Architecture diagram
```

---

## 📋 Comprehensive End-to-End Execution Checklist

### 1. Build C++ System Dependencies
```bash
# GMP 6.3.0
wget https://gmplib.org/download/gmp/gmp-6.3.0.tar.xz
tar -xf gmp-6.3.0.tar.xz && cd gmp-6.3.0
./configure && make -j$(nproc) && sudo make install
cd ..

# NTL 11.5.1
wget https://www.shoup.net/ntl/ntl-11.5.1.tar.gz
tar -xf ntl-11.5.1.tar.gz && cd ntl-11.5.1/src
./configure NTL_GMP_LIP=on && make -j$(nproc) && sudo make install
cd ../..

# OpenMP
sudo apt-get install libomp-dev
```

### 2. Build Modified Microsoft SEAL 3.6.6
```bash
cd fhe/cpu-ckks/single-key/seal-modified-3.6.6
cmake -S . -B build
cmake --build build -j$(nproc)
sudo cmake --install build
cd ../../../..
```

### 3. Build the `cnn` FHE Executable
```bash
cd fhe
cmake -S . -B build
cd build && make -j$(nproc)
# Output binary: ./cnn (or ./fhe/build/cnn)
cd ..
```

### 4. Prepare Python Environment & Datasets
```bash
# Set up Python 3.9 environment with uv
uv venv .venv --python 3.9
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux: source .venv/bin/activate
uv pip install -r requirements.txt

# Download training dataset (WebFace4M) → ./data/train/
# Download evaluation dataset (FaceEmore bin files) → ./data/test/

# Convert evaluation bin files to patch txt format for FHE
uv run pytorch/datasets.py ./data/test -o ./fhe_data/faces_emore_patch --use-patch --input-size 64
```

### 5. Train Model & Export Weights to FHE Format
```bash
# Option A: Train from scratch
uv run pytorch/train.py config.yaml

# Option B: Convert trained checkpoint to CKKS text weights
uv run pytorch/ckks.py config.yaml --ckpt-path ./checkpoints/model.ckpt --output-dir ./fhe_weights/cryptoface_64
```

### 6. Run Encrypted Homomorphic Inference
```bash
mkdir -p ./results/cryptoface/64

./fhe/build/cnn cryptoface 64 lfw 0 \
    ./fhe_weights \
    ./fhe_data/faces_emore_patch \
    ./results 0 1
```

### 7. Verification Steps
After inference completes, check the output directory:
```bash
ls ./results/cryptoface/64/
# Expected output files:
# - pred_lfw_fold0.txt
# - offline_latency.txt
# - online_latency.txt
# - match_latency.txt
```

---

## 🔗 Pretrained Checkpoints & External Datasets

| Resource | Source Link |
|----------|-------------|
| **CryptoFaceNet4 Checkpoints ($64\times64$)** | [Google Drive](https://drive.google.com/drive/folders/1oEA6Z5k7c54Hbrk4HC8dhKjyzGFyDejA?usp=sharing) |
| **CryptoFaceNet9 Checkpoints ($96\times96$)** | [Google Drive](https://drive.google.com/drive/folders/1Mst2GjCmEAlwk9razBxH1pgY-9gb90-h?usp=sharing) |
| **CryptoFaceNet16 Checkpoints ($128\times128$)** | [Google Drive](https://drive.google.com/drive/folders/1WtU58I48ymCFP_4S1mmiBe0dt5FjHzdU?usp=sharing) |
| **CKKS Off-the-Shelf Weights** | [Google Drive](https://drive.google.com/drive/folders/1WAt7TFIf1UgbE-sFzYsspXIu8JGr7quD?usp=sharing) |
| **InsightFace Datasets** | [InsightFace GitHub](https://github.com/deepinsight/insightface) |

---

## 📜 Citation

```bibtex
@inproceedings{ao2025cryptoface,
  title={{CryptoFace}: End-to-End Encrypted Face Recognition},
  author={Ao, Wei and Boddeti, Vishnu Naresh},
  booktitle = {CVPR},
  year = {2025},
  pages = {19197-19206},
  month = {June}
}
```
