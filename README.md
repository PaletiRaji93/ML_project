# 👁️ EyeScan AI

> **Production-ready AI system for eye disease detection using dual-input pipelines (image + text).**

![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=flat&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13-FF6F00?style=flat&logo=tensorflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28-FF4B4B?style=flat&logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=flat)

---

## 🚀 Overview

EyeScan AI detects four common eye diseases using two **independent** AI pipelines:

| Input | Model | Accuracy Target |
|-------|-------|----------------|
| 👁️ Fundus Image | EfficientNetB0 (Transfer Learning) | ≥ 80% |
| 📝 Symptom Text | TF-IDF + Voting Ensemble | ≥ 85% |

**Detectable Conditions:**
- 🔵 **Cataract** — Lens clouding causing blurry/foggy vision
- 🔴 **Diabetic Retinopathy** — Diabetes-related retinal blood vessel damage
- 🟠 **Glaucoma** — Optic nerve damage from elevated intraocular pressure
- 🟢 **Normal** — No disease detected

> ⚠️ **Disclaimer:** This tool is for educational purposes only. Not a substitute for professional medical diagnosis.

---

## 🏗️ Architecture

```
eyescan-ai/
│
├── 📷 IMAGE PIPELINE
│   Input: Fundus image (JPG/PNG)
│     ↓
│   Preprocessing: Resize 224×224, Normalize [0,1]
│     ↓
│   EfficientNetB0 (ImageNet weights, frozen)
│     ↓
│   Custom Head: GAP → BN → Dense(256) → Dropout(0.4)
│                        → Dense(128) → Dropout(0.3)
│                        → Dense(4, Softmax)
│     ↓
│   Stage 2: Unfreeze top 30 layers → Fine-tune
│     ↓
│   Output: [Cataract, DR, Glaucoma, Normal] + Confidence %
│
└── 📝 TEXT PIPELINE
    Input: Symptom description text
      ↓
    Preprocessing: Lowercase, Lemmatize, Remove stopwords
      ↓
    TF-IDF Word n-grams (1-3) + Char n-grams (3-5)
      ↓
    Voting Ensemble:
      ├── Logistic Regression (weight: 2)
      ├── Calibrated LinearSVC (weight: 1)
      └── Gradient Boosting (weight: 1)
      ↓
    Output: [Cataract, DR, Glaucoma, Normal] + Confidence %
```

---

## 📦 Datasets

### Dataset 1: Eye Diseases Classification
- **Link:** https://www.kaggle.com/datasets/andrearubis/eye-diseases-classification
- **Size:** ~250MB
- **Classes:** Cataract, Diabetic Retinopathy, Glaucoma, Normal (~1000 per class)
- **Why:** Clean, balanced, primary dataset with high-quality fundus images

### Dataset 2: ODIR-5K (Ocular Disease Recognition)
- **Link:** https://www.kaggle.com/datasets/andrewmvd/ocular-disease-recognition-odir5k
- **Size:** ~450MB
- **Classes:** Multiple conditions including our 4 targets
- **Why:** Clinical-grade images from real patients, increases diversity

### Dataset 3: Glaucoma Detection
- **Link:** https://www.kaggle.com/datasets/sshikamaru/glaucoma-detection
- **Size:** ~120MB
- **Classes:** Glaucoma / Non-glaucoma
- **Why:** Supplements glaucoma class which tends to be underrepresented

**Combined:** ~820MB total (within 500MB–1GB target)

---

## ⚙️ Setup & Installation

### Prerequisites
- Python 3.9+
- pip
- Kaggle account (for dataset download)
- GPU recommended (not required)

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/eyescan-ai.git
cd eyescan-ai
```

### 2. Create Virtual Environment

```bash
python -m venv venv

# Activate:
# Linux/Mac:
source venv/bin/activate
# Windows:
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Setup Kaggle API

```bash
# Go to https://www.kaggle.com/account → Create API Token
mkdir -p ~/.kaggle
mv ~/Downloads/kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json
```

---

## 📂 Dataset Download & Preparation

```bash
# Download all datasets and prepare them
python data/download_datasets.py

# Options:
python data/download_datasets.py --raw_dir data/raw --processed_dir data/processed --samples 1200

# If datasets already downloaded:
python data/download_datasets.py --skip_download
```

This will:
1. Download 3 Kaggle datasets
2. Collect and normalize images per class
3. Balance classes (~1200 images per class)
4. Split into Train (70%) / Val (15%) / Test (15%)
5. Resize all images to 224×224
6. Save manifest: `data/processed/dataset_manifest.json`

---

## 🧠 Training

### Train Both Models (Recommended)

```bash
python backend/train.py
```

### Train Only Image Model

```bash
python backend/train.py --model image

# Custom epochs:
python backend/train.py --model image --epochs_stage1 15 --epochs_stage2 20
```

### Train Only Text Model

```bash
python backend/train.py --model text
```

### Training Output

```
models/
├── image_model_final.h5           # Final production model
├── image_model_best_stage1.h5     # Best stage 1 checkpoint
├── image_model_best_stage2.h5     # Best stage 2 checkpoint
├── image_class_indices.json       # Class index mapping
├── image_model_results.json       # Evaluation metrics
├── text_model_ensemble.joblib     # Trained ensemble
├── text_vectorizer_word.joblib    # Word TF-IDF vectorizer
├── text_vectorizer_char.joblib    # Char TF-IDF vectorizer
├── text_label_encoder.joblib      # Label encoder
├── text_preprocessor.joblib       # Text preprocessor
├── text_model_results.json        # Evaluation metrics
└── training_curves_stage*.png     # Training plots
```

---

## 🖥️ Running the App

```bash
streamlit run frontend/app.py
```

Open browser: http://localhost:8501

---

## 🔮 Making Predictions (Programmatic)

```python
from backend.predict import EyeScanPredictor

predictor = EyeScanPredictor("models")

# Image prediction
result = predictor.predict_from_image("path/to/fundus.jpg")
print(result["predicted_class"])    # e.g., "glaucoma"
print(result["confidence"])         # e.g., 92.3
print(result["top_predictions"])    # All 4 class probabilities

# Text prediction
result = predictor.predict_from_text(
    "I have been losing peripheral vision gradually over two years. "
    "My eye pressure was found to be elevated at my last checkup."
)
print(result["predicted_class"])    # e.g., "glaucoma"
```

---

## 📊 Expected Performance

| Model | Training Acc | Val Acc | Test Acc |
|-------|-------------|---------|----------|
| EfficientNetB0 (Stage 1) | ~85% | ~80% | — |
| EfficientNetB0 (Stage 2, fine-tuned) | ~92% | ~87% | ~85% |
| TF-IDF Ensemble | ~95% | ~90% | ~88% |

*Actual results depend on dataset quality and GPU availability.*

---

## 🔧 Configuration

Edit `config.json` (created on first run) to customize:

```json
{
  "model_dir": "models",
  "data_dir": "data/processed",
  "confidence_threshold": 0.50,
  "app_title": "EyeScan AI",
  "version": "1.0.0"
}
```

---

## 📁 Project Structure

```
eyescan-ai/
│
├── backend/
│   ├── __init__.py
│   ├── train.py                    # Master training script
│   ├── predict.py                  # Prediction pipeline
│   ├── image_model/
│   │   ├── __init__.py
│   │   └── train_image_model.py    # EfficientNetB0 training
│   ├── text_model/
│   │   ├── __init__.py
│   │   └── train_text_model.py     # TF-IDF + Ensemble training
│   └── utils/
│       ├── __init__.py
│       └── helpers.py              # Shared utilities
│
├── frontend/
│   └── app.py                      # Streamlit UI
│
├── data/
│   ├── download_datasets.py        # Kaggle download + preprocessing
│   ├── raw/                        # Downloaded raw images
│   │   ├── cataract/
│   │   ├── diabetic_retinopathy/
│   │   ├── glaucoma/
│   │   └── normal/
│   └── processed/                  # Resized, split images
│       ├── train/
│       ├── val/
│       └── test/
│
├── models/                         # Saved model files
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 🐛 Troubleshooting

| Issue | Solution |
|-------|----------|
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` |
| `FileNotFoundError: No image model` | Run `python backend/train.py --model image` |
| `Kaggle 403 error` | Check `~/.kaggle/kaggle.json` permissions |
| GPU not detected | Install `tensorflow-gpu` or use CPU (slower) |
| Low accuracy | Increase dataset size or training epochs |
| OOM error | Reduce batch size in `train_image_model.py` |

---

## 📤 GitHub Upload

```bash
# Initialize git
git init
git add .
git commit -m "Initial commit: EyeScan AI"

# Push to GitHub
git remote add origin https://github.com/yourusername/eyescan-ai.git
git branch -M main
git push -u origin main
```

---

## 📝 License

MIT License — Free for educational and research use.

---

## 👨‍💻 Author

Built as a production-ready AI project for eye disease detection.
**EyeScan AI** — Combining computer vision and NLP for accessible healthcare AI.
