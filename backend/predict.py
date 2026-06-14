"""
=============================================================
EyeScan AI - Prediction Pipeline (PyTorch version)
=============================================================
Provides clean prediction APIs for:
  - Image-based disease prediction (PyTorch + timm)
  - Text-based disease prediction  (TF-IDF + ensemble)

Usage:
    from backend.predict import ImagePredictor, TextPredictor

    img_pred  = ImagePredictor("models")
    txt_pred  = TextPredictor("models")

    result = img_pred.predict("path/to/eye.jpg")
    result = txt_pred.predict("I see halos around lights")
"""

import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

# ─── Classes & Disease Info ───────────────────────────────────────────────────

CLASSES = ["cataract", "diabetic_retinopathy", "glaucoma", "normal"]

DISEASE_INFO = {
    "cataract": {
        "display_name": "Cataract",
        "description" : "Clouding of the eye's natural lens, leading to blurry vision.",
        "severity"    : "Moderate",
        "treatment"   : "Surgical removal and lens implantation (phacoemulsification).",
        "urgency"     : "Schedule appointment within weeks to months.",
        "icon"        : "🔵",
        "color"       : "#4A90D9"
    },
    "diabetic_retinopathy": {
        "display_name": "Diabetic Retinopathy",
        "description" : "Diabetes-related damage to blood vessels in the retina.",
        "severity"    : "High",
        "treatment"   : "Laser therapy, anti-VEGF injections, blood sugar control.",
        "urgency"     : "Urgent — see an ophthalmologist within days.",
        "icon"        : "🔴",
        "color"       : "#D94A4A"
    },
    "glaucoma": {
        "display_name": "Glaucoma",
        "description" : "Optic nerve damage often caused by high eye pressure.",
        "severity"    : "High",
        "treatment"   : "Eye drops, laser therapy, or surgery to reduce IOP.",
        "urgency"     : "Urgent — if acute attack, go to emergency immediately.",
        "icon"        : "🟠",
        "color"       : "#E8A838"
    },
    "normal": {
        "display_name": "Normal / Healthy",
        "description" : "No signs of eye disease detected.",
        "severity"    : "None",
        "treatment"   : "Continue routine annual eye examinations.",
        "urgency"     : "No immediate action required.",
        "icon"        : "🟢",
        "color"       : "#4CAF50"
    }
}


# ─── Prediction Result ────────────────────────────────────────────────────────

@dataclass
class PredictionResult:
    predicted_class  : str
    confidence       : float
    all_probabilities: Dict[str, float]
    input_type       : str
    model_version    : str = "1.0.0"
    error            : Optional[str] = None

    def is_confident(self, threshold: float = 0.50) -> bool:
        return self.confidence >= threshold

    def top_predictions(self, n: int = 4) -> List[Tuple[str, float]]:
        return sorted(self.all_probabilities.items(), key=lambda x: x[1], reverse=True)[:n]

    def to_dict(self) -> dict:
        return {
            "predicted_class"  : self.predicted_class,
            "confidence"       : round(self.confidence * 100, 2),
            "all_probabilities": {k: round(v * 100, 2) for k, v in self.all_probabilities.items()},
            "input_type"       : self.input_type,
            "model_version"    : self.model_version,
            "error"            : self.error
        }


# ─── Image Predictor ──────────────────────────────────────────────────────────

class ImagePredictor:
    """
    Loads PyTorch EfficientNetB0 model (.pth) and predicts eye disease from image.
    Accepts: file path, PIL Image, numpy array, or Streamlit UploadedFile.
    """

    IMAGE_SIZE = 224

    def __init__(self, model_dir: str = "models"):
        self.model_dir = Path(model_dir)
        self.model     = None
        self.class_map = None
        self._loaded   = False
        self._device   = None
        self._load()

    def _load(self):
        try:
            import torch
            import timm

            self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

            # Find model file (prefer final > stage2 > stage1)
            candidates = [
                self.model_dir / "image_model_final.pth",
                self.model_dir / "image_model_best_stage2.pth",
                self.model_dir / "image_model_best_stage1.pth",
            ]
            model_path = next((p for p in candidates if p.exists()), None)
            if model_path is None:
                raise FileNotFoundError(
                    f"No image model found in {self.model_dir}. "
                    "Run: python backend/train.py --model image"
                )

            print(f"📷 Loading image model: {model_path.name} ...")
            checkpoint = torch.load(str(model_path), map_location=self._device)

            # Rebuild architecture
            num_classes = checkpoint.get("num_classes", 4)
            self.model  = timm.create_model("efficientnet_b0", pretrained=False, num_classes=0)
            import torch.nn as nn
            num_features = self.model.num_features
            self.model.classifier = nn.Sequential(
                nn.BatchNorm1d(num_features),
                nn.Linear(num_features, 256), nn.ReLU(inplace=True), nn.Dropout(0.40),
                nn.Linear(256, 128), nn.ReLU(inplace=True), nn.Dropout(0.30),
                nn.Linear(128, num_classes)
            )
            self.model.load_state_dict(checkpoint["model_state_dict"])
            self.model.to(self._device).eval()

            # Class map
            class_to_idx = checkpoint.get("class_to_idx", {c: i for i, c in enumerate(CLASSES)})
            self.class_map = {v: k for k, v in class_to_idx.items()}

            self._loaded = True
            print("   ✅ Image model loaded.")
        except Exception as e:
            print(f"   ⚠️  Image model not loaded: {e}")
            self._loaded = False

    def _preprocess(self, image_input):
        """Preprocess image to (1, 3, 224, 224) tensor."""
        import torch
        from PIL import Image as PILImage
        from torchvision import transforms

        tfm = transforms.Compose([
            transforms.Resize((self.IMAGE_SIZE, self.IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

        try:
            if isinstance(image_input, (str, Path)):
                img = PILImage.open(str(image_input)).convert("RGB")
            elif hasattr(image_input, "read"):       # Streamlit UploadedFile
                img = PILImage.open(image_input).convert("RGB")
            elif isinstance(image_input, np.ndarray):
                img = PILImage.fromarray(image_input.astype("uint8")).convert("RGB")
            elif isinstance(image_input, PILImage.Image):
                img = image_input.convert("RGB")
            else:
                raise ValueError(f"Unsupported type: {type(image_input)}")

            return tfm(img).unsqueeze(0).to(self._device)
        except Exception as e:
            print(f"   ❌ Preprocessing error: {e}")
            return None

    def predict(self, image_input) -> PredictionResult:
        if not self._loaded:
            return PredictionResult("unknown", 0.0, {c: 0.0 for c in CLASSES}, "image",
                                    error="Model not loaded. Run: python backend/train.py --model image")
        import torch
        tensor = self._preprocess(image_input)
        if tensor is None:
            return PredictionResult("unknown", 0.0, {c: 0.0 for c in CLASSES}, "image",
                                    error="Image preprocessing failed.")
        with torch.no_grad():
            logits = self.model(tensor)
            probs  = torch.softmax(logits, dim=1).cpu().numpy()[0]

        pred_idx   = int(np.argmax(probs))
        pred_class = self.class_map.get(pred_idx, CLASSES[pred_idx])
        confidence = float(probs[pred_idx])
        all_probs  = {self.class_map.get(i, CLASSES[i]): float(p) for i, p in enumerate(probs)}

        return PredictionResult(pred_class, confidence, all_probs, "image")


# ─── Text Predictor ───────────────────────────────────────────────────────────

class TextPredictor:
    """
    Loads TF-IDF + ensemble model and predicts eye disease from symptom text.
    Unchanged — no TensorFlow dependency here.
    """

    MIN_TEXT_LENGTH = 5

    def __init__(self, model_dir: str = "models"):
        self.model_dir    = Path(model_dir)
        self.ensemble     = None
        self.word_vec     = None
        self.char_vec     = None
        self.label_enc    = None
        self.preprocessor = None
        self._loaded      = False
        self._load()

    def _load(self):
        try:
            import joblib
            required = {
                "ensemble"    : "text_model_ensemble.joblib",
                "word_vec"    : "text_vectorizer_word.joblib",
                "char_vec"    : "text_vectorizer_char.joblib",
                "label_enc"   : "text_label_encoder.joblib",
                "preprocessor": "text_preprocessor.joblib"
            }
            missing = [f for f in required.values() if not (self.model_dir / f).exists()]
            if missing:
                raise FileNotFoundError(f"Missing: {missing}. Run: python backend/train.py --model text")

            print("📝 Loading text model...")
            self.ensemble     = joblib.load(self.model_dir / required["ensemble"])
            self.word_vec     = joblib.load(self.model_dir / required["word_vec"])
            self.char_vec     = joblib.load(self.model_dir / required["char_vec"])
            self.label_enc    = joblib.load(self.model_dir / required["label_enc"])
            self.preprocessor = joblib.load(self.model_dir / required["preprocessor"])
            self._loaded = True
            print("   ✅ Text model loaded.")
        except Exception as e:
            print(f"   ⚠️  Text model not loaded: {e}")

    def predict(self, text: str) -> PredictionResult:
        if not self._loaded:
            return PredictionResult("unknown", 0.0, {c: 0.0 for c in CLASSES}, "text",
                                    error="Model not loaded. Run: python backend/train.py --model text")
        text = str(text).strip()
        if len(text) < self.MIN_TEXT_LENGTH:
            return PredictionResult("unknown", 0.0, {c: 0.0 for c in CLASSES}, "text",
                                    error=f"Text too short (min {self.MIN_TEXT_LENGTH} chars).")
        try:
            from scipy.sparse import hstack
            clean     = self.preprocessor.clean(text)
            feat_word = self.word_vec.transform([clean])
            feat_char = self.char_vec.transform([clean])
            features  = hstack([feat_word, feat_char])
            probs     = self.ensemble.predict_proba(features)[0]
            pred_idx  = int(np.argmax(probs))
            pred_cls  = self.label_enc.inverse_transform([pred_idx])[0]
            all_probs = {self.label_enc.inverse_transform([i])[0]: float(p) for i, p in enumerate(probs)}
            return PredictionResult(pred_cls, float(probs[pred_idx]), all_probs, "text")
        except Exception as e:
            return PredictionResult("unknown", 0.0, {c: 0.0 for c in CLASSES}, "text",
                                    error=f"Prediction error: {e}")


# ─── Unified Predictor ────────────────────────────────────────────────────────

class EyeScanPredictor:
    """High-level API — routes to image or text predictor automatically."""

    def __init__(self, model_dir: str = "models"):
        print("\n🚀 Initializing EyeScan AI Predictor...")
        self.image_predictor = ImagePredictor(model_dir)
        self.text_predictor  = TextPredictor(model_dir)

    def predict_from_image(self, image_input) -> Dict:
        return self._enrich(self.image_predictor.predict(image_input))

    def predict_from_text(self, text: str) -> Dict:
        return self._enrich(self.text_predictor.predict(text))

    def _enrich(self, result: PredictionResult) -> Dict:
        output = result.to_dict()
        if result.predicted_class in DISEASE_INFO:
            output["disease_info"] = DISEASE_INFO[result.predicted_class]
        output["top_predictions"] = [
            {"class": cls, "probability": round(prob * 100, 2)}
            for cls, prob in result.top_predictions(4)
        ]
        return output


# ─── CLI ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse, json
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", default="models")
    parser.add_argument("--image",     help="Path to eye image")
    parser.add_argument("--text",      help="Symptom description")
    args = parser.parse_args()

    predictor = EyeScanPredictor(args.model_dir)
    if args.image:
        print(json.dumps(predictor.predict_from_image(args.image), indent=2))
    elif args.text:
        print(json.dumps(predictor.predict_from_text(args.text), indent=2))
    else:
        print("Provide --image or --text")