"""
=============================================================
EyeScan AI - Utility Functions
=============================================================
Shared utilities used across the backend pipeline.
"""

import os
import json
import logging
import hashlib
from pathlib import Path
from typing import Optional, Dict, Any
from datetime import datetime


# ─── Logging ──────────────────────────────────────────────────────────────────

def get_logger(name: str, log_file: Optional[str] = None) -> logging.Logger:
    """Create a formatted logger."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)

    formatter = logging.Formatter(
        "%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    # File handler (optional)
    if log_file:
        fh = logging.FileHandler(log_file)
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(formatter)
        logger.addHandler(fh)

    return logger


# ─── Image Validation ─────────────────────────────────────────────────────────

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}
MAX_IMAGE_SIZE_MB = 10


def validate_image_file(file_path_or_bytes) -> Dict[str, Any]:
    """
    Validate an uploaded image file.
    Returns dict with 'valid' bool and 'error' message if invalid.
    """
    from PIL import Image as PILImage
    import io

    try:
        if hasattr(file_path_or_bytes, "read"):
            # File-like object (Streamlit UploadedFile)
            content = file_path_or_bytes.read()
            file_path_or_bytes.seek(0)  # reset pointer

            size_mb = len(content) / (1024 * 1024)
            if size_mb > MAX_IMAGE_SIZE_MB:
                return {"valid": False, "error": f"Image too large ({size_mb:.1f}MB). Max {MAX_IMAGE_SIZE_MB}MB."}

            img = PILImage.open(io.BytesIO(content))

        else:
            path = Path(file_path_or_bytes)
            if not path.exists():
                return {"valid": False, "error": f"File not found: {path}"}
            if path.suffix.lower() not in ALLOWED_IMAGE_EXTENSIONS:
                return {"valid": False, "error": f"Unsupported format: {path.suffix}. Use JPG/PNG."}

            size_mb = path.stat().st_size / (1024 * 1024)
            if size_mb > MAX_IMAGE_SIZE_MB:
                return {"valid": False, "error": f"Image too large ({size_mb:.1f}MB). Max {MAX_IMAGE_SIZE_MB}MB."}

            img = PILImage.open(path)

        # Check dimensions
        w, h = img.size
        if w < 32 or h < 32:
            return {"valid": False, "error": f"Image too small ({w}x{h}px). Minimum 32x32."}

        return {
            "valid"     : True,
            "width"     : w,
            "height"    : h,
            "format"    : img.format,
            "mode"      : img.mode,
            "size_mb"   : round(size_mb, 2)
        }

    except Exception as e:
        return {"valid": False, "error": f"Invalid image: {str(e)}"}


def validate_text_input(text: str) -> Dict[str, Any]:
    """Validate symptom text input."""
    text = str(text).strip()
    word_count = len(text.split())

    if len(text) < 10:
        return {"valid": False, "error": "Please describe your symptoms in more detail (at least 10 characters)."}
    if word_count < 3:
        return {"valid": False, "error": "Please use at least 3 words to describe your symptoms."}
    if len(text) > 2000:
        return {"valid": False, "error": "Text too long. Please keep it under 2000 characters."}

    return {
        "valid"     : True,
        "length"    : len(text),
        "word_count": word_count
    }


# ─── Config ───────────────────────────────────────────────────────────────────

def load_config(config_path: str = "config.json") -> Dict:
    """Load app configuration."""
    defaults = {
        "model_dir"          : "models",
        "data_dir"           : "data/processed",
        "confidence_threshold": 0.50,
        "app_title"          : "EyeScan AI",
        "version"            : "1.0.0"
    }
    path = Path(config_path)
    if path.exists():
        with open(path) as f:
            user_config = json.load(f)
        defaults.update(user_config)
    return defaults


# ─── Prediction Logging ───────────────────────────────────────────────────────

def log_prediction(result: Dict, log_dir: str = "logs"):
    """Save prediction to JSON log file for analytics."""
    log_path = Path(log_dir)
    log_path.mkdir(exist_ok=True)

    entry = {
        "timestamp"       : datetime.utcnow().isoformat(),
        "input_type"      : result.get("input_type"),
        "predicted_class" : result.get("predicted_class"),
        "confidence"      : result.get("confidence"),
        "error"           : result.get("error")
    }

    log_file = log_path / f"predictions_{datetime.utcnow().strftime('%Y%m%d')}.jsonl"
    with open(log_file, "a") as f:
        f.write(json.dumps(entry) + "\n")


# ─── Model Status ─────────────────────────────────────────────────────────────

def check_model_status(model_dir: str = "models") -> Dict[str, bool]:
    """Check which models are available."""
    path = Path(model_dir)

    image_files = [
        "image_model_final.pth",
        "image_model_best_stage2.pth",
        "image_model_best_stage1.pth"
    ]
    text_files = [
        "text_model_ensemble.joblib",
        "text_vectorizer_word.joblib",
        "text_vectorizer_char.joblib",
        "text_label_encoder.joblib",
        "text_preprocessor.joblib"
    ]

    image_ready = any((path / f).exists() for f in image_files)
    text_ready  = all((path / f).exists() for f in text_files)

    return {
        "image_model_ready": image_ready,
        "text_model_ready" : text_ready,
        "both_ready"       : image_ready and text_ready
    }
