"""
=============================================================
EyeScan AI - Master Training Script
=============================================================
Trains both the Image Model and Text Model sequentially.

Usage:
    # Train both models
    python backend/train.py

    # Train only image model
    python backend/train.py --model image

    # Train only text model
    python backend/train.py --model text

    # Custom directories
    python backend/train.py --data_dir data/processed --model_dir models
"""

import argparse
import sys
import time
from pathlib import Path


def train_image_model(args):
    print("\n" + "█" * 60)
    print("█  TRAINING IMAGE MODEL (EfficientNetB0)               █")
    print("█" * 60)

    # Import and run image training
    sys.path.insert(0, str(Path(__file__).parent))
    from image_model.train_image_model import train as train_img

    class ImageArgs:
        data_dir       = args.data_dir
        model_dir      = args.model_dir
        epochs_stage1  = args.epochs_stage1
        epochs_stage2  = args.epochs_stage2

    t0 = time.time()
    train_img(ImageArgs())
    elapsed = time.time() - t0
    print(f"\n⏱️  Image model training took {elapsed / 60:.1f} minutes")


def train_text_model(args):
    print("\n" + "█" * 60)
    print("█  TRAINING TEXT MODEL (TF-IDF + Ensemble)             █")
    print("█" * 60)

    from text_model.train_text_model import train as train_txt

    class TextArgs:
        model_dir = args.model_dir

    t0 = time.time()
    train_txt(TextArgs())
    elapsed = time.time() - t0
    print(f"\n⏱️  Text model training took {elapsed:.1f} seconds")


def main():
    parser = argparse.ArgumentParser(
        description="EyeScan AI - Master Training Pipeline"
    )
    parser.add_argument(
        "--model", choices=["image", "text", "both"],
        default="both", help="Which model to train"
    )
    parser.add_argument("--data_dir",      default="data/processed")
    parser.add_argument("--model_dir",     default="models")
    parser.add_argument("--epochs_stage1", type=int, default=15)
    parser.add_argument("--epochs_stage2", type=int, default=20)
    args = parser.parse_args()

    print("\n" + "═" * 60)
    print("  👁  EyeScan AI — Training Pipeline")
    print("═" * 60)

    # Validate data directory
    data_path = Path(args.data_dir)
    if args.model in ("image", "both") and not data_path.exists():
        print(f"\n❌ Data directory not found: {data_path}")
        print("   Run first: python data/download_datasets.py")
        sys.exit(1)

    total_start = time.time()

    if args.model in ("image", "both"):
        train_image_model(args)

    if args.model in ("text", "both"):
        train_text_model(args)

    total_elapsed = time.time() - total_start
    print("\n" + "═" * 60)
    print(f"  ✅ All training complete in {total_elapsed / 60:.1f} minutes")
    print(f"  📁 Models saved to: {Path(args.model_dir).resolve()}")
    print("═" * 60)
    print("\n🚀 Launch the app with:")
    print("   streamlit run frontend/app.py")


if __name__ == "__main__":
    main()
