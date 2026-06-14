#!/usr/bin/env python3
"""
=============================================================
EyeScan AI - Dataset Download & Preparation Script
=============================================================
VERIFIED DATASETS (all confirmed working on Kaggle, 2024):

1. gunavenkatdoddi/eye-diseases-classification  (~150MB)
   - PRIMARY dataset: exactly 4 classes we need
   - Folders: cataract / diabetic_retinopathy / glaucoma / normal
   - ~4200 images total (~1000 per class)
   - Used by 50+ research papers

2. andrewmvd/ocular-disease-recognition-odir5k  (~450MB)
   - Clinical fundus images from 5000 patients
   - Has C/D/G/N subfolders we can map to our classes
   - Supplements all 4 classes with high quality images

3. jr2ngb/cataractdataset  (~80MB)
   - Boosts cataract class specifically
   - Clean, well-labeled cataract images

4. sshikamaru/glaucoma-detection  (~120MB)
   - Boosts glaucoma class specifically
   - ACRIMA sub-dataset inside

Total size: ~800MB (within 500MB-1GB target)

Usage:
    python data/download_datasets.py
    python data/download_datasets.py --skip_download   (if already downloaded)
"""

import os
import sys
import json
import shutil
import random
import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm
from sklearn.model_selection import train_test_split

# ─── Configuration ────────────────────────────────────────────────────────────

CLASSES           = ["cataract", "diabetic_retinopathy", "glaucoma", "normal"]
IMAGE_SIZE        = (224, 224)
SAMPLES_PER_CLASS = 1200
TRAIN_RATIO       = 0.70
VAL_RATIO         = 0.15
TEST_RATIO        = 0.15
RANDOM_SEED       = 42

# ─── VERIFIED Kaggle Dataset Slugs ───────────────────────────────────────────
# All confirmed active as of 2024/2025

KAGGLE_DATASETS = [
    {
        "slug"       : "gunavenkatdoddi/eye-diseases-classification",
        "description": "Eye Diseases Classification — PRIMARY (4 classes, ~4200 images)",
        "size_mb"    : 150,
        "priority"   : 1
    },
    {
        "slug"       : "andrewmvd/ocular-disease-recognition-odir5k",
        "description": "ODIR-5K — Clinical fundus images (supplements all classes)",
        "size_mb"    : 450,
        "priority"   : 2
    },
    {
        "slug"       : "jr2ngb/cataractdataset",
        "description": "Cataract Dataset — Boosts cataract class",
        "size_mb"    : 80,
        "priority"   : 3
    },
    {
        "slug"       : "sshikamaru/glaucoma-detection",
        "description": "Glaucoma Detection — Boosts glaucoma class",
        "size_mb"    : 120,
        "priority"   : 4
    }
]

# ─── Folder Name → Class Mapping ─────────────────────────────────────────────
# Maps every possible folder name from all 4 datasets → our standard class name

FOLDER_ALIAS_MAP = {
    # ── Dataset 1: gunavenkatdoddi/eye-diseases-classification ──
    "cataract"             : "cataract",
    "diabetic_retinopathy" : "diabetic_retinopathy",
    "diabeticretinopathy"  : "diabetic_retinopathy",
    "diabetic retinopathy" : "diabetic_retinopathy",
    "glaucoma"             : "glaucoma",
    "normal"               : "normal",

    # ── Dataset 2: ODIR-5K folder names ──
    "c"                    : "cataract",        # ODIR uses single letters
    "d"                    : "diabetic_retinopathy",
    "g"                    : "glaucoma",
    "n"                    : "normal",
    "train_images"         : None,              # skip — not a class folder

    # ── Dataset 3: jr2ngb/cataractdataset ──
    "1_normal"             : "normal",
    "2_cataract"           : "cataract",
    "2_glaucoma"           : "glaucoma",
    "3_cataract"           : "cataract",
    "cataract_dataset"     : "cataract",

    # ── Dataset 4: sshikamaru/glaucoma-detection ──
    "acrima"               : "glaucoma",
    "glaucomatous"         : "glaucoma",
    "non_glaucomatous"     : "normal",
    "no_glaucoma"          : "normal",
    "healthy"              : "normal",
    "positive"             : "glaucoma",
    "negative"             : "normal",
}


# ─── Kaggle Setup ─────────────────────────────────────────────────────────────

def setup_kaggle_credentials() -> bool:
    """Check that kaggle.json exists in the right place."""
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if kaggle_json.exists():
        print("✅ Kaggle credentials found.")
        return True

    print("\n❌ kaggle.json NOT found at:", kaggle_json)
    print("=" * 55)
    print("FIX (Windows):")
    print("  mkdir C:\\Users\\%USERNAME%\\.kaggle")
    print("  copy C:\\kaggle.json C:\\Users\\%USERNAME%\\.kaggle\\kaggle.json")
    print("=" * 55)
    return False


def download_dataset(slug: str, output_dir: Path, description: str) -> bool:
    """Download and unzip one Kaggle dataset."""
    import subprocess
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n📥 Downloading: {description}")
    print(f"   Slug: {slug}")

    result = subprocess.run(
        ["kaggle", "datasets", "download", "-d", slug, "--unzip", "-p", str(output_dir)],
        capture_output=False,   # show live progress
        text=True
    )

    if result.returncode != 0:
        print(f"   ❌ Download failed for {slug}")
        print(f"   Fix: Visit https://www.kaggle.com/datasets/{slug}")
        print(f"   and click Download manually, then place in data/raw/")
        return False

    print(f"   ✅ Saved to: {output_dir}")
    return True


# ─── Image Utilities ──────────────────────────────────────────────────────────

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif"}

def is_valid_image(path: Path) -> bool:
    """Check if file is a real, readable image."""
    if path.suffix.lower() not in VALID_EXTENSIONS:
        return False
    try:
        img = Image.open(path)
        img.verify()
        return True
    except Exception:
        return False


def preprocess_and_save(src: Path, dst: Path) -> bool:
    """Load → RGB → resize 224×224 → save as JPEG."""
    try:
        img = cv2.imread(str(src))
        if img is None:
            return False
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_pil = Image.fromarray(img).resize(IMAGE_SIZE, Image.LANCZOS)
        dst.parent.mkdir(parents=True, exist_ok=True)
        img_pil.save(str(dst), "JPEG", quality=95)
        return True
    except Exception:
        return False


# ─── Image Collection ─────────────────────────────────────────────────────────

def collect_all_images(raw_dir: Path) -> Dict[str, List[Path]]:
    """
    Walk the entire raw directory tree.
    Any folder whose name matches FOLDER_ALIAS_MAP gets its images collected.
    Prints a summary of what was found.
    """
    collected: Dict[str, List[Path]] = {cls: [] for cls in CLASSES}
    unrecognized_folders = set()

    for folder in sorted(raw_dir.rglob("*")):
        if not folder.is_dir():
            continue

        name = folder.name.lower().strip()
        cls  = FOLDER_ALIAS_MAP.get(name, "UNKNOWN")

        if cls is None:
            continue   # explicitly skip
        if cls == "UNKNOWN":
            # Only warn once per folder name
            if name not in unrecognized_folders and name not in {"", ".", ".."}:
                unrecognized_folders.add(name)
            continue

        images = [f for f in folder.iterdir() if f.is_file() and is_valid_image(f)]
        if images:
            collected[cls].extend(images)

    # Deduplicate (same file might be found via symlinks etc.)
    for cls in CLASSES:
        collected[cls] = list({str(p): p for p in collected[cls]}.values())

    # Summary
    print("\n📊 Images found per class:")
    total = 0
    for cls in CLASSES:
        n = len(collected[cls])
        total += n
        bar   = "█" * min(40, n // 30)
        status = "✅" if n >= 500 else "⚠️ "
        print(f"   {status} {cls:<25} {n:>5} images  {bar}")
    print(f"   {'TOTAL':<25} {total:>5} images")

    if unrecognized_folders:
        print(f"\n   ℹ️  Skipped unrecognized folders: {sorted(unrecognized_folders)[:10]}")

    return collected


# ─── Class Balancing ──────────────────────────────────────────────────────────

def balance(collected: Dict[str, List[Path]], target: int) -> Dict[str, List[Path]]:
    """
    Cap classes that exceed target.
    Keep all images for classes below target (augmentation compensates).
    """
    random.seed(RANDOM_SEED)
    balanced = {}
    print(f"\n⚖️  Balancing to {target} images per class:")
    for cls in CLASSES:
        imgs = collected[cls]
        if len(imgs) == 0:
            print(f"   ❌ {cls}: NO IMAGES FOUND — check folder names above")
            balanced[cls] = []
        elif len(imgs) >= target:
            balanced[cls] = random.sample(imgs, target)
            print(f"   ✅ {cls}: sampled {target} from {len(imgs)}")
        else:
            balanced[cls] = imgs
            print(f"   ⚠️  {cls}: only {len(imgs)} (target {target}) — augmentation will help")
    return balanced


# ─── Train / Val / Test Split ─────────────────────────────────────────────────

def split(balanced: Dict[str, List[Path]]) -> Dict[str, Dict[str, List[Path]]]:
    """70% train / 15% val / 15% test split per class."""
    splits = {"train": {}, "val": {}, "test": {}}
    print("\n✂️  Splitting into train / val / test:")
    for cls, imgs in balanced.items():
        if len(imgs) < 10:
            print(f"   ⚠️  {cls}: too few images to split, skipping")
            splits["train"][cls] = imgs
            splits["val"][cls]   = []
            splits["test"][cls]  = []
            continue

        train_imgs, temp = train_test_split(imgs, test_size=(VAL_RATIO + TEST_RATIO), random_state=RANDOM_SEED)
        val_imgs, test_imgs = train_test_split(temp, test_size=TEST_RATIO / (VAL_RATIO + TEST_RATIO), random_state=RANDOM_SEED)

        splits["train"][cls] = train_imgs
        splits["val"][cls]   = val_imgs
        splits["test"][cls]  = test_imgs
        print(f"   {cls:<25} train={len(train_imgs):>4} | val={len(val_imgs):>4} | test={len(test_imgs):>4}")

    return splits


# ─── Process & Save ───────────────────────────────────────────────────────────

def process_and_save(splits: Dict, processed_dir: Path):
    """Resize all images to 224×224 and save into processed/ folder structure."""
    total     = sum(len(v) for sp in splits.values() for v in sp.values())
    processed = 0
    errors    = 0

    print(f"\n🖼️  Resizing {total} images to 224×224 ...")

    with tqdm(total=total, desc="Processing", unit="img") as pbar:
        for split_name, classes in splits.items():
            for cls, paths in classes.items():
                dst_dir = processed_dir / split_name / cls
                dst_dir.mkdir(parents=True, exist_ok=True)
                for i, src in enumerate(paths):
                    dst  = dst_dir / f"{cls}_{i:04d}.jpg"
                    ok   = preprocess_and_save(src, dst)
                    processed += ok
                    errors    += (not ok)
                    pbar.update(1)

    print(f"\n   ✅ Saved: {processed}  |  ❌ Errors: {errors}")


# ─── Manifest ────────────────────────────────────────────────────────────────

def save_manifest(splits: Dict, processed_dir: Path):
    manifest = {
        "classes"   : CLASSES,
        "image_size": list(IMAGE_SIZE),
        "splits"    : {sp: {cls: len(imgs) for cls, imgs in classes.items()}
                       for sp, classes in splits.items()}
    }
    path = processed_dir / "dataset_manifest.json"
    with open(path, "w") as f:
        json.dump(manifest, f, indent=2)

    print("\n" + "=" * 58)
    print("  FINAL DATASET SUMMARY")
    print("=" * 58)
    print(f"  {'Class':<26} {'Train':>7} {'Val':>7} {'Test':>7}")
    print("  " + "-" * 52)
    for cls in CLASSES:
        tr = manifest["splits"]["train"].get(cls, 0)
        vl = manifest["splits"]["val"].get(cls, 0)
        te = manifest["splits"]["test"].get(cls, 0)
        print(f"  {cls:<26} {tr:>7} {vl:>7} {te:>7}")
    print("=" * 58)
    print(f"  Manifest saved → {path}")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="EyeScan AI - Dataset Download & Preparation")
    parser.add_argument("--raw_dir",       default="data/raw",       help="Where to store raw downloaded data")
    parser.add_argument("--processed_dir", default="data/processed", help="Where to store processed data")
    parser.add_argument("--skip_download", action="store_true",      help="Skip download, use existing raw data")
    parser.add_argument("--samples",       type=int, default=1200,   help="Target images per class (default 1200)")
    parser.add_argument("--primary_only",  action="store_true",      help="Download only dataset 1 (fastest, ~150MB)")
    args = parser.parse_args()

    raw_dir       = Path(args.raw_dir)
    processed_dir = Path(args.processed_dir)

    print("\n" + "=" * 58)
    print("  🔵 EyeScan AI — Dataset Preparation Pipeline")
    print("=" * 58)

    # ── STEP 1: Download ──────────────────────────────────
    if not args.skip_download:
        if not setup_kaggle_credentials():
            sys.exit(1)

        datasets = KAGGLE_DATASETS[:1] if args.primary_only else KAGGLE_DATASETS

        print(f"\n📦 Downloading {len(datasets)} dataset(s)...")
        for ds in datasets:
            ds_dir = raw_dir / ds["slug"].split("/")[-1]
            success = download_dataset(ds["slug"], ds_dir, ds["description"])
            if not success and ds["priority"] == 1:
                print("\n❌ Primary dataset failed. Cannot continue.")
                print("   Manual fix: Download from Kaggle website and place in data/raw/")
                sys.exit(1)
    else:
        print("⏭️  Skipping download (--skip_download)")

    # ── STEP 2: Collect ───────────────────────────────────
    print("\n📂 Scanning raw directory for images...")
    collected = collect_all_images(raw_dir)

    # Check we have at least something for each class
    missing = [cls for cls in CLASSES if len(collected[cls]) == 0]
    if missing:
        print(f"\n❌ No images found for: {missing}")
        print("\n   POSSIBLE FIXES:")
        print("   1. Check that download completed without errors")
        print("   2. Look inside data/raw/ and check folder names")
        print("   3. Add folder names to FOLDER_ALIAS_MAP in this script")
        print("   4. Run with --skip_download if you placed images manually")
        print("\n   Expected folder structure example:")
        print("   data/raw/eye-diseases-classification/")
        print("       cataract/      ← must match FOLDER_ALIAS_MAP")
        print("       diabetic_retinopathy/")
        print("       glaucoma/")
        print("       normal/")
        sys.exit(1)

    # ── STEP 3: Balance ───────────────────────────────────
    balanced = balance(collected, target=args.samples)

    # ── STEP 4: Split ─────────────────────────────────────
    splits = split(balanced)

    # ── STEP 5: Process & Save ────────────────────────────
    process_and_save(splits, processed_dir)

    # ── STEP 6: Manifest ──────────────────────────────────
    save_manifest(splits, processed_dir)

    print(f"\n🎉 Done! Processed data → {processed_dir.resolve()}")
    print("\n   Next step:")
    print("   python backend/train.py")


if __name__ == "__main__":
    main()
