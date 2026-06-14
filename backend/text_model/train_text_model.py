"""
=============================================================
EyeScan AI - Text Model Training
=============================================================
Architecture : TF-IDF (char+word n-grams) + Voting Ensemble
               [Logistic Regression + SVM + Random Forest]
Input        : User-entered symptom text
Output       : 4 classes (Cataract, DR, Glaucoma, Normal)
Target Acc   : ≥ 85% (text is more controlled input)

Why this approach over transformers?
  - No GPU required
  - Inference < 5ms
  - Production deployable anywhere
  - Explainable predictions
  - BERT overkill for structured symptom descriptions

Usage:
    python backend/text_model/train_text_model.py \
        --model_dir models
"""

import os
import json
import re
import argparse
import warnings
import numpy as np
import joblib
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List, Tuple, Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    train_test_split, cross_val_score, StratifiedKFold
)
from sklearn.metrics import (
    classification_report, accuracy_score, confusion_matrix
)
from sklearn.preprocessing import LabelEncoder
from sklearn.calibration import CalibratedClassifierCV
from sklearn.utils.class_weight import compute_class_weight

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

warnings.filterwarnings("ignore")

# ─── Download NLTK data ───────────────────────────────────────────────────────
for pkg in ["stopwords", "wordnet", "punkt", "averaged_perceptron_tagger"]:
    try:
        nltk.download(pkg, quiet=True)
    except Exception:
        pass

# ─── Constants ────────────────────────────────────────────────────────────────

CLASSES = ["cataract", "diabetic_retinopathy", "glaucoma", "normal"]
RANDOM_SEED = 42


# ─── Symptom Dataset ──────────────────────────────────────────────────────────
#
# Carefully curated symptom descriptions per disease.
# Each list entry = one training sample.
# Expanded with medical literature-aligned terminology.

SYMPTOM_DATASET: Dict[str, List[str]] = {

    "cataract": [
        "cloudy or blurry vision in one or both eyes",
        "colors seem faded or yellowed",
        "difficulty seeing at night, poor night vision",
        "sensitivity to light and glare from headlights",
        "halos around lights especially at night",
        "double vision in a single eye",
        "frequent changes in eyeglass or contact lens prescription",
        "blurred vision that gets worse gradually over time",
        "vision like looking through foggy glass or window",
        "need brighter light for reading activities",
        "fading or yellowing of colors",
        "cloudy lens in the eye visible to others",
        "dim vision that has been worsening slowly",
        "difficulty reading because letters appear blurred",
        "seeing a brownish tint or yellowish hue in vision",
        "glare from lamps and sunlight causes discomfort",
        "objects appear washed out or lack contrast",
        "reading is increasingly difficult even with glasses",
        "my vision has become progressively cloudy over months",
        "lights appear to scatter or have a starburst effect",
        "I have been having blurry vision especially for distant objects",
        "my glasses prescription keeps changing every few months",
        "cloudy patches in my vision that make things appear foggy",
        "color contrast is reduced everything looks dim",
        "I notice halos around streetlights while driving at night",
        "one eye seems cloudier than the other",
        "gradual loss of vision not sudden",
        "feeling like there is a veil or film over my eye",
        "difficulty with bright lights causes squinting",
        "images appear doubled in a single eye not both",
        "reduced contrast sensitivity especially outdoors",
        "my doctor mentioned lens opacity",
        "nuclear sclerotic cataract symptoms mentioned by doctor",
        "cortical cataract with spoke like opacities",
        "subcapsular cataract causing reading difficulty",
        "milky white appearance of the pupil area",
        "my vision is hazy and gets worse in bright light",
        "near vision temporarily improved then worsened again",
        "I am having trouble distinguishing faces in dim lighting",
        "aging related lens changes causing vision impairment",
        "I see better on overcast days than sunny days",
        "driving at night is very difficult due to headlight glare",
        "photophobia and light sensitivity with blurred vision",
        "progressive opacity of crystalline lens",
        "difficulty reading small text even with reading glasses",
        "my vision has a milky or cloudy quality to it",
        "the center of my vision is more blurred than the edges",
        "I cannot see clearly even with my corrective lenses",
        "sensation of a film over my eye that does not go away",
        "colors were once vivid but now appear dull and faded",
    ],

    "diabetic_retinopathy": [
        "blurry or fluctuating vision due to diabetes",
        "dark or empty areas in my central vision",
        "difficulty seeing colors particularly reading materials",
        "floaters or spots in vision dark shapes floating around",
        "sudden vision loss or significant blurring",
        "I have diabetes and my vision has been changing",
        "retinal bleeding mentioned by my eye doctor",
        "microaneurysms and hemorrhages in retinal scan",
        "macular edema swelling in the center of retina",
        "dark streaks or red haze blocking vision",
        "blurry vision that fluctuates with blood sugar levels",
        "I have type 2 diabetes and notice vision problems",
        "sudden flashes of light along with floaters",
        "cotton wool spots noted on my retinal exam",
        "neovascularization new blood vessel growth in retina",
        "my blood sugar is poorly controlled and vision is blurry",
        "vision changes related to my long standing diabetes",
        "I have had diabetes for 10 years and vision is worsening",
        "retinal detachment symptoms like curtain over vision",
        "loss of peripheral vision with central vision affected",
        "floaters that appeared suddenly and are increasing",
        "dark floating spots that move when I move my eyes",
        "central vision loss making it hard to read",
        "proliferative diabetic retinopathy diagnosed",
        "non proliferative diabetic retinopathy early stage",
        "HbA1c elevated and experiencing vision changes",
        "diabetic macular edema affecting central vision",
        "I cannot read properly due to macular swelling",
        "vitreous hemorrhage blood leaking into eye cavity",
        "traction retinal detachment due to diabetic complications",
        "I see wavy or distorted lines when reading",
        "my central vision has a dark spot that is expanding",
        "moderate NPDR on fundus examination",
        "hard exudates seen in my retinal photograph",
        "vascular abnormalities noted in my diabetic eye exam",
        "intraretinal microvascular abnormalities IRMA present",
        "venous beading on retinal veins noted by doctor",
        "pan retinal photocoagulation recommended by doctor",
        "intravitreal injection was suggested for my eye",
        "my optometrist found diabetic changes in retina",
        "sudden loss of vision in one eye due to vitreous bleed",
        "retinal ischemia due to diabetes related vascular damage",
        "background diabetic retinopathy with cotton wool spots",
        "fundus photography shows hemorrhages and exudates",
        "impaired color discrimination noticed recently",
        "I have juvenile diabetes and recently developed eye issues",
        "flashes and floaters with diabetes in my medical history",
        "I see grey or dark patches in my central vision",
        "macular area affected by swelling reducing reading vision",
        "advanced diabetic eye disease with threat of blindness",
    ],

    "glaucoma": [
        "gradual loss of peripheral or side vision",
        "tunnel vision where edges of sight are disappearing",
        "sudden severe eye pain with headache nausea vomiting",
        "blurred vision with rainbow colored halos around lights",
        "redness of the eye with severe pain",
        "elevated eye pressure detected during eye exam",
        "optic nerve damage noted by ophthalmologist",
        "side vision disappearing slowly over years",
        "I am losing my peripheral vision gradually",
        "narrow angle or closed angle glaucoma symptoms",
        "acute angle closure glaucoma attack with pain",
        "open angle glaucoma with no obvious symptoms early on",
        "intraocular pressure above 21 mmHg detected",
        "visual field test showed superior arcuate scotoma",
        "cupping of optic nerve disc noticed in exam",
        "cup to disc ratio increased noted by doctor",
        "I notice I am bumping into things on the sides",
        "my peripheral vision has been narrowing for years",
        "eye pressure is consistently high on every check",
        "asymmetric optic disc cupping between two eyes",
        "normal tension glaucoma with low pressure but field loss",
        "visual field defect in superior or inferior arcuate region",
        "I failed the visual field test repeatedly",
        "glaucoma medications like timolol or latanoprost prescribed",
        "optic nerve head pallor observed during examination",
        "I have a family history of glaucoma and my eyes are affected",
        "nerve fiber layer thinning on OCT scan",
        "RNFL thinning noted on optical coherence tomography",
        "sudden halos and eye pain after watching TV in dark",
        "mid dilated pupil that is fixed and unresponsive to light",
        "corneal edema causing blurred vision with pain",
        "feeling of pressure or fullness inside the eye",
        "headache around the brow with nausea and eye redness",
        "I get headaches in the forehead when my eyes feel strained",
        "photophobia and tearing with acute eye pressure episode",
        "laser peripheral iridotomy was recommended for my eyes",
        "trabeculectomy surgery was discussed for pressure control",
        "progressive optic neuropathy due to elevated IOP",
        "loss of contrast sensitivity noted in visual field",
        "early glaucoma on fundus examination without symptoms",
        "my glaucoma is being treated but vision loss continues",
        "secondary glaucoma from long term steroid use",
        "pigmentary glaucoma pigment dispersion syndrome",
        "exfoliative glaucoma pseudoexfoliation of lens capsule",
        "I have difficulty seeing in dim or dark environments",
        "visual field narrowing confirmed with Humphrey test",
        "central vision is still good but edges are disappearing",
        "I was told I have suspicious optic nerve appearance",
        "repeat OCT showed worsening nerve fiber layer thickness",
        "bilateral visual field loss more severe on one side",
    ],

    "normal": [
        "my vision is clear and I have no eye complaints",
        "I had a routine eye check and everything was normal",
        "no symptoms just a regular eye examination",
        "vision is fine and there is no blurring or pain",
        "I do not have any eye problems currently",
        "routine checkup showed no abnormalities",
        "my eyes are healthy based on recent examination",
        "I see clearly with my corrective lenses",
        "no floaters no pain no blurring and no halos",
        "slight headache from too much screen time but eyes are healthy",
        "mild eye strain from reading but no disease found",
        "occasional dry eyes but overall healthy",
        "mild myopia corrected with glasses no other issues",
        "I wear glasses for distance vision but eyes are otherwise healthy",
        "annual eye exam was completely normal this year",
        "my intraocular pressure and optic nerve are normal",
        "visual acuity is 20 20 in both eyes",
        "no signs of retinal disease or nerve damage",
        "fundus examination was completely normal",
        "I just need glasses for reading but otherwise fine",
        "my eye doctor said everything looks healthy",
        "minor astigmatism corrected with glasses no disease",
        "no change in prescription for the past two years",
        "peripheral vision is fully intact and normal",
        "I have no family history of eye disease and my eyes are fine",
        "healthy macula and normal optic nerve head appearance",
        "retinal examination showed no abnormal findings",
        "no diabetic changes no glaucoma no cataract seen",
        "just checking my eyes as part of routine health checkup",
        "I am here for a routine screening with no symptoms",
        "my eyes are slightly tired after working on computer all day",
        "using artificial tears for dry eye but no serious condition",
        "I have 20 20 vision and no complaints today",
        "comprehensive eye exam showed no pathology",
        "I wanted to make sure my vision was okay no issues found",
        "normal intraocular pressure normal cup to disc ratio",
        "no hemorrhages no exudates no optic nerve changes",
        "contrast sensitivity is normal and color vision intact",
        "I have no history of eye surgery or eye disease",
        "bilateral healthy eyes with no concern from examination",
        "only complaint is occasional allergic itching in spring",
        "no progressive changes in vision over the past year",
        "healthy retina with normal vasculature on fundus photo",
        "my eyes were checked after a minor injury and are fine",
        "I wear contact lenses and my eyes are regularly checked",
        "first time getting an eye exam and results are normal",
        "no visual field defects detected on automated testing",
        "overall eye health is excellent no treatment needed",
        "minor fluctuation in vision that resolved on its own",
        "no concern raised during my recent slit lamp examination",
    ]
}

# ─── Text Preprocessing ───────────────────────────────────────────────────────

class TextPreprocessor:
    """Medical-aware text preprocessor for symptom descriptions."""

    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words("english")) - {
            # Keep these negation/qualifier words — medically important
            "no", "not", "nor", "neither", "never", "without",
            "more", "most", "less", "least", "very", "severe",
            "mild", "moderate", "sudden", "gradual", "worse",
            "better", "left", "right", "both", "bilateral"
        }

    def clean(self, text: str) -> str:
        """Normalize, lemmatize, and clean text."""
        # Lowercase
        text = text.lower().strip()
        # Expand common contractions
        text = re.sub(r"i'm", "i am", text)
        text = re.sub(r"can't", "cannot", text)
        text = re.sub(r"n't", " not", text)
        # Remove punctuation except hyphens (medical terms use them)
        text = re.sub(r"[^\w\s\-]", " ", text)
        # Collapse whitespace
        text = re.sub(r"\s+", " ", text)
        # Tokenize → lemmatize → remove stopwords
        tokens = text.split()
        tokens = [
            self.lemmatizer.lemmatize(t) for t in tokens
            if t not in self.stop_words and len(t) > 1
        ]
        return " ".join(tokens)

    def transform(self, texts: List[str]) -> List[str]:
        return [self.clean(t) for t in texts]


# ─── Feature Engineering ──────────────────────────────────────────────────────

def build_tfidf_vectorizer() -> TfidfVectorizer:
    """
    Dual-analyzer TF-IDF:
    - Word n-grams (1-3): 'blurry vision', 'loss of peripheral vision'
    - Char n-grams (3-5): 'cat', 'glauco', 'retinopath' — handles misspellings
    Combined into one vectorizer using sublinear TF for better calibration.
    """
    return TfidfVectorizer(
        analyzer       = "word",
        ngram_range    = (1, 3),
        max_features   = 8000,
        min_df         = 1,
        max_df         = 0.95,
        sublinear_tf   = True,    # log(1 + tf) dampens high freq terms
        strip_accents  = "unicode",
        token_pattern  = r"(?u)\b[a-zA-Z][a-zA-Z\-]{1,}\b"
    )


def build_char_vectorizer() -> TfidfVectorizer:
    """Character n-gram vectorizer for robustness to typos."""
    return TfidfVectorizer(
        analyzer    = "char_wb",   # char within word boundaries
        ngram_range = (3, 5),
        max_features= 4000,
        min_df      = 1,
        max_df      = 0.95,
        sublinear_tf= True
    )


# ─── Model Building ───────────────────────────────────────────────────────────

def build_ensemble_pipeline(X_train: np.ndarray, y_train: np.ndarray):
    """
    Soft-voting ensemble:
      - Logistic Regression (strong baseline for text)
      - Calibrated LinearSVC (fast, good margins)
      - Gradient Boosting (captures non-linear symptom combos)
    """
    # Class weights
    classes = np.unique(y_train)
    weights = compute_class_weight("balanced", classes=classes, y=y_train)
    cw = dict(zip(classes, weights))

    lr = LogisticRegression(
        C             = 5.0,
        solver        = "lbfgs",
        multi_class   = "multinomial",
        class_weight  = cw,
        max_iter      = 2000,
        random_state  = RANDOM_SEED
    )

    svm = CalibratedClassifierCV(
        LinearSVC(
            C            = 1.0,
            class_weight = cw,
            max_iter     = 3000,
            random_state = RANDOM_SEED
        ),
        cv = 5
    )

    gb = GradientBoostingClassifier(
        n_estimators   = 150,
        max_depth      = 4,
        learning_rate  = 0.08,
        subsample      = 0.85,
        random_state   = RANDOM_SEED
    )

    ensemble = VotingClassifier(
        estimators = [("lr", lr), ("svm", svm), ("gb", gb)],
        voting     = "soft",     # use predicted probabilities
        weights    = [2, 1, 1]   # LR gets more weight — most reliable
    )

    return ensemble


# ─── Main Training ────────────────────────────────────────────────────────────

def train(args):
    model_dir = Path(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 60)
    print(" EyeScan AI — Text Model Training")
    print("=" * 60)

    # ── Prepare Dataset ───────────────────────────────────
    print("\n📝 Building symptom dataset...")
    texts, labels = [], []
    for cls, samples in SYMPTOM_DATASET.items():
        for sample in samples:
            texts.append(sample)
            labels.append(cls)

    preprocessor = TextPreprocessor()
    texts_clean = preprocessor.transform(texts)

    print(f"   Total samples : {len(texts)}")
    for cls in CLASSES:
        count = labels.count(cls)
        print(f"   [{cls}] {count} samples")

    # Encode labels
    le = LabelEncoder()
    le.fit(CLASSES)
    y = le.transform(labels)

    # ── Train/Val/Test Split ──────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        texts_clean, y,
        test_size    = 0.20,
        random_state = RANDOM_SEED,
        stratify     = y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train,
        test_size    = 0.15,
        random_state = RANDOM_SEED,
        stratify     = y_train
    )

    print(f"\n✂️  Split: train={len(X_train)} | val={len(X_val)} | test={len(X_test)}")

    # ── Featurize ─────────────────────────────────────────
    print("\n🔢 Building TF-IDF features...")
    word_vec  = build_tfidf_vectorizer()
    char_vec  = build_char_vectorizer()

    X_train_w = word_vec.fit_transform(X_train)
    X_val_w   = word_vec.transform(X_val)
    X_test_w  = word_vec.transform(X_test)

    X_train_c = char_vec.fit_transform(X_train)
    X_val_c   = char_vec.transform(X_val)
    X_test_c  = char_vec.transform(X_test)

    # Stack word + char features
    from scipy.sparse import hstack
    X_train_feat = hstack([X_train_w, X_train_c])
    X_val_feat   = hstack([X_val_w, X_val_c])
    X_test_feat  = hstack([X_test_w, X_test_c])

    print(f"   Feature shape : {X_train_feat.shape}")

    # ── Train Ensemble ────────────────────────────────────
    print("\n🤖 Training soft-voting ensemble...")
    ensemble = build_ensemble_pipeline(X_train_feat, y_train)
    ensemble.fit(X_train_feat, y_train)

    # ── Cross-validation ──────────────────────────────────
    print("\n📊 Cross-validating on training data...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    cv_scores = cross_val_score(
        ensemble, X_train_feat, y_train, cv=cv, scoring="accuracy"
    )
    print(f"   CV Accuracy: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # ── Validation Results ────────────────────────────────
    val_pred = ensemble.predict(X_val_feat)
    val_acc  = accuracy_score(y_val, val_pred)
    print(f"\n✅ Validation Accuracy: {val_acc * 100:.2f}%")

    # ── Test Results ──────────────────────────────────────
    test_pred = ensemble.predict(X_test_feat)
    test_acc  = accuracy_score(y_test, test_pred)

    print(f"\n✅ Test Accuracy: {test_acc * 100:.2f}%")
    print("\n📋 Classification Report:")
    print(classification_report(
        y_test, test_pred,
        target_names=le.inverse_transform(sorted(le.transform(CLASSES)))
    ))

    # ── Save Artifacts ────────────────────────────────────
    print("\n💾 Saving model artifacts...")

    joblib.dump(ensemble,       model_dir / "text_model_ensemble.joblib")
    joblib.dump(word_vec,       model_dir / "text_vectorizer_word.joblib")
    joblib.dump(char_vec,       model_dir / "text_vectorizer_char.joblib")
    joblib.dump(le,             model_dir / "text_label_encoder.joblib")
    joblib.dump(preprocessor,   model_dir / "text_preprocessor.joblib")

    results = {
        "test_accuracy" : float(test_acc),
        "val_accuracy"  : float(val_acc),
        "cv_mean"       : float(cv_scores.mean()),
        "cv_std"        : float(cv_scores.std()),
        "classes"       : CLASSES,
        "num_features"  : int(X_train_feat.shape[1])
    }
    with open(model_dir / "text_model_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n🎉 Text model training complete!")
    print(f"   Test Accuracy : {test_acc * 100:.2f}%")
    print(f"   CV Accuracy   : {cv_scores.mean() * 100:.2f}% ± {cv_scores.std() * 100:.2f}%")


# ─── Entry Point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="EyeScan AI - Text Model Training")
    parser.add_argument("--model_dir", default="models", help="Directory to save model artifacts")
    args = parser.parse_args()
    train(args)
