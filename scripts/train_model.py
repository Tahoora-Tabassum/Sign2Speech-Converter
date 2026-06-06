import os
import glob
import time
import numpy as np
import cv2
import mediapipe as mp
import joblib
import kagglehub
from sklearn.ensemble import (
    RandomForestClassifier,
    HistGradientBoostingClassifier,
    VotingClassifier,
)
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
MAX_IMAGES_PER_CLASS = 800   # cap per class to avoid bias
MIN_IMAGES_PER_CLASS = 20    # skip classes with too few images
AUGMENT_COPIES = 3           # data augmentation: generate N noisy copies per sample
NOISE_STD = 0.006            # Gaussian noise std for augmentation
SCALE_JITTER = 0.06          # ±6 % scale jitter for augmentation
RANDOM_STATE = 42

# Classes to skip — too ambiguous, too few samples, or overlap with others
SKIP_CUSTOM_CLASSES = {
    "SORRY",           # 0 images
    "E T",             # only 15 images, ambiguous
    "NAME M E R",      # ambiguous spelled-out name
    "ME FINE ME",      # overlaps with ME FINE
    "HELLO MY NAME",   # overlaps with HELLO
    "AGAIN OR REPEAT", # overlaps with AGAIN and REPEAT
    "EAT FOOD",        # overlaps with EAT
    "I OR ME",         # overlaps with I and ME
    "HOW ARE",         # overlaps with HOW
    "GO TO",           # overlaps with TO
    "SEE YOU LATER",   # overlaps with SEE and LATER
    "NICE TO MEET YOU",# overlaps with NICE and MEET YOU
}


# ---------------------------------------------------------------------------
# Normalization  (MUST match backend/predictor.py exactly)
# ---------------------------------------------------------------------------
def normalize_landmarks(landmarks: list) -> np.ndarray:
    """
    Normalize hand landmarks so the classifier is position- and scale-invariant.
    Each hand block (63 values = 21 pts x 3) is centered on the wrist and
    scaled by the furthest point from the wrist.
    This MUST match the same function in backend/predictor.py.
    """
    lm = np.array(landmarks, dtype=np.float32)
    total = len(lm)
    out = np.zeros_like(lm)
    hand_size = 63  # 21 landmarks x 3 coords

    for hand_idx in range(total // hand_size):
        start = hand_idx * hand_size
        hand = lm[start : start + hand_size].reshape(21, 3)

        # skip padding hands (all zeros)
        if np.all(hand == 0):
            out[start : start + hand_size] = 0.0
            continue

        # center on wrist (landmark 0)
        wrist = hand[0].copy()
        hand = hand - wrist

        # scale by max distance from wrist so size/distance doesn't matter
        dists = np.linalg.norm(hand, axis=1)
        max_d = dists.max()
        if max_d > 1e-6:
            hand = hand / max_d

        out[start : start + hand_size] = hand.reshape(-1)

    return out


# ---------------------------------------------------------------------------
# Data Augmentation
# ---------------------------------------------------------------------------
def augment_landmarks(lm_arr: np.ndarray, n_copies: int = AUGMENT_COPIES) -> list[np.ndarray]:
    """
    Generate augmented copies of a normalised landmark array.
    Applies independent Gaussian noise + scale jitter to each copy.
    Returns a list of numpy arrays (each shape (126,)).
    """
    copies = []
    hand_size = 63

    for _ in range(n_copies):
        aug = lm_arr.copy()

        # Add small Gaussian noise to all coords
        aug += np.random.normal(0, NOISE_STD, aug.shape).astype(np.float32)

        # Per-hand scale jitter
        for hand_idx in range(len(aug) // hand_size):
            start = hand_idx * hand_size
            hand_block = aug[start : start + hand_size].reshape(21, 3)
            if np.all(hand_block == 0):
                continue
            scale = np.random.uniform(1.0 - SCALE_JITTER, 1.0 + SCALE_JITTER)
            aug[start : start + hand_size] = (hand_block * scale).reshape(-1)

        copies.append(aug)
    return copies


# ---------------------------------------------------------------------------
# Landmark extraction
# ---------------------------------------------------------------------------
def extract_landmarks(image_path: str, mp_hands, hands) -> np.ndarray | None:
    img = cv2.imread(image_path)
    if img is None:
        return None

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if not results.multi_hand_landmarks:
        return None

    landmarks = []
    for hand_landmarks in results.multi_hand_landmarks[:2]:
        for lm in hand_landmarks.landmark:
            landmarks.extend([lm.x, lm.y, lm.z])

    if len(results.multi_hand_landmarks) == 1:
        landmarks.extend([0.0] * 63)

    return normalize_landmarks(landmarks)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    np.random.seed(RANDOM_STATE)

    base_dir = os.path.dirname(os.path.dirname(__file__))
    model_path = os.path.join(base_dir, "models", "sign_model.pkl")
    labels_path = os.path.join(base_dir, "utils", "sign_labels.py")

    print("=" * 60)
    print("  ASL Sign Recognition — High-Accuracy Training Pipeline")
    print("=" * 60)

    # ------------------------------------------------------------------ data
    print("\n[1/5] Downloading Kaggle ASL Alphabet dataset...")
    kaggle_dir = kagglehub.dataset_download("grassknoted/asl-alphabet")

    kaggle_train_dir = os.path.join(kaggle_dir, "asl_alphabet_train", "asl_alphabet_train")
    if not os.path.exists(kaggle_train_dir):
        kaggle_train_dir = os.path.join(kaggle_dir, "asl_alphabet_train")

    common_words_dir = os.path.join(base_dir, "data", "common_words")
    os.makedirs(common_words_dir, exist_ok=True)

    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=2,
        min_detection_confidence=0.5,
    )

    X: list[np.ndarray] = []
    y: list[str] = []

    # -------------------------------------------------- Kaggle ASL alphabet
    print("\n[2/5] Extracting landmarks from Kaggle ASL dataset...")
    SKIP_CLASSES = {"del", "nothing", "space"}

    if os.path.exists(kaggle_train_dir):
        classes = sorted(os.listdir(kaggle_train_dir))
        for class_name in tqdm(classes, desc="Kaggle Classes"):
            # Skip non-sign classes
            if class_name.lower() in SKIP_CLASSES:
                continue
            # Skip multi-word labels (3+ words) — BUG FIX: check BEFORE append
            if len(class_name.split()) > 2:
                print(f"  [skip] Multi-word label: '{class_name}'")
                continue

            class_dir = os.path.join(kaggle_train_dir, class_name)
            if not os.path.isdir(class_dir):
                continue

            images = glob.glob(os.path.join(class_dir, "*.jpg"))
            np.random.shuffle(images)
            images = images[:MAX_IMAGES_PER_CLASS]

            label = class_name.upper()
            for img_path in images:
                lm = extract_landmarks(img_path, mp_hands, hands)
                if lm is not None:
                    X.append(lm)
                    y.append(label)
                    # Data augmentation: add AUGMENT_COPIES noisy copies
                    for aug_lm in augment_landmarks(lm):
                        X.append(aug_lm)
                        y.append(label)
    else:
        print(f"  [WARNING] Kaggle dataset not found at: {kaggle_train_dir}")

    # -------------------------------------------------- Custom common words
    print("\n[3/5] Processing custom common words...")
    if os.path.exists(common_words_dir) and os.listdir(common_words_dir):
        custom_classes = sorted(os.listdir(common_words_dir))
        for class_name in tqdm(custom_classes, desc="Custom Classes"):
            # Skip ambiguous/overlapping/empty classes
            if class_name.upper() in SKIP_CUSTOM_CLASSES:
                print(f"  [skip] Excluded class: '{class_name}'")
                continue
            if len(class_name.split()) > 2:
                print(f"  [skip] Too many words: '{class_name}'")
                continue
            class_dir = os.path.join(common_words_dir, class_name)
            if not os.path.isdir(class_dir):
                continue

            images = glob.glob(os.path.join(class_dir, "*.jpg"))
            if len(images) < MIN_IMAGES_PER_CLASS:
                print(f"  [skip] Too few images ({len(images)}): '{class_name}'")
                continue

            # Cap images to prevent any single class dominating
            np.random.shuffle(images)
            images = images[:MAX_IMAGES_PER_CLASS]

            label = class_name.upper()
            for img_path in images:
                lm = extract_landmarks(img_path, mp_hands, hands)
                if lm is not None:
                    X.append(lm)
                    y.append(label)
                    for aug_lm in augment_landmarks(lm):
                        X.append(aug_lm)
                        y.append(label)
    else:
        print("  No custom words found — using Kaggle data only.")

    hands.close()

    if len(X) == 0:
        print("\n[ERROR] No valid landmark data extracted. Check your dataset paths.")
        return

    X_arr = np.array(X, dtype=np.float32)
    y_arr = np.array(y)

    unique_labels = sorted(set(y_arr))
    print(f"\n  Total samples  : {len(X_arr):,}")
    print(f"  Features/sample: {X_arr.shape[1]}")
    print(f"  Classes        : {len(unique_labels)}")

    # -------------------------------------------------- Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_arr, y_arr,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y_arr,
    )
    print(f"  Train: {len(X_train):,}  |  Test: {len(X_test):,}")

    # -------------------------------------------------- Build ensemble model
    print("\n[4/5] Training high-accuracy ensemble model...")
    print("  Components:")
    print("    • RandomForestClassifier      (500 trees)")
    print("    • HistGradientBoostingClassifier")
    print("    • MLPClassifier               (256-128 hidden layers)")

    rf = RandomForestClassifier(
        n_estimators=500,
        max_depth=None,
        min_samples_leaf=1,
        max_features="sqrt",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight="balanced",
    )

    hgbc = HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.08,
        max_depth=8,
        min_samples_leaf=10,
        l2_regularization=0.1,
        random_state=RANDOM_STATE,
    )

    mlp = MLPClassifier(
        hidden_layer_sizes=(256, 128),
        activation="relu",
        solver="adam",
        alpha=0.001,
        batch_size=256,
        learning_rate_init=0.001,
        max_iter=300,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=RANDOM_STATE,
    )

    ensemble = VotingClassifier(
        estimators=[
            ("rf", rf),
            ("hgbc", hgbc),
            ("mlp", mlp),
        ],
        voting="soft",          # average predicted probabilities
        n_jobs=-1,
    )

    t0 = time.time()
    ensemble.fit(X_train, y_train)
    elapsed = time.time() - t0
    print(f"  Training complete in {elapsed:.1f}s")

    # -------------------------------------------------- Evaluation
    print("\n[5/5] Evaluating model...")
    y_pred = ensemble.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n  Test Accuracy: {acc * 100:.2f}%")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    # Per-component accuracy for insight
    print("  Per-estimator accuracy (on test set):")
    for name, estimator in ensemble.named_estimators_.items():
        sub_acc = accuracy_score(y_test, estimator.predict(X_test))
        print(f"    {name:6s}: {sub_acc * 100:.2f}%")

    # -------------------------------------------------- Save
    print(f"\nSaving model → {model_path}")
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(ensemble, model_path)

    print(f"Updating sign_labels.py with {len(unique_labels)} labels -> {labels_path}")
    with open(labels_path, "w", encoding="utf-8") as f:
        f.write("# Auto-generated by scripts/train_model.py\n")
        f.write("SIGN_LABELS = [\n")
        for label in unique_labels:
            f.write(f'    "{label}",\n')
        f.write("]\n")

    print("\n" + "=" * 60)
    print(f"  Training complete!  Test Accuracy: {acc * 100:.2f}%")
    print("=" * 60)



if __name__ == "__main__":
    main()
