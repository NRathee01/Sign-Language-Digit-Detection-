"""
sign_language_digits.py
=========================
End-to-end Sign Language Digit Recognition (CNN) — single file.

Covers the whole pipeline: dataset download, preprocessing, CNN model,
training with augmentation, evaluation, and single-image inference.

USAGE
-----
1. Download the dataset (one-time, needs Kaggle API credentials at
   ~/.kaggle/kaggle.json, or kagglehub will prompt you to log in):

       python sign_language_digits.py download

2. Train the model:

       python sign_language_digits.py train --epochs 40 --batch_size 32

3. Predict on a new image:

       python sign_language_digits.py predict --image path/to/hand_sign.jpg

Dataset: https://www.kaggle.com/datasets/ardamavi/sign-language-digits-dataset
  - X.npy: (2062, 64, 64) grayscale hand sign images
  - Y.npy: (2062, 10) one-hot encoded digit labels (0-9)

Note: the Kaggle version of this dataset has a known quirk where the
one-hot label columns aren't in strict 0-9 order. If your confusion
matrix looks "swapped", that's why — remap get_class_names() as needed.
"""

import argparse
import json
import os
import shutil

import numpy as np


# ======================================================================
# 1. DATA DOWNLOAD
# ======================================================================

def download_dataset(dest_dir="data"):
    """Downloads the Sign Language Digits dataset from Kaggle via kagglehub
    and copies X.npy / Y.npy into dest_dir."""
    import kagglehub

    os.makedirs(dest_dir, exist_ok=True)

    print("Downloading dataset from Kaggle (via kagglehub)...")
    path = kagglehub.dataset_download("ardamavi/sign-language-digits-dataset")
    print(f"Dataset downloaded to cache: {path}")

    found_files = {}
    for root, _, files in os.walk(path):
        for f in files:
            if f in ("X.npy", "Y.npy"):
                found_files[f] = os.path.join(root, f)

    if "X.npy" not in found_files or "Y.npy" not in found_files:
        raise FileNotFoundError(
            "Could not find X.npy and Y.npy in the downloaded dataset. "
            f"Files found: {found_files}"
        )

    for fname, fpath in found_files.items():
        dest_path = os.path.join(dest_dir, fname)
        shutil.copy(fpath, dest_path)
        print(f"Copied {fname} -> {dest_path}")

    print("\nDone! Dataset is ready in the 'data/' folder.")


# ======================================================================
# 2. DATA LOADING & PREPROCESSING
# ======================================================================

def load_data(data_dir="data"):
    """Loads X.npy and Y.npy. Returns images normalized to [0, 1] and
    one-hot labels."""
    X = np.load(f"{data_dir}/X.npy")
    Y = np.load(f"{data_dir}/Y.npy")

    if X.max() > 1.0:
        X = X / 255.0

    return X, Y


def prepare_splits(X, Y, test_size=0.15, val_size=0.15, random_state=42):
    """Splits into train/val/test and adds a channel dim: (N,64,64) -> (N,64,64,1)."""
    from sklearn.model_selection import train_test_split

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, Y, test_size=test_size, random_state=random_state,
        stratify=np.argmax(Y, axis=1)
    )

    val_fraction_of_remaining = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=val_fraction_of_remaining,
        random_state=random_state, stratify=np.argmax(y_train_val, axis=1)
    )

    X_train = X_train[..., np.newaxis]
    X_val = X_val[..., np.newaxis]
    X_test = X_test[..., np.newaxis]

    return X_train, X_val, X_test, y_train, y_val, y_test


def get_class_names():
    return [str(i) for i in range(10)]


# ======================================================================
# 3. MODEL ARCHITECTURE
# ======================================================================

def build_cnn(input_shape=(64, 64, 1), num_classes=10, dropout_rate=0.4, l2_reg=1e-4):
    """CNN: [Conv-BN-ReLU x2 -> MaxPool -> Dropout] x3 -> Dense -> Softmax."""
    from tensorflow.keras import layers, models, regularizers, Input

    model = models.Sequential(name="sign_digit_cnn")
    model.add(Input(shape=input_shape))

    # Block 1
    model.add(layers.Conv2D(32, (3, 3), padding="same",
                             kernel_regularizer=regularizers.l2(l2_reg)))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))
    model.add(layers.Conv2D(32, (3, 3), padding="same",
                             kernel_regularizer=regularizers.l2(l2_reg)))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(dropout_rate / 2))

    # Block 2
    model.add(layers.Conv2D(64, (3, 3), padding="same",
                             kernel_regularizer=regularizers.l2(l2_reg)))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))
    model.add(layers.Conv2D(64, (3, 3), padding="same",
                             kernel_regularizer=regularizers.l2(l2_reg)))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(dropout_rate / 2))

    # Block 3
    model.add(layers.Conv2D(128, (3, 3), padding="same",
                             kernel_regularizer=regularizers.l2(l2_reg)))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))
    model.add(layers.MaxPooling2D((2, 2)))
    model.add(layers.Dropout(dropout_rate))

    # Classifier head
    model.add(layers.Flatten())
    model.add(layers.Dense(256, kernel_regularizer=regularizers.l2(l2_reg)))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))
    model.add(layers.Dropout(dropout_rate))
    model.add(layers.Dense(num_classes, activation="softmax"))

    return model


def build_augmentor():
    """No horizontal flip — flipping a hand sign can change its meaning."""
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    return ImageDataGenerator(
        rotation_range=12,
        width_shift_range=0.08,
        height_shift_range=0.08,
        zoom_range=0.1,
        shear_range=0.05,
        brightness_range=(0.85, 1.15),
        fill_mode="nearest",
    )


# ======================================================================
# 4. PLOTTING HELPERS
# ======================================================================

def plot_history(history, output_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(history.history["accuracy"], label="Train")
    axes[0].plot(history.history["val_accuracy"], label="Validation")
    axes[0].set_title("Accuracy over epochs")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(history.history["loss"], label="Train")
    axes[1].plot(history.history["val_loss"], label="Validation")
    axes[1].set_title("Loss over epochs")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "training_curves.png"), dpi=150)
    plt.close()


def plot_confusion_matrix(y_true, y_pred, class_names, output_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    from sklearn.metrics import confusion_matrix

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix - Test Set")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "confusion_matrix.png"), dpi=150)
    plt.close()


# ======================================================================
# 5. TRAINING
# ======================================================================

def train(args):
    from sklearn.metrics import classification_report
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
    from tensorflow.keras.optimizers import Adam

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.model_dir, exist_ok=True)

    print("Loading dataset...")
    X, Y = load_data(args.data_dir)
    print(f"Loaded {X.shape[0]} samples, image shape {X.shape[1:]}")

    X_train, X_val, X_test, y_train, y_val, y_test = prepare_splits(X, Y)
    print(f"Train: {X_train.shape[0]} | Val: {X_val.shape[0]} | Test: {X_test.shape[0]}")

    class_names = get_class_names()

    print("Building model...")
    model = build_cnn(
        input_shape=X_train.shape[1:],
        num_classes=Y.shape[1],
        dropout_rate=args.dropout_rate,
    )
    model.compile(
        optimizer=Adam(learning_rate=args.learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    callbacks = [
        EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=4, min_lr=1e-6),
        ModelCheckpoint(
            os.path.join(args.model_dir, "best_model.keras"),
            monitor="val_accuracy", save_best_only=True,
        ),
    ]

    if args.no_augmentation:
        print("Training without data augmentation...")
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=args.epochs,
            batch_size=args.batch_size,
            callbacks=callbacks,
            verbose=2,
        )
    else:
        print("Training with data augmentation...")
        augmentor = build_augmentor()
        augmentor.fit(X_train)
        train_gen = augmentor.flow(X_train, y_train, batch_size=args.batch_size)

        steps_per_epoch = max(1, int(np.ceil(len(X_train) / args.batch_size)))
        history = model.fit(
            train_gen,
            validation_data=(X_val, y_val),
            epochs=args.epochs,
            steps_per_epoch=steps_per_epoch,
            callbacks=callbacks,
            verbose=2,
        )

    print("\nEvaluating on test set...")
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test accuracy: {test_acc * 100:.2f}%")
    print(f"Test loss: {test_loss:.4f}")

    y_pred_probs = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = np.argmax(y_test, axis=1)

    report = classification_report(y_true, y_pred, target_names=class_names)
    print("\nClassification Report:\n", report)

    with open(os.path.join(args.output_dir, "classification_report.txt"), "w") as f:
        f.write(f"Test Accuracy: {test_acc * 100:.2f}%\n")
        f.write(f"Test Loss: {test_loss:.4f}\n\n")
        f.write(report)

    plot_history(history, args.output_dir)
    plot_confusion_matrix(y_true, y_pred, class_names, args.output_dir)

    final_model_path = os.path.join(args.model_dir, "final_model.keras")
    model.save(final_model_path)
    print(f"\nSaved final model to {final_model_path}")

    metrics_summary = {
        "test_accuracy": float(test_acc),
        "test_loss": float(test_loss),
        "epochs_trained": len(history.history["loss"]),
    }
    with open(os.path.join(args.output_dir, "metrics_summary.json"), "w") as f:
        json.dump(metrics_summary, f, indent=2)

    print("Training complete. See outputs/ for plots and metrics.")


# ======================================================================
# 6. INFERENCE
# ======================================================================

def preprocess_image(image_path, img_size=64):
    import cv2

    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Could not read image at: {image_path}")

    img = cv2.resize(img, (img_size, img_size))
    img = img.astype("float32") / 255.0
    img = img[np.newaxis, ..., np.newaxis]
    return img


def predict(args):
    from tensorflow.keras.models import load_model

    print(f"Loading model from {args.model}...")
    model = load_model(args.model)

    print(f"Processing image: {args.image}")
    img = preprocess_image(args.image, args.img_size)

    probs = model.predict(img, verbose=0)[0]
    predicted_class = int(np.argmax(probs))
    confidence = float(probs[predicted_class])

    print(f"\nPredicted digit: {predicted_class}")
    print(f"Confidence: {confidence * 100:.2f}%")

    print("\nAll class probabilities:")
    for digit, p in enumerate(probs):
        bar = "█" * int(p * 30)
        print(f"  {digit}: {p * 100:5.2f}% {bar}")


# ======================================================================
# 7. CLI
# ======================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Sign Language Digit Recognition - download / train / predict"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # download
    subparsers.add_parser("download", help="Download dataset from Kaggle")

    # train
    train_parser = subparsers.add_parser("train", help="Train the CNN")
    train_parser.add_argument("--data_dir", type=str, default="data")
    train_parser.add_argument("--output_dir", type=str, default="outputs")
    train_parser.add_argument("--model_dir", type=str, default="models")
    train_parser.add_argument("--epochs", type=int, default=40)
    train_parser.add_argument("--batch_size", type=int, default=32)
    train_parser.add_argument("--learning_rate", type=float, default=1e-3)
    train_parser.add_argument("--dropout_rate", type=float, default=0.4)
    train_parser.add_argument("--no_augmentation", action="store_true")

    # predict
    predict_parser = subparsers.add_parser("predict", help="Predict on a single image")
    predict_parser.add_argument("--image", type=str, required=True)
    predict_parser.add_argument("--model", type=str, default="models/final_model.keras")
    predict_parser.add_argument("--img_size", type=int, default=64)

    return parser.parse_args()


def main():
    args = parse_args()

    if args.command == "download":
        download_dataset()
    elif args.command == "train":
        train(args)
    elif args.command == "predict":
        predict(args)


if __name__ == "__main__":
    main()
