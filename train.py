import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets, models, transforms


BASE_DIR = Path(__file__).resolve().parent
TRAIN_DIR = BASE_DIR / "Training"
TEST_DIR = BASE_DIR / "Testing"
MODEL_DIR = BASE_DIR / "model"
MODEL_PATH = MODEL_DIR / "brain_tumor_model.pt"
METRICS_PATH = MODEL_DIR / "metrics.json"

IMG_SIZE = 224
EXTRACT_BATCH_SIZE = 128
HEAD_BATCH_SIZE = 256
HEAD_EPOCHS = 60
SEED = 42
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def build_classifier(in_features: int, num_classes: int) -> nn.Sequential:
    return nn.Sequential(
        nn.LayerNorm(in_features),
        nn.Dropout(p=0.3),
        nn.Linear(in_features, 256),
        nn.GELU(),
        nn.Dropout(p=0.2),
        nn.Linear(256, num_classes),
    )


def build_model(num_classes: int, pretrained: bool = True) -> nn.Module:
    weights = models.MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v3_large(weights=weights)
    in_features = model.classifier[0].in_features
    model.classifier = build_classifier(in_features, num_classes)
    return model


def extract_features(
    backbone: nn.Module,
    samples: list[tuple[str, int]],
    transform: transforms.Compose,
    label: str,
):
    backbone.eval()
    feats_list = []
    targets_list = []
    total = len(samples)
    total_batches = (total + EXTRACT_BATCH_SIZE - 1) // EXTRACT_BATCH_SIZE
    t0 = time.time()

    def load_one(item: tuple[str, int]) -> tuple[torch.Tensor, int]:
        path, target = item
        with Image.open(path) as img:
            return transform(img.convert("RGB")), target

    with ThreadPoolExecutor(max_workers=8) as pool, torch.inference_mode():
        for b_idx in range(total_batches):
            chunk = samples[b_idx * EXTRACT_BATCH_SIZE : (b_idx + 1) * EXTRACT_BATCH_SIZE]
            results = list(pool.map(load_one, chunk))
            imgs = torch.stack([r[0] for r in results])
            tgts = torch.tensor([r[1] for r in results], dtype=torch.long)

            x = backbone.features(imgs)
            x = backbone.avgpool(x)
            x = torch.flatten(x, 1)
            feats_list.append(x)
            targets_list.append(tgts)

            step = b_idx + 1
            if step % 10 == 0 or step == total_batches:
                print(f"  [{label}] batch {step}/{total_batches} ({time.time() - t0:.1f}s)")

    return torch.cat(feats_list, dim=0), torch.cat(targets_list, dim=0)


def main():
    set_seed(SEED)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    num_threads = min(12, os.cpu_count() or 4)
    torch.set_num_threads(num_threads)
    print(f"Using CPU with {num_threads} threads")

    eval_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    train_dataset = datasets.ImageFolder(TRAIN_DIR)
    test_dataset = datasets.ImageFolder(TEST_DIR)
    classes = train_dataset.classes
    assert classes == test_dataset.classes, f"Class mismatch: {classes} vs {test_dataset.classes}"

    print(f"Classes ({len(classes)}): {classes}")
    print(f"Training images: {len(train_dataset)}, Testing images: {len(test_dataset)}")

    t_start = time.time()
    model = build_model(len(classes), pretrained=True)

    print("\nExtracting MobileNetV3-Large embeddings (single pass)...")
    X_all_train, y_all_train = extract_features(model, train_dataset.samples, eval_tf, "Train")
    X_test, y_test = extract_features(model, test_dataset.samples, eval_tf, "Test")

    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.1, random_state=SEED)
    train_idx, val_idx = next(splitter.split(np.zeros(len(y_all_train)), y_all_train.numpy()))

    X_train, y_train = X_all_train[train_idx], y_all_train[train_idx]
    X_val, y_val = X_all_train[val_idx], y_all_train[val_idx]

    head = model.classifier
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(head.parameters(), lr=1.5e-3, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=HEAD_EPOCHS)

    feat_train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=HEAD_BATCH_SIZE, shuffle=True)

    best_val_acc = -1.0
    best_head_state = None
    history = []

    print(f"\nTraining classifier head ({HEAD_EPOCHS} epochs)...")
    for epoch in range(1, HEAD_EPOCHS + 1):
        head.train()
        running_loss = 0.0
        correct = 0
        total = 0
        for bx, by in feat_train_loader:
            optimizer.zero_grad()
            logits = head(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * bx.size(0)
            correct += (logits.argmax(dim=1) == by).sum().item()
            total += bx.size(0)
        scheduler.step()

        head.eval()
        with torch.inference_mode():
            val_logits = head(X_val)
            val_loss = criterion(val_logits, y_val).item()
            val_acc = (val_logits.argmax(dim=1) == y_val).float().mean().item()

        tr_loss = running_loss / total
        tr_acc = correct / total
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_head_state = {k: v.clone() for k, v in head.state_dict().items()}

        if epoch in {1, 10, 20, 40, HEAD_EPOCHS}:
            print(
                f"  [Epoch {epoch:02d}/{HEAD_EPOCHS}] "
                f"train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} | "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}"
            )
        history.append({
            "epoch": epoch,
            "train_loss": round(tr_loss, 4),
            "train_acc": round(tr_acc, 4),
            "val_loss": round(val_loss, 4),
            "val_acc": round(val_acc, 4),
        })

    head.load_state_dict(best_head_state)
    head.eval()

    with torch.inference_mode():
        test_logits = head(X_test)
        test_loss = criterion(test_logits, y_test).item()
        y_pred = test_logits.argmax(dim=1).numpy().tolist()

    y_true = y_test.numpy().tolist()
    test_acc = accuracy_score(y_true, y_pred)
    test_correct = int(sum(1 for a, b in zip(y_true, y_pred) if a == b))
    report = classification_report(y_true, y_pred, target_names=classes, output_dict=True, digits=4)
    cm = confusion_matrix(y_true, y_pred).tolist()
    total_seconds = time.time() - t_start

    print(f"\nTest Accuracy: {test_acc * 100:.2f}% ({test_correct}/{len(y_true)}) in {total_seconds:.1f}s")
    print(classification_report(y_true, y_pred, target_names=classes, digits=4))
    print("Confusion matrix:", cm)

    torch.save({
        "arch": "mobilenet_v3_large",
        "classes": classes,
        "img_size": IMG_SIZE,
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
        "model_state_dict": model.state_dict(),
    }, MODEL_PATH)

    per_class_metrics = {}
    for idx, cls in enumerate(classes):
        row = cm[idx]
        cls_total = sum(row)
        cls_acc = (row[idx] / cls_total) if cls_total else 0.0
        per_class_metrics[cls] = {
            "precision": round(report[cls]["precision"], 4),
            "recall": round(report[cls]["recall"], 4),
            "f1_score": round(report[cls]["f1-score"], 4),
            "support": int(report[cls]["support"]),
            "accuracy": round(cls_acc, 4),
        }

    metrics_payload = {
        "dataset": "Brain Tumor MRI Dataset (Masoud Nickparvar)",
        "architecture": "MobileNetV3-Large (Transfer Learning + MLP Head)",
        "classes": classes,
        "train_split_count": len(train_idx),
        "val_split_count": len(val_idx),
        "test_total": len(y_true),
        "test_correct": test_correct,
        "test_accuracy": round(test_acc, 4),
        "test_loss": round(test_loss, 4),
        "best_val_accuracy": round(best_val_acc, 4),
        "macro_f1": round(report["macro avg"]["f1-score"], 4),
        "training_seconds": round(total_seconds, 1),
        "per_class": per_class_metrics,
        "confusion_matrix": cm,
        "history": history,
    }
    METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"Saved model to {MODEL_PATH}")
    print(f"Saved metrics to {METRICS_PATH}")


if __name__ == "__main__":
    main()
