"""Fine-tune a pretrained ResNet18 on an ImageFolder dataset.

Expected layout:  data/images/{train,val,test}/<class_name>/*.png
Usage:            python -m ml.train_image --data-dir data/images --epochs 15
Train on a GPU (Colab/Kaggle) if you can; then copy model/image_model.pt and
model/image_classes.json back into this repo's model/ folder.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix, recall_score
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

from backend.config import MODEL_DIR

IMAGE_SIZE = 224
NORM = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


def make_loaders(data_dir: Path, batch_size: int):
    train_tf = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(), NORM,
    ])
    eval_tf = transforms.Compose([transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)), transforms.ToTensor(), NORM])
    sets = {
        "train": datasets.ImageFolder(data_dir / "train", train_tf),
        "val": datasets.ImageFolder(data_dir / "val", eval_tf),
        "test": datasets.ImageFolder(data_dir / "test", eval_tf),
    }
    loaders = {k: DataLoader(v, batch_size=batch_size, shuffle=(k == "train"), num_workers=2) for k, v in sets.items()}
    return sets, loaders


def evaluate(model, loader, device, loss_fn=None):
    model.eval()
    ys, ps, total_loss = [], [], 0.0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            if loss_fn:
                total_loss += loss_fn(out, y).item() * len(y)
            ys.extend(y.cpu().tolist())
            ps.extend(out.argmax(1).cpu().tolist())
    return total_loss / max(len(ys), 1), np.array(ys), np.array(ps)


def run_phase(model, params, lr, epochs, loaders, loss_fn, device, best):
    opt = torch.optim.Adam(params, lr=lr)
    for epoch in range(epochs):
        model.train()
        for x, y in loaders["train"]:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss_fn(model(x), y).backward()
            opt.step()
        val_loss, y, p = evaluate(model, loaders["val"], device, loss_fn)
        macro_recall = recall_score(y, p, average="macro", zero_division=0)
        print(f"  epoch {epoch + 1}/{epochs}  val_loss={val_loss:.4f}  val_macro_recall={macro_recall:.4f}")
        if macro_recall > best["score"]:  # keep the checkpoint with the best per-class recall
            best["score"] = macro_recall
            best["state"] = {k: v.cpu().clone() for k, v in model.state_dict().items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data/images"))
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sets, loaders = make_loaders(args.data_dir, args.batch_size)
    classes = sets["train"].classes
    print(f"device={device} classes={classes}")

    # Class weights counter imbalance (BUSI has far fewer 'normal'/'malignant' than 'benign').
    counts = np.bincount([t for _, t in sets["train"].samples], minlength=len(classes))
    weights = torch.tensor(counts.sum() / (len(classes) * counts), dtype=torch.float32).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=weights)

    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.to(device)
    best = {"score": -1.0, "state": None}

    # Phase 1: train only the new classifier head. Phase 2: also fine-tune layer4 at a small LR.
    for p in model.parameters():
        p.requires_grad = False
    for p in model.fc.parameters():
        p.requires_grad = True
    print("Phase 1: head only")
    run_phase(model, model.fc.parameters(), 1e-3, max(args.epochs // 3, 1), loaders, loss_fn, device, best)

    for p in model.layer4.parameters():
        p.requires_grad = True
    print("Phase 2: fine-tune layer4 + head")
    run_phase(model, [*model.layer4.parameters(), *model.fc.parameters()], 1e-4,
              args.epochs - max(args.epochs // 3, 1), loaders, loss_fn, device, best)

    model.load_state_dict(best["state"])
    _, y, p = evaluate(model, loaders["test"], device)
    report = classification_report(y, p, target_names=classes, output_dict=True, zero_division=0)
    print(classification_report(y, p, target_names=classes, zero_division=0))
    print("confusion matrix (rows=true):\n", confusion_matrix(y, p))

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(best["state"], MODEL_DIR / "image_model.pt")
    (MODEL_DIR / "image_classes.json").write_text(json.dumps({"classes": classes, "image_size": IMAGE_SIZE, "arch": "resnet18"}, indent=2))
    (MODEL_DIR / "metrics_image.json").write_text(json.dumps(report, indent=2))
    print("saved model/image_model.pt, image_classes.json, metrics_image.json")


if __name__ == "__main__":
    main()
