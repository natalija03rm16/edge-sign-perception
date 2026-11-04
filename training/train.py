"""Usage:
    python training/train.py                 # downloads GTSRB (Hugging Face mirror) into ./data and trains
    python training/train.py --epochs 15     # train longer
    python training/train.py --fake          # smoke test on random images, no download
 
Data source: Hugging Face dataset "tanganke/gtsrb" (train 26,640 / test 12,630 images, 43 classes).
Only the train and test parquet files are downloaded (~360 MB), once; later runs reuse them.
The original torchvision source (sid.erda.dk) is often unreachable, but can still be used with --source torchvision.
 
Outputs (in ./models):
    model.pt            best weights (state_dict), chosen by validation accuracy
    preprocess.json     input size + normalization; the C++ service must use exactly these values
    confusion.npy       43x43 confusion matrix on the test set (rows = true class, cols = predicted)
"""
 
import argparse
import io
import json
import time
from pathlib import Path
 
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms
 
NUM_CLASSES = 43
IMG_SIZE = 32
# Fixed, simple normalization: pixel in [0,1] -> (x - 0.5) / 0.5 -> [-1, 1].
# Kept deliberately simple so the C++ preprocessing (Day 4) is easy to match exactly.
MEAN = (0.5, 0.5, 0.5)
STD = (0.5, 0.5, 0.5)
 
 
class SmallCNN(nn.Module):
    """Three conv blocks (16 -> 32 -> 64 channels), each halving the resolution: 32 -> 16 -> 8 -> 4.
 
    About 210k parameters (~0.8 MB in FP32). Uses only Conv/BatchNorm/ReLU/MaxPool/Linear,
    which every edge runtime and NPU supports - important for Day 3.
    """
 
    def __init__(self, num_classes: int = NUM_CLASSES):
        super().__init__()
 
        def block(c_in, c_out):
            return nn.Sequential(
                nn.Conv2d(c_in, c_out, kernel_size=3, padding=1),
                nn.BatchNorm2d(c_out),
                nn.ReLU(),
                nn.Conv2d(c_out, c_out, kernel_size=3, padding=1),
                nn.BatchNorm2d(c_out),
                nn.ReLU(),
                nn.MaxPool2d(2),
            )
 
        self.features = nn.Sequential(block(3, 16), block(16, 32), block(32, 64))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),  # raw scores (logits); softmax is applied only when needed
        )
 
    def forward(self, x):
        return self.classifier(self.features(x))
 
 
def make_transforms():
    normalize = transforms.Normalize(MEAN, STD)
    # Augmentation only for training: small rotations and shifts, like a camera that is never perfectly aligned.
    # No horizontal flip: a flipped "turn left" sign becomes "turn right" - the label would be wrong.
    train_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.ColorJitter(brightness=0.3, contrast=0.3),
        transforms.ToTensor(),
        normalize,
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        normalize,
    ])
    return train_tf, eval_tf
 
 
class EncodedImageDataset(Dataset):
    """Images kept as encoded bytes (PNG/JPEG) in memory, decoded one at a time when the loader asks for them."""
 
    def __init__(self, samples, transform):
        self.samples = samples      # list of (image_bytes, label)
        self.transform = transform
 
    def __len__(self):
        return len(self.samples)
 
    def __getitem__(self, index):
        image_bytes, label = self.samples[index]
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        return self.transform(image), label
 
 
def read_parquet_split(folder: Path, split: str):
    """Read every <split>-*.parquet file in folder into a list of (image_bytes, label)."""
    import pyarrow.parquet as pq
 
    files = sorted(folder.glob(f"{split}-*.parquet"))
    if not files:
        raise FileNotFoundError(f"no {split}-*.parquet files in {folder}")
    samples = []
    for f in files:
        table = pq.read_table(f, columns=["image", "label"]).to_pydict()
        samples += [(img["bytes"], int(label)) for img, label in zip(table["image"], table["label"])]
    return samples
 
 
def download_gtsrb_hf(data_dir: str) -> Path:
    from huggingface_hub import snapshot_download
 
    local = Path(data_dir) / "gtsrb_hf"
    snapshot_download("tanganke/gtsrb", repo_type="dataset", local_dir=local,
                      allow_patterns=["data/train-*", "data/test-*"])  # skip the 7 corrupted test sets
    return local / "data"
 
 
def load_data(data_dir: str, source: str, fake: bool, val_fraction: float, seed: int):
    train_tf, eval_tf = make_transforms()
 
    if fake:
        # Random images with random labels: only checks that the code runs end to end.
        def mk(size, tf):
            return datasets.FakeData(size=size, image_size=(3, 40, 40), num_classes=NUM_CLASSES, transform=tf)
        train_full, val_full, test_set = mk(512, train_tf), mk(512, eval_tf), mk(256, eval_tf)
    elif source == "hf":
        folder = download_gtsrb_hf(data_dir)
        train_samples = read_parquet_split(folder, "train")
        test_samples = read_parquet_split(folder, "test")
        # Two views of the same training images: one with augmentation, one without.
        train_full = EncodedImageDataset(train_samples, train_tf)
        val_full = EncodedImageDataset(train_samples, eval_tf)
        test_set = EncodedImageDataset(test_samples, eval_tf)
    else:
        # Two views of the same training images: one with augmentation, one without.
        train_full = datasets.GTSRB(data_dir, split="train", transform=train_tf, download=True)
        val_full = datasets.GTSRB(data_dir, split="train", transform=eval_tf, download=True)
        test_set = datasets.GTSRB(data_dir, split="test", transform=eval_tf, download=True)
 
    # Hold out part of the training set for validation. The test set is touched only once, at the end.
    n = len(train_full)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed)).tolist()
    n_val = int(n * val_fraction)
    return Subset(train_full, perm[n_val:]), Subset(val_full, perm[:n_val]), test_set
 
 
def run_epoch(model, loader, device, criterion, optimizer=None):
    """One pass over the data. With an optimizer it trains, without one it only evaluates."""
    training = optimizer is not None
    model.train(training)  # switches Dropout and BatchNorm between train and eval behaviour
    total_loss, correct, count = 0.0, 0, 0
 
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)                # forward pass
            loss = criterion(logits, labels)      # how wrong the predictions are
 
            if training:
                optimizer.zero_grad()             # clear gradients from the previous batch
                loss.backward()                   # backpropagation: gradient of loss w.r.t. every weight
                optimizer.step()                  # move each weight a small step against its gradient
 
            total_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            count += labels.size(0)
 
    return total_loss / count, 100.0 * correct / count
 
 
@torch.no_grad()
def confusion_matrix(model, loader, device):
    model.eval()
    cm = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.int64)
    for images, labels in loader:
        preds = model(images.to(device)).argmax(dim=1).cpu()
        for t, p in zip(labels, preds):
            cm[t, p] += 1
    return cm.numpy()
 
 
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out-dir", default="models")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--source", choices=["hf", "torchvision"], default="hf",
                        help="where to download GTSRB from (default: Hugging Face mirror)")
    parser.add_argument("--fake", action="store_true", help="random data, for a quick smoke test")
    args = parser.parse_args()
 
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"  # laptop: cpu, Colab: cuda
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
 
    train_set, val_set, test_set = load_data(args.data_dir, args.source, args.fake, args.val_fraction, args.seed)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.workers)
    val_loader = DataLoader(val_set, batch_size=256, num_workers=args.workers)
    test_loader = DataLoader(test_set, batch_size=256, num_workers=args.workers)
    print(f"device={device}  train={len(train_set)}  val={len(val_set)}  test={len(test_set)}")
 
    model = SmallCNN().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"parameters={n_params:,}  (~{n_params * 4 / 1e6:.2f} MB in FP32)")
 
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    # Learning rate starts at lr and smoothly decreases to ~0 by the last epoch.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
 
    best_val = -1.0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, train_acc = run_epoch(model, train_loader, device, criterion, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, device, criterion)
        scheduler.step()
        print(f"epoch {epoch:2d}/{args.epochs}  train loss {train_loss:.3f} acc {train_acc:5.1f}%  "
              f"val loss {val_loss:.3f} acc {val_acc:5.1f}%  ({time.time() - t0:.0f}s)")
        if val_acc > best_val:  # keep the weights from the best epoch, not necessarily the last one
            best_val = val_acc
            torch.save(model.state_dict(), out / "model.pt")
 
    # Final, one-time check on data the model has never seen.
    model.load_state_dict(torch.load(out / "model.pt", map_location=device))
    test_loss, test_acc = run_epoch(model, test_loader, device, criterion)
    print(f"\nTEST accuracy: {test_acc:.2f}%  (best val {best_val:.2f}%)")
 
    cm = confusion_matrix(model, test_loader, device)
    np.save(out / "confusion.npy", cm)
    off_diag = cm.copy()
    np.fill_diagonal(off_diag, 0)
    print("Most confused pairs (true -> predicted: count):")
    for idx in np.argsort(off_diag, axis=None)[::-1][:5]:
        t, p = np.unravel_index(idx, off_diag.shape)
        if off_diag[t, p] > 0:
            print(f"  {t:2d} -> {p:2d}: {off_diag[t, p]}")
 
    with open(out / "preprocess.json", "w") as f:
        json.dump({"input_size": [IMG_SIZE, IMG_SIZE], "channel_order": "RGB", "layout": "NCHW",
                   "scale": "pixel/255", "mean": MEAN, "std": STD, "num_classes": NUM_CLASSES}, f, indent=2)
    print(f"\nSaved {out / 'model.pt'}, {out / 'preprocess.json'}, {out / 'confusion.npy'}")
 
 
if __name__ == "__main__":
    main()
 
