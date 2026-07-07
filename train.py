"""
train.py
========
PyTorch training script for RGB + Thermal (4-channel) fire classification.

Model: A lightweight CNN designed for embedded deployment (STM32H7).
Input shape: (4, 64, 48)  →  [R, G, B, Thermal_norm]
Output: 3 classes  →  normal (0), warning (1), fire (2)

Usage:
  python train.py
"""

import os
import time
import argparse
import csv
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim

# Local imports
from dataset import FireAlarmFusedDataset, get_dataloaders


# ======================================================================
# Model Definition — Wider CNN for 4-channel input
# ======================================================================


class FireAlarmCNN(nn.Module):
    """
    面向嵌入式部署的加宽版 CNN。

    相比原始版本，主要扩大中间通道和分类头容量，保持相同的
    3 个卷积块 + GAP + 2 层全连接的结构，方便 int8 导出和 STM32 端实现。
    """

    def __init__(self, in_channels=4, num_classes=3, channels=(16, 32, 64), hidden_dim=64):
        super().__init__()

        if len(channels) != 3:
            raise ValueError("channels must contain exactly 3 stage widths")

        c1, c2, c3 = channels

        # Block 1: (4, 64, 48) → (16, 32, 24)
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, c1, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        # Block 2: (16, 32, 24) → (32, 16, 12)
        self.conv2 = nn.Sequential(
            nn.Conv2d(c1, c2, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        # Block 3: (32, 16, 12) → (64, 8, 6)
        self.conv3 = nn.Sequential(
            nn.Conv2d(c2, c3, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c3),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        # Global Average Pooling → (64, 1, 1)
        self.gap = nn.AdaptiveAvgPool2d(1)

        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(c3, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim, num_classes),
        )

        self.in_channels = in_channels
        self.num_classes = num_classes
        self.channels = tuple(channels)
        self.hidden_dim = hidden_dim

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.conv1(x)   # (B, 16, H/2, W/2)
        x = self.conv2(x)   # (B, 32, H/4, W/4)
        x = self.conv3(x)   # (B, 64, H/8, W/8)
        x = self.gap(x)     # (B, 64, 1, 1)
        x = torch.flatten(x, 1)  # (B, 64)
        x = self.classifier(x)   # (B, 3)
        return x


def export_model_to_onnx(model, onnx_path, device, opset_version=11):
    """Export the trained PyTorch model to ONNX for X-CUBE-AI import."""
    model.eval()
    dummy_input = torch.randn(1, 4, 64, 48, device=device)

    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
    )
    print(f"[INFO] ONNX model exported to {onnx_path}")


# ======================================================================
# Training Utilities
# ======================================================================

class AverageMeter:
    """Computes and stores the average and current value."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


class CSVWriter:
    """Fallback metric writer when TensorBoard is unavailable."""

    def __init__(self, log_path):
        self.log_path = log_path
        self._file = open(log_path, "w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow(["tag", "step", "value"])

    def add_scalar(self, tag, value, step):
        self._writer.writerow([tag, step, float(value)])
        self._file.flush()

    def close(self):
        self._file.close()


def accuracy(output, target, topk=(1,)):
    """Computes the accuracy over the k top predictions."""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)

        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))

        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res


def train_one_epoch(model, loader, criterion, optimizer, device, epoch):
    model.train()
    loss_meter = AverageMeter()
    acc_meter  = AverageMeter()

    tic = time.time()
    for batch_idx, (inputs, targets) in enumerate(loader):
        inputs, targets = inputs.to(device), targets.to(device)

        # Forward
        outputs = model(inputs)
        loss = criterion(outputs, targets)

        # Backward
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Statistics
        acc1, = accuracy(outputs, targets, topk=(1,))
        loss_meter.update(loss.item(), inputs.size(0))
        acc_meter.update(acc1.item(), inputs.size(0))

        if batch_idx % 10 == 0:
            print(f"  Train | Epoch {epoch} | Batch {batch_idx}/{len(loader)} | "
                  f"Loss: {loss_meter.avg:.4f} | Acc@1: {acc_meter.avg:.2f}%")

    toc = time.time()
    print(f"  === Train Epoch {epoch} === Loss: {loss_meter.avg:.4f} "
          f"Acc@1: {acc_meter.avg:.2f}% Time: {toc-tic:.1f}s")
    return loss_meter.avg, acc_meter.avg


@torch.no_grad()
def validate(model, loader, criterion, device, epoch):
    model.eval()
    loss_meter = AverageMeter()
    acc_meter  = AverageMeter()

    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, targets)

        acc1, = accuracy(outputs, targets, topk=(1,))
        loss_meter.update(loss.item(), inputs.size(0))
        acc_meter.update(acc1.item(), inputs.size(0))

    print(f"  === Val   Epoch {epoch} === Loss: {loss_meter.avg:.4f} "
          f"Acc@1: {acc_meter.avg:.2f}%")
    return loss_meter.avg, acc_meter.avg


# ======================================================================
# Main Training Loop
# ======================================================================

def main(args):
    device = torch.device("cpu")
    print(f"[INFO] Using device: {device}")

    # Create output directory
    os.makedirs(args.save_dir, exist_ok=True)

    # Metric writer
    log_dir = os.path.join(args.save_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)
    writer = CSVWriter(os.path.join(log_dir, "metrics.csv"))
    print(f"[INFO] Using CSV logs: {writer.log_path}")

    # Data
    train_loader, val_loader, test_loader = get_dataloaders(
        root_dir=args.data_dir,
        batch_size=args.batch_size,
        train_split=args.train_split,
        val_split=args.val_split,
        test_split=args.test_split,
        num_workers=args.workers,
        seed=args.seed,
    )

    # Model
    model = FireAlarmCNN(
        in_channels=4,
        num_classes=3,
        channels=(args.c1_channels, args.c2_channels, args.c3_channels),
        hidden_dim=args.hidden_dim,
    ).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"[INFO] Model parameters: {total_params:,}")
    print(f"[INFO] Model width: channels={model.channels}, hidden_dim={model.hidden_dim}")

    # Loss & Optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # Learning rate scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # Training loop
    best_val_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch}/{args.epochs}")
        print(f"{'='*60}")

        # Train
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion,
                                                 optimizer, device, epoch)
        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Acc/train", train_acc, epoch)

        # Validate
        val_loss, val_acc = validate(model, val_loader, criterion, device, epoch)
        writer.add_scalar("Loss/val", val_loss, epoch)
        writer.add_scalar("Acc/val", val_acc, epoch)

        # Scheduler step
        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]
        writer.add_scalar("LR", current_lr, epoch)

        # Save checkpoint if best validation accuracy
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_acc": best_val_acc,
                "args": args,
            }
            best_path = os.path.join(args.save_dir, "best_model.pth")
            torch.save(checkpoint, best_path)
            print(f"[INFO] Best model saved to {best_path} (Acc: {best_val_acc:.2f}%)")

    # Final test evaluation
    print(f"\n{'='*60}")
    print("Final Test Evaluation")
    print(f"{'='*60}")
    # Reload best model
    checkpoint = torch.load(os.path.join(args.save_dir, "best_model.pth"), map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_loss, test_acc = validate(model, test_loader, criterion, device, "final")
    print(f"\n[DONE] Test Accuracy: {test_acc:.2f}%")
    print(f"       Best Val Accuracy: {best_val_acc:.2f}%")

    # Export ONNX for X-CUBE-AI by default after training. Keep the .pth checkpoint for retraining/debugging.
    export_model_to_onnx(model, args.onnx_path, device, opset_version=args.onnx_opset)

    writer.close()
    print(f"\nTraining complete. Results saved to {args.save_dir}")


# ======================================================================
# Entry Point
# ======================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FireAlarm RGB-Thermal Fusion Training")
    parser.add_argument("--data-dir", type=str, default="dataset_fused",
                        help="Path to fused dataset (default: dataset_fused)")
    parser.add_argument("--save-dir", type=str, default="checkpoints",
                        help="Directory to save checkpoints (default: checkpoints)")
    parser.add_argument("--epochs", type=int, default=80,
                        help="Number of training epochs (default: 100)")
    parser.add_argument("--batch-size", type=int, default=16,
                        help="Batch size (default: 16)")
    parser.add_argument("--lr", type=float, default=1e-3,
                        help="Initial learning rate (default: 0.001)")
    parser.add_argument("--weight-decay", type=float, default=1e-3,
                        help="Weight decay (default: 0.001)")
    parser.add_argument("--train-split", type=float, default=0.8,
                        help="Fraction for training (default: 0.8)")
    parser.add_argument("--val-split", type=float, default=0.1,
                        help="Fraction for validation (default: 0.1)")
    parser.add_argument("--test-split", type=float, default=0.1,
                        help="Fraction for testing (default: 0.1)")
    parser.add_argument("--workers", type=int, default=0,
                        help="Number of DataLoader workers (default: 0)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (default: 42)")
    parser.add_argument("--c1-channels", type=int, default=16,
                        help="Conv1 output channels (default: 16)")
    parser.add_argument("--c2-channels", type=int, default=32,
                        help="Conv2 output channels (default: 32)")
    parser.add_argument("--c3-channels", type=int, default=64,
                        help="Conv3 output channels (default: 64)")
    parser.add_argument("--hidden-dim", type=int, default=64,
                        help="Classifier hidden dimension (default: 64)")
    parser.add_argument("--onnx-path", type=str, default=None,
                        help="Path to save ONNX model (default: <save-dir>/best_model.onnx)")
    parser.add_argument("--onnx-opset", type=int, default=11,
                        help="ONNX opset version (default: 11)")
    args = parser.parse_args()

    if args.onnx_path is None:
        args.onnx_path = os.path.join(args.save_dir, "best_model.onnx")

    main(args)