#!/usr/bin/env python3
"""
Train EfficientNet classifier for traffic sign recognition.

This script trains an EfficientNet model on the extracted patch dataset
with class weighting, augmentation, and proper validation.
"""

import argparse
import json
import os
import time
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
import torchvision.transforms as transforms
from torchvision import models
from torchvision.datasets import ImageFolder
from tqdm import tqdm
import numpy as np


class TrafficSignDataset(ImageFolder):
    """Custom dataset wrapper for traffic signs with class weights."""

    def __init__(self, root, transform=None, class_weights=None):
        super().__init__(root, transform=transform)
        self.class_weights = class_weights

        # Map class indices to class names
        self.idx_to_class = {v: k for k, v in self.class_to_idx.items()}


def get_transforms(mode='train', image_size=128):
    """
    Get data augmentation transforms.

    Args:
        mode: 'train' or 'val'
        image_size: input image size
    """
    if mode == 'train':
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
            transforms.RandomAdjustSharpness(sharpness_factor=2, p=0.5),
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])


def load_class_weights(weights_file, class_to_idx):
    """
    Load class weights from JSON file.

    Args:
        weights_file: path to class_weights.json
        class_to_idx: mapping from class name to index

    Returns:
        torch tensor of weights indexed by class_to_idx
    """
    if not weights_file.exists():
        print(f"Warning: {weights_file} not found. Using uniform weights.")
        return None

    with open(weights_file, 'r') as f:
        weight_dict = json.load(f)

    # Create weight tensor indexed by class index
    num_classes = len(class_to_idx)
    weights = torch.ones(num_classes)

    for class_name, idx in class_to_idx.items():
        if class_name in weight_dict:
            weights[idx] = weight_dict[class_name]

    return weights


def create_model(num_classes, model_name='efficientnet_b0', pretrained=True):
    """
    Create EfficientNet model.

    Args:
        num_classes: number of output classes
        model_name: 'efficientnet_b0', 'efficientnet_b1', etc.
        pretrained: use ImageNet pretrained weights

    Returns:
        model
    """
    if model_name == 'efficientnet_b0':
        model = models.efficientnet_b0(pretrained=pretrained)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
    elif model_name == 'efficientnet_b1':
        model = models.efficientnet_b1(pretrained=pretrained)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
    elif model_name == 'efficientnet_b2':
        model = models.efficientnet_b2(pretrained=pretrained)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    return model


def train_epoch(model, dataloader, criterion, optimizer, device, epoch, writer=None):
    """Train for one epoch."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(dataloader, desc=f'Epoch {epoch} [Train]')

    for batch_idx, (inputs, labels) in enumerate(pbar):
        inputs, labels = inputs.to(device), labels.to(device)

        # Forward pass
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)

        # Backward pass
        loss.backward()
        optimizer.step()

        # Statistics
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += labels.size(0)
        correct += predicted.eq(labels).sum().item()

        # Update progress bar
        pbar.set_postfix({
            'loss': running_loss / (batch_idx + 1),
            'acc': 100. * correct / total
        })

        # Log to tensorboard
        if writer is not None:
            step = epoch * len(dataloader) + batch_idx
            writer.add_scalar('train/batch_loss', loss.item(), step)

    epoch_loss = running_loss / len(dataloader)
    epoch_acc = 100. * correct / total

    return epoch_loss, epoch_acc


def validate(model, dataloader, criterion, device, epoch, writer=None, class_names=None):
    """Validate the model."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    # Per-class accuracy
    class_correct = {}
    class_total = {}

    if class_names:
        for name in class_names:
            class_correct[name] = 0
            class_total[name] = 0

    pbar = tqdm(dataloader, desc=f'Epoch {epoch} [Val]')

    with torch.no_grad():
        for batch_idx, (inputs, labels) in enumerate(pbar):
            inputs, labels = inputs.to(device), labels.to(device)

            # Forward pass
            outputs = model(inputs)
            loss = criterion(outputs, labels)

            # Statistics
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            # Per-class accuracy
            if class_names:
                for i in range(labels.size(0)):
                    label = labels[i].item()
                    pred = predicted[i].item()
                    class_name = class_names[label]
                    class_total[class_name] += 1
                    if label == pred:
                        class_correct[class_name] += 1

            # Update progress bar
            pbar.set_postfix({
                'loss': running_loss / (batch_idx + 1),
                'acc': 100. * correct / total
            })

    epoch_loss = running_loss / len(dataloader)
    epoch_acc = 100. * correct / total

    # Log per-class accuracy
    if writer is not None and class_names:
        for class_name in class_names:
            if class_total[class_name] > 0:
                class_acc = 100. * class_correct[class_name] / class_total[class_name]
                writer.add_scalar(f'val/class_acc/{class_name}', class_acc, epoch)

    return epoch_loss, epoch_acc, class_correct, class_total


def save_checkpoint(model, optimizer, epoch, best_acc, save_dir, is_best=False):
    """Save model checkpoint."""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'best_acc': best_acc,
    }

    # Save last checkpoint
    last_path = save_dir / 'last.pth'
    torch.save(checkpoint, last_path)

    # Save best checkpoint
    if is_best:
        best_path = save_dir / 'best.pth'
        torch.save(checkpoint, best_path)
        print(f"Saved best model with accuracy: {best_acc:.2f}%")


def load_checkpoint(checkpoint_path, model, optimizer=None):
    """Load model checkpoint."""
    checkpoint = torch.load(checkpoint_path)
    model.load_state_dict(checkpoint['model_state_dict'])

    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

    epoch = checkpoint['epoch']
    best_acc = checkpoint['best_acc']

    return epoch, best_acc


def main():
    parser = argparse.ArgumentParser(description='Train EfficientNet for traffic sign classification')

    # Data parameters
    parser.add_argument('--data-root', type=str, default='/data/datasets/mtsd_patches_128',
                        help='Root directory of patch dataset')
    parser.add_argument('--image-size', type=int, default=128,
                        help='Input image size (default: 128)')

    # Model parameters
    parser.add_argument('--model', type=str, default='efficientnet_b0',
                        choices=['efficientnet_b0', 'efficientnet_b1', 'efficientnet_b2'],
                        help='EfficientNet model variant')
    parser.add_argument('--pretrained', action='store_true', default=True,
                        help='Use ImageNet pretrained weights')
    parser.add_argument('--no-pretrained', action='store_false', dest='pretrained',
                        help='Train from scratch')

    # Training parameters
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of training epochs (default: 50)')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Batch size (default: 32)')
    parser.add_argument('--lr', type=float, default=0.001,
                        help='Learning rate (default: 0.001)')
    parser.add_argument('--weight-decay', type=float, default=1e-4,
                        help='Weight decay (default: 1e-4)')
    parser.add_argument('--scheduler', type=str, default='cosine',
                        choices=['step', 'cosine', 'plateau'],
                        help='Learning rate scheduler')

    # Class weighting
    parser.add_argument('--use-class-weights', action='store_true', default=True,
                        help='Use class weights in loss function')
    parser.add_argument('--no-class-weights', action='store_false', dest='use_class_weights',
                        help='Do not use class weights')

    # Checkpointing
    parser.add_argument('--resume', type=str, default=None,
                        help='Resume from checkpoint')
    parser.add_argument('--output-dir', type=str, default='experiments',
                        help='Output directory for checkpoints and logs')

    # Other
    parser.add_argument('--num-workers', type=int, default=4,
                        help='Number of data loading workers')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')

    args = parser.parse_args()

    # Set random seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Create output directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    exp_name = f"{args.model}_{timestamp}"
    output_dir = Path(args.output_dir) / exp_name
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save arguments
    with open(output_dir / 'config.json', 'w') as f:
        json.dump(vars(args), f, indent=2)

    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load datasets
    print("\nLoading datasets...")
    data_root = Path(args.data_root)
    train_dataset = TrafficSignDataset(
        data_root / 'train',
        transform=get_transforms('train', args.image_size)
    )
    val_dataset = TrafficSignDataset(
        data_root / 'val',
        transform=get_transforms('val', args.image_size)
    )

    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")
    print(f"Number of classes: {len(train_dataset.classes)}")
    print(f"Classes: {train_dataset.classes}")

    # Load class weights
    class_weights = None
    if args.use_class_weights:
        weights_file = data_root / 'class_weights.json'
        class_weights = load_class_weights(weights_file, train_dataset.class_to_idx)
        if class_weights is not None:
            class_weights = class_weights.to(device)
            print(f"\nUsing class weights")

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )

    # Create model
    print(f"\nCreating model: {args.model}")
    num_classes = len(train_dataset.classes)
    model = create_model(num_classes, args.model, args.pretrained)
    model = model.to(device)

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # Learning rate scheduler
    if args.scheduler == 'step':
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.1)
    elif args.scheduler == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    elif args.scheduler == 'plateau':
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max',
                                                          factor=0.5, patience=5)

    # Tensorboard
    writer = SummaryWriter(output_dir / 'logs')

    # Resume from checkpoint
    start_epoch = 0
    best_acc = 0.0
    if args.resume:
        print(f"\nResuming from {args.resume}")
        start_epoch, best_acc = load_checkpoint(args.resume, model, optimizer)
        print(f"Resuming from epoch {start_epoch}, best acc: {best_acc:.2f}%")

    # Training loop
    print("\nStarting training...")
    print("="*80)

    for epoch in range(start_epoch, args.epochs):
        # Train
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device, epoch, writer
        )

        # Validate
        val_loss, val_acc, class_correct, class_total = validate(
            model, val_loader, criterion, device, epoch, writer,
            train_dataset.classes
        )

        # Update learning rate
        if args.scheduler == 'plateau':
            scheduler.step(val_acc)
        else:
            scheduler.step()

        # Log to tensorboard
        writer.add_scalar('train/epoch_loss', train_loss, epoch)
        writer.add_scalar('train/epoch_acc', train_acc, epoch)
        writer.add_scalar('val/epoch_loss', val_loss, epoch)
        writer.add_scalar('val/epoch_acc', val_acc, epoch)
        writer.add_scalar('learning_rate', optimizer.param_groups[0]['lr'], epoch)

        # Print epoch summary
        print(f"\nEpoch {epoch}/{args.epochs-1}")
        print(f"  Train - Loss: {train_loss:.4f}, Acc: {train_acc:.2f}%")
        print(f"  Val   - Loss: {val_loss:.4f}, Acc: {val_acc:.2f}%")
        print(f"  LR: {optimizer.param_groups[0]['lr']:.6f}")

        # Print per-class accuracy for rare classes
        print("\n  Per-class accuracy (rare classes):")
        rare_classes = ['detour', 'no_straight', 'no_right_turn', 'roadwork']
        for class_name in rare_classes:
            if class_name in class_total and class_total[class_name] > 0:
                class_acc = 100. * class_correct[class_name] / class_total[class_name]
                print(f"    {class_name:20s}: {class_acc:5.1f}% ({class_correct[class_name]}/{class_total[class_name]})")

        # Save checkpoint
        is_best = val_acc > best_acc
        if is_best:
            best_acc = val_acc

        save_checkpoint(model, optimizer, epoch, best_acc, output_dir, is_best)

        print("="*80)

    # Close tensorboard writer
    writer.close()

    print(f"\nTraining complete!")
    print(f"Best validation accuracy: {best_acc:.2f}%")
    print(f"Checkpoints saved to: {output_dir}")


if __name__ == '__main__':
    main()
