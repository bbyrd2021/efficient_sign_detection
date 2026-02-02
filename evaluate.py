#!/usr/bin/env python3
"""
Evaluate trained EfficientNet classifier on validation set.

This script loads a trained model and evaluates it on the validation set,
providing detailed per-class metrics and confusion matrix.
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report


def get_transforms(image_size=128):
    """Get validation transforms."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])


def load_model(checkpoint_path, num_classes, model_name='efficientnet_b0'):
    """Load trained model from checkpoint."""
    from train import create_model

    model = create_model(num_classes, model_name, pretrained=False)
    checkpoint = torch.load(checkpoint_path)
    model.load_state_dict(checkpoint['model_state_dict'])

    return model, checkpoint.get('epoch', -1), checkpoint.get('best_acc', 0.0)


def evaluate_model(model, dataloader, device, class_names):
    """
    Evaluate model and return predictions and labels.

    Returns:
        all_preds: list of predictions
        all_labels: list of true labels
        all_probs: list of prediction probabilities
    """
    model.eval()

    all_preds = []
    all_labels = []
    all_probs = []

    with torch.no_grad():
        for inputs, labels in tqdm(dataloader, desc='Evaluating'):
            inputs, labels = inputs.to(device), labels.to(device)

            outputs = model(inputs)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = outputs.max(1)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    return np.array(all_preds), np.array(all_labels), np.array(all_probs)


def plot_confusion_matrix(cm, class_names, save_path):
    """Plot and save confusion matrix."""
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Saved confusion matrix to: {save_path}")
    plt.close()


def plot_per_class_accuracy(class_report, save_path):
    """Plot per-class accuracy bar chart."""
    # Extract per-class metrics
    classes = []
    precisions = []
    recalls = []
    f1_scores = []

    for class_name, metrics in class_report.items():
        if class_name not in ['accuracy', 'macro avg', 'weighted avg']:
            classes.append(class_name)
            precisions.append(metrics['precision'])
            recalls.append(metrics['recall'])
            f1_scores.append(metrics['f1-score'])

    # Sort by f1-score
    sorted_indices = np.argsort(f1_scores)
    classes = [classes[i] for i in sorted_indices]
    precisions = [precisions[i] for i in sorted_indices]
    recalls = [recalls[i] for i in sorted_indices]
    f1_scores = [f1_scores[i] for i in sorted_indices]

    # Plot
    fig, ax = plt.subplots(figsize=(12, 8))
    x = np.arange(len(classes))
    width = 0.25

    ax.barh(x - width, precisions, width, label='Precision', alpha=0.8)
    ax.barh(x, recalls, width, label='Recall', alpha=0.8)
    ax.barh(x + width, f1_scores, width, label='F1-Score', alpha=0.8)

    ax.set_xlabel('Score')
    ax.set_ylabel('Class')
    ax.set_title('Per-Class Performance Metrics')
    ax.set_yticks(x)
    ax.set_yticklabels(classes)
    ax.legend()
    ax.grid(axis='x', alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Saved per-class metrics to: {save_path}")
    plt.close()


def save_misclassified_samples(preds, labels, probs, class_names, save_path, top_k=50):
    """Save information about top-k most confidently misclassified samples."""
    misclassified = []

    for i, (pred, label, prob) in enumerate(zip(preds, labels, probs)):
        if pred != label:
            confidence = prob[pred]
            misclassified.append({
                'sample_idx': i,
                'true_label': class_names[label],
                'pred_label': class_names[pred],
                'confidence': float(confidence),
                'true_prob': float(prob[label])
            })

    # Sort by confidence (most confident mistakes first)
    misclassified.sort(key=lambda x: x['confidence'], reverse=True)

    # Save top-k
    with open(save_path, 'w') as f:
        json.dump(misclassified[:top_k], f, indent=2)

    print(f"Saved top-{min(top_k, len(misclassified))} misclassifications to: {save_path}")


def main():
    parser = argparse.ArgumentParser(description='Evaluate EfficientNet traffic sign classifier')

    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--data-root', type=str, default='/data/datasets/mtsd_patches_128',
                        help='Root directory of patch dataset')
    parser.add_argument('--image-size', type=int, default=128,
                        help='Input image size')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Batch size')
    parser.add_argument('--model', type=str, default='efficientnet_b0',
                        choices=['efficientnet_b0', 'efficientnet_b1', 'efficientnet_b2'],
                        help='EfficientNet model variant')
    parser.add_argument('--output-dir', type=str, default=None,
                        help='Output directory for evaluation results (default: same as checkpoint dir)')
    parser.add_argument('--num-workers', type=int, default=4,
                        help='Number of data loading workers')

    args = parser.parse_args()

    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load validation dataset
    print("\nLoading validation dataset...")
    data_root = Path(args.data_root)
    val_dataset = ImageFolder(
        data_root / 'val',
        transform=get_transforms(args.image_size)
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True
    )

    print(f"Validation samples: {len(val_dataset)}")
    print(f"Number of classes: {len(val_dataset.classes)}")

    # Get class names
    class_names = val_dataset.classes
    idx_to_class = {v: k for k, v in val_dataset.class_to_idx.items()}

    # Load model
    print(f"\nLoading model from: {args.checkpoint}")
    model, epoch, best_acc = load_model(args.checkpoint, len(class_names), args.model)
    model = model.to(device)
    print(f"Model trained for {epoch+1} epochs, best acc: {best_acc:.2f}%")

    # Evaluate
    print("\nEvaluating...")
    preds, labels, probs = evaluate_model(model, val_loader, device, class_names)

    # Calculate metrics
    accuracy = 100. * np.sum(preds == labels) / len(labels)
    print(f"\nOverall Accuracy: {accuracy:.2f}%")

    # Classification report
    class_report = classification_report(
        labels, preds,
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    print("\nPer-Class Performance:")
    print("-" * 70)
    print(f"{'Class':<25} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'Support':>10}")
    print("-" * 70)

    for class_name in class_names:
        metrics = class_report[class_name]
        print(f"{class_name:<25} {metrics['precision']:>10.3f} {metrics['recall']:>10.3f} "
              f"{metrics['f1-score']:>10.3f} {int(metrics['support']):>10}")

    print("-" * 70)
    print(f"{'Macro Avg':<25} {class_report['macro avg']['precision']:>10.3f} "
          f"{class_report['macro avg']['recall']:>10.3f} "
          f"{class_report['macro avg']['f1-score']:>10.3f}")
    print(f"{'Weighted Avg':<25} {class_report['weighted avg']['precision']:>10.3f} "
          f"{class_report['weighted avg']['recall']:>10.3f} "
          f"{class_report['weighted avg']['f1-score']:>10.3f}")

    # Setup output directory
    if args.output_dir is None:
        output_dir = Path(args.checkpoint).parent
    else:
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

    # Save results
    results_file = output_dir / 'evaluation_results.json'
    with open(results_file, 'w') as f:
        json.dump({
            'checkpoint': str(args.checkpoint),
            'overall_accuracy': float(accuracy),
            'classification_report': class_report,
            'num_samples': len(labels)
        }, f, indent=2)
    print(f"\nSaved results to: {results_file}")

    # Plot confusion matrix
    cm = confusion_matrix(labels, preds)
    plot_confusion_matrix(cm, class_names, output_dir / 'confusion_matrix.png')

    # Plot per-class metrics
    plot_per_class_accuracy(class_report, output_dir / 'per_class_metrics.png')

    # Save misclassified samples
    save_misclassified_samples(preds, labels, probs, class_names,
                               output_dir / 'misclassified_samples.json', top_k=100)

    print("\nEvaluation complete!")


if __name__ == '__main__':
    main()
