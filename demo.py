#!/usr/bin/env python3
"""
Demo script for traffic sign classification.

Usage:
    python demo.py                           # Use default sample image
    python demo.py --image path/to/sign.jpg  # Use custom image
"""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np


def get_transforms(image_size=128):
    """Get inference transforms."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])


def load_model(checkpoint_path, image_size=128):
    """Load trained model from checkpoint."""
    from train import create_model

    # Load checkpoint to get number of classes
    checkpoint = torch.load(checkpoint_path, map_location='cpu')

    # Infer number of classes from model state dict
    num_classes = checkpoint['model_state_dict']['classifier.1.bias'].shape[0]

    # Create model
    model = create_model(num_classes, 'efficientnet_b0', pretrained=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    return model, num_classes


def get_class_names(data_root):
    """Get class names from dataset directory."""
    from torchvision.datasets import ImageFolder

    train_dir = Path(data_root) / 'train'
    if train_dir.exists():
        dataset = ImageFolder(train_dir)
        return dataset.classes
    return None


def predict(model, image, transform, device='cpu'):
    """
    Run inference on a single image.

    Returns:
        predicted_class_idx: int
        confidence: float
        all_probs: numpy array of all class probabilities
    """
    # Preprocess
    img_tensor = transform(image).unsqueeze(0).to(device)

    # Inference
    with torch.no_grad():
        outputs = model(img_tensor)
        probs = F.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probs, 1)

    return predicted.item(), confidence.item(), probs.cpu().numpy()[0]


def visualize_prediction(image, predicted_class, confidence, class_names=None,
                        top_k_probs=None, save_path=None):
    """Visualize the prediction with the image."""
    fig = plt.figure(figsize=(12, 5))

    # Plot image
    ax1 = plt.subplot(1, 2, 1)
    ax1.imshow(image)
    ax1.axis('off')

    # Add prediction text
    class_name = class_names[predicted_class] if class_names else f"Class {predicted_class}"
    title = f"Prediction: {class_name.replace('_', ' ').title()}\nConfidence: {confidence*100:.2f}%"
    ax1.set_title(title, fontsize=14, fontweight='bold')

    # Plot top-k predictions if provided
    if top_k_probs is not None and class_names is not None:
        ax2 = plt.subplot(1, 2, 2)

        # Get top-k predictions
        k = min(5, len(class_names))
        top_k_indices = np.argsort(top_k_probs)[-k:][::-1]
        top_k_values = top_k_probs[top_k_indices]
        top_k_names = [class_names[i].replace('_', ' ').title() for i in top_k_indices]

        # Create horizontal bar chart
        colors = ['green' if i == predicted_class else 'skyblue'
                 for i in top_k_indices]
        y_pos = np.arange(k)

        ax2.barh(y_pos, top_k_values, color=colors)
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels(top_k_names)
        ax2.invert_yaxis()
        ax2.set_xlabel('Confidence')
        ax2.set_title('Top-5 Predictions')
        ax2.set_xlim(0, 1)

        # Add percentage labels
        for i, v in enumerate(top_k_values):
            ax2.text(v + 0.01, i, f'{v*100:.1f}%',
                    va='center', fontsize=10)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved visualization to: {save_path}")
    else:
        plt.show()

    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Traffic Sign Classification Demo')

    # Model parameters
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--data-root', type=str,
                       default='/data/datasets/mtsd_patches_128',
                       help='Path to dataset (to load class names)')

    # Input image
    parser.add_argument('--image', type=str,
                       default='samples/Shield-12-Your-Speed-53-1024x636.png',
                       help='Path to input image')

    # Output
    parser.add_argument('--save', type=str, default=None,
                       help='Path to save visualization (default: display only)')
    parser.add_argument('--no-viz', action='store_true',
                       help='Skip visualization (text output only)')

    # Device
    parser.add_argument('--device', type=str, default='cuda',
                       choices=['cuda', 'cpu'],
                       help='Device to run inference on')

    args = parser.parse_args()

    # Check if CUDA is available
    if args.device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        args.device = 'cpu'

    device = torch.device(args.device)
    print(f"Using device: {device}")

    # Check if image exists
    image_path = Path(args.image)
    if not image_path.exists():
        print(f"Error: Image not found: {image_path}")
        print(f"Please provide a valid image path or place the default sample at:")
        print(f"  {Path('samples/Shield-12-Your-Speed-53-1024x636.png').absolute()}")
        return

    # Load model
    print(f"\nLoading model from: {args.checkpoint}")
    model, num_classes = load_model(args.checkpoint)
    model = model.to(device)
    print(f"Model loaded with {num_classes} classes")

    # Load class names
    class_names = get_class_names(args.data_root)
    if class_names is None:
        print(f"Warning: Could not load class names from {args.data_root}")
        class_names = [f"Class_{i}" for i in range(num_classes)]

    # Load and preprocess image
    print(f"\nLoading image: {image_path}")
    image = Image.open(image_path).convert('RGB')
    print(f"Image size: {image.size}")

    transform = get_transforms(image_size=128)

    # Run inference
    print("\nRunning inference...")
    predicted_class, confidence, all_probs = predict(
        model, image, transform, device
    )

    # Print results
    print("\n" + "="*60)
    print("PREDICTION RESULTS")
    print("="*60)

    class_name = class_names[predicted_class].replace('_', ' ').title()
    print(f"\nPredicted Class: {class_name}")
    print(f"Confidence: {confidence*100:.2f}%")

    # Print top-5 predictions
    print("\nTop-5 Predictions:")
    print("-" * 50)
    top_5_indices = np.argsort(all_probs)[-5:][::-1]
    for i, idx in enumerate(top_5_indices, 1):
        class_name = class_names[idx].replace('_', ' ').title()
        prob = all_probs[idx]
        bar = '█' * int(prob * 40)
        print(f"{i}. {class_name:25s} {prob*100:5.2f}% {bar}")

    # Visualize
    if not args.no_viz:
        print("\nGenerating visualization...")
        save_path = args.save if args.save else None
        visualize_prediction(
            image, predicted_class, confidence,
            class_names, all_probs, save_path
        )
        if not save_path:
            print("(Close the plot window to exit)")

    print("\n" + "="*60)
    print("Demo complete!")
    print("="*60)


if __name__ == '__main__':
    main()
