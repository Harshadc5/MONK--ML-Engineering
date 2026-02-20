"""
Visualization script for model predictions
Creates annotated images showing predicted attributes
"""
import os
import argparse
import torch
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
from inference import load_model, predict_image


def visualize_prediction(image_path, model_path, output_path=None, threshold=0.5, device=None):
    """
    Visualize predictions on an image
    
    Args:
        image_path: Path to input image
        model_path: Path to trained model
        output_path: Path to save visualization (None to display)
        threshold: Classification threshold
        device: Device to use
    """
    # Set device
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load model
    model, attr_columns = load_model(model_path, device)
    
    # Get predictions
    present_attrs, all_preds = predict_image(
        image_path, model, attr_columns, device, threshold
    )
    
    # Load original image
    img = Image.open(image_path).convert('RGB')
    
    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    ax.imshow(img)
    ax.axis('off')
    
    # Create text for predictions
    text_lines = [f"Image: {os.path.basename(image_path)}", ""]
    
    for attr in attr_columns:
        prob = all_preds[attr]
        if prob >= threshold:
            status = "✓ PRESENT"
            color = 'green'
        else:
            status = "✗ Absent"
            color = 'red'
        
        text_lines.append(f"{attr}: {prob:.3f} {status}")
    
    # Add text box
    text = '\n'.join(text_lines)
    props = dict(boxstyle='round', facecolor='white', alpha=0.8)
    ax.text(0.02, 0.98, text, transform=ax.transAxes, fontsize=11,
            verticalalignment='top', bbox=props, family='monospace')
    
    plt.tight_layout()
    
    # Save or display
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Visualization saved to {output_path}")
    else:
        plt.show()
    
    plt.close()


def visualize_batch(images_dir, model_path, output_dir, num_images=9, threshold=0.5, device=None):
    """
    Visualize predictions for multiple images in a grid
    
    Args:
        images_dir: Directory containing images
        model_path: Path to trained model
        output_dir: Directory to save visualizations
        num_images: Number of images to visualize
        threshold: Classification threshold
        device: Device to use
    """
    # Set device
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load model
    model, attr_columns = load_model(model_path, device)
    
    # Get image files
    valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
    image_files = [
        os.path.join(images_dir, f) 
        for f in os.listdir(images_dir) 
        if os.path.splitext(f.lower())[1] in valid_extensions
    ][:num_images]
    
    if not image_files:
        print(f"No images found in {images_dir}")
        return
    
    # Create grid
    n_rows = int(num_images ** 0.5)
    n_cols = (num_images + n_rows - 1) // n_rows
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4*n_cols, 4*n_rows))
    if num_images == 1:
        axes = [axes]
    else:
        axes = axes.flatten()
    
    # Process each image
    for idx, img_path in enumerate(image_files):
        ax = axes[idx]
        
        # Get predictions
        present_attrs, all_preds = predict_image(
            img_path, model, attr_columns, device, threshold
        )
        
        # Load and display image
        img = Image.open(img_path).convert('RGB')
        ax.imshow(img)
        ax.axis('off')
        
        # Create title with predictions
        title_lines = [os.path.basename(img_path)]
        for attr in attr_columns:
            prob = all_preds[attr]
            if prob >= threshold:
                title_lines.append(f"{attr}: {prob:.2f} ✓")
        
        title = '\n'.join(title_lines)
        ax.set_title(title, fontsize=9, pad=10)
    
    # Hide extra subplots
    for idx in range(len(image_files), len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, 'batch_visualization.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Batch visualization saved to {output_path}")
    
    plt.close()


def create_confusion_visualization(predictions_file, labels_file, output_path='confusion_viz.png'):
    """
    Create visual representation of predictions vs ground truth
    
    Args:
        predictions_file: CSV file with predictions
        labels_file: Ground truth labels file
        output_path: Path to save visualization
    """
    import pandas as pd
    import numpy as np
    
    # Load data
    preds_df = pd.read_csv(predictions_file)
    
    # Load labels with proper parsing
    try:
        labels_df = pd.read_csv(labels_file, sep='\t', engine='python', na_values=['NA', 'na', 'N/A'])
        if 'Image Name' not in labels_df.columns:
            raise ValueError("No header")
    except:
        labels_df = pd.read_csv(labels_file, sep=r'\s+', header=None, engine='python', na_values=['NA', 'na', 'N/A'])
        num_cols = len(labels_df.columns)
        labels_df.columns = ['Image Name'] + [f'Attr{i}' for i in range(1, num_cols)]
    
    # Merge
    merged = pd.merge(preds_df, labels_df, on='Image Name', suffixes=('_pred', '_true'))
    
    # Get attribute columns
    attr_columns = [col for col in preds_df.columns 
                   if col != 'Image Name' and not col.endswith('_prob')]
    
    # Create confusion matrices for each attribute
    n_attrs = len(attr_columns)
    fig, axes = plt.subplots(1, n_attrs, figsize=(4*n_attrs, 4))
    if n_attrs == 1:
        axes = [axes]
    
    for idx, attr in enumerate(attr_columns):
        ax = axes[idx]
        
        pred_col = f"{attr}"
        true_col = f"{attr}_true"
        
        # Filter valid values
        valid_mask = merged[true_col].notna()
        valid_data = merged[valid_mask]
        
        # Create confusion matrix
        confusion = np.zeros((2, 2))
        confusion[0, 0] = ((valid_data[pred_col] == 0) & (valid_data[true_col] == 0)).sum()  # TN
        confusion[0, 1] = ((valid_data[pred_col] == 1) & (valid_data[true_col] == 0)).sum()  # FP
        confusion[1, 0] = ((valid_data[pred_col] == 0) & (valid_data[true_col] == 1)).sum()  # FN
        confusion[1, 1] = ((valid_data[pred_col] == 1) & (valid_data[true_col] == 1)).sum()  # TP
        
        # Plot
        im = ax.imshow(confusion, cmap='Blues')
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(['Pred: 0', 'Pred: 1'])
        ax.set_yticklabels(['True: 0', 'True: 1'])
        ax.set_title(attr)
        
        # Add text annotations
        for i in range(2):
            for j in range(2):
                text = ax.text(j, i, int(confusion[i, j]),
                             ha="center", va="center", color="black", fontsize=14)
        
        plt.colorbar(im, ax=ax)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"Confusion visualization saved to {output_path}")
    plt.close()


def main(args):
    if args.mode == 'single':
        visualize_prediction(
            image_path=args.image_path,
            model_path=args.model_path,
            output_path=args.output_path,
            threshold=args.threshold
        )
    
    elif args.mode == 'batch':
        visualize_batch(
            images_dir=args.images_dir,
            model_path=args.model_path,
            output_dir=args.output_dir,
            num_images=args.num_images,
            threshold=args.threshold
        )
    
    elif args.mode == 'confusion':
        if not args.predictions_file or not args.labels_file:
            print("--predictions_file and --labels_file required for confusion mode")
            return
        
        create_confusion_visualization(
            predictions_file=args.predictions_file,
            labels_file=args.labels_file,
            output_path=args.output_path
        )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Visualize model predictions')
    
    parser.add_argument('--mode', type=str, choices=['single', 'batch', 'confusion'],
                       required=True, help='Visualization mode')
    
    # Single image mode
    parser.add_argument('--image_path', type=str,
                       help='Path to input image (for single mode)')
    parser.add_argument('--output_path', type=str,
                       help='Path to save visualization')
    
    # Batch mode
    parser.add_argument('--images_dir', type=str,
                       help='Directory containing images (for batch mode)')
    parser.add_argument('--output_dir', type=str, default='visualizations',
                       help='Directory to save visualizations (for batch mode)')
    parser.add_argument('--num_images', type=int, default=9,
                       help='Number of images to visualize in batch mode')
    
    # Confusion mode
    parser.add_argument('--predictions_file', type=str,
                       help='CSV file with predictions (for confusion mode)')
    parser.add_argument('--labels_file', type=str,
                       help='Ground truth labels file (for confusion mode)')
    
    # Common arguments
    parser.add_argument('--model_path', type=str, default='best_model.pth',
                       help='Path to trained model')
    parser.add_argument('--threshold', type=float, default=0.5,
                       help='Classification threshold')
    
    args = parser.parse_args()
    main(args)
