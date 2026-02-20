"""
Batch inference script for processing multiple images
Useful for evaluating model on test set or processing production data
"""
import os
import argparse
import torch
import pandas as pd
from tqdm import tqdm
from inference import load_model, predict_image


def batch_inference(images_dir, model_path, output_file, threshold=0.5, device=None):
    """
    Run inference on all images in a directory
    
    Args:
        images_dir: Directory containing images
        model_path: Path to trained model
        output_file: CSV file to save results
        threshold: Classification threshold
        device: Device to use (auto-detected if None)
    """
    # Set device
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")
    
    # Load model
    model, attr_columns = load_model(model_path, device)
    
    # Get all image files
    valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
    image_files = [
        f for f in os.listdir(images_dir) 
        if os.path.splitext(f.lower())[1] in valid_extensions
    ]
    
    if not image_files:
        print(f"No image files found in {images_dir}")
        return
    
    print(f"Found {len(image_files)} images")
    print(f"Processing with threshold: {threshold}\n")
    
    # Prepare results storage
    results = []
    
    # Process each image
    for img_file in tqdm(image_files, desc='Processing images'):
        img_path = os.path.join(images_dir, img_file)
        
        try:
            # Predict
            present_attrs, all_preds = predict_image(
                img_path, model, attr_columns, device, threshold
            )
            
            # Store results
            result = {'Image Name': img_file}
            
            # Add binary predictions (0 or 1)
            for attr, prob in all_preds.items():
                result[attr] = 1 if prob >= threshold else 0
            
            # Add probabilities
            for attr, prob in all_preds.items():
                result[f'{attr}_prob'] = prob
            
            results.append(result)
            
        except Exception as e:
            print(f"\nError processing {img_file}: {str(e)}")
            continue
    
    # Convert to DataFrame and save
    df = pd.DataFrame(results)
    df.to_csv(output_file, index=False)
    
    print(f"\n✓ Results saved to {output_file}")
    print(f"Processed {len(results)} images successfully")
    
    # Print summary statistics
    print("\n=== Summary Statistics ===")
    for attr in attr_columns:
        if attr in df.columns:
            count = df[attr].sum()
            percentage = (count / len(df)) * 100
            print(f"{attr}: {count}/{len(df)} ({percentage:.1f}%)")


def compare_with_labels(predictions_file, labels_file):
    """
    Compare predictions with ground truth labels
    
    Args:
        predictions_file: CSV file with predictions
        labels_file: Ground truth labels file
    """
    # Load predictions and labels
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
    
    # Merge on image name
    merged = pd.merge(
        preds_df, labels_df, 
        on='Image Name', 
        suffixes=('_pred', '_true')
    )
    
    # Get attribute columns (exclude Image Name and probability columns)
    attr_columns = [col for col in preds_df.columns 
                   if col != 'Image Name' and not col.endswith('_prob')]
    
    print("\n=== Comparison with Ground Truth ===")
    print(f"Total images: {len(merged)}\n")
    
    for attr in attr_columns:
        pred_col = f"{attr}"
        true_col = f"{attr}_true"
        
        if true_col not in merged.columns:
            continue
        
        # Filter out NA values
        valid_mask = merged[true_col].notna()
        valid_data = merged[valid_mask]
        
        if len(valid_data) == 0:
            continue
        
        # Calculate accuracy
        correct = (valid_data[pred_col] == valid_data[true_col]).sum()
        total = len(valid_data)
        accuracy = (correct / total) * 100
        
        # Count true positives, false positives, etc.
        tp = ((valid_data[pred_col] == 1) & (valid_data[true_col] == 1)).sum()
        fp = ((valid_data[pred_col] == 1) & (valid_data[true_col] == 0)).sum()
        tn = ((valid_data[pred_col] == 0) & (valid_data[true_col] == 0)).sum()
        fn = ((valid_data[pred_col] == 0) & (valid_data[true_col] == 1)).sum()
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        print(f"{attr}:")
        print(f"  Accuracy: {accuracy:.2f}% ({correct}/{total})")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall: {recall:.4f}")
        print(f"  F1-Score: {f1:.4f}")
        print(f"  TP: {tp}, FP: {fp}, TN: {tn}, FN: {fn}\n")


def main(args):
    # Run batch inference
    batch_inference(
        images_dir=args.images_dir,
        model_path=args.model_path,
        output_file=args.output_file,
        threshold=args.threshold
    )
    
    # Compare with ground truth if provided
    if args.labels_file:
        compare_with_labels(args.output_file, args.labels_file)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Batch inference for multiple images')
    
    parser.add_argument('--images_dir', type=str, required=True,
                       help='Directory containing images')
    parser.add_argument('--model_path', type=str, default='best_model.pth',
                       help='Path to trained model')
    parser.add_argument('--output_file', type=str, default='predictions.csv',
                       help='Output CSV file for predictions')
    parser.add_argument('--threshold', type=float, default=0.5,
                       help='Classification threshold')
    parser.add_argument('--labels_file', type=str, default=None,
                       help='Optional: Ground truth labels for comparison')
    
    args = parser.parse_args()
    main(args)
