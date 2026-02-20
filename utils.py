"""
Utility functions for model evaluation and analysis
"""
import torch
import numpy as np
from sklearn.metrics import precision_recall_fscore_support, hamming_loss, accuracy_score
from tqdm import tqdm


def evaluate_model(model, dataloader, device, threshold=0.5):
    """
    Evaluate model performance on a dataset
    
    Args:
        model: Trained model
        dataloader: DataLoader for evaluation
        device: Device to use
        threshold: Classification threshold
    
    Returns:
        Dictionary containing various metrics
    """
    model.eval()
    
    all_predictions = []
    all_labels = []
    all_masks = []
    
    with torch.no_grad():
        for images, labels, masks, _ in tqdm(dataloader, desc='Evaluating'):
            images = images.to(device)
            
            # Get predictions
            outputs = model(images)
            probs = torch.sigmoid(outputs)
            preds = (probs >= threshold).float()
            
            all_predictions.append(preds.cpu())
            all_labels.append(labels)
            all_masks.append(masks)
    
    # Concatenate all batches
    all_predictions = torch.cat(all_predictions, dim=0).numpy()
    all_labels = torch.cat(all_labels, dim=0).numpy()
    all_masks = torch.cat(all_masks, dim=0).numpy()
    
    # Calculate metrics
    metrics = {}
    
    # Overall metrics
    # Only consider valid (non-NA) labels
    valid_mask = all_masks.astype(bool)
    valid_preds = all_predictions[valid_mask]
    valid_labels = all_labels[valid_mask]
    
    metrics['hamming_loss'] = hamming_loss(valid_labels, valid_preds)
    
    # Subset accuracy (all labels must be correct)
    subset_accuracy = accuracy_score(all_labels, all_predictions)
    metrics['subset_accuracy'] = subset_accuracy
    
    # Per-class metrics
    num_classes = all_labels.shape[1]
    per_class_metrics = []
    
    for i in range(num_classes):
        class_mask = all_masks[:, i].astype(bool)
        if class_mask.sum() > 0:  # If there are valid labels for this class
            class_preds = all_predictions[class_mask, i]
            class_labels = all_labels[class_mask, i]
            
            precision, recall, f1, support = precision_recall_fscore_support(
                class_labels, class_preds, average='binary', zero_division=0
            )
            
            per_class_metrics.append({
                'class': i,
                'precision': precision,
                'recall': recall,
                'f1': f1,
                'support': support
            })
    
    metrics['per_class'] = per_class_metrics
    
    # Calculate micro and macro averages
    all_precisions = [m['precision'] for m in per_class_metrics]
    all_recalls = [m['recall'] for m in per_class_metrics]
    all_f1s = [m['f1'] for m in per_class_metrics]
    
    metrics['macro_precision'] = np.mean(all_precisions)
    metrics['macro_recall'] = np.mean(all_recalls)
    metrics['macro_f1'] = np.mean(all_f1s)
    
    return metrics


def print_evaluation_results(metrics, attr_names=None):
    """
    Print evaluation metrics in a readable format
    
    Args:
        metrics: Dictionary of metrics from evaluate_model
        attr_names: List of attribute names
    """
    print("\n" + "="*60)
    print("EVALUATION RESULTS")
    print("="*60)
    
    print(f"\nOverall Metrics:")
    print(f"  Hamming Loss: {metrics['hamming_loss']:.4f}")
    print(f"  Subset Accuracy: {metrics['subset_accuracy']:.4f}")
    print(f"  Macro Precision: {metrics['macro_precision']:.4f}")
    print(f"  Macro Recall: {metrics['macro_recall']:.4f}")
    print(f"  Macro F1-Score: {metrics['macro_f1']:.4f}")
    
    print(f"\nPer-Class Metrics:")
    print(f"{'Attribute':<15} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'Support':<10}")
    print("-" * 60)
    
    for m in metrics['per_class']:
        class_idx = m['class']
        if attr_names:
            name = attr_names[class_idx]
        else:
            name = f"Class {class_idx}"
        
        print(f"{name:<15} {m['precision']:<12.4f} {m['recall']:<12.4f} "
              f"{m['f1']:<12.4f} {m['support']:<10}")
    
    print("="*60 + "\n")


def find_optimal_threshold(model, dataloader, device, attr_names=None):
    """
    Find optimal threshold for each attribute by maximizing F1-score
    
    Args:
        model: Trained model
        dataloader: Validation dataloader
        device: Device to use
        attr_names: List of attribute names
    
    Returns:
        Dictionary of optimal thresholds per attribute
    """
    model.eval()
    
    all_probs = []
    all_labels = []
    all_masks = []
    
    with torch.no_grad():
        for images, labels, masks, _ in tqdm(dataloader, desc='Computing probabilities'):
            images = images.to(device)
            outputs = model(images)
            probs = torch.sigmoid(outputs)
            
            all_probs.append(probs.cpu())
            all_labels.append(labels)
            all_masks.append(masks)
    
    all_probs = torch.cat(all_probs, dim=0).numpy()
    all_labels = torch.cat(all_labels, dim=0).numpy()
    all_masks = torch.cat(all_masks, dim=0).numpy()
    
    num_classes = all_labels.shape[1]
    optimal_thresholds = {}
    
    print("\n" + "="*60)
    print("FINDING OPTIMAL THRESHOLDS")
    print("="*60 + "\n")
    
    for i in range(num_classes):
        attr_name = attr_names[i] if attr_names else f"Attr{i}"
        
        # Get valid samples for this attribute
        class_mask = all_masks[:, i].astype(bool)
        if class_mask.sum() == 0:
            optimal_thresholds[attr_name] = 0.5
            continue
        
        class_probs = all_probs[class_mask, i]
        class_labels = all_labels[class_mask, i]
        
        # Try different thresholds
        best_f1 = 0
        best_threshold = 0.5
        
        for threshold in np.arange(0.1, 0.9, 0.05):
            preds = (class_probs >= threshold).astype(int)
            _, _, f1, _ = precision_recall_fscore_support(
                class_labels, preds, average='binary', zero_division=0
            )
            
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = threshold
        
        optimal_thresholds[attr_name] = best_threshold
        print(f"{attr_name}: {best_threshold:.2f} (F1={best_f1:.4f})")
    
    print("\n" + "="*60 + "\n")
    
    return optimal_thresholds


if __name__ == '__main__':
    print("This is a utility module. Import it in other scripts.")
    print("\nExample usage:")
    print("  from utils import evaluate_model, print_evaluation_results")
    print("  metrics = evaluate_model(model, val_loader, device)")
    print("  print_evaluation_results(metrics, attr_names)")
