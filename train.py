"""
Training script for multilabel image classification
Handles NA values and class imbalance
Uses transfer learning with ImageNet pretrained weights
"""
import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import models
from tqdm import tqdm
import matplotlib.pyplot as plt

from dataset import MultilabelDataset, get_transforms, calculate_pos_weights


class MultilabelClassifier(nn.Module):
    """
    Multilabel classifier using transfer learning.
    Uses ResNet50 pretrained on ImageNet.
    """
    
    def __init__(self, num_classes, pretrained=True):
        super(MultilabelClassifier, self).__init__()
        
        # Load pretrained ResNet50
        self.backbone = models.resnet50(pretrained=pretrained)
        
        # Replace final fully connected layer
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(num_features, num_classes)
    
    def forward(self, x):
        return self.backbone(x)


class MaskedBCEWithLogitsLoss(nn.Module):
    """
    Binary Cross Entropy Loss that handles NA values using masks.
    Only computes loss for non-NA labels.
    """
    
    def __init__(self, pos_weight=None):
        super(MaskedBCEWithLogitsLoss, self).__init__()
        self.pos_weight = pos_weight
        self.bce_loss = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction='none')
    
    def forward(self, outputs, targets, masks):
        """
        Args:
            outputs: Model predictions (logits) [batch_size, num_classes]
            targets: Ground truth labels [batch_size, num_classes]
            masks: Binary mask (1 for valid, 0 for NA) [batch_size, num_classes]
        
        Returns:
            Masked loss value
        """
        # Compute loss for all elements
        loss = self.bce_loss(outputs, targets)
        
        # Apply mask to ignore NA values
        masked_loss = loss * masks
        
        # Average over valid (non-NA) elements
        num_valid = masks.sum()
        if num_valid > 0:
            return masked_loss.sum() / num_valid
        else:
            return masked_loss.sum()


def train_epoch(model, dataloader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    running_loss = 0.0
    
    pbar = tqdm(dataloader, desc='Training')
    for images, labels, masks, _ in pbar:
        images = images.to(device)
        labels = labels.to(device)
        masks = masks.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        outputs = model(images)
        
        # Compute loss with mask
        loss = criterion(outputs, labels, masks)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})
    
    return running_loss / len(dataloader)


def validate(model, dataloader, criterion, device):
    """Validate the model"""
    model.eval()
    running_loss = 0.0
    
    with torch.no_grad():
        for images, labels, masks, _ in tqdm(dataloader, desc='Validation'):
            images = images.to(device)
            labels = labels.to(device)
            masks = masks.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels, masks)
            
            running_loss += loss.item()
    
    return running_loss / len(dataloader)


def plot_loss_curve(train_losses, save_path='loss_curve.png'):
    """
    Plot training loss curve
    
    Args:
        train_losses: List of training losses per iteration
        save_path: Path to save the plot
    """
    plt.figure(figsize=(10, 6))
    iterations = list(range(1, len(train_losses) + 1))
    plt.plot(iterations, train_losses, 'b-', linewidth=2)
    plt.xlabel('iteration_number', fontsize=12)
    plt.ylabel('training_loss', fontsize=12)
    plt.title('Aimonk_multilabel_problem', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"Loss curve saved to {save_path}")
    plt.close()


def main(args):
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Calculate positive weights for class imbalance
    print("\n=== Calculating Class Weights ===")
    pos_weights = calculate_pos_weights(args.labels_file)
    pos_weights = pos_weights.to(device)
    
    # Create dataset
    print("\n=== Loading Dataset ===")
    full_dataset = MultilabelDataset(
        labels_file=args.labels_file,
        images_dir=args.images_dir,
        transform=get_transforms(is_training=True)
    )
    
    # Split into train and validation
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    
    # Update validation dataset transform
    val_dataset.dataset.transform = get_transforms(is_training=False)
    
    print(f"Train size: {train_size}, Validation size: {val_size}")
    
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
    print("\n=== Creating Model ===")
    num_classes = full_dataset.num_classes
    model = MultilabelClassifier(num_classes=num_classes, pretrained=True)
    model = model.to(device)
    print(f"Model created with {num_classes} output classes")
    
    # Loss function with class weights
    criterion = MaskedBCEWithLogitsLoss(pos_weight=pos_weights)
    
    # Optimizer
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3
    )
    
    # Training loop
    print("\n=== Starting Training ===")
    best_val_loss = float('inf')
    train_losses_per_iteration = []
    
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        
        # Train
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        train_losses_per_iteration.append(train_loss)
        
        # Validate
        val_loss = validate(model, val_loader, criterion, device)
        
        print(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
        
        # Learning rate scheduling
        old_lr = optimizer.param_groups[0]['lr']
        scheduler.step(val_loss)
        new_lr = optimizer.param_groups[0]['lr']
        if new_lr < old_lr:
            print(f"Learning rate reduced: {old_lr:.6f} → {new_lr:.6f}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
                'num_classes': num_classes,
                'attr_columns': full_dataset.attr_columns
            }, args.model_save_path)
            print(f"✓ Best model saved (val_loss: {val_loss:.4f})")
    
    # Plot loss curve
    print("\n=== Saving Loss Curve ===")
    plot_loss_curve(train_losses_per_iteration, args.loss_plot_path)
    
    print("\n=== Training Complete ===")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Model saved to: {args.model_save_path}")
    print(f"Loss plot saved to: {args.loss_plot_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train multilabel classification model')
    
    # Data arguments
    parser.add_argument('--labels_file', type=str, default='labels.txt',
                       help='Path to labels file')
    parser.add_argument('--images_dir', type=str, default='images',
                       help='Path to images directory')
    
    # Training arguments
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size for training')
    parser.add_argument('--epochs', type=int, default=20,
                       help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                       help='Weight decay for optimizer')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='Number of data loading workers')
    
    # Output arguments
    parser.add_argument('--model_save_path', type=str, default='best_model.pth',
                       help='Path to save the best model')
    parser.add_argument('--loss_plot_path', type=str, default='loss_curve.png',
                       help='Path to save loss plot')
    
    args = parser.parse_args()
    main(args)
