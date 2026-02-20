"""
Inference script for multilabel image classification
Takes an image as input and prints the list of attributes present
"""
import argparse
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms


class MultilabelClassifier(nn.Module):
    """
    Multilabel classifier using transfer learning.
    Must match the architecture used in training.
    """
    
    def __init__(self, num_classes, pretrained=False):
        super(MultilabelClassifier, self).__init__()
        
        # Load ResNet50
        self.backbone = models.resnet50(pretrained=pretrained)
        
        # Replace final fully connected layer
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(num_features, num_classes)
    
    def forward(self, x):
        return self.backbone(x)


def get_inference_transform():
    """Get image transformation for inference"""
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])


def load_model(model_path, device):
    """
    Load trained model from checkpoint
    
    Args:
        model_path: Path to saved model checkpoint
        device: Device to load model on
    
    Returns:
        model: Loaded model
        attr_columns: List of attribute names
    """
    # Load checkpoint
    checkpoint = torch.load(model_path, map_location=device)
    
    # Get model parameters
    num_classes = checkpoint['num_classes']
    attr_columns = checkpoint['attr_columns']
    
    # Create model
    model = MultilabelClassifier(num_classes=num_classes, pretrained=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    print(f"Model loaded from {model_path}")
    print(f"Number of classes: {num_classes}")
    print(f"Attributes: {attr_columns}")
    
    return model, attr_columns


def predict_image(image_path, model, attr_columns, device, threshold=0.5):
    """
    Predict attributes for a single image
    
    Args:
        image_path: Path to input image
        model: Trained model
        attr_columns: List of attribute names
        device: Device for inference
        threshold: Classification threshold (default: 0.5)
    
    Returns:
        present_attributes: List of attributes present in the image
        all_predictions: Dictionary of all attributes with probabilities
    """
    # Load and preprocess image
    image = Image.open(image_path).convert('RGB')
    transform = get_inference_transform()
    image_tensor = transform(image).unsqueeze(0)  # Add batch dimension
    image_tensor = image_tensor.to(device)
    
    # Perform inference
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = torch.sigmoid(outputs).squeeze(0)  # Apply sigmoid and remove batch dim
    
    # Get predictions
    all_predictions = {}
    present_attributes = []
    
    for i, attr in enumerate(attr_columns):
        prob = probabilities[i].item()
        all_predictions[attr] = prob
        
        if prob >= threshold:
            present_attributes.append(attr)
    
    return present_attributes, all_predictions


def main(args):
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}\n")
    
    # Load model
    model, attr_columns = load_model(args.model_path, device)
    
    # Perform inference
    print(f"\n=== Running Inference ===")
    print(f"Image: {args.image_path}")
    print(f"Threshold: {args.threshold}\n")
    
    present_attributes, all_predictions = predict_image(
        args.image_path, 
        model, 
        attr_columns, 
        device, 
        args.threshold
    )
    
    # Print results
    print("=== Prediction Results ===")
    print("\nAll Attribute Probabilities:")
    for attr, prob in all_predictions.items():
        status = "✓ PRESENT" if prob >= args.threshold else "✗ Absent"
        print(f"  {attr}: {prob:.4f} {status}")
    
    print(f"\n=== Attributes Present (threshold >= {args.threshold}) ===")
    if present_attributes:
        for attr in present_attributes:
            print(f"  • {attr}")
    else:
        print("  (No attributes detected above threshold)")
    
    # Optionally save results to file
    if args.output_file:
        with open(args.output_file, 'w') as f:
            f.write(f"Image: {args.image_path}\n")
            f.write(f"Threshold: {args.threshold}\n\n")
            f.write("Attributes Present:\n")
            for attr in present_attributes:
                f.write(f"  {attr}\n")
            f.write("\nAll Predictions:\n")
            for attr, prob in all_predictions.items():
                f.write(f"  {attr}: {prob:.4f}\n")
        print(f"\nResults saved to {args.output_file}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Inference for multilabel classification')
    
    parser.add_argument('--image_path', type=str, required=True,
                       help='Path to input image')
    parser.add_argument('--model_path', type=str, default='best_model.pth',
                       help='Path to trained model checkpoint')
    parser.add_argument('--threshold', type=float, default=0.5,
                       help='Classification threshold (0-1)')
    parser.add_argument('--output_file', type=str, default=None,
                       help='Optional: Save results to text file')
    
    args = parser.parse_args()
    main(args)
