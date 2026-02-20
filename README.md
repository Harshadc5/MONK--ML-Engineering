# Multilabel Image Classification - Aimonk Technical Test

A deep learning solution for multilabel image classification that handles missing labels (NA values) and class imbalance using transfer learning with PyTorch.

## Problem Statement

Given a set of images with 4 attributes where:
- Each image can have multiple attributes (multilabel classification)
- Labels: `1` (attribute present), `0` (attribute absent), `NA` (information not available)
- Dataset is imbalanced across different attributes
- Images are in `images/` folder, labels in `labels.txt`

## Solution Overview

### Key Features

1. **Transfer Learning**: Uses ResNet50 pretrained on ImageNet for feature extraction
2. **NA Value Handling**: Implements masked loss to exclude NA values from training
3. **Class Imbalance**: Uses weighted Binary Cross Entropy loss with class-specific weights
4. **Data Augmentation**: Applies random transformations to increase training data diversity
5. **Modular Design**: Separate files for dataset, training, and inference

## Project Structure

```
.
├── dataset.py           # Dataset loader with NA handling
├── train.py            # Training script with loss plotting
├── inference.py        # Inference script for single images
├── requirements.txt    # Python dependencies
├── README.md          # This file
├── best_model.pth     # Saved model weights (after training)
└── loss_curve.png     # Training loss plot (after training)
```

## Installation

```bash
pip install -r requirements.txt
```

**Requirements:**
- Python 3.8+
- PyTorch 2.0+
- CUDA (optional, for GPU acceleration)

## Usage

### 1. Training

Place your data in the following structure:
```
images/
  image_0.jpg
  image_1.jpg
  ...
labels.txt
```

Format of `labels.txt` (tab-separated):
```
Image Name    Attr1    Attr2    Attr3    Attr4
image_0.jpg   1        NA       0        1mobilenet
image_1.jpg   NA       0        0        0
...
```

Run training:
```bash
python train.py --labels_file labels.txt --images_dir images --epochs 20 --batch_size 32
```

**Training Arguments:**
- `--labels_file`: Path to labels file (default: `labels.txt`)
- `--images_dir`: Path to images directory (default: `images`)
- `--batch_size`: Batch size (default: 32)
- `--epochs`: Number of epochs (default: 20)
- `--lr`: Learning rate (default: 0.001)
- `--model_save_path`: Where to save model (default: `best_model.pth`)
- `--loss_plot_path`: Where to save loss curve (default: `loss_curve.png`)

**Outputs:**
- `best_model.pth`: Trained model with weights
- `loss_curve.png`: Loss curve plot with title "Aimonk_multilabel_problem"

### 2. Inference

Run inference on a single image:
```bash
python inference.py --image_path images/image_0.jpg --model_path best_model.pth
```

**Inference Arguments:**
- `--image_path`: Path to input image (required)
- `--model_path`: Path to trained model (default: `best_model.pth`)
- `--threshold`: Classification threshold 0-1 (default: 0.5)
- `--output_file`: Optional file to save results

**Output:**
```
=== Prediction Results ===

All Attribute Probabilities:
  Attr1: 0.8523 ✓ PRESENT
  Attr2: 0.2341 ✗ Absent
  Attr3: 0.1245 ✗ Absent
  Attr4: 0.9012 ✓ PRESENT

=== Attributes Present (threshold >= 0.5) ===
  • Attr1
  • Attr4
```

## Technical Approach

### 1. Handling NA Values

**Problem**: Some labels are marked as "NA" indicating missing information.

**Solution**: 
- Create a binary mask for each label (1 = valid, 0 = NA)
- Implement `MaskedBCEWithLogitsLoss` that only computes loss for valid labels
- During training, NA labels don't contribute to gradient updates
- This prevents the model from learning incorrect patterns from missing data

```python
# Example: If Attr2 is NA, its mask is 0
labels = [1, 0, 0, 1]  # Original labels (with NA replaced by 0)
masks  = [1, 0, 1, 1]  # Mask: 0 means NA, don't compute loss for this
```

### 2. Handling Class Imbalance

**Problem**: Dataset is skewed - some attributes appear much more frequently than others.

**Solution**:
- Calculate positive class weights: `weight = num_negative / num_positive`
- Apply weights in `BCEWithLogitsLoss` to give more importance to minority class
- This helps the model learn rare attributes better

**Example**:
```
Attr1: 90% positive → low weight (common class)
Attr2: 10% positive → high weight (rare class, needs more attention)
```

### 3. Transfer Learning Strategy

**Why ResNet50?**
- Pretrained on ImageNet (1.2M images, 1000 classes)
- Proven architecture for image classification
- Better than training from scratch with limited data
- Good balance between accuracy and computational cost

**Implementation**:
- Load ResNet50 with pretrained weights
- Replace final FC layer with custom layer (4 outputs for 4 attributes)
- Fine-tune entire network (all layers trainable)
- Use lower learning rate to preserve pretrained features

### 4. Data Augmentation

Applied during training to increase data diversity:
- Random crop and resize
- Random horizontal flip
- Random rotation (±15°)
- Color jittering (brightness, contrast, saturation)

This helps prevent overfitting and improves generalization.

### 5. Loss Function Design

```python
MaskedBCEWithLogitsLoss:
  1. Compute BCE loss for all labels
  2. Multiply by mask (zeros out NA values)
  3. Average only over valid (non-NA) labels
```

Benefits:
- Handles variable number of valid labels per image
- Combines logit computation and sigmoid in one stable operation
- Integrates class weights for imbalance

## Additional Techniques & Future Improvements

These techniques could further improve performance but weren't implemented due to time constraints:

### 1. Advanced Architectures
- **EfficientNet**: Better accuracy-efficiency tradeoff than ResNet
- **Vision Transformer (ViT)**: State-of-art for image classification
- **Multi-scale features**: Combine features from multiple layers

### 2. Training Enhancements
- **Focal Loss**: Alternative to weighted BCE, focuses on hard examples
- **Label Smoothing**: Prevents overconfident predictions
- **Mixup/CutMix**: Advanced augmentation techniques
- **Progressive resizing**: Start with smaller images, gradually increase
- **Test-Time Augmentation (TTA)**: Average predictions over multiple augmentations

### 3. Handling NA Values
- **Multi-task Learning**: Predict presence/absence AND confidence
- **Semi-supervised Learning**: Use NA values as unlabeled data
- **Auxiliary classifier**: Predict which attributes have NA values

### 4. Class Imbalance Solutions
- **Oversampling**: SMOTE or similar for minority classes
- **Focal Loss**: Automatically focuses on hard/minority examples
- **Class-balanced sampling**: Ensure balanced batches
- **Ensemble methods**: Combine multiple models trained with different sampling

### 5. Threshold Optimization
- **Per-class thresholds**: Different threshold for each attribute
- **F1-score optimization**: Find optimal threshold on validation set
- **Precision-Recall tradeoff**: Adjust based on application requirements

### 6. Model Ensembling
- Train multiple models with different architectures
- Average predictions for better robustness
- Use different data splits or augmentation strategies

### 7. Attention Mechanisms
- **Spatial Attention**: Focus on relevant image regions per attribute
- **Channel Attention**: Weight feature channels differently
- **Class Activation Maps (CAM)**: Visualize what model looks at

### 8. Cross-validation
- K-fold cross-validation for better performance estimation
- Stratified splits to maintain class distribution

### 9. Hyperparameter Tuning
- Grid search or random search for optimal hyperparameters
- Learning rate scheduling (cosine annealing, one-cycle)
- Optimal batch size, weight decay, dropout rate

### 10. Monitoring & Debugging
- **Learning curves**: Plot train vs validation loss
- **Per-class metrics**: Precision, recall, F1 for each attribute
- **Confusion matrices**: Understand misclassifications
- **Gradient monitoring**: Detect vanishing/exploding gradients

## Performance Metrics

For multilabel classification, consider these metrics:

### Overall Metrics:
- **Hamming Loss**: Fraction of incorrect labels
- **Subset Accuracy**: Percentage of samples with all labels correct
- **Micro/Macro F1**: Weighted and unweighted average F1 scores

### Per-Attribute Metrics:
- **Precision**: Of predicted positives, how many are correct?
- **Recall**: Of actual positives, how many did we find?
- **F1-Score**: Harmonic mean of precision and recall
- **ROC-AUC**: Area under ROC curve

These metrics should be computed separately for validation during training.

## Architecture Details

### Model Architecture
```
ResNet50 (pretrained on ImageNet)
├── Conv layers (frozen or fine-tuned)
├── Residual blocks
├── Global Average Pooling
└── Fully Connected (2048 → 4)
    └── Output: 4 logits (one per attribute)
```

### Loss Computation Flow
```
Input Image → Model → Logits (4 values)
                         ↓
              Sigmoid → Probabilities (0-1)
                         ↓
              BCELoss + Mask → Final Loss
```

## Training Best Practices

1. **Start with pretrained weights**: Much better than random initialization
2. **Use validation set**: Monitor for overfitting, early stopping
3. **Learning rate scheduling**: Reduce LR when validation loss plateaus
4. **Save best model**: Keep model with lowest validation loss
5. **Batch normalization**: Keep it on, helps with training stability
6. **Gradient clipping**: Prevent exploding gradients (if needed)

## Common Issues & Solutions

### Issue 1: Model predicts all 0s or all 1s
- **Cause**: Extreme class imbalance or improper loss weights
- **Solution**: Check pos_weight calculation, try focal loss

### Issue 2: High training loss, low validation loss
- **Cause**: Too much regularization or augmentation
- **Solution**: Reduce weight decay, decrease augmentation strength

### Issue 3: Overfitting (low train loss, high val loss)
- **Cause**: Model complexity too high for data size
- **Solution**: More augmentation, higher dropout, early stopping

### Issue 4: Slow convergence
- **Cause**: Learning rate too low
- **Solution**: Increase LR, use LR warmup, try Adam optimizer

## Computational Requirements

- **GPU Memory**: ~4-6 GB for batch size 32 with ResNet50
- **Training Time**: ~1-2 hours for 20 epochs (depends on dataset size and GPU)
- **Inference Time**: ~50ms per image on GPU, ~200ms on CPU

## References

- ResNet: "Deep Residual Learning for Image Recognition" (He et al., 2015)
- Transfer Learning: "How transferable are features in deep neural networks?" (Yosinski et al., 2014)
- Class Imbalance: "Focal Loss for Dense Object Detection" (Lin et al., 2017)
- Multilabel Classification: "A Review on Multi-Label Learning Algorithms" (Zhang & Zhou, 2014)

## Contact & Support

For questions or issues, please refer to the code comments or documentation within each module.

---

**Note**: This solution prioritizes solving the core problem (multilabel classification with NA handling and class imbalance) over code cleanliness, as per project requirements. The code is structured to be functional first, with modularity as a secondary consideration.
