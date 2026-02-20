# Quick Start Guide

This guide will help you get started with training and inference for the multilabel classification problem.

## Step 1: Setup Environment

```bash
# Navigate to project directory
cd i:\MONK

# Install dependencies
pip install -r requirements.txt
```

## Step 2: Prepare Your Data

Ensure your data is organized as follows:
```
i:\MONK\
├── images/
│   ├── image_0.jpg
│   ├── image_1.jpg
│   ├── image_2.jpg
│   └── ...
└── labels.txt
```

**labels.txt format** (tab-separated):
```
Image Name	Attr1	Attr2	Attr3	Attr4
image_0.jpg	1	NA	0	1mobilenet
image_1.jpg	NA	0	0	0
image_2.jpg	1	1	0	0
```

## Step 3: Train the Model

### Basic Training
```bash
# On Windows, use --num_workers 0 to avoid multiprocessing issues
python train.py --labels_file labels.txt --images_dir images --num_workers 0
```

### Training with Custom Parameters
```bash
python train.py \
  --labels_file labels.txt \
  --images_dir images \
  --batch_size 32 \
  --epochs 20 \
  --lr 0.001 \
  --num_workers 0 \
  --model_save_path best_model.pth \
  --loss_plot_path loss_curve.png
```

### Expected Output:
- Model will download ResNet50 pretrained weights (first time only)
- Shows dataset statistics (class distribution, NA values)
- Displays training progress with loss per epoch
- Saves best model to `best_model.pth`
- Generates loss curve plot: `loss_curve.png`

**Training time**: ~1-2 hours depending on dataset size and GPU availability

## Step 4: Run Inference

### Single Image Prediction
```bash
python inference.py --image_path images/image_0.jpg --model_path best_model.pth
```

### With Custom Threshold
```bash
python inference.py \
  --image_path images/image_0.jpg \
  --model_path best_model.pth \
  --threshold 0.6
```

### Save Results to File
```bash
python inference.py \
  --image_path images/image_0.jpg \
  --model_path best_model.pth \
  --output_file results.txt
```

### Expected Output:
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

## Step 5: Evaluate Model (Optional)

You can add evaluation to your training script or create a separate evaluation script using `utils.py`:

```python
from utils import evaluate_model, print_evaluation_results
from dataset import MultilabelDataset, get_transforms
from torch.utils.data import DataLoader

# Load validation data
val_dataset = MultilabelDataset('labels.txt', 'images', get_transforms(False))
val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

# Evaluate
metrics = evaluate_model(model, val_loader, device)
print_evaluation_results(metrics, val_dataset.attr_columns)
```

## Troubleshooting

### Issue: CUDA out of memory
**Solution**: Reduce batch size
```bash
python train.py --batch_size 16  # or even 8
```

### Issue: ModuleNotFoundError
**Solution**: Install missing dependencies
```bash
pip install -r requirements.txt
```

### Issue: Image file not found
**Solution**: Check paths are correct
```bash
# Use absolute paths if needed
python inference.py --image_path "i:\MONK\images\image_0.jpg"
```

### Issue: Training is too slow
**Solution**: 
- Reduce `--num_workers` if CPU bottleneck
- Use GPU if available (automatically detected)
- Reduce image size in transforms (edit dataset.py)

### Issue: DataLoader worker errors (Windows)
**Solution**: Set `--num_workers 0` to avoid multiprocessing issues on Windows
```bash
python train.py --labels_file labels.txt --images_dir images --num_workers 0
```

### Issue: "FileNotFoundError" for some images
**Solution**: Some images in labels.txt may not exist. The code automatically skips them now.
- Check the warning message showing which images are missing
- If desired, remove missing entries from labels.txt

## Tips for Best Results

1. **More epochs**: If loss is still decreasing, train longer
   ```bash
   python train.py --epochs 50
   ```

2. **Learning rate tuning**: Try different learning rates
   ```bash
   python train.py --lr 0.0001  # Lower for fine-tuning
   python train.py --lr 0.01    # Higher if training is slow
   ```

3. **Threshold optimization**: Default is 0.5, but try others
   ```bash
   python inference.py --threshold 0.4  # More sensitive
   python inference.py --threshold 0.6  # More conservative
   ```

4. **Monitor validation loss**: Stop training when val loss stops improving

## Example Workflow

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train model
python train.py --labels_file labels.txt --images_dir images --epochs 20 --num_workers 0

# 3. Check results
# - View loss_curve.png
# - Model saved to best_model.pth

# 4. Test on new images
python inference.py --image_path images/image_0.jpg

# 5. Batch inference (use a loop)
for img in images/*.jpg; do
    python inference.py --image_path "$img"
done
```

## What Each File Does

- **train.py**: Main training script
  - Loads data with NA handling
  - Trains model with class imbalance handling
  - Saves best model and loss plot

- **inference.py**: Prediction on single images
  - Loads trained model
  - Preprocesses image
  - Outputs predicted attributes

- **dataset.py**: Data loading and preprocessing
  - Handles NA values with masks
  - Applies data augmentation
  - Calculates class weights

- **utils.py**: Evaluation utilities
  - Calculate metrics (F1, precision, recall)
  - Find optimal thresholds
  - Detailed performance analysis

- **requirements.txt**: Python dependencies

- **README.md**: Full documentation

## Next Steps

After basic training and inference work:

1. **Improve performance**:
   - Try different architectures (EfficientNet, ViT)
   - Optimize hyperparameters
   - Use cross-validation

2. **Production deployment**:
   - Create REST API with Flask/FastAPI
   - Batch processing for multiple images
   - Model optimization (ONNX, TensorRT)

3. **Analysis**:
   - Visualize mistakes
   - Class activation maps
   - Confusion matrices

## Need Help?

- Check README.md for detailed documentation
- Read code comments in each file
- Verify data format matches expected structure
- Ensure GPU drivers are installed (for CUDA)

---

Happy training! 🚀
