"""
Dataset loader for multilabel classification with NA handling
"""
import os
import torch
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


class MultilabelDataset(Dataset):
    """
    Custom Dataset for multilabel classification.
    Handles NA values by masking them during loss calculation.
    """
    
    def __init__(self, labels_file, images_dir, transform=None):
        """
        Args:
            labels_file: Path to labels.txt file
            images_dir: Path to images folder
            transform: Image transformations
        """
        self.images_dir = images_dir
        self.transform = transform
        
        # Read labels file - handle various formats
        try:
            # First try with header (tab-separated)
            self.df = pd.read_csv(labels_file, sep='\t', engine='python', na_values=['NA', 'na', 'N/A'])
            # Check if it parsed correctly (should have 'Image Name' column)
            if 'Image Name' not in self.df.columns and 'image name' not in [c.lower() for c in self.df.columns]:
                # No header found, reload without header
                raise ValueError("No proper header found")
        except:
            # Read without header, space-separated
            self.df = pd.read_csv(labels_file, sep=r'\s+', header=None, engine='python', na_values=['NA', 'na', 'N/A'])
            # Add column names: Image Name, Attr1, Attr2, Attr3, Attr4
            num_cols = len(self.df.columns)
            self.df.columns = ['Image Name'] + [f'Attr{i}' for i in range(1, num_cols)]
        
        # Strip whitespace from column names
        self.df.columns = self.df.columns.str.strip()
        
        # Get attribute columns (all except Image Name)
        self.attr_columns = [col for col in self.df.columns if col.lower() not in ['image name', 'image_name', 'imagename']]
        self.num_classes = len(self.attr_columns)
        
        # Filter out images that don't exist
        original_count = len(self.df)
        self.df['_exists'] = self.df['Image Name'].apply(
            lambda x: os.path.exists(os.path.join(self.images_dir, x))
        )
        missing_images = self.df[~self.df['_exists']]['Image Name'].tolist()
        self.df = self.df[self.df['_exists']].drop(columns=['_exists']).reset_index(drop=True)
        
        if missing_images:
            print(f"Warning: {len(missing_images)} images not found and will be skipped")
            if len(missing_images) <= 5:
                print(f"  Missing: {missing_images}")
        
        print(f"Dataset loaded: {len(self.df)} images")
        print(f"Attributes: {self.attr_columns}")
        
        # Analyze class distribution and NA values
        self._analyze_dataset()
    
    def _analyze_dataset(self):
        """Analyze dataset for class imbalance and NA values"""
        print("\n=== Dataset Analysis ===")
        for attr in self.attr_columns:
            total = len(self.df)
            na_count = self.df[attr].isna().sum()
            ones = (self.df[attr] == 1).sum()
            zeros = (self.df[attr] == 0).sum()
            
            print(f"{attr}:")
            print(f"  1s: {ones} ({ones/(total-na_count)*100:.1f}%)")
            print(f"  0s: {zeros} ({zeros/(total-na_count)*100:.1f}%)")
            print(f"  NAs: {na_count} ({na_count/total*100:.1f}%)")
    
    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        # Get image name and path
        img_name = self.df.iloc[idx]['Image Name']
        img_path = os.path.join(self.images_dir, img_name)
        
        # Load image
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        # Get labels for all attributes
        labels = []
        mask = []  # Mask to ignore NA values during loss calculation
        
        for attr in self.attr_columns:
            value = self.df.iloc[idx][attr]
            
            if pd.isna(value):
                # NA value - we'll mask this in loss calculation
                labels.append(0.0)  # Placeholder value
                mask.append(0.0)    # Don't include in loss
            else:
                labels.append(float(value))
                mask.append(1.0)    # Include in loss
        
        labels = torch.FloatTensor(labels)
        mask = torch.FloatTensor(mask)
        
        return image, labels, mask, img_name


def get_transforms(is_training=True):
    """
    Get image transformations for training and validation
    
    Args:
        is_training: Whether transformations are for training set
    
    Returns:
        torchvision.transforms composition
    """
    if is_training:
        return transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomCrop((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
    else:
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])


def calculate_pos_weights(labels_file):
    """
    Calculate positive class weights for handling class imbalance.
    Used in BCEWithLogitsLoss for better handling of imbalanced classes.
    
    Args:
        labels_file: Path to labels.txt
    
    Returns:
        torch.Tensor: Positive weights for each class
    """
    # Read with same logic as MultilabelDataset
    try:
        df = pd.read_csv(labels_file, sep='\t', engine='python', na_values=['NA', 'na', 'N/A'])
        if 'Image Name' not in df.columns and 'image name' not in [c.lower() for c in df.columns]:
            raise ValueError("No proper header found")
    except:
        df = pd.read_csv(labels_file, sep=r'\s+', header=None, engine='python', na_values=['NA', 'na', 'N/A'])
        num_cols = len(df.columns)
        df.columns = ['Image Name'] + [f'Attr{i}' for i in range(1, num_cols)]
    
    df.columns = df.columns.str.strip()
    attr_columns = [col for col in df.columns if col.lower() not in ['image name', 'image_name', 'imagename']]
    
    pos_weights = []
    
    for attr in attr_columns:
        # Count valid (non-NA) values
        valid_values = df[attr].dropna()
        num_pos = (valid_values == 1).sum()
        num_neg = (valid_values == 0).sum()
        
        if num_pos > 0:
            # Weight for positive class = num_neg / num_pos
            weight = num_neg / num_pos
        else:
            weight = 1.0
        
        pos_weights.append(weight)
        print(f"{attr}: pos_weight = {weight:.2f} (pos={num_pos}, neg={num_neg})")
    
    return torch.FloatTensor(pos_weights)
