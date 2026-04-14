"""
Remote Sensing Dataset Loader
Works with your exact folder structure:

data/
├── test/
│   ├── images/
│   └── labels/
├── train/
│   ├── images/
│   └── labels/
├── valid/
│   ├── images/
│   └── labels/
└── data.yaml

Usage:
    python load_dataset.py
"""

import os
import yaml
from pathlib import Path
from PIL import Image
import random


class RemoteSensingDataset:
    """Dataset loader for your remote sensing data"""
    
    def __init__(self, data_root='./data', split='train'):
        """
        Args:
            data_root: Path to 'data' folder (default: './data')
            split: 'train', 'valid', or 'test'
        """
        self.data_root = Path(data_root)
        self.split = split
        
        # Load data.yaml
        yaml_path = self.data_root / 'data.yaml'
        if not yaml_path.exists():
            raise FileNotFoundError(f"data.yaml not found at {yaml_path}")
        
        with open(yaml_path, 'r') as f:
            config = yaml.safe_load(f)
        
        self.class_names = config['names']
        self.num_classes = config['nc']
        
        print(f"📁 Dataset: {self.data_root}")
        print(f"📊 Classes ({self.num_classes}): {', '.join(self.class_names)}")
        
        # Set paths based on your structure
        self.img_dir = self.data_root / split / 'images'
        self.label_dir = self.data_root / split / 'labels'
        
        # Verify directories exist
        if not self.img_dir.exists():
            raise FileNotFoundError(f"Images directory not found: {self.img_dir}")
        if not self.label_dir.exists():
            raise FileNotFoundError(f"Labels directory not found: {self.label_dir}")
        
        # Load all samples
        self.samples = []
        self._load_samples()
        
        print(f"✓ Loaded {len(self.samples)} images from '{split}' split\n")
        self._print_stats()
    
    def _load_samples(self):
        """Load all image-label pairs"""
        # Get all image files
        image_extensions = ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']
        
        for ext in image_extensions:
            for img_path in self.img_dir.glob(f'*{ext}'):
                # Get corresponding label file
                label_path = self.label_dir / f"{img_path.stem}.txt"
                
                if label_path.exists():
                    # Read YOLO label (format: class_id x_center y_center width height)
                    with open(label_path, 'r') as f:
                        line = f.readline().strip()
                        if line:
                            class_id = int(line.split()[0])
                            self.samples.append({
                                'image_path': str(img_path),
                                'label': class_id,
                                'class_name': self.class_names[class_id]
                            })
    
    def _print_stats(self):
        """Print dataset statistics"""
        print("Class Distribution:")
        print("-" * 40)
        
        class_counts = {}
        for sample in self.samples:
            name = sample['class_name']
            class_counts[name] = class_counts.get(name, 0) + 1
        
        for name in self.class_names:
            count = class_counts.get(name, 0)
            bar = '█' * (count // 5) if count > 0 else ''
            print(f"  {name:<15}: {count:3d} {bar}")
        
        print("-" * 40)
        print(f"Total: {len(self.samples)} images\n")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        """
        Get a sample by index
        
        Returns:
            dict with keys:
                - 'image': PIL Image
                - 'label': int (0-13)
                - 'class_name': str
                - 'path': str
        """
        sample = self.samples[idx]
        image = Image.open(sample['image_path']).convert('RGB')
        
        return {
            'image': image,
            'label': sample['label'],
            'class_name': sample['class_name'],
            'path': sample['image_path']
        }
    
    def get_random(self):
        """Get a random sample"""
        idx = random.randint(0, len(self) - 1)
        return self[idx]
    
    def get_by_class(self, class_name, n=5):
        """
        Get n samples of a specific class
        
        Args:
            class_name: Name of the class (e.g., 'Airport')
            n: Number of samples to get
        
        Returns:
            List of sample dictionaries
        """
        class_samples = [i for i, s in enumerate(self.samples) 
                        if s['class_name'] == class_name]
        
        if not class_samples:
            print(f"No samples found for class '{class_name}'")
            return []
        
        n = min(n, len(class_samples))
        selected_indices = random.sample(class_samples, n)
        
        return [self[i] for i in selected_indices]


# ============================================================================
# Example Usage Functions
# ============================================================================

def example_1_basic_loading():
    """Example 1: Basic dataset loading"""
    print("="*60)
    print("Example 1: Basic Loading")
    print("="*60)
    
    # Load train split
    dataset = RemoteSensingDataset(data_root='./data', split='train')
    
    print(f"Dataset size: {len(dataset)} images")
    print(f"Classes: {dataset.class_names}")
    
    # Get first sample
    sample = dataset[0]
    print(f"\nFirst sample:")
    print(f"  - Image size: {sample['image'].size}")
    print(f"  - Label: {sample['label']}")
    print(f"  - Class: {sample['class_name']}")
    print(f"  - Path: {sample['path']}")


def example_2_iterate_all():
    """Example 2: Iterate through all samples"""
    print("\n" + "="*60)
    print("Example 2: Iterate All Samples")
    print("="*60)
    
    dataset = RemoteSensingDataset(data_root='./data', split='train')
    
    print("\nFirst 10 samples:")
    for i in range(min(10, len(dataset))):
        sample = dataset[i]
        print(f"  {i:3d}: {sample['class_name']:<15} (label: {sample['label']})")


def example_3_filter_by_class():
    """Example 3: Get samples of specific class"""
    print("\n" + "="*60)
    print("Example 3: Filter by Class")
    print("="*60)
    
    dataset = RemoteSensingDataset(data_root='./data', split='train')
    
    # Get Airport samples
    airport_samples = dataset.get_by_class('Airport', n=3)
    
    print(f"\nFound {len(airport_samples)} Airport samples:")
    for i, sample in enumerate(airport_samples):
        print(f"  {i+1}. {sample['class_name']} - {Path(sample['path']).name}")


def example_4_random_samples():
    """Example 4: Get random samples"""
    print("\n" + "="*60)
    print("Example 4: Random Samples")
    print("="*60)
    
    dataset = RemoteSensingDataset(data_root='./data', split='train')
    
    print("\n5 random samples:")
    for i in range(5):
        sample = dataset.get_random()
        print(f"  {i+1}. {sample['class_name']:<15} (label: {sample['label']})")


def example_5_all_splits():
    """Example 5: Load all splits (train, valid, test)"""
    print("\n" + "="*60)
    print("Example 5: All Splits")
    print("="*60)
    
    for split in ['train', 'valid', 'test']:
        try:
            dataset = RemoteSensingDataset(data_root='./data', split=split)
            print(f"\n{split.upper()} split: {len(dataset)} images")
        except Exception as e:
            print(f"\n{split.upper()} split: Error - {e}")


def example_6_create_training_batch():
    """Example 6: Create a batch for training (like PyTorch DataLoader)"""
    print("\n" + "="*60)
    print("Example 6: Create Training Batch")
    print("="*60)
    
    dataset = RemoteSensingDataset(data_root='./data', split='train')
    
    # Simulate creating a batch
    batch_size = 4
    batch_indices = random.sample(range(len(dataset)), batch_size)
    
    print(f"\nBatch of {batch_size} samples:")
    batch_images = []
    batch_labels = []
    
    for idx in batch_indices:
        sample = dataset[idx]
        batch_images.append(sample['image'])
        batch_labels.append(sample['label'])
        print(f"  - {sample['class_name']:<15} (label: {sample['label']})")
    
    print(f"\nBatch created:")
    print(f"  - Images: {len(batch_images)} PIL Images")
    print(f"  - Labels: {batch_labels}")


def example_7_save_sample():
    """Example 7: Save a sample image with label"""
    print("\n" + "="*60)
    print("Example 7: Save Sample")
    print("="*60)
    
    dataset = RemoteSensingDataset(data_root='./data', split='train')
    
    # Get random sample
    sample = dataset.get_random()
    
    # Save image
    output_path = f"sample_{sample['class_name'].lower()}.jpg"
    sample['image'].save(output_path)
    
    print(f"\n✓ Saved sample:")
    print(f"  - Class: {sample['class_name']}")
    print(f"  - Label: {sample['label']}")
    print(f"  - Output: {output_path}")


def example_8_pytorch_style():
    """Example 8: PyTorch-style usage"""
    print("\n" + "="*60)
    print("Example 8: PyTorch-Style Usage")
    print("="*60)
    
    dataset = RemoteSensingDataset(data_root='./data', split='train')
    
    print("""
# This is how you'd use it with PyTorch:

from torch.utils.data import DataLoader

# Create a DataLoader wrapper
class PyTorchDataset(torch.utils.data.Dataset):
    def __init__(self, dataset, transform=None):
        self.dataset = dataset
        self.transform = transform
    
    def __len__(self):
        return len(self.dataset)
    
    def __getitem__(self, idx):
        sample = self.dataset[idx]
        image = sample['image']
        label = sample['label']
        
        if self.transform:
            image = self.transform(image)
        
        return image, label

# Use it
dataset = RemoteSensingDataset('./data', 'train')
pytorch_dataset = PyTorchDataset(dataset, transform=your_transform)
dataloader = DataLoader(pytorch_dataset, batch_size=32, shuffle=True)

# Train
for images, labels in dataloader:
    # Your training code here
    pass
""")


# ============================================================================
# Main Interactive Demo
# ============================================================================

def main():
    """Interactive demo"""
    print("="*60)
    print("Remote Sensing Dataset Loader")
    print("="*60)
    print("\nYour folder structure:")
    print("  data/")
    print("  ├── test/images & labels")
    print("  ├── train/images & labels")
    print("  ├── valid/images & labels")
    print("  └── data.yaml")
    print("="*60)
    
    # Run all examples
    examples = [
        example_1_basic_loading,
        example_2_iterate_all,
        example_3_filter_by_class,
        example_4_random_samples,
        example_5_all_splits,
        example_6_create_training_batch,
        # example_7_save_sample,  # Uncomment to save sample
        example_8_pytorch_style,
    ]
    
    for example_func in examples:
        try:
            example_func()
        except Exception as e:
            print(f"\n❌ Error in {example_func.__name__}: {e}")
            import traceback
            traceback.print_exc()
    
    # Quick reference
    print("\n" + "="*60)
    print("Quick Reference")
    print("="*60)
    print("""
# Import
from load_dataset import RemoteSensingDataset

# Load dataset
dataset = RemoteSensingDataset('./data', split='train')

# Get sample
sample = dataset[0]
image = sample['image']        # PIL Image
label = sample['label']        # 0-13
class_name = sample['class_name']  # e.g., 'Airport'

# Iterate
for i in range(len(dataset)):
    sample = dataset[i]
    # Process...

# Random sample
sample = dataset.get_random()

# Filter by class
airports = dataset.get_by_class('Airport', n=5)
""")
    
    print("="*60)
    print("✓ All examples completed!")
    print("="*60)


if __name__ == "__main__":
    main()