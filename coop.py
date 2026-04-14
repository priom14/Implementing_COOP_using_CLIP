import torch
import torch.nn as nn
from transformers import CLIPModel, CLIPProcessor
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import yaml
from pathlib import Path
import json
from datetime import datetime


# ============================================================================
# Dataset Loader for Your Actual Data
# ============================================================================

class RemoteSensingDataset(Dataset):
    """
    Dataset loader for your remote sensing data
    
    Structure:
        data/
        ├── train/images & labels
        ├── valid/images & labels
        ├── test/images & labels
        └── data.yaml
    """
    
    def __init__(self, data_root='./data', split='train', processor=None, n_shot=None):
        """
        Args:
            data_root: Path to 'data' folder
            split: 'train', 'valid', or 'test'
            processor: CLIPProcessor for image preprocessing
            n_shot: If specified, use only n_shot samples per class (for few-shot)
        """
        self.data_root = Path(data_root)
        self.split = split
        self.processor = processor
        
        # Load data.yaml
        yaml_path = self.data_root / 'data.yaml'
        with open(yaml_path, 'r') as f:
            config = yaml.safe_load(f)
        
        self.class_names = config['names']
        self.num_classes = config['nc']
        
        # Your 14 classes
        assert self.class_names == [
            'Agriculture', 'Airport', 'Beach', 'City', 'Desert', 
            'Forest', 'Grassland', 'Highway', 'Lake', 'Mountain', 
            'Parking', 'Port', 'Railway', 'River'
        ], "Class names don't match expected!"
        
        # Set paths
        self.img_dir = self.data_root / split / 'images'
        self.label_dir = self.data_root / split / 'labels'
        
        # Load samples
        self.samples = []
        self._load_samples()
        
        # Apply n-shot sampling for training
        if n_shot is not None and split == 'train':
            self.samples = self._sample_n_shot(n_shot)
        
        print(f"✓ Loaded {len(self.samples)} images from '{split}' split")
        self._print_distribution()
    
    def _load_samples(self):
        """Load all image-label pairs"""
        for ext in ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']:
            for img_path in self.img_dir.glob(f'*{ext}'):
                label_path = self.label_dir / f"{img_path.stem}.txt"
                
                if label_path.exists():
                    with open(label_path, 'r') as f:
                        line = f.readline().strip()
                        if line:
                            class_id = int(line.split()[0])
                            self.samples.append({
                                'image_path': str(img_path),
                                'label': class_id
                            })
    
    def _sample_n_shot(self, n_shot):
        """Sample n_shot images per class for few-shot learning"""
        import random
        
        # Group by class
        class_samples = {i: [] for i in range(self.num_classes)}
        for sample in self.samples:
            class_samples[sample['label']].append(sample)
        
        # Sample n_shot per class
        sampled = []
        for class_id in range(self.num_classes):
            samples = class_samples[class_id]
            if len(samples) >= n_shot:
                selected = random.sample(samples, n_shot)
                sampled.extend(selected)
            else:
                sampled.extend(samples)
                print(f"  Warning: {self.class_names[class_id]} has only {len(samples)} samples")
        
        return sampled
    
    def _print_distribution(self):
        """Print class distribution"""
        class_counts = {i: 0 for i in range(self.num_classes)}
        for sample in self.samples:
            class_counts[sample['label']] += 1
        
        print("\nClass distribution:")
        for class_id, count in class_counts.items():
            print(f"  {self.class_names[class_id]:<15}: {count:3d} images")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        """
        Returns:
            pixel_values: Preprocessed image tensor
            label: Class label (0-13)
        """
        sample = self.samples[idx]
        
        # Load image
        image = Image.open(sample['image_path']).convert('RGB')
        label = sample['label']
        
        # Preprocess with CLIP processor
        if self.processor:
            pixel_values = self.processor(images=image, return_tensors="pt")["pixel_values"][0]
        else:
            pixel_values = image
        
        return pixel_values, label


# ============================================================================
# CoOp Model Components
# ============================================================================

class PromptLearnerHF(nn.Module):
    """Learnable prompt module for CoOp"""
    
    def __init__(self, clip_model, classnames, n_ctx=16):
        super().__init__()
        
        self.n_cls = len(classnames)
        self.n_ctx = n_ctx
        
        # Get text model config
        text_config = clip_model.text_model.config
        ctx_dim = text_config.hidden_size  # 512 for CLIP
        
        # Initialize learnable context vectors
        ctx_vectors = torch.empty(n_ctx, ctx_dim)
        nn.init.normal_(ctx_vectors, std=0.02)
        self.ctx = nn.Parameter(ctx_vectors)
        
        self.classnames = classnames
    
    def forward(self):
        return self.ctx


class CoOpModel(nn.Module):
    """CoOp model using HuggingFace CLIP"""
    
    def __init__(self, model_name="openai/clip-vit-base-patch32", classnames=None, n_ctx=16):
        super().__init__()
        
        if classnames is None:
            classnames = ["cat", "dog"]
        
        print(f"\n🔧 Initializing CoOp Model")
        print(f"  - CLIP model: {model_name}")
        print(f"  - Classes: {len(classnames)}")
        print(f"  - Context length: {n_ctx}")
        
        # Load pre-trained CLIP
        self.clip_model = CLIPModel.from_pretrained(model_name)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        
        # Create prompt learner
        self.prompt_learner = PromptLearnerHF(self.clip_model, classnames, n_ctx)
        self.classnames = classnames
        self.n_ctx = n_ctx
        
        # Freeze CLIP parameters
        for param in self.clip_model.parameters():
            param.requires_grad = False
        
        # Get text embeddings for class names
        with torch.no_grad():
            text_inputs = self.processor(
                text=[f"a satellite photo of {name}" for name in classnames],
                return_tensors="pt",
                padding=True
            )
            self.register_buffer("class_tokens", text_inputs["input_ids"])
    
    def encode_text_with_prompts(self, device):
        """Encode text with learnable prompts"""
        # Get learnable context
        ctx = self.prompt_learner.ctx.to(device)
        
        # Get base class embeddings
        text_inputs = self.processor(
            text=[f"a satellite photo of {name}" for name in self.classnames],
            return_tensors="pt",
            padding=True
        ).to(device)
        
        # Get text features
        text_outputs = self.clip_model.text_model(**text_inputs)
        text_features = text_outputs.pooler_output
        
        # Add learnable context
        ctx_projection = ctx.mean(dim=0).unsqueeze(0).expand(len(self.classnames), -1)
        text_features = text_features + ctx_projection
        
        # Project and normalize
        text_features = self.clip_model.text_projection(text_features)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        
        return text_features
    
    def forward(self, images):
        """
        Forward pass
        
        Args:
            images: Preprocessed image tensors [B, 3, 224, 224]
        
        Returns:
            logits: Classification logits [B, num_classes]
        """
        device = next(self.parameters()).device
        images = images.to(device)
        
        # Get image features
        vision_outputs = self.clip_model.vision_model(pixel_values=images)
        image_features = vision_outputs.pooler_output
        image_features = self.clip_model.visual_projection(image_features)
        
        # Normalize
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        
        # Get text features with learnable prompts
        text_features = self.encode_text_with_prompts(device)
        
        # Compute similarity logits
        logit_scale = self.clip_model.logit_scale.exp()
        logits = logit_scale * image_features @ text_features.t()
        
        return logits


# ============================================================================
# Training Function
# ============================================================================

def train_coop(model, train_loader, val_loader, config, device='cuda'):
    """
    Train CoOp model
    
    Args:
        model: CoOp model
        train_loader: Training data loader
        val_loader: Validation data loader
        config: Training configuration
        device: Device to use
    
    Returns:
        Trained model and training history
    """
    model.to(device)
    
    # Optimizer - only optimize prompt learner
    optimizer = torch.optim.SGD(
        model.prompt_learner.parameters(),
        lr=config['lr'],
        momentum=0.9,
        weight_decay=config.get('weight_decay', 0.0)
    )
    
    # Scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, 
        T_max=config['epochs']
    )
    
    # Loss function
    criterion = nn.CrossEntropyLoss()
    
    # Training history
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_acc': [],
        'best_acc': 0.0,
        'best_epoch': 0
    }
    
    print("\n" + "="*60)
    print("Training Started")
    print("="*60)
    
    for epoch in range(config['epochs']):
        # Warmup for first epoch
        if epoch == 0:
            for param_group in optimizer.param_groups:
                param_group['lr'] = 1e-5
        elif epoch == 1:
            for param_group in optimizer.param_groups:
                param_group['lr'] = config['lr']
        
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)
            
            # Forward pass
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            # Statistics
            train_loss += loss.item()
            _, predicted = logits.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()
        
        # Update scheduler (after first epoch)
        if epoch >= 1:
            scheduler.step()
        
        # Calculate training metrics
        avg_train_loss = train_loss / len(train_loader)
        train_acc = 100. * train_correct / train_total
        
        # Validation phase
        model.eval()
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                logits = model(images)
                _, predicted = logits.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()
        
        val_acc = 100. * val_correct / val_total
        
        # Save best model
        if val_acc > history['best_acc']:
            history['best_acc'] = val_acc
            history['best_epoch'] = epoch + 1
            torch.save(model.state_dict(), 'best_model.pth')
        
        # Update history
        history['train_loss'].append(avg_train_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        
        # Print progress
        print(f"Epoch [{epoch+1:3d}/{config['epochs']}] "
              f"Loss: {avg_train_loss:.4f} | "
              f"Train Acc: {train_acc:6.2f}% | "
              f"Val Acc: {val_acc:6.2f}% | "
              f"Best: {history['best_acc']:6.2f}%")
    
    print("="*60)
    print(f"✓ Training Complete!")
    print(f"  Best Validation Accuracy: {history['best_acc']:.2f}% (Epoch {history['best_epoch']})")
    print("="*60)
    
    return model, history


# ============================================================================
# Evaluation Function
# ============================================================================

def evaluate_model(model, test_loader, class_names, device='cuda'):
    """
    Evaluate model on test set
    
    Returns:
        Dictionary with overall and per-class accuracy
    """
    model.eval()
    
    # Overall metrics
    test_correct = 0
    test_total = 0
    
    # Per-class metrics
    class_correct = [0] * len(class_names)
    class_total = [0] * len(class_names)
    
    print("\n" + "="*60)
    print("Evaluating on Test Set")
    print("="*60)
    
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            _, predicted = logits.max(1)
            
            # Overall accuracy
            test_total += labels.size(0)
            test_correct += predicted.eq(labels).sum().item()
            
            # Per-class accuracy
            for label, pred in zip(labels, predicted):
                class_total[label] += 1
                if label == pred:
                    class_correct[label] += 1
    
    # Calculate metrics
    overall_acc = 100. * test_correct / test_total
    
    print(f"\n📊 Overall Test Accuracy: {overall_acc:.2f}%")
    print(f"   ({test_correct}/{test_total} correct)")
    
    print("\n📋 Per-Class Accuracy:")
    print("-" * 60)
    
    per_class_acc = {}
    for i, name in enumerate(class_names):
        if class_total[i] > 0:
            acc = 100. * class_correct[i] / class_total[i]
            per_class_acc[name] = acc
            print(f"  {name:<15}: {acc:6.2f}% ({class_correct[i]}/{class_total[i]})")
        else:
            per_class_acc[name] = 0.0
            print(f"  {name:<15}: No samples")
    
    print("-" * 60)
    
    return {
        'overall_accuracy': overall_acc,
        'per_class_accuracy': per_class_acc,
        'correct': test_correct,
        'total': test_total

    }


## Image feature extraction



def extract_image_features(model, dataloader, device='cuda'):
    model.eval()
    all_features = []
    all_labels = []
    
    print("\n" + "="*60)
    print("Extracting Image Features")
    print("="*60)
    
    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(dataloader):
            images = images.to(device)
            vision_outputs = model.clip_model.vision_model(pixel_values=images)
            pooled_features = vision_outputs.pooler_output
            image_features = model.clip_model.visual_projection(pooled_features)
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            all_features.append(image_features.cpu())
            all_labels.append(labels.cpu())
            
            if (batch_idx + 1) % 10 == 0:
                print(f"Processed {batch_idx + 1}/{len(dataloader)} batches...")

    features_tensor = torch.cat(all_features, dim=0)
    labels_tensor = torch.cat(all_labels, dim=0)
    return features_tensor, labels_tensor


# ============================================================================
# Main Training Pipeline
# ============================================================================

def main():
    """Main training pipeline"""
    
    print("="*60)
    print("CoOp Training for Remote Sensing Classification")
    print("="*60)
    
    # Configuration
    config = {
        # Data settings
        'data_root': './data',
        'n_shot': 16,  # Number of shots per class (1, 2, 4, 8, 16, or None for all)
        'batch_size': 32,
        'num_workers': 4,
        
        # Model settings
        'clip_model': 'openai/clip-vit-base-patch32',
        'n_ctx': 16,  # Number of learnable context tokens
        
        # Training settings
        'epochs': 10,  # 50 for 1-shot, 100 for 4-shot, 200 for 16-shot
        'lr': 0.002,
        'weight_decay': 0.0,
        
        # Output settings
        'save_dir': './results',
    }
    
    print("\n⚙️  Configuration:")
    for key, value in config.items():
        print(f"  {key}: {value}")
    
    # Set device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n🖥️  Device: {device}")
    
    # Your 14 remote sensing classes
    class_names = [
        'Agriculture', 'Airport', 'Beach', 'City', 'Desert', 
        'Forest', 'Grassland', 'Highway', 'Lake', 'Mountain', 
        'Parking', 'Port', 'Railway', 'River'
    ]
    
    print(f"\n📚 Classes ({len(class_names)}):")
    for i, name in enumerate(class_names):
        print(f"  {i:2d}: {name}")
    
    # Create model
    print("\n" + "="*60)
    print("Creating Model")
    print("="*60)
    
    model = CoOpModel(
        model_name=config['clip_model'],
        classnames=class_names,
        n_ctx=config['n_ctx']
    )
    
    # Count parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    
    print(f"\n📊 Model Statistics:")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    print(f"  Frozen parameters: {total_params - trainable_params:,}")
    print(f"  Percentage trainable: {100 * trainable_params / total_params:.2f}%")
    
    # Create datasets
    print("\n" + "="*60)
    print("Loading Datasets")
    print("="*60)
    
    train_dataset = RemoteSensingDataset(
        data_root=config['data_root'],
        split='train',
        processor=model.processor,
        n_shot=config['n_shot']
    )
    
    val_dataset = RemoteSensingDataset(
        data_root=config['data_root'],
        split='valid',
        processor=model.processor,
        n_shot=None
    )
    
    test_dataset = RemoteSensingDataset(
        data_root=config['data_root'],
        split='test',
        processor=model.processor,
        n_shot=None
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=config['num_workers'],
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=config['num_workers'],
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=config['num_workers'],
        pin_memory=True
    )
    
    print(f"\n📦 DataLoaders:")
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Valid batches: {len(val_loader)}")
    print(f"  Test batches: {len(test_loader)}")
    
    # Train model
    trained_model, history = train_coop(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        device=device
    )
    
    # Load best model for evaluation
    trained_model.load_state_dict(torch.load('best_model.pth'))
    
    # Evaluate on test set
    test_results = evaluate_model(
        model=trained_model,
        test_loader=test_loader,
        class_names=class_names,
        device=device
    )
    
    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = Path(config['save_dir'])
    results_dir.mkdir(exist_ok=True, parents=True)
    
    # Save final model
    model_path = results_dir / f"coop_remote_sensing_{config['n_shot']}shot_{timestamp}.pth"
    torch.save(trained_model.state_dict(), model_path)
    
    # Save results
    results = {
        'config': config,
        'class_names': class_names,
        'training_history': {
            'best_val_acc': history['best_acc'],
            'best_epoch': history['best_epoch'],
            'final_train_acc': history['train_acc'][-1],
        },
        'test_results': test_results,
        'timestamp': timestamp
    }
    
    results_path = results_dir / f"results_{config['n_shot']}shot_{timestamp}.json"
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print("\n" + "="*60)
    print("💾 Saved Results")
    print("="*60)
    print(f"  Model: {model_path}")
    print(f"  Results: {results_path}")
    
    print("\n" + "="*60)
    print("✅ Training Pipeline Complete!")
    print("="*60)
    print(f"  Best Val Acc: {history['best_acc']:.2f}%")
    print(f"  Test Acc: {test_results['overall_accuracy']:.2f}%")
    print("="*60)


if __name__ == "__main__":
    main()