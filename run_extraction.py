import torch
from torch.utils.data import DataLoader
from coop import CoOpModel, RemoteSensingDataset, extract_image_features

def main_extraction():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"🖥️ Using Device: {device}")
    
    # 1. Define the exact classes used during training
    class_names = [
        'Agriculture', 'Airport', 'Beach', 'City', 'Desert', 
        'Forest', 'Grassland', 'Highway', 'Lake', 'Mountain', 
        'Parking', 'Port', 'Railway', 'River'
    ]
    
    # 2. Re-instantiate the model architecture
    print("\nInitializing model architecture...")
    model = CoOpModel(
        model_name='openai/clip-vit-base-patch32',
        classnames=class_names,
        n_ctx=16
    )
    
    # 3. Load specific saved weights
    model_path = "results\coop_remote_sensing_16shot_20260323_051540.pth"
    print(f"Loading saved weights from: {model_path}")
    
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    
    # 4. Set up the DataLoader for the data you want to extract
    # Change 'split' to 'train' if you want training features instead
    data_split = 'train' 
    print(f"\nSetting up DataLoader for '{data_split}' split...")
    
    dataset = RemoteSensingDataset(
        data_root='./data', 
        split=data_split, 
        processor=model.processor, 
        n_shot=None 
    )
    
    dataloader = DataLoader(
        dataset, 
        batch_size=32, 
        shuffle=False, 
        num_workers=4,
        pin_memory=True
    )
    
    # 5. Run the imported extraction function
    features, labels = extract_image_features(model, dataloader, device=device)
    
    # 6. Save the tensor output
    output_filename = f"extracted_features_{data_split}.pt"
    torch.save({
        'features': features,
        'labels': labels
    }, output_filename)
    
    print("\n" + "="*60)
    print(f"✅ Extraction Complete!")
    print(f"💾 Saved to: {output_filename}")
    print("="*60)

if __name__ == "__main__":
    main_extraction()