import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def main_fft_analysis():
    # 1. Configuration
    feature_file = "extracted_features_train.pt"
    
    # Verify the file exists before trying to load it
    if not Path(feature_file).exists():
        print(f"❌ Error: Could not find {feature_file}.")
        print("Please ensure you ran the extraction script first!")
        return

    print("\n" + "="*60)
    print("Starting FFT Analysis on CLIP Embeddings")
    print("="*60)
    
    # 2. Load the extracted features and labels
    print(f"Loading data from {feature_file}...")
    data = torch.load(feature_file, map_location='cpu')
    
    # Convert PyTorch tensors to NumPy arrays for easy math/plotting
    features = data['features'].numpy()  # Shape: [N_samples, 512]
    labels = data['labels'].numpy()      # Shape: [N_samples]
    
    print(f"✓ Loaded {features.shape[0]} images with {features.shape[1]} feature dimensions.")
    
    # Your 14 Remote Sensing Classes
    class_names = [
        'Agriculture', 'Airport', 'Beach', 'City', 'Desert', 
        'Forest', 'Grassland', 'Highway', 'Lake', 'Mountain', 
        'Parking', 'Port', 'Railway', 'River'
    ]
    
    # 3. Perform 1D Fast Fourier Transform
    print("\nComputing 1D Fast Fourier Transform...")
    # We use rfft (Real FFT) because our CLIP features are real numbers, not complex.
    # For a 512-dim input, rfft outputs 257 frequency bins.
    fft_results = np.fft.rfft(features, axis=1)
    
    # Calculate the magnitude (Amplitude) spectrum
    # We add a tiny epsilon (1e-10) to avoid log(0) errors
    magnitude_spectrum = np.abs(fft_results)
    log_magnitude_spectrum = np.log10(magnitude_spectrum + 1e-10)
    
    # 4. Analyze and aggregate by class
    print("Aggregating frequency signatures by class...")
    class_avg_spectrums = {}
    
    for class_id, class_name in enumerate(class_names):
        # Find all images belonging to this specific class
        class_indices = np.where(labels == class_id)[0]
        
        if len(class_indices) > 0:
            # Get the spectrums for this class and average them
            class_spectrums = log_magnitude_spectrum[class_indices]
            class_avg_spectrums[class_name] = np.mean(class_spectrums, axis=0)
        else:
            print(f"  Warning: No samples found for {class_name}")

    # 5. Visualize the results
    print("\nGenerating visualizations...")
    plot_fft_signatures(class_avg_spectrums)

def plot_fft_signatures(class_avg_spectrums):
    """
    Plots the average FFT magnitude spectrum for each class.
    We split it into two subplots so the lines aren't too clustered.
    """
    plt.style.use('seaborn-v0_8-darkgrid')
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), sharex=True)
    
    classes = list(class_avg_spectrums.keys())
    half_point = len(classes) // 2
    
    # Frequency bins (X-axis)
    # The number of bins is determined by the rfft output size (257)
    freq_bins = np.arange(len(class_avg_spectrums[classes[0]]))
    
    # Plot first half of classes
    for class_name in classes[:half_point]:
        ax1.plot(freq_bins, class_avg_spectrums[class_name], label=class_name, alpha=0.8, linewidth=2)
        
    ax1.set_title('Average CLIP Feature FFT Spectrum (Classes 1-7)', fontsize=14, pad=10)
    ax1.set_ylabel('Log Magnitude', fontsize=12)
    ax1.legend(bbox_to_anchor=(1.01, 1), loc='upper left')
    
    # Plot second half of classes
    for class_name in classes[half_point:]:
        ax2.plot(freq_bins, class_avg_spectrums[class_name], label=class_name, alpha=0.8, linewidth=2)
        
    ax2.set_title('Average CLIP Feature FFT Spectrum (Classes 8-14)', fontsize=14, pad=10)
    ax2.set_xlabel('Frequency Bin', fontsize=12)
    ax2.set_ylabel('Log Magnitude', fontsize=12)
    ax2.legend(bbox_to_anchor=(1.01, 1), loc='upper left')
    
    plt.tight_layout()
    
    # Save the plot
    save_path = "fft_analysis_plot.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"📊 Saved plot to: {save_path}")
    
    # Show the plot
    plt.show()

if __name__ == "__main__":
    main_fft_analysis()