from load_dataset import RemoteSensingDataset

# Load training data
dataset = RemoteSensingDataset('./data', split='train')

# # Iterate through all images
# for i in range(len(dataset)):
#     sample = dataset[i]
#     print(f"{sample['class_name']}: label={sample['label']}")

# Get 5 Airport images
airports = dataset.get_by_class('Airport', n=5)

for sample in airports:
    sample['image'].show()  # Display image