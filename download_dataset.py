import os
from datasets import load_dataset
from huggingface_hub import dataset_info
from config import DATASET_NAME, DATA_DIR

def check_dataset_exists(dataset_name):
    """Check if dataset exists on Hugging Face Hub"""
    try:
        dataset_info(dataset_name)
        return True
    except Exception:
        return False

def download_dataset(dataset_name, data_dir):
    """Download dataset from Hugging Face to specified directory"""
    try:
        print(f"Checking dataset: {dataset_name}")
        
        if not check_dataset_exists(dataset_name):
            print(f"Dataset '{dataset_name}' not found on Hugging Face Hub")
            return None
            
        # Create directory if it doesn't exist
        os.makedirs(data_dir, exist_ok=True)
        
        print(f"Dataset found. Downloading {dataset_name} to {data_dir}...")
        dataset = load_dataset(dataset_name, cache_dir=data_dir)
        print(f"Dataset '{dataset_name}' downloaded successfully to {data_dir}")
        return dataset
        
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        return None

def print_dataset_example(dataset):
    """Print example from dataset"""
    if not dataset:
        return
        
    # Check if dataset has train split
    if 'train' in dataset:
        split_dataset = dataset['train']
        split_name = 'train'
    else:
        # Use first available split
        split_name = list(dataset.keys())[0]
        split_dataset = dataset[split_name]
    
    if len(split_dataset) > 0:
        print(f"\nDataset size ({split_name}): {len(split_dataset)} examples")
        print(f"\nExample from dataset:")
        print(f"Keys: {split_dataset[0].keys()}")
        for key, value in split_dataset[0].items():
            print(f"{key}: {value}")
    else:
        print(f"\nDataset ({split_name}) is empty")

if __name__ == "__main__":
    dataset = download_dataset(DATASET_NAME, DATA_DIR)
    if dataset:
        print(f"Dataset info: {dataset}")
        print_dataset_example(dataset)