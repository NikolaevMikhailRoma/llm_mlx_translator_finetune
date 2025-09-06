#!/usr/bin/env python3
"""
LoRA fine-tuning script
"""

import os
import subprocess
import sys
from config import (
    MODEL_NAME, DATA_DIR, DATASET_NAME, 
    TRAINING_PARAMS, MODEL_CACHE_DIR
)

def get_processed_data_path():
    """Get the path to processed training data"""
    # Convert dataset name format: Youseff1987/multilingual_translation_gpt4o_gen -> Youseff1987___multilingual_translation_gpt4o_gen
    processed_name = DATASET_NAME.replace('/', '___')
    data_path = os.path.join(DATA_DIR, processed_name, "processed", "text_format")
    
    if not os.path.exists(data_path):
        print(f"Error: Training data not found at {data_path}")
        print("Run preprocess_dataset.py first to prepare the data")
        sys.exit(1)
    
    return data_path

def get_model_path():
    """Get cached model path or use HF model ID"""
    model_cache_path = os.path.join(MODEL_CACHE_DIR, MODEL_NAME.split('/')[-1])
    
    if os.path.exists(model_cache_path):
        print(f"Using cached model: {model_cache_path}")
        return model_cache_path
    else:
        print(f"Using HuggingFace model: {MODEL_NAME}")
        return MODEL_NAME

def train_lora():
    """Train LoRA adapter"""
    data_path = get_processed_data_path()
    model_path = get_model_path()
    
    print("=== Starting LoRA Training ===")
    print(f"Model: {model_path}")
    print(f"Data: {data_path}")
    print(f"Adapter path: {TRAINING_PARAMS['adapter_path']}")
    print(f"Batch size: {TRAINING_PARAMS['batch_size']}")
    print(f"Iterations: {TRAINING_PARAMS['iters']}")
    print(f"Layers: {TRAINING_PARAMS['num_layers']}")
    
    cmd = [
        "mlx_lm.lora",
        "--model", model_path,
        "--data", data_path,
        "--train",
        "--fine-tune-type", TRAINING_PARAMS["fine_tune_type"],
        "--batch-size", str(TRAINING_PARAMS["batch_size"]),
        "--num-layers", str(TRAINING_PARAMS["num_layers"]),
        "--iters", str(TRAINING_PARAMS["iters"]),
        "--adapter-path", TRAINING_PARAMS["adapter_path"]
    ]
    
    try:
        print(f"\nRunning command: {' '.join(cmd)}")
        subprocess.run(cmd, check=True)
        print(f"\n✅ Training completed! Adapter saved to: {TRAINING_PARAMS['adapter_path']}")
    except subprocess.CalledProcessError as e:
        print(f"❌ Training failed: {e}")
        sys.exit(1)

def test_adapter():
    """Test the trained adapter"""
    data_path = get_processed_data_path()
    model_path = get_model_path()
    adapter_path = TRAINING_PARAMS["adapter_path"]
    
    if not os.path.exists(adapter_path):
        print(f"❌ Adapter not found: {adapter_path}")
        return
    
    print(f"\n=== Testing Adapter ===")
    
    cmd = [
        "mlx_lm.lora",
        "--model", model_path,
        "--adapter-path", adapter_path,
        "--data", data_path,
        "--test"
    ]
    
    try:
        print(f"Running test command: {' '.join(cmd)}")
        subprocess.run(cmd, check=True)
        print("✅ Adapter test completed!")
    except subprocess.CalledProcessError as e:
        print(f"❌ Adapter test failed: {e}")

def main():
    """Main training function"""
    print("=== MLX LoRA Training ===")
    
    # Create adapter directory
    os.makedirs(TRAINING_PARAMS["adapter_path"], exist_ok=True)
    
    # Train adapter
    train_lora()
    
    # Test adapter
    test_adapter()
    
    print(f"\n🎉 Training pipeline completed!")
    print(f"Adapter available at: {TRAINING_PARAMS['adapter_path']}")
    print("You can now run inference.py or benchmark.py to test the model")

if __name__ == "__main__":
    main()