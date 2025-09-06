#!/usr/bin/env python3
"""
Main script to run the complete MLX LLM fine-tuning pipeline
"""

import sys
import os

# Import modules
import download_dataset
import preprocess_multilingual_translation_dataset as preprocess_dataset
import download_model
import inference
import train
import benchmark

def main():
    """Run the complete pipeline: download -> preprocess -> inference -> train -> benchmark"""
    
    print("🚀 Starting MLX LLM Fine-tuning Pipeline")
    print("=" * 50)
    
    # Step 1: Download dataset
    print("\n⬇️ Step 1: Downloading dataset")
    print("-" * 30)
    # download_dataset.main()
    
    # Step 2: Preprocess dataset
    print("\n📊 Step 2: Preprocessing dataset")
    print("-" * 30)
    # preprocess_dataset.main()
    
    # Step 3: Download model
    print("\n📥 Step 3: Downloading model")
    print("-" * 30)
    download_model.main()
    
    # Step 4: Initial inference test
    print("\n📋 Step 4: Initial inference test")
    print("-" * 30)
    inference.main()
    
    # Step 5: Train LoRA adapter
    print("\n🎯 Step 5: Training LoRA adapter")
    print("-" * 30)
    train.main()
    
    # Step 6: Run benchmark comparison
    print("\n📊 Step 6: Running benchmark")
    print("-" * 30)
    benchmark.main()
    
    print("\n🎉 Pipeline completed successfully!")
    print("=" * 50)

if __name__ == "__main__":
    main()