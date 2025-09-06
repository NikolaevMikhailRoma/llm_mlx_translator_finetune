#!/usr/bin/env python3
"""
Model download script
"""

import os
import subprocess
import sys
from config import MODEL_NAME, MODEL_CACHE_DIR

def download_model():
    """Download model to local cache directory"""
    os.makedirs(MODEL_CACHE_DIR, exist_ok=True)
    model_path = os.path.join(MODEL_CACHE_DIR, MODEL_NAME.split('/')[-1])
    
    if os.path.exists(model_path):
        print(f"✅ Model already cached at: {model_path}")
        return model_path
    
    print(f"📥 Downloading model to cache: {model_path}")
    print(f"Model ID: {MODEL_NAME}")
    
    cmd = [
        "huggingface-cli", "download", MODEL_NAME,
        "--local-dir", model_path,
        "--local-dir-use-symlinks", "False"
    ]
    
    try:
        subprocess.run(cmd, check=True)
        print(f"✅ Model downloaded successfully to: {model_path}")
        return model_path
    except subprocess.CalledProcessError as e:
        print(f"❌ Error downloading model: {e}")
        sys.exit(1)

def main():
    """Main download function"""
    print("=== MLX Model Download ===")
    download_model()

if __name__ == "__main__":
    main()