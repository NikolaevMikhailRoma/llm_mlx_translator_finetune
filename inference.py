#!/usr/bin/env python3
"""
Model inference script with local model caching
"""

import os
import subprocess
import sys
from config import MODEL_NAME, MODEL_CACHE_DIR, MAX_TOKENS, TEST_PROMPT

def download_model_to_cache():
    """Download model to local cache directory"""
    os.makedirs(MODEL_CACHE_DIR, exist_ok=True)
    model_path = os.path.join(MODEL_CACHE_DIR, MODEL_NAME.split('/')[-1])
    
    if os.path.exists(model_path):
        print(f"Model already cached at: {model_path}")
        return model_path
    
    print(f"Downloading model to cache: {model_path}")
    cmd = [
        "huggingface-cli", "download", MODEL_NAME,
        "--local-dir", model_path,
        "--local-dir-use-symlinks", "False"
    ]
    
    try:
        subprocess.run(cmd, check=True)
        print(f"Model downloaded successfully to: {model_path}")
        return model_path
    except subprocess.CalledProcessError as e:
        print(f"Error downloading model: {e}")
        sys.exit(1)

def generate_text(model_path, prompt, adapter_path=None):
    """Generate text using mlx_lm.generate"""
    cmd = [
        "mlx_lm.generate",
        "--model", model_path,
        "--max-tokens", str(MAX_TOKENS),
        "--prompt", prompt
    ]
    
    if adapter_path and os.path.exists(adapter_path):
        cmd.extend(["--adapter-path", adapter_path])
        print(f"Using adapter: {adapter_path}")
    else:
        print("Using base model without adapter")
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return result.stdout
    except subprocess.CalledProcessError as e:
        print(f"Error generating text: {e}")
        print(f"stderr: {e.stderr}")
        return None

def main():
    """Main inference function"""
    print("=== MLX LLM Inference ===")
    
    # Download and cache model
    model_path = download_model_to_cache()
    
    # Test generation
    print("\n--- Testing base model ---")
    output = generate_text(model_path, TEST_PROMPT)
    if output:
        print("Generated text:")
        print(output)
    
    # Check if adapter exists (but don't test yet)
    adapter_path = "adapters"
    if os.path.exists(adapter_path) and os.path.exists(os.path.join(adapter_path, "adapter_config.json")):
        print(f"\n--- Adapter found: {adapter_path} ---")
        print("Adapter is available for training comparison")
    else:
        print(f"\n--- No adapter found: {adapter_path} ---")
        print("Adapter will be created during training step")

if __name__ == "__main__":
    main()