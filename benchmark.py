#!/usr/bin/env python3
"""
Benchmark script for comparing base model vs fine-tuned model with adapters
"""

import os
import subprocess
import sys
import time
import json
from datetime import datetime
from config import (
    MODEL_NAME, MODEL_CACHE_DIR, MAX_TOKENS, 
    BENCHMARK_PROMPTS, TRAINING_PARAMS
)

def get_model_path():
    """Get cached model path or use HF model ID"""
    model_cache_path = os.path.join(MODEL_CACHE_DIR, MODEL_NAME.split('/')[-1])
    
    if os.path.exists(model_cache_path):
        return model_cache_path
    else:
        return MODEL_NAME

def generate_text(model_path, prompt, adapter_path=None):
    """Generate text and measure performance"""
    cmd = [
        "mlx_lm.generate",
        "--model", model_path,
        "--max-tokens", str(MAX_TOKENS),
        "--prompt", prompt
    ]
    
    if adapter_path and os.path.exists(adapter_path):
        cmd.extend(["--adapter-path", adapter_path])
    
    start_time = time.time()
    
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        end_time = time.time()
        
        # Parse output to extract generation stats
        output_lines = result.stdout.strip().split('\n')
        generated_text = ""
        prompt_stats = ""
        generation_stats = ""
        memory_usage = ""
        
        in_generated_section = False
        for line in output_lines:
            if line.startswith("=========="):
                in_generated_section = not in_generated_section
                continue
                
            if in_generated_section:
                generated_text += line + "\n"
            elif line.startswith("Prompt:"):
                prompt_stats = line
            elif line.startswith("Generation:"):
                generation_stats = line
            elif line.startswith("Peak memory:"):
                memory_usage = line
        
        return {
            "success": True,
            "generated_text": generated_text.strip(),
            "total_time": end_time - start_time,
            "prompt_stats": prompt_stats,
            "generation_stats": generation_stats,
            "memory_usage": memory_usage,
            "raw_output": result.stdout
        }
        
    except subprocess.CalledProcessError as e:
        return {
            "success": False,
            "error": str(e),
            "stderr": e.stderr
        }

def run_benchmark():
    """Run benchmark comparing base model vs adapter model"""
    model_path = get_model_path()
    adapter_path = TRAINING_PARAMS["adapter_path"]
    
    print("=== MLX LLM Benchmark ===")
    print(f"Model: {model_path}")
    print(f"Adapter: {adapter_path}")
    print(f"Test prompts: {len(BENCHMARK_PROMPTS)}")
    print(f"Timestamp: {datetime.now().isoformat()}")
    print("=" * 50)
    
    results = {
        "timestamp": datetime.now().isoformat(),
        "model_path": model_path,
        "adapter_path": adapter_path,
        "test_results": []
    }
    
    for i, prompt in enumerate(BENCHMARK_PROMPTS):
        print(f"\n--- Test {i+1}/{len(BENCHMARK_PROMPTS)} ---")
        print(f"Prompt: {prompt[:50]}...")
        
        test_result = {
            "test_id": i + 1,
            "prompt": prompt,
            "base_model": {},
            "adapter_model": {}
        }
        
        # Test base model
        print("\n🔵 Testing base model...")
        base_result = generate_text(model_path, prompt)
        test_result["base_model"] = base_result
        
        if base_result["success"]:
            print(f"✅ Base model completed in {base_result['total_time']:.2f}s")
            print(f"Generated: {base_result['generated_text'][:100]}...")
        else:
            print(f"❌ Base model failed: {base_result['error']}")
        
        # Test adapter model (if adapter exists)
        if os.path.exists(adapter_path):
            print("\n🟡 Testing adapter model...")
            adapter_result = generate_text(model_path, prompt, adapter_path)
            test_result["adapter_model"] = adapter_result
            
            if adapter_result["success"]:
                print(f"✅ Adapter model completed in {adapter_result['total_time']:.2f}s")
                print(f"Generated: {adapter_result['generated_text'][:100]}...")
            else:
                print(f"❌ Adapter model failed: {adapter_result['error']}")
        else:
            print(f"\n⚠️ Adapter not found: {adapter_path}")
            print("Run train.py first to create adapters")
            test_result["adapter_model"] = {"success": False, "error": "Adapter not found"}
        
        results["test_results"].append(test_result)
    
    # Save results to file
    results_file = f"benchmark_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n📊 Benchmark completed!")
    print(f"Results saved to: {results_file}")
    
    # Print summary
    print("\n=== Summary ===")
    successful_base = sum(1 for r in results["test_results"] if r["base_model"].get("success", False))
    successful_adapter = sum(1 for r in results["test_results"] if r["adapter_model"].get("success", False))
    
    print(f"Base model successful tests: {successful_base}/{len(BENCHMARK_PROMPTS)}")
    print(f"Adapter model successful tests: {successful_adapter}/{len(BENCHMARK_PROMPTS)}")
    
    if successful_base > 0 and successful_adapter > 0:
        avg_base_time = sum(r["base_model"]["total_time"] for r in results["test_results"] if r["base_model"].get("success", False)) / successful_base
        avg_adapter_time = sum(r["adapter_model"]["total_time"] for r in results["test_results"] if r["adapter_model"].get("success", False)) / successful_adapter
        
        print(f"Average base model time: {avg_base_time:.2f}s")
        print(f"Average adapter model time: {avg_adapter_time:.2f}s")
        print(f"Time difference: {avg_adapter_time - avg_base_time:.2f}s ({((avg_adapter_time/avg_base_time-1)*100):+.1f}%)")

def main():
    """Main benchmark function"""
    run_benchmark()

if __name__ == "__main__":
    main()