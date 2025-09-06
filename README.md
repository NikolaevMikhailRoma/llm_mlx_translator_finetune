# LLM Fine-tuning with MLX

Universal fine-tuning pipeline for language models using LoRA and Apple MLX framework. Configured for bidirectional English-Russian translation, but adaptable to other language pairs.

## Structure
```
├── config.py                      # Model and training configuration
├── download_dataset.py            # Download multilingual translation dataset
├── preprocess_multilingual_translation_dataset.py  # Preprocess data for training
├── download_model.py              # Download and store model locally
├── train.py                       # LoRA fine-tuning script
├── inference.py                   # Test model inference
├── benchmark.py                   # Evaluate model performance
├── main.py                        # Full pipeline runner
├── requirements.txt               # Python dependencies
├── data/datasets/                 # Dataset storage
├── models/                        # Model storage
└── adapters/                      # Trained LoRA adapters
```

## Setup
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Configuration
Edit `config.py`:
- `MODEL_NAME`: Language model to fine-tune (supports various HuggingFace models)
- `TARGET_LANGUAGES`: ['en', 'ru'] for English-Russian (changeable to other pairs)
- `DATASET_NAME`: Translation dataset (current: multilingual_translation_gpt4o_gen)
- `TRAINING_PARAMS`: Batch size, iterations, LoRA layers

## Training
Trains model for bidirectional translation (EN→RU and RU→EN by default):
```bash
python main.py              # Run full pipeline
# OR step by step:
python download_dataset.py  # Download dataset
python preprocess_*.py      # Prepare training data
python train.py             # Train LoRA adapter
python benchmark.py         # Test results
```

## Other Language Pairs
To use different languages, update `TARGET_LANGUAGES` in `config.py` and find a suitable translation dataset. You may need to modify the preprocessing script for different dataset formats.

## Requirements
- macOS with Apple Silicon
- Python 3.10+
- MLX framework