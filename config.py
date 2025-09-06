# Dataset configuration
DATASET_NAME = "Youseff1987/multilingual_translation_gpt4o_gen"
DATA_DIR = "data/datasets"

# Target languages for preprocessing
TARGET_LANGUAGES = ['en', 'ru']

# Model configuration for fine-tuning
# MODEL_NAME = "mlx-community/Ministral-8B-Instruct-2410-4bit"
# MODEL_NAME = "Qwen/Qwen3-1.7B"
MODEL_NAME = "Qwen/Qwen3-4B-Instruct-2507"

# Training parameters
ADAPTER_PATH = f"adapters/{MODEL_NAME.replace('/', '_').replace('-', '_')}"

TRAINING_PARAMS = {
    "fine_tune_type": "lora",
    "batch_size": 4,
    "num_layers": 16,
    "iters": 1000,  # Reduced for quick testing
    "adapter_path": ADAPTER_PATH
}

# Model cache directory
MODEL_CACHE_DIR = "models"

# Generation configuration
MAX_TOKENS = 500

# Test prompts
TEST_PROMPT = """Translate text from English to Russian. Text to translate: 'Yo, check it out - this dude's totally rockin' a legendary greataxe in the game, and I'm like, mad jealous! 😂 Cherry-flavored energy drinks are my jam when we're grinding those economic warfare strategies online. Bruh, the way we're strategizing in this server is straight fire, no cap! These skills are gonna make our clan absolutely dominate the leaderboards, no doubt. 💯🔥'. Translation: """

# Benchmark test cases
BENCHMARK_PROMPTS = [
    "Translate text from English to Russian. Text to translate: 'Hello, how are you?'. Translation: ",
    "Translate text from English to Russian. Text to translate: 'The weather is nice today'. Translation: ",
    "Translate text from English to Russian. Text to translate: 'I love programming in Python'. Translation: ",
    TEST_PROMPT
]