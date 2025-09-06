import json
import os
import random
from datasets import load_dataset
from config import DATASET_NAME, DATA_DIR, TARGET_LANGUAGES

def get_language_name(lang_code):
    """Convert language code to full language name"""
    language_map = {
        'en': 'English',
        'ru': 'Russian',
        'es': 'Spanish',
        'fr': 'French',
        'de': 'German',
        'it': 'Italian',
        'pt': 'Portuguese',
        'zh': 'Chinese',
        'ja': 'Japanese',
        'ko': 'Korean',
        'ar': 'Arabic',
        'hi': 'Hindi',
        'th': 'Thai',
        'vi': 'Vietnamese',
        'id': 'Indonesian',
        'ms': 'Malay',
        'tl': 'Filipino',
        'nl': 'Dutch',
        'sv': 'Swedish',
        'da': 'Danish',
        'no': 'Norwegian',
        'fi': 'Finnish',
        'pl': 'Polish',
        'cs': 'Czech',
        'sk': 'Slovak',
        'hu': 'Hungarian',
        'ro': 'Romanian',
        'bg': 'Bulgarian',
        'hr': 'Croatian',
        'sr': 'Serbian',
        'sl': 'Slovenian',
        'lt': 'Lithuanian',
        'lv': 'Latvian',
        'et': 'Estonian',
        'mt': 'Maltese',
        'ga': 'Irish',
        'cy': 'Welsh',
        'is': 'Icelandic',
        'tr': 'Turkish',
        'he': 'Hebrew',
        'fa': 'Persian',
        'ur': 'Urdu',
        'bn': 'Bengali',
        'ta': 'Tamil',
        'te': 'Telugu',
        'ml': 'Malayalam',
        'kn': 'Kannada',
        'gu': 'Gujarati',
        'pa': 'Punjabi',
        'or': 'Odia',
        'as': 'Assamese',
        'ne': 'Nepali',
        'si': 'Sinhala',
        'my': 'Myanmar',
        'km': 'Khmer',
        'lo': 'Lao',
        'ka': 'Georgian',
        'am': 'Amharic',
        'sw': 'Swahili',
        'zu': 'Zulu',
        'af': 'Afrikaans',
        'eu': 'Basque',
        'ca': 'Catalan',
        'gl': 'Galician'
    }
    return language_map.get(lang_code, lang_code.upper())

def create_training_example(system_prompt, user_text, assistant_text):
    """Create a training example in chat format"""
    return {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": assistant_text}
        ]
    }

def preprocess_multilingual_translation_dataset(dataset, target_languages=None):
    """
    Preprocess multilingual translation dataset from Youseff1987/multilingual_translation_gpt4o_gen
    Creates training examples for fine-tuning translation models
    
    Args:
        dataset: HuggingFace dataset
        target_languages: List of target languages to filter (e.g., ['en', 'ru'])
    
    Returns:
        List of training examples in chat format
    """
    if target_languages is None:
        target_languages = TARGET_LANGUAGES
    
    training_examples = []
    statistics = {
        'total_original_examples': 0,
        'filtered_examples': 0,
        'generated_training_examples': 0,
        'language_pairs': {},
        'topics': {}
    }
    
    # Get the train split
    if 'train' in dataset:
        data = dataset['train']
    else:
        split_name = list(dataset.keys())[0]
        data = dataset[split_name]
    
    statistics['total_original_examples'] = len(data)
    
    for example in data:
        origin_lang = example['origin_language']
        target_lang = example['target_language']
        
        # Filter by target languages if specified - both languages must be in target list
        if target_languages and not (origin_lang in target_languages and target_lang in target_languages):
            continue
            
        statistics['filtered_examples'] += 1
        
        topic = example.get('topic', 'Unknown')
        statistics['topics'][topic] = statistics['topics'].get(topic, 0) + 1
        
        origin_lang_name = get_language_name(origin_lang)
        target_lang_name = get_language_name(target_lang)
        
        # Create two training examples from each dataset row
        
        # Example 1: Origin -> Target translation
        system_prompt_1 = f"Translate text from {origin_lang_name} to {target_lang_name}"
        training_example_1 = create_training_example(
            system_prompt_1,
            example['origin_text'],
            example['translated_text']
        )
        training_examples.append(training_example_1)
        
        # Example 2: Target -> Origin translation (reverse)
        system_prompt_2 = f"Translate text from {target_lang_name} to {origin_lang_name}"
        training_example_2 = create_training_example(
            system_prompt_2,
            example['translated_text'],
            example['origin_text']
        )
        training_examples.append(training_example_2)
        
        statistics['generated_training_examples'] += 2
    
    # Count actual language pairs in generated training examples
    for example in training_examples:
        system_msg = example['messages'][0]['content']
        # Extract direction from system message
        if "from English to Russian" in system_msg:
            pair_key = "en->ru"
        elif "from Russian to English" in system_msg:
            pair_key = "ru->en"
        else:
            continue
        statistics['language_pairs'][pair_key] = statistics['language_pairs'].get(pair_key, 0) + 1
    
    return training_examples, statistics

def create_text_format_data(training_examples):
    """Convert chat format to single text format similar to medical diagnosis example"""
    text_data = []
    
    for example in training_examples:
        system_msg = example['messages'][0]['content']
        user_msg = example['messages'][1]['content']
        assistant_msg = example['messages'][2]['content']
        
        # Create single text prompt in format similar to medical example
        prompt = f"{system_msg}. Text to translate: '{user_msg}'. Translation: {assistant_msg}"
        text_data.append({"text": prompt})
    
    # Shuffle the data
    random.shuffle(text_data)
    return text_data

def split_and_save_text_format(text_data, output_dir):
    """Split data into train/test/valid and save as JSONL files"""
    # Calculate split indices (2/3 train, 1/6 test, 1/6 valid)
    total_records = len(text_data)
    train_split = int(total_records * 2 / 3)
    test_split = int(total_records * 1 / 6)
    
    print(f"Data splits: train={train_split}, test={test_split}, valid={total_records - train_split - test_split}")
    
    # Split the data
    train_data = text_data[:train_split]
    test_data = text_data[train_split:train_split + test_split]
    valid_data = text_data[train_split + test_split:]
    
    # Save split data to JSONL files
    os.makedirs(output_dir, exist_ok=True)
    
    datasets = {
        'train': train_data,
        'test': test_data, 
        'valid': valid_data
    }
    
    for split_name, data in datasets.items():
        file_path = f"{output_dir}/{split_name}.jsonl"
        with open(file_path, 'w', encoding='utf-8') as f:
            for entry in data:
                json.dump(entry, f, ensure_ascii=False)
                f.write('\n')
        print(f"{split_name.capitalize()} dataset saved to: {file_path} ({len(data)} examples)")

def save_training_dataset(training_examples, output_path, dataset_name_suffix="multilingual_translation"):
    """Save training examples in JSONL format"""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        for example in training_examples:
            json.dump(example, f, ensure_ascii=False)
            f.write('\n')
    
    print(f"Training dataset saved to: {output_path}")

def print_dataset_statistics(statistics):
    """Print comprehensive dataset statistics"""
    print(f"\n=== MULTILINGUAL TRANSLATION DATASET STATISTICS ===")
    print(f"Original dataset examples: {statistics['total_original_examples']:,}")
    print(f"Filtered examples (matching target languages): {statistics['filtered_examples']:,}")
    print(f"Generated training examples: {statistics['generated_training_examples']:,}")
    print(f"Expansion ratio: {statistics['generated_training_examples'] / max(statistics['filtered_examples'], 1):.1f}x")
    
    print(f"\n=== LANGUAGE PAIRS ===")
    sorted_pairs = sorted(statistics['language_pairs'].items(), key=lambda x: x[1], reverse=True)
    for pair, count in sorted_pairs[:10]:  # Top 10 pairs
        print(f"{pair}: {count:,}")
    if len(sorted_pairs) > 10:
        print(f"... and {len(sorted_pairs) - 10} more language pairs")
    
    print(f"\n=== TOPICS ===")
    sorted_topics = sorted(statistics['topics'].items(), key=lambda x: x[1], reverse=True)
    for topic, count in sorted_topics[:10]:  # Top 10 topics
        print(f"{topic}: {count:,}")
    if len(sorted_topics) > 10:
        print(f"... and {len(sorted_topics) - 10} more topics")

def show_training_examples(training_examples, num_examples=3):
    """Show sample training examples"""
    print(f"\n=== SAMPLE TRAINING EXAMPLES (Chat Format) ===")
    for i, example in enumerate(training_examples[:num_examples]):
        print(f"\n--- Example {i+1} ---")
        for message in example['messages']:
            role = message['role'].upper()
            content = message['content'][:100] + "..." if len(message['content']) > 100 else message['content']
            print(f"{role}: {content}")

def show_text_format_examples(text_data, num_examples=3):
    """Show sample text format examples"""
    print(f"\n=== SAMPLE TRAINING EXAMPLES (Text Format) ===")
    for i, example in enumerate(text_data[:num_examples]):
        print(f"\n--- Example {i+1} ---")
        content = example['text'][:200] + "..." if len(example['text']) > 200 else example['text']
        print(f"TEXT: {content}")

def cleanup_lock_files(data_dir):
    """Remove HuggingFace cache lock files"""
    import glob
    lock_files = glob.glob(f"{data_dir}/*.lock")
    for lock_file in lock_files:
        try:
            os.remove(lock_file)
            print(f"Removed lock file: {lock_file}")
        except:
            pass

if __name__ == "__main__":
    # Load the dataset
    print(f"Loading dataset: {DATASET_NAME}")
    dataset = load_dataset(DATASET_NAME, cache_dir=DATA_DIR)
    
    # Preprocess the dataset
    print(f"Preprocessing dataset for languages: {TARGET_LANGUAGES}")
    training_examples, statistics = preprocess_multilingual_translation_dataset(dataset, TARGET_LANGUAGES)
    
    # Show examples in chat format
    show_training_examples(training_examples)
    
    # Print statistics
    print_dataset_statistics(statistics)
    
    # Save chat format dataset
    dataset_folder = f"{DATA_DIR}/Youseff1987___multilingual_translation_gpt4o_gen/processed"
    os.makedirs(dataset_folder, exist_ok=True)
    chat_output_path = f"{dataset_folder}/en_ru_finetune_ready_chat.jsonl"
    save_training_dataset(training_examples, chat_output_path)
    
    # Create and save text format dataset with splits
    print(f"\n=== CREATING TEXT FORMAT DATASET ===")
    text_data = create_text_format_data(training_examples)
    show_text_format_examples(text_data)
    
    # Save text format with train/test/valid splits
    text_output_dir = f"{dataset_folder}/text_format"
    split_and_save_text_format(text_data, text_output_dir)
    
    # Clean up lock files
    cleanup_lock_files(DATA_DIR)
    
    print(f"\n=== PROCESSING COMPLETE ===")
    print(f"✅ EN-RU Translation Dataset prepared in TWO formats!")
    print(f"📁 Chat format: {chat_output_path}")
    print(f"📁 Text format (split): {text_output_dir}/")
    print(f"📊 Ready for training with {len(training_examples):,} examples")
    print(f"🎯 Optimized for English ↔ Russian translation tasks")