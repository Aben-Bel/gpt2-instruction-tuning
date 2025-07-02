import os
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from collections import defaultdict

from helper import *
from finetuning import *
from decoder import *

# Initialize experiment tracking
results_dir = f"experiment_results_{GROUP}"
os.makedirs(results_dir, exist_ok=True)
os.makedirs(f"{results_dir}/plots", exist_ok=True)

# Define configurations
fine_tune_configs = [
    {"name": "config_A", "epochs": 2, "lr": 5e-5, "batch_size": 8},
    {"name": "config_B", "epochs": 2, "lr": 1e-5, "batch_size": 16},
    {"name": "config_C", "epochs": 2, "lr": 2e-4, "batch_size": 32},
]

# Load dataset
print("Loading dataset...")
dataset = load_and_split_dataset("tatsu-lab/alpaca", small=False)

# Fine-tune models
print("\n=== FINE-TUNING PHASE ===")
for config in fine_tune_configs:
    model_path = f"{results_dir}/fine_tuned_{config['name']}"
    if not os.path.exists(model_path):
        print(f"\nFine-tuning with {config['name']}...")
        model = GPT2Model(model_name="gpt2", max_length=128)
        model.train(
            dataset=dataset['train'],
            epochs=config['epochs'],
            batch_size=config['batch_size'],
            learning_rate=config['lr'],
            save_path=model_path
        )


print("\n=== EVALUATING MODELS WITH GENERATE_AND_EVALUATE ===")
models_to_evaluate = [
    ("pretrained", "gpt2"),
    ("finetuned_A", f"fine_tuned_config_A"),
    ("finetuned_B", f"fine_tuned_config_B"),
    ("finetuned_C", f"fine_tuned_config_C"),
]

for model_name, model_path in models_to_evaluate:
    print(f"\nEvaluating {model_name}...")
    generate_and_evaluate(
        model_name=model_path,
        max_length=256,
        batch_size=128,
        small=False
    )

all_generation_results = {}

for model_name, model_path in models_to_evaluate:
    print(f"\nGenerating with {model_name}...")
    
    # Check if the path exists for local models
    if model_name != "pretrained":
        if not os.path.exists(model_path):
            print(f"Warning: Model path {model_path} does not exist. Skipping...")
            continue
    
    # Use test_custom_decoder function
    results = test_custom_decoder(
        model_name=model_path,
        max_new_tokens=50,
        use_intruction_dataset=True
    )
    
    # Rename the output file to prevent overwriting so that we have all results for each fine tuned models
    original_filename = f"custom_decoder_results_GROUP_{GROUP}.txt"
    new_filename = f"{results_dir}/custom_decoder_results_{model_name}_GROUP_{GROUP}.txt"
    all_generation_results[model_name] = results


all_results = []

for model_name, generation_results in all_generation_results.items():
    if model_name == "pretrained":
        model_path = "gpt2"
    else:
        # Extract config letter from model name (e.g., "finetuned_A" -> "A")
        config_letter = model_name.split('_')[1]
        model_path = f"{results_dir}/fine_tuned_config_{config_letter}"
    
    # Verify model path exists before loading
    if model_name != "pretrained" and not os.path.exists(model_path):
        print(f"Warning: Model path {model_path} not found for {model_name}. Skipping metrics calculation...")
        continue
        
    model = GPT2Model(model_name=model_path, max_length=128)
    
    # Calculate perplexity once per model
    test_subset = dataset['test'].select(range(min(20, len(dataset['test']))))
    perplexity = model._calculate_perplexity(test_subset)
    
    # Group results by config
    config_groups = defaultdict(list)
    for result in generation_results:
        if result['success']:
            config_str = json.dumps(result['config'], sort_keys=True)
            config_groups[config_str].append(result)
    
    # Calculate metrics for each decoding config
    for config_str, config_results in config_groups.items():
        config = json.loads(config_str)
        
        repetition_scores = []
        diversity_scores = []
        jaccard_scores = []
        
        for result in config_results:
            generated = result['generated']
            prompt = result['prompt']
            
            # Find true output for this prompt
            true_output = ""
            for i, test_prompt in enumerate(dataset['test']['text']):
                if test_prompt == prompt and 'output' in dataset['test'].features:
                    true_output = dataset['test'][i]['output']
                    break
            
            repetition_scores.append(model._calculate_repetition_score(generated))
            diversity_scores.append(model._calculate_diversity_score(generated))
            if true_output:
                jaccard_scores.append(model._calculate_jaccard_similarity(true_output, generated))
        
        # Create a readable config name
        if config.get('do_sample', True) == False:
            config_name = "greedy"
        else:
            parts = []
            if 'temperature' in config:
                parts.append(f"temp{config['temperature']}")
            if 'top_k' in config:
                parts.append(f"k{config['top_k']}")
            if 'top_p' in config:
                parts.append(f"p{config['top_p']}")
            config_name = "_".join(parts) if parts else "default"
        
        result_entry = {
            "model": model_name,
            "decoding": config_name,
            "perplexity": perplexity,
            "avg_repetition": sum(repetition_scores) / len(repetition_scores) if repetition_scores else 0,
            "avg_diversity": sum(diversity_scores) / len(diversity_scores) if diversity_scores else 0,
            "avg_jaccard": sum(jaccard_scores) / len(jaccard_scores) if jaccard_scores else 0,
            **config
        }
        all_results.append(result_entry)
        print(f"  {model_name} - {config_name}: Perplexity={perplexity:.2f}, Diversity={result_entry['avg_diversity']:.3f}")

df = pd.DataFrame(all_results)
df.to_csv(f"{results_dir}/master_results.csv", index=False)
