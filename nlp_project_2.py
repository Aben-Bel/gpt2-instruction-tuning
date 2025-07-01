


%pip install transformers==4.52.3 datasets==3.6.0 torch==2.6.0 tqdm==4.67.1





from hashlib import new
import logging
import torch
import random
import logging
import numpy as np
from datasets import Dataset, load_dataset

GROUP = "37" # TODO: Your group number here

def load_and_split_dataset(dataset_name: str = "tatsu-lab/alpaca",
                       small: bool = False, test_size=0.2) -> Dataset:
    """
    Load a local dataset from the specified path.
    Split the dataset into training and testing sets.
    Args:
        path: Path to the dataset directory
        small: If True, load a smaller subset of the dataset for testing purposes.
    """
    logger = logging.getLogger(__name__)
    logger.info(f"Loading dataset: {dataset_name}")
    logger.info(f"Small dataset: {small}, Test size: {test_size}")

    dataset = load_dataset(dataset_name, split="train")
    logger.info(f"Original dataset size: {len(dataset)}")

    dataset = dataset.select(range(10)) if small else dataset
    if small:
        logger.info(f"Selected subset size: {len(dataset)}")


    # TODO: split the dataset into train and test sets
    # Your code here
    dataset = dataset.train_test_split(test_size=test_size)


    logger.info(f"Train set size: {len(dataset['train'])}")
    logger.info(f"Test set size: {len(dataset['test'])}")

    # TODO: remove the "### Response:" part (i.e. true/gold output) from the text in the test set
    # Your code here

    #create a list and assign it the texts in the test set
    new_list = []
    #check if each of them contains a "response part"
    for text in dataset['test']['text']:
      rindex = text.rfind("### Response:")
      #if they do: remove it
      if rindex != -1:
        new_list.append(text[:rindex])
      else:
        new_list.append(text)

    temp_data = dataset['test'].to_dict()
    temp_data['text'] = new_list
    dataset['test'] = Dataset.from_dict(temp_data)

    logger.info("Removed response parts from test set")

    print(dataset['test']['text'])

    return dataset

def setup_logging(GROUP):
    """Set up logging configuration to log to both file and console"""
    log_filename = f"log_GROUP_{GROUP}.log"

    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    file_handler = logging.FileHandler(log_filename, mode='a')
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)

    logging.basicConfig(
        level=logging.INFO,
        handlers=[file_handler, console_handler],
        format='%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )

    logger = logging.getLogger(__name__)
    logger.info(f"Logging initialized. Log file: {log_filename}")
    return logger


# For reproducibility, this should be at the very beginning of your script, do NOT change this
def set_seed(seed_value=42):
    """Set seed for reproducibility."""
    random.seed(seed_value)
    np.random.seed(seed_value)
    torch.manual_seed(seed_value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_value)

def _print(a,b):
    """Helper function"""
    logger = logging.getLogger(__name__)
    delim = "--" * 5
    message = f"{delim}\n{a}\n{b}\n{delim}"
    logger.info(message)
    print(message)

load_and_split_dataset("tatsu-lab/alpaca", False,0.2)





import logging
import torch
import torch.nn.functional as F
from transformers import GPT2Tokenizer, GPT2LMHeadModel
# from helper import *


logger = setup_logging(GROUP)
set_seed(42)  # For reproducibility, do not change

class CustomDecoder:
    def __init__(self, model_name: str = 'gpt2', device: str = None):
        self.logger = logging.getLogger(__name__)
        self.logger.info(f"Initializing CustomDecoder with model: {model_name}")

        self.tokenizer = GPT2Tokenizer.from_pretrained(model_name)
        self.model = GPT2LMHeadModel.from_pretrained(model_name)
        self.logger.info(f"Loaded tokenizer and model: {model_name}")

        self.device = device if device else torch.device("cpu")
        self.logger.info(f"Using device: {self.device}")

        self.model.to(self.device)
        self.model.eval()
        self.logger.info("Model moved to device and set to evaluation mode")

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.logger.info("Set pad_token to eos_token")

        self.logger.info(f"CustomDecoder initialized successfully")
        print(f"CustomDecoder initialized with model: {model_name} on device: {self.device}")

    def _sample_token(self, logits: torch.Tensor,
                      temperature: float = 1.0,
                      top_k: int = 0,
                      top_p: float = 0.0,
                      do_sample: bool = True) -> torch.Tensor:
        """
        Samples a token from the logits.

        Args:
            logits: Raw logits from the model (batch_size, vocab_size).
            temperature: Controls randomness. 0 means greedy.
            top_k: Filters to top_k most likely tokens. 0 means no top-k filtering.
            top_p: Nucleus sampling. Filters to the smallest set of tokens whose cumulative probability exceeds top_p. 0.0 means no top-p filtering.
            do_sample: If False, forces greedy sampling regardless of other parameters.
        Returns:
            Sampled token IDs (batch_size, 1).
        """
        self.logger.debug(f"Sampling token with params - temp: {temperature}, top_k: {top_k}, top_p: {top_p}, do_sample: {do_sample}")

        # print(logits)
        if not do_sample or temperature == 0:
            self.logger.debug("Using greedy sampling")
            # TODO: Implement greedy sampling
            next_token = torch.argmax(logits, dim=-1, keepdim=True)
            return next_token

        # TODO: Implement temperature scaling to logits
        #logits = None # Your code here

        #example logits => sunny:     3.0 cloudy:    2.5 rainy:     1.0
        # divide each of the logits by the temperature value  = > 3.0/temperature, 2.5/temperature, 1.0/temperature
        logits = logits/temperature
        # print("after logits/temp")
        #print(logits)


        self.logger.debug(f"Applied temperature scaling: {temperature}")

        # TODO: Implement top-k filtering
        if top_k > 0:
            top_k_actual = min(top_k, logits.size(-1)) # Ensure top_k is not larger than vocab size
            if top_k_actual > 0:
                # Your code here
                # sort the values in top_k_actual
                sorted_logit_values, sorted_logit_indices = torch.sort(logits, descending=True)

                # get the indicies of the first k values
                # Set all but top-k to -inf in the sorted array
                # eg: [5.0, 3.0, -inf, -inf, -inf]
                sorted_logit_values[..., top_k_actual:] = float('-inf')

                # assign -inf to all other indices that aren't in highest_k_indices
                # Restore original vocabulary order after top-k filtering
                logits = logits.scatter(-1, sorted_logit_indices, sorted_logit_values)
                # print("top-k", logits)
                self.logger.debug(f"Applied top-k filtering with k={top_k_actual}")

        # TODO: Implement top-p (nucleus) filtering
        if 0.0 < top_p < 1.0:
            self.logger.debug(f"Applying nucleus sampling with top_p={top_p}")
            # Your code here
            # hints:
            # 1. Sort logits and get cumulative probabilities
            # 2. Create a mask for tokens to remove based on cumulative probabilities
            # 3. Apply the mask to logits

            # Sort logits and get cumulative probabilities
            sorted_logit_values, sorted_logit_indices = torch.sort(logits, descending=True)
            cum_probs = torch.cumsum(F.softmax(sorted_logit_values, dim=-1), dim=-1)

            # Find where cumulative probability exceeds top_p
            # We keep tokens until cumulative prob > top_p
            sorted_indices_to_remove = cum_probs > top_p

            # Keep at least one token (the highest probability one)
            # like let's say Paris is 0.95 but the top_p is 0.9, then we will have nothing to select
            # we avoid this issue
            # Keep at least one token (the highest probability one)
            sorted_indices_to_remove[..., 0] = False
            # Set filtered tokens to -inf
            sorted_logit_values[sorted_indices_to_remove] = float('-inf')
            # Restore original token order after filtering
            logits = logits.scatter(-1, sorted_logit_indices, sorted_logit_values)

            self.logger.debug("Applied nucleus filtering")

        # apply softmax:
        # do an exponent of "math.e" raised to each of the scaled_logits  ->  e^ scaled_logits[0], e^ scaled_logits[1], e^ scaled_logits[2] then divide by their sum
        # logits = torch.nn.functional.softmax(logits,  dim=-1)

        # TODO: Implement ancestral sampling
        # Convert logits to probabilities for sampling
        probs = torch.nn.functional.softmax(logits, dim=-1)
        # Sample from probability distribution
        next_token = torch.multinomial(probs, num_samples=1)

        return next_token

    def generate(self, prompt: str,
                 max_new_tokens: int = 50,
                 temperature: float = 1.0,
                 top_k: int = 50,
                 top_p: float = 0.9,
                 do_sample: bool = True,
                 **kwargs # keep for potential future use or to pass to model.generate if used
                ):
        """
        Generates text from a prompt.
        Args:
            prompt: The initial text to start generation from.
            max_new_tokens: Maximum number of new tokens to generate.
            temperature: Softmax temperature for sampling.
            top_k: Top-k filtering.
            top_p: Nucleus (top-p) filtering.
            do_sample: Whether to sample or use greedy decoding.
        Returns:
            The generated text string.
        """
        # This method was already implemented for you
        self.logger.info("=== STARTING TEXT GENERATION ===")
        self.logger.info(f"Generation parameters:")
        self.logger.info(f"  Prompt length: {len(prompt)} characters")
        self.logger.info(f"  Max new tokens: {max_new_tokens}")
        self.logger.info(f"  Temperature: {temperature}")
        self.logger.info(f"  Top-k: {top_k}")
        self.logger.info(f"  Top-p: {top_p}")
        self.logger.info(f"  Do sample: {do_sample}")
        self.logger.info(f"  Prompt: {prompt[:100]}{'...' if len(prompt) > 100 else ''}")

        self.model.eval() # Ensure model is in eval mode
        self.logger.debug("Model set to evaluation mode")

        input_ids = self.tokenizer.encode(prompt, return_tensors='pt').to(self.device)
        self.logger.info(f"Input tokenized to {input_ids.shape[1]} tokens")
        generated_ids = input_ids.clone()

        tokens_generated = 0
        early_stop = False

        with torch.no_grad():
            self.logger.info("Starting token-by-token generation...")
            for step in range(max_new_tokens):
                outputs = self.model(input_ids=generated_ids)
                next_token_logits = outputs.logits[:, -1, :]
                current_do_sample = do_sample and temperature > 0.0

                next_token = self._sample_token(
                    next_token_logits,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    do_sample=current_do_sample
                )

                generated_ids = torch.cat((generated_ids, next_token), dim=1)
                tokens_generated += 1
                if step % 10 == 0:
                    self.logger.debug(f"Generated {step} tokens so far")

                if next_token.item() == self.tokenizer.eos_token_id:
                    self.logger.info(f"EOS token reached at step {step}")
                    early_stop = True
                    break

        self.logger.info(f"Generation completed:")
        self.logger.info(f"  Tokens generated: {tokens_generated}")
        self.logger.info(f"  Early stop (EOS): {early_stop}")
        self.logger.info(f"  Total sequence length: {generated_ids.shape[1]}")

        generated_text = self.tokenizer.decode(generated_ids[0], skip_special_tokens=True)
        self.logger.info(f"Generated text length: {len(generated_text)} characters")
        self.logger.info(f"Generated text preview: {generated_text[:200]}{'...' if len(generated_text) > 200 else ''}")
        self.logger.info("=== TEXT GENERATION COMPLETED ===")

        return generated_text


def test_custom_decoder(model_name: str=None, # use your fine-tuned model here or original gpt2
                        max_new_tokens: int=50,
                        use_intruction_dataset: bool=False):
    """Test function for CustomDecoder with logging"""
    logger = setup_logging(GROUP)
    logger.info("=== STARTING CUSTOM DECODER TEST ===")

    decoder = CustomDecoder(model_name=model_name, device=device)
    # decoder = CustomDecoder(model_name=f"./fine_tuned_gpt2_GROUP_{GROUP}") # use your fine-tuned model here
    if not use_intruction_dataset:
        test_prompts = [
            "The future of artificial intelligence is",
            "Once upon a time in a distant galaxy",
            "The key to happiness lies in"
        ]
    else:
        dataset = load_and_split_dataset("tatsu-lab/alpaca", small=True)
        test_prompts = dataset['test']['text'][:5]


    # Generation parameters to test
    test_configs = [
        {"temperature": 0.5},
        {"do_sample": False},
        {"top_k": 10},
        {"top_k": 50},
        {"top_p": 0.5},
        {"top_p": 0.95},
        {"temperature": 0.7, "top_k": 50, "top_p": 0.9, "do_sample": True},
        {"temperature": 1.0, "top_k": 40, "top_p": 0.8, "do_sample": True},

    ]

    results = []

    for i, prompt in enumerate(test_prompts):
        logger.info(f"Testing prompt {i+1}/{len(test_prompts)}: {prompt}")

        for j, config in enumerate(test_configs):
            logger.info(f"Using configuration {j+1}/{len(test_configs)}: {config}")

            try:
                generated_text = decoder.generate(
                    prompt=prompt,
                    max_new_tokens=max_new_tokens,
                    **config
                )

                result = {
                    "prompt": prompt,
                    "config": config,
                    "generated": generated_text,
                    "success": True
                }
                results.append(result)

                logger.info(f"Generation successful for prompt {i+1}, config {j+1}")

            except Exception as e:
                logger.error(f"Generation failed for prompt {i+1}, config {j+1}: {str(e)}")
                result = {
                    "prompt": prompt,
                    "config": config,
                    "error": str(e),
                    "success": False
                }
                results.append(result)

    # Save results
    results_file = f"custom_decoder_results_GROUP_{GROUP}.txt"
    with open(results_file, "w") as f:
        f.write("=== CUSTOM DECODER TEST RESULTS ===\n\n")
        for i, result in enumerate(results):
            f.write(f"Test {i+1}:\n")
            f.write(f"Prompt: {result['prompt']}\n")
            f.write(f"Config: {result['config']}\n")
            if result['success']:
                f.write(f"Generated: {result['generated']}\n")
            else:
                f.write(f"Error: {result['error']}\n")
            f.write("-" * 50 + "\n\n")

    logger.info(f"Test results saved to {results_file}")
    logger.info(f"Total tests: {len(results)}")
    logger.info(f"Successful: {sum(1 for r in results if r['success'])}")
    logger.info(f"Failed: {sum(1 for r in results if not r['success'])}")
    logger.info("=== CUSTOM DECODER TEST COMPLETED ===")

    return results

if __name__ == "__main__":

    # TODO: Analyze the results of the test_custom_decoder function on the instruction dataset

    # example usage
    global device

    # Check for MPS (Metal Performance Shaders) on Mac
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print(f"✅ Apple Silicon GPU available (M3)")
        print(f"   Using Metal Performance Shaders (MPS)")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"✅ CUDA GPU available: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("⚠️ No GPU acceleration available. Using CPU.")
        print("   Training will be slower than with GPU.")
        response = input("Continue anyway? (y/n): ")
        if response.lower() != 'y':
            raise SystemExit("Stopped. Please check your PyTorch installation.")

    print(f"\n🎯 Using device: {device}")
    test_results = test_custom_decoder(model_name="gpt2", use_intruction_dataset=True)

    # or use directly
    # decoder = CustomDecoder(model_name='gpt2')
    # result = decoder.generate(
    #     prompt="The meaning of life is",
    #     max_new_tokens=50,
    #     temperature=0.8,
    #     top_k=50,
    #     top_p=0.9
    # )
    # print(result)



from torch.utils.data import DataLoader
from transformers import GPT2LMHeadModel, GPT2Tokenizer, get_linear_schedule_with_warmup, BatchEncoding
from datasets import Dataset
import torch.nn.functional as F
from torch.optim import AdamW
from tqdm import tqdm
import os
import numpy as np
import re
# from helper import *

logger = setup_logging(GROUP)

# for reproducibility, do NOT change
set_seed(42)

class GPT2Model:
    def __init__(self, model_name="gpt2", max_length=128, device=None):
        """
        Initialize custom GPT-2 model for fine-tuning and text generation.

        Args:
            model_name: Pre-trained model name (e.g., "gpt2", "gpt2-medium")
            max_length: Maximum sequence length
            device: Device to use for training
        """
        self.logger = logging.getLogger(__name__)
        self.logger.info(f"Initializing GPT2Model with model: {model_name}")

        self.device = device if device else torch.device("cpu")
        
        self.model_name = model_name
        self.max_length = max_length


        self.model = GPT2LMHeadModel.from_pretrained(model_name).to(self.device)
        self.tokenizer = GPT2Tokenizer.from_pretrained(model_name)
        self.logger.info(f"Loaded model and tokenizer: {model_name}")

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.logger.info("Set pad_token to eos_token")

        self.model.to(self.device)
        self.logger.info(f"Using device: {self.device}")
        self.logger.info(f"Max length: {max_length}")

    def tokenize_function(self, examples: Dataset) -> BatchEncoding:
        """
        Tokenize the text data
        Args:
            examples: Dataset examples with "text" feature
        Returns:
            Tokenized BatchEncoding object
        """
        # TODO: Tokenize the input examples
        # Use tokenizer to tokenize examples["text"]
        # Truncate and pad the sequences to max_length
        # Your code here
        tokenized = self.tokenizer(
            examples["text"],
            truncation=True,
            padding=True,
            max_length=self.max_length
        )

        #  TODO: For language modeling, labels are the same as input_ids
        # Set labels equal to input_ids for language modeling
        # Your code here
        tokenized["labels"] = tokenized["input_ids"].copy()

        # TODO: Return the tokenized examples
        # Your code here
        return tokenized

    def prepare_dataset(self, dataset: Dataset, batch_size: int=4) -> DataLoader:
        """
        Prepare the dataset for training

        Args:
            dataset: HuggingFace Dataset
            batch_size: Batch size for training

        Returns:
            DataLoader object
        """
        # This function was already implemented for you
        self.logger.info(f"Preparing dataset with batch size: {batch_size}")
        tokenized_dataset = dataset.map(
            self.tokenize_function,
            batched=True,
            remove_columns=dataset.column_names
        )
        self.logger.info("Dataset tokenized successfully")

        tokenized_dataset.set_format(
            type="torch",
            columns=["input_ids", "attention_mask", "labels"]
        )

        dataloader = DataLoader(
            tokenized_dataset,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=self.data_collator
        )
        self.logger.info(f"DataLoader created with {len(dataloader)} batches")
        return dataloader

    def data_collator(self, batch: list) -> dict:
        """
        Custom data collator to handle batching
        Takes a list of examples and pads them to the maximum length in the batch.
        This is necessary for the model to accept variable-length sequences.
        The attention mask is to indicate which tokens are padding.

        Args:
            batch: List of examples from the dataset
        Returns:
            Dictionary with padded input_ids, attention_mask, and labels
        """
        # This function was already implemented for you
        input_ids = [item["input_ids"] for item in batch]
        attention_mask = [item["attention_mask"] for item in batch]
        labels = [item["labels"] for item in batch]

        input_ids = torch.nn.utils.rnn.pad_sequence(
            input_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id
        )
        attention_mask = torch.nn.utils.rnn.pad_sequence(
            attention_mask, batch_first=True, padding_value=0
        )
        labels = torch.nn.utils.rnn.pad_sequence(
            labels, batch_first=True, padding_value=-100
        )

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels
        }

    def train(self, dataset: Dataset, epochs: int=3,
              batch_size: int=4, learning_rate: float=5e-5,
              warmup_steps: int=100, save_path: str="./fine_tuned_gpt2"):
        """
        Fine-tune the GPT-2 model

        Args:
            dataset: HuggingFace Dataset
            epochs: Number of training epochs
            batch_size: Batch size for training
            learning_rate: Learning rate for optimizer
            warmup_steps: Number of warmup steps for scheduler
            save_path: Path to save the fine-tuned model
        """
        self.logger.info("=== STARTING TRAINING ===")
        self.logger.info(f"Training parameters:")
        self.logger.info(f"  Epochs: {epochs}")
        self.logger.info(f"  Batch size: {batch_size}")
        self.logger.info(f"  Learning rate: {learning_rate}")
        self.logger.info(f"  Warmup steps: {warmup_steps}")
        self.logger.info(f"  Save path: {save_path}")
        self.logger.info(f"  Dataset size: {len(dataset)}")

        dataloader = self.prepare_dataset(dataset, batch_size)
        optimizer = AdamW(self.model.parameters(), lr=learning_rate)

        total_steps = len(dataloader) * epochs
        self.logger.info(f"Total training steps: {total_steps}")

        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )

        # TODO: Complete the training loop
        self.model.train()
        total_loss = 0

        # iterate through epochs
        for epoch in range(epochs):
            epoch_loss = 0
            progress_bar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}")
            # iterate through batches
            for batch_idx, batch in enumerate(progress_bar):
                # (hints)
                # Move batch to device
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)

                # Reset optimizer gradients to 0
                optimizer.zero_grad()

                # Pass batch to model
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)

                # Calculate the loss
                loss = outputs.loss

                # Perform backward pass
                loss.backward()

                # Clip gradients to prevent exploding gradients
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)

                # Update weights using optimizer
                optimizer.step()

                # Update learning rate using scheduler
                scheduler.step()

                # Your code here
                epoch_loss += loss.item()
                total_loss += loss.item()

                # tracking the training progress, do not change
                progress_bar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'avg_loss': f'{epoch_loss/(batch_idx+1):.4f}'
                })

                # Log every 10 batches
                if batch_idx % 10 == 0:
                    self.logger.info(f"Epoch {epoch+1}, Batch {batch_idx}: loss={loss.item():.4f}")

            avg_epoch_loss = epoch_loss / len(dataloader)
            self.logger.info(f"Epoch {epoch+1} completed. Average loss: {avg_epoch_loss:.4f}")

        avg_total_loss = total_loss/(len(dataloader)*epochs)
        self.logger.info(f"Training completed. Average loss: {avg_total_loss:.4f}")

        self.save_model(save_path)

    def save_model(self, save_path: str=f"./fine_tuned_gpt2_GROUP_{GROUP}") -> None:
        """Save the fine-tuned model and tokenizer
        Args:
            save_path: Path to save the model
        Returns:
            None
        """
        # This function was already implemented for you
        self.logger.info(f"Saving model to: {save_path}")
        os.makedirs(save_path, exist_ok=True)
        self.model.save_pretrained(save_path)
        self.tokenizer.save_pretrained(save_path)
        self.logger.info(f"Model saved successfully to {save_path}")

    def generate_text(self, prompt, max_length=128):
        """
        Generate text using the fine-tuned model

        Tokenizes the input prompt and generates text using the model.
        The generated text is decoded and returned as a list of strings.
        The model is set to evaluation mode to disable dropout and other training-specific behaviors.

        Args:
            prompt: Input text prompt
            max_length: Maximum length of generated text
            temperature: Sampling temperature
            num_return_sequences: Number of sequences to generate

        Returns:
            List of generated texts
        """
        # This function was already implemented for you
        self.model.eval()

        inputs = self.tokenizer.encode(prompt, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                inputs,
                max_length=max_length,
                pad_token_id=self.tokenizer.eos_token_id
            )

        generated_texts = []
        for output in outputs:
            text = self.tokenizer.decode(output, skip_special_tokens=True)
            generated_texts.append(text)

        return generated_texts


    def _calculate_perplexity(self, test_dataset: Dataset, batch_size: int=4):
        """
        Calculate perplexity on test dataset
        Returns:
            Perplexity score (float)
        """
        self.logger.info("Calculating perplexity...")
        self.model.eval()
        test_dataloader = self.prepare_dataset(test_dataset, batch_size)
        total_loss = 0
        total_tokens = 0
        # TODO: Complete the method
        with torch.no_grad():
            for batch_idx, batch in enumerate(tqdm(test_dataloader, desc="Calculating perplexity")):
                # Your code here
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)

                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs.loss

                num_valid_tokens = (labels != -100).sum().item()
                total_loss += loss.item() * num_valid_tokens
                
                total_tokens += (labels != -100).sum().item()

        avg_loss = total_loss / total_tokens
        perplexity = np.exp(avg_loss)
        self.logger.info(f"Perplexity: {perplexity:.4f}")
        return perplexity

    def _calculate_repetition_score(self, generated_text):
        """Calculate repetition score
        (percentage of repeated bi-grams and tri-grams-grams in the generated text)"""
        words = set(re.findall(r'\w+', generated_text.lower()))
        if len(words) < 4:
            return 0.0
        # TODO: Implement the method
        # Your code here
        words_list = re.findall(r'\w+', generated_text.lower())
        if len(words_list) < 3:
            return 0.0

        bigrams = [tuple(words_list[i:i+2]) for i in range(len(words_list)-1)]
        trigrams = [tuple(words_list[i:i+3]) for i in range(len(words_list)-2)]

        total_ngrams = len(bigrams) + len(trigrams)
        unique_ngrams = len(set(bigrams)) + len(set(trigrams))

        if total_ngrams == 0:
            return 0.0

        repetition_score = 1.0 - (unique_ngrams / total_ngrams)
        return repetition_score

    def _calculate_diversity_score(self, generated_text):
        """Calculate lexical diversity (unique words / total words)"""
        words = set(re.findall(r'\w+', generated_text.lower()))
        # TODO: Implement the method
        # Your code here
        words_list = re.findall(r'\w+', generated_text.lower())
        if len(words_list) == 0:
            return 0.0

        unique_words = set(words_list)
        diversity_score = len(unique_words) / len(words_list)
        return diversity_score

    def _calculate_jaccard_similarity(self, true_text, generated_text):
        """Calculate Jaccard similarity between two texts"""
        true_words = set(re.findall(r'\w+', true_text.lower()))
        generated_words = set(re.findall(r'\w+', generated_text.lower()))
        # TODO: Implement the method
        # Your code here
        if len(true_words) == 0 and len(generated_words) == 0:
            return 1.0

        intersection = true_words.intersection(generated_words)
        union = true_words.union(generated_words)

        if len(union) == 0:
            return 0.0

        jaccard_similarity = len(intersection) / len(union)
        return jaccard_similarity

    def _calculate_generation_metrics(self, test_dataset):
        """Calculate generation quality metrics"""
        # This method was already implemented for you
        self.logger.info("Calculating generation metrics...")
        repetition_scores = []
        diversity_scores = []
        jaccard_scores = []

        outputs = []
        for idx, example in enumerate(tqdm(test_dataset, desc="Calculating generation metrics")):
            prompt = example["text"]
            true_output = example['output']

            try:
                generated_texts = self.generate_text(
                    prompt=prompt,
                    max_length=self.max_length
                )

                if generated_texts:
                    generated = generated_texts[0]
                    outputs.append(generated)
                    repetition = self._calculate_repetition_score(generated)
                    repetition_scores.append(repetition)

                    diversity = self._calculate_diversity_score(generated)
                    diversity_scores.append(diversity)

                    jaccard_similarity = self._calculate_jaccard_similarity(true_output, generated)
                    jaccard_scores.append(jaccard_similarity)

                    if idx % 100 == 0:
                        self.logger.info(f"Processed {idx} examples for generation metrics")

            except Exception as e:
                self.logger.warning(f"Error processing example {idx}: {str(e)}")
                continue

        outputs_file = f"generated_outputs_{self.model_name}_{GROUP}.txt"
        with open(outputs_file, "w") as f:
            for output in outputs:
                f.write(output + "\n")
        self.logger.info(f"Saved generated outputs to {outputs_file}")

        metrics = {
            "avg_repetition_score": np.mean(repetition_scores) if repetition_scores else 0.0,
            "avg_diversity_score": np.mean(diversity_scores) if diversity_scores else 0.0,
            "avg_jaccard_similarity": np.mean(jaccard_scores) if jaccard_scores else 0.0
        }
        self.logger.info(f"Generation metrics calculated: {metrics}")
        return metrics

    def evaluate(self, test_dataset: Dataset, batch_size: int=4):
        """
        Evaluate the model on test dataset

        Args:
            test_dataset: HuggingFace Dataset for evaluation
            batch_size: Batch size for evaluation
            max_gen_length: Maximum length for text generation (for BLEU calculation)
            num_samples_bleu: Number of samples to use for BLEU score calculation

        Returns:
            Dictionary containing perplexity and BLEU score
        """
        # This method was already implemented for you
        self.logger.info("=== STARTING EVALUATION ===")
        self.logger.info(f"Test dataset size: {len(test_dataset)}")
        self.logger.info(f"Batch size: {batch_size}")

        generation_metrics = self._calculate_generation_metrics(test_dataset)
        results = {
            "perplexity": self._calculate_perplexity(test_dataset, batch_size),
            **generation_metrics
        }

        self.logger.info("=== EVALUATION RESULTS ===")
        print(f"Evaluation Results:")
        for k, v in results.items():
            self.logger.info(f"{k}: {v:.4f}")
            print(f"{k}: {v:.4f}")

        results_file = f"evaluation_results_{self.model_name}_{GROUP}.txt"
        with open(results_file, "w") as f:
            for k, v in results.items():
                f.write(f"{k}: {v:.4f}\n")
        self.logger.info(f"Evaluation results saved to {results_file}")
        print(f"Evaluation results saved to {results_file}")

        return results


def fine_tune(model_name: str='gpt2',
              dataset: Dataset=None,
              max_length: int=128,
              epochs: int=1,
              batch_size: int=8,
              lr: float=5e-5,
              warmup_steps: int=100,
              ):
    """
    Fine-tune the GPT-2 model on the provided dataset.
    Args:
        model_name: Pre-trained model name (e.g., "gpt2", "gpt2-medium")
        dataset: HuggingFace Dataset for fine-tuning
        max_length: Maximum sequence length for text generation
        epochs: Number of training epochs
        batch_size: Batch size for training
        lr: Learning rate for optimizer
        warmup_steps: Number of warmup steps for scheduler
    """
    logger = setup_logging(GROUP)
    logger.info("=== STARTING FINE-TUNING PROCESS ===")
    logger.info(f"Parameters:")
    logger.info(f"  Model: {model_name}")
    logger.info(f"  Max length: {max_length}")
    logger.info(f"  Epochs: {epochs}")
    logger.info(f"  Batch size: {batch_size}")
    logger.info(f"  Learning rate: {lr}")
    logger.info(f"  Warmup steps: {warmup_steps}")

    train_dataset = dataset['train']
    model = GPT2Model(model_name=model_name, max_length=max_length)

    logger.info(f"Fine-tuning {model_name} model...")
    print(f"Fine-tuning {model_name} model...")
    model.train(
        dataset=dataset['train'],
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=lr,
        warmup_steps=warmup_steps
    )

    logger.info("Evaluating fine-tuned GPT-2 model...")
    print("Evaluating fine-tuned GPT-2 model...")
    model.evaluate(
            test_dataset=train_dataset,
            batch_size=batch_size
        )
    logger.info("=== FINE-TUNING PROCESS COMPLETED ===")


def generate_and_evaluate(model_name: str='gpt2',
              max_length: int=128,
              batch_size: int=8,
              small: bool=False,
              ):
    """
    Generate and evaluate the GPT-2 model on the test dataset.
    Args:
        model_name: Pre-trained or fine-tuned model name (e.g., "gpt2", "fine_tuned_gpt2_GROUP_XX")
        max_length: Maximum sequence length for text generation
        batch_size: Batch size for evaluation
        small: If True, use a smaller subset of the dataset for testing purposes.
    """
    logger = setup_logging(GROUP)
    logger.info("=== STARTING GENERATE AND EVALUATE ===")
    logger.info(f"Model: {model_name}")
    logger.info(f"Max length: {max_length}")
    logger.info(f"Batch size: {batch_size}")
    logger.info(f"Small dataset: {small}")

    dataset = load_and_split_dataset(small=small)
    test_dataset = dataset['test']

    model = GPT2Model(model_name=model_name, max_length=max_length)

    logger.info(f"Evaluating {model_name} model...")
    print(f"Evaluating {model_name} model...")
    model.evaluate(
            test_dataset=test_dataset,
            batch_size=batch_size,
        )
    logger.info("=== GENERATE AND EVALUATE COMPLETED ===")



import os
import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from collections import defaultdict

# Initialize experiment tracking
results_dir = f"experiment_results_{GROUP}"
os.makedirs(results_dir, exist_ok=True)
os.makedirs(f"{results_dir}/plots", exist_ok=True)

# Define configurations
fine_tune_configs = [
    {"name": "config_A", "epochs": 2, "lr": 5e-5, "batch_size": 8},
    {"name": "config_B", "epochs": 3, "lr": 3e-5, "batch_size": 4},
    {"name": "config_C", "epochs": 2, "lr": 2e-4, "batch_size": 32},
]

# Load dataset
print("Loading dataset...")
dataset = load_and_split_dataset("tatsu-lab/alpaca", small=False)

# 1. Fine-tune models (same as before)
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

# 2. Use test_custom_decoder for generation
print("\n=== GENERATION PHASE ===")
# FIXED: Corrected the model paths to match the saved model names
models_to_test = [
    {"name": "pretrained", "path": "gpt2"},
    {"name": "finetuned_A", "path": f"{results_dir}/fine_tuned_config_A"},  # Fixed path
    {"name": "finetuned_B", "path": f"{results_dir}/fine_tuned_config_B"},  # Fixed path
    {"name": "finetuned_C", "path": f"{results_dir}/fine_tuned_config_C"},  # Fixed path
]

all_generation_results = {}

# Generate outputs using your existing function
for model_config in models_to_test:
    print(f"\nGenerating with {model_config['name']}...")
    
    # Check if the path exists for local models
    if model_config['name'] != "pretrained":
        if not os.path.exists(model_config['path']):
            print(f"Warning: Model path {model_config['path']} does not exist. Skipping...")
            continue
    
    # Use your test_custom_decoder function
    results = test_custom_decoder(
        model_name=model_config['path'],
        max_new_tokens=50,
        use_intruction_dataset=True  # Note: there's a typo here - should be 'instruction'
    )
    
    # Rename the output file to prevent overwriting
    original_filename = f"custom_decoder_results_GROUP_{GROUP}.txt"
    new_filename = f"{results_dir}/custom_decoder_results_{model_config['name']}_GROUP_{GROUP}.txt"
    
    if os.path.exists(original_filename):
        os.rename(original_filename, new_filename)
        print(f"  Saved generation results to: {new_filename}")
    else:
        print(f"  Warning: Could not find output file {original_filename}")
    
    all_generation_results[model_config['name']] = results

# 3. Calculate metrics for generated outputs
print("\n=== CALCULATING METRICS ===")
all_results = []

for model_name, generation_results in all_generation_results.items():
    # FIXED: Corrected model path construction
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

# 4. Save and visualize
df = pd.DataFrame(all_results)
df.to_csv(f"{results_dir}/master_results.csv", index=False)

# Add sample outputs comparison
print("\n=== GENERATING SAMPLE OUTPUTS ===")
sample_outputs_file = f"{results_dir}/sample_outputs_comparison.txt"
with open(sample_outputs_file, "w") as f:
    f.write("SAMPLE OUTPUTS COMPARISON\n")
    f.write("=" * 80 + "\n\n")
    
    # Get first prompt from each model's results
    for model_name, generation_results in all_generation_results.items():
        if generation_results and len(generation_results) > 0:
            f.write(f"MODEL: {model_name}\n")
            f.write("-" * 40 + "\n")
            
            # Show first result for each unique config
            shown_configs = set()
            for result in generation_results[:8]:  # Show up to 8 examples
                if result['success']:
                    config_str = json.dumps(result['config'], sort_keys=True)
                    if config_str not in shown_configs:
                        shown_configs.add(config_str)
                        f.write(f"Config: {result['config']}\n")
                        f.write(f"Prompt: {result['prompt'][:100]}...\n")
                        f.write(f"Generated: {result['generated'][len(result['prompt']):][:150]}...\n\n")
            
            f.write("\n")

# 5. Generate plots
print("\n=== GENERATING PLOTS ===")

# Only generate plots if we have results
if len(df) > 0:
    # Metrics heatmap
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    metrics = ['perplexity', 'avg_repetition', 'avg_diversity', 'avg_jaccard']
    for idx, metric in enumerate(metrics):
        ax = axes[idx//2, idx%2]
        pivot = df.pivot(index='model', columns='decoding', values=metric)
        if not pivot.empty:
            sns.heatmap(pivot, annot=True, fmt='.3f', cmap='coolwarm', ax=ax)
            ax.set_title(f'{metric.replace("_", " ").title()}')
    plt.tight_layout()
    plt.savefig(f"{results_dir}/plots/metrics_heatmap.png", dpi=300)
    plt.close()

    # Perplexity comparison bar plot
    plt.figure(figsize=(10, 6))
    df_grouped = df.groupby('model')['perplexity'].first()
    if not df_grouped.empty:
        df_grouped.plot(kind='bar', color=['blue', 'green', 'orange', 'red'])
        plt.title('Perplexity Comparison Across Models')
        plt.ylabel('Perplexity')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(f"{results_dir}/plots/perplexity_comparison.png", dpi=300)
        plt.close()

    # 6. Generate summary report
    best_overall = df.loc[df['perplexity'].idxmin()]
    best_diversity = df.loc[df['avg_diversity'].idxmax()]

    with open(f"{results_dir}/summary_report.txt", "w") as f:
        f.write("EXPERIMENT SUMMARY\n")
        f.write(f"Total experiments run: {len(df)}\n\n")
        f.write(f"BEST OVERALL (lowest perplexity):\n")
        f.write(f"  Model: {best_overall['model']}\n")
        f.write(f"  Decoding: {best_overall['decoding']}\n")
        f.write(f"  Perplexity: {best_overall['perplexity']:.2f}\n\n")
        f.write(f"BEST DIVERSITY:\n")
        f.write(f"  Model: {best_diversity['model']}\n")
        f.write(f"  Decoding: {best_diversity['decoding']}\n")
        f.write(f"  Diversity: {best_diversity['avg_diversity']:.3f}\n")
else:
    print("Warning: No results to plot. Check if models were trained and generation was successful.")

print(f"\n✅ ALL EXPERIMENTS COMPLETE!")
print(f"📊 Results saved in: {results_dir}/")
print(f"📈 Check master_results.csv for all metrics")
print(f"📝 Check sample_outputs_comparison.txt for qualitative analysis")
print(f"📃 Individual model outputs saved as custom_decoder_results_<model_name>_GROUP_{GROUP}.txt")
print(f"🎨 Check plots/ folder for visualizations")



