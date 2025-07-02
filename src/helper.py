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