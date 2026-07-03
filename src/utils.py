import os
import random
import json
import logging
import numpy as np
import torch

def setup_logging(log_file: str = "bert_ner.log") -> logging.Logger:
    """
    Sets up a standardized logging configuration for the BERT NER project.
    
    EDUCATIONAL EXPLANATION:
    - What the code does: Configures python's logging module to log messages to both the console and a file.
    - Why it is needed: Real-time logging is vital for monitoring model training, especially for large transformer models
      where training can be slow or encounter memory/runtime exceptions.
    - Relation to BERT: Helps track metrics (loss, F1 score) at each epoch to detect training issues like gradient explosion
      or catastrophic forgetting during fine-tuning.
    """
    # Create logger
    logger = logging.getLogger("BERT_NER")
    logger.setLevel(logging.INFO)
    
    # Avoid duplicate handlers if logger is already configured
    if not logger.handlers:
        # Formatter
        formatter = logging.Formatter(
            "[%(asctime)s] %(levelname)s [%(name)s:%(filename)s:%(lineno)d] - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
        
        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
        
        # File handler
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        
    return logger

def set_seed(seed: int = 42):
    """
    Sets random seeds for reproducibility across random, numpy, and PyTorch (CPU + GPU).
    
    EDUCATIONAL EXPLANATION:
    - What the code does: Pins the random number generators of Python, NumPy, and PyTorch to a fixed seed, 
      and configures PyTorch backends to be deterministic.
    - Why it is needed: Deep learning involves many stochastic elements: initial weights of classification heads, 
      dataset shuffling, and dropout layers. Without pinning the seed, training run results will vary, making it 
      impossible to isolate the impact of hyperparameter changes.
    - Relation to BERT: In fine-tuning, the pre-trained BERT weights are stable, but the new linear token-classification
      head weights are initialized randomly. Pinned seeds guarantee this random initialization is identical across runs.
    """
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # if using multi-GPU
    
    # Configure PyTorch backends for deterministic behavior
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    # Set MPS seed if Apple Silicon GPU is available
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)

def save_json(data: dict, filepath: str):
    """
    Saves a dictionary as a JSON file. Useful for storing tag-to-id mappings.
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=4, ensure_ascii=False)

def load_json(filepath: str) -> dict:
    """
    Loads a JSON file as a dictionary.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"JSON file not found at: {filepath}")
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)
