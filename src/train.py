import os
import sys
import logging
import numpy as np
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    TrainingArguments,
    Trainer,
    DataCollatorForTokenClassification,
    EarlyStoppingCallback
)
from seqeval.metrics import precision_score, recall_score, f1_score, accuracy_score

# Add project root to path if running directly
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import setup_logging, set_seed, save_json
from src.dataset import load_ner_dataset, tokenize_and_align_labels

# Initialize logging
logger = setup_logging()

def main():
    logger.info("Starting BERT NER fine-tuning pipeline...")
    
    # 1. Reproducibility
    set_seed(42)
    
    # 2. Set Device
    # EDUCATIONAL EXPLANATION:
    # - What the code does: Automatically selects the best hardware backend (CUDA for Nvidia, MPS for Apple Silicon, CPU as fallback).
    # - Why it is needed: BERT is a deep transformer network with 110M parameters. Training on a CPU is extremely slow,
    #   whereas GPUs parallelize matrix multiplication (tensor operations) to speed up training by 10x-50x.
    # - Relation to BERT: Self-attention involves computing large query-key-value dot-product matrices, which are highly parallelizable.
    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    logger.info(f"Using training device backend: {device.upper()}")
    
    # 3. Load dataset
    dataset, label_list, label2id, id2label = load_ner_dataset()
    
    # Create saved_model directory early
    save_dir = "saved_model"
    os.makedirs(save_dir, exist_ok=True)
    
    # Save label list metadata for the Streamlit UI and inference pipelines
    save_json({"labels": label_list, "label2id": label2id, "id2label": id2label}, os.path.join(save_dir, "labels.json"))
    
    # 4. Initialize Fast Tokenizer
    # EDUCATIONAL EXPLANATION:
    # - Why bert-base-cased? Capitalization is a strong signal for NER in English (e.g. "Apple" is a company, "apple" is a fruit).
    #   A cased model preserves capital letter representations.
    # - Fast Tokenizer: Written in Rust. It generates the 'word_ids()' which map subword tokens back to original word indexes.
    model_checkpoint = "bert-base-cased"
    logger.info(f"Loading pretrained tokenizer for: {model_checkpoint}")
    tokenizer = AutoTokenizer.from_pretrained(model_checkpoint, use_fast=True)
    
    # 5. Preprocess/Tokenize datasets
    logger.info("Preprocessing and aligning labels for train, validation, and test splits...")
    tokenized_datasets = dataset.map(
        lambda x: tokenize_and_align_labels(x, tokenizer, label_all_tokens=False),
        batched=True,
        remove_columns=dataset["train"].column_names
    )
    
    # 6. Load pretrained Token Classification model
    # EDUCATIONAL EXPLANATION:
    # - What this does: Loads BERT's 12 transformer encoder layers, adds a randomly initialized Linear layer on top
    #   (which maps the 768 hidden dimensions of each token to the classification space of length len(label_list)), 
    #   and sets up classification loss.
    # - Relation to BERT: The final hidden state h_i for token i is passed to: logits = W * h_i + b.
    #   CrossEntropyLoss is computed only on subword tokens whose ground truth is not -100.
    logger.info(f"Loading pretrained model: {model_checkpoint}")
    model = AutoModelForTokenClassification.from_pretrained(
        model_checkpoint,
        num_labels=len(label_list),
        id2label=id2label,
        label2id=label2id
    )
    
    # Send model to device
    model = model.to(device)
    
    # 7. Define Dynamic Data Collator
    # EDUCATIONAL EXPLANATION:
    # - What this does: Dynamic padding pads token lists and labels in a batch to match the *longest* sentence in that batch,
    #   rather than pad all sequences globally to max_length (512).
    # - Why it is needed: Reduces unnecessary padding tokens in shorter batches, speeding up attention calculations and saving memory.
    data_collator = DataCollatorForTokenClassification(tokenizer)
    
    # 8. Define Evaluation Metrics
    # EDUCATIONAL EXPLANATION:
    # - What this does: Formulates standard sequence evaluation metrics (Precision, Recall, F1, Accuracy) at the entity level.
    # - Why we use seqeval: Accuracy is misleading in NER because 90%+ of tokens are 'O' (Outside). F1-score on entity boundaries
    #   (e.g., matching the whole multi-token entity "New York City" correctly) is the industry standard.
    def compute_metrics(p):
        predictions, labels = p
        predictions = np.argmax(predictions, axis=2)
        
        # Filter out special tokens (-100) and convert IDs to labels
        true_predictions = [
            [label_list[p] for (p, l) in zip(prediction, label) if l != -100]
            for prediction, label in zip(predictions, labels)
        ]
        true_labels = [
            [label_list[l] for (p, l) in zip(prediction, label) if l != -100]
            for prediction, label in zip(predictions, labels)
        ]
        
        return {
            "precision": precision_score(true_labels, true_predictions),
            "recall": recall_score(true_labels, true_predictions),
            "f1": f1_score(true_labels, true_predictions),
            "accuracy": accuracy_score(true_labels, true_predictions),
        }
        
    # 9. Training Arguments
    # EDUCATIONAL EXPLANATION:
    # - Learning Rate (2e-5): Standard fine-tuning rate. Large rates (e.g. 1e-3) cause catastrophic forgetting of BERT's features.
    # - Weight Decay (0.01): L2 regularization to prevent overfitting on small training datasets.
    training_args = TrainingArguments(
        output_dir="checkpoints",
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=8,  # Small batch size to run comfortably on standard hardware
        per_device_eval_batch_size=8,
        num_train_epochs=3,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        greater_is_better=True,
        logging_dir="logs",
        logging_steps=10,
        save_total_limit=2,
        disable_tqdm=False,
        report_to="none" # Turn off wandb/tensorboard to run cleanly offline
    )
    
    # 10. Instantiate Trainer with Early Stopping
    # EDUCATIONAL EXPLANATION:
    # - Early Stopping: Stops training if the validation F1 score does not improve for 2 consecutive epochs.
    #   This prevents overfitting where training loss continues to drop but validation performance deteriorates.
    import inspect
    trainer_params = inspect.signature(Trainer.__init__).parameters
    trainer_kwargs = {
        "model": model,
        "args": training_args,
        "train_dataset": tokenized_datasets["train"],
        "eval_dataset": tokenized_datasets["validation"],
        "data_collator": data_collator,
        "compute_metrics": compute_metrics,
        "callbacks": [EarlyStoppingCallback(early_stopping_patience=2)]
    }
    
    if "processing_class" in trainer_params:
        trainer_kwargs["processing_class"] = tokenizer
    elif "tokenizer" in trainer_params:
        trainer_kwargs["tokenizer"] = tokenizer
        
    trainer = Trainer(**trainer_kwargs)
    
    # 11. Train model
    logger.info("Starting model training...")
    trainer.train()
    logger.info("Model training completed successfully!")
    
    # 12. Evaluate on Test Set
    logger.info("Evaluating fine-tuned model on test set...")
    test_metrics = trainer.evaluate(tokenized_datasets["test"])
    logger.info(f"Test Set Evaluation Metrics:")
    logger.info(f"  - Precision: {test_metrics['eval_precision']:.4f}")
    logger.info(f"  - Recall:    {test_metrics['eval_recall']:.4f}")
    logger.info(f"  - F1 Score:  {test_metrics['eval_f1']:.4f}")
    logger.info(f"  - Accuracy:  {test_metrics['eval_accuracy']:.4f}")
    
    # 13. Save fine-tuned model and tokenizer
    logger.info(f"Saving final trained model to '{save_dir}/'...")
    trainer.save_model(save_dir)
    tokenizer.save_pretrained(save_dir)
    logger.info("Model saving complete! Ready for inference.")

if __name__ == "__main__":
    main()
