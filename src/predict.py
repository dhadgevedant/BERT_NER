import os
import sys
import argparse
import logging
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForTokenClassification, pipeline

# Add project root to path if running directly
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import setup_logging, load_json

# Initialize logging
logger = setup_logging()

class BERTAgentNER:
    """
    Production-ready wrapper for BERT Named Entity Recognition.
    
    EDUCATIONAL EXPLANATION:
    - What this class does: Coordinates model loading, raw forward passes for subword analysis, 
      and high-level aggregated entity extraction.
    - Why it is needed: Direct inference exposes the subwords, logits, and token attention, 
      while aggregated extraction merges subwords (e.g. "Space", "##X") into single phrases ("SpaceX") 
      for standard application consumption.
    """
    def __init__(self, model_dir: str = "saved_model"):
        self.model_dir = model_dir
        if not os.path.exists(model_dir) or not os.path.exists(os.path.join(model_dir, "config.json")):
            raise FileNotFoundError(
                f"Model configuration not found in '{model_dir}'. "
                "Please run training first: 'python src/train.py'"
            )
            
        logger.info(f"Loading BERT NER tokenizer and model from '{model_dir}'...")
        
        # Load mapping info
        try:
            label_data = load_json(os.path.join(model_dir, "labels.json"))
            self.label_list = label_data["labels"]
            self.label2id = label_data["label2id"]
            self.id2label = {int(k): v for k, v in label_data["id2label"].items()}
        except Exception:
            # Fallback if labels.json is missing but config.json is present
            logger.warning("labels.json missing. Attempting to parse mapping from model's configuration.")
            import json
            with open(os.path.join(model_dir, "config.json"), 'r') as f:
                cfg = json.load(f)
            self.id2label = {int(k): v for k, v in cfg["id2label"].items()}
            self.label_list = [self.id2label[i] for i in sorted(self.id2label.keys())]
            self.label2id = {v: k for k, v in self.id2label.items()}
            
        # Determine device
        self.device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForTokenClassification.from_pretrained(model_dir).to(self.device)
        self.model.eval()
        
        # Initialize pipeline for simple high-level extraction
        self.ner_pipeline = pipeline(
            "ner", 
            model=self.model, 
            tokenizer=self.tokenizer, 
            device=-1 if self.device == "cpu" else 0, # Pipeline expects integer device index
            aggregation_strategy="simple"
        )
        logger.info("Model loaded and pipeline initialized successfully.")

    def predict_raw_tokens(self, text: str) -> list[dict]:
        """
        Runs model inference showing exact subwords, raw activation logits, and raw BIO classifications.
        
        EDUCATIONAL EXPLANATION:
        - What the code does:
          1. Tokenizes raw text into subwords (WordPieces) and maps them to input tensors.
          2. Passes inputs through BERT's layers without computing gradients (`torch.no_grad`).
          3. Applies argmax over the model's output logits to retrieve the highest probability tag index.
        - How it relates to BERT:
          BERT outputs a logit vector of shape [1, sequence_length, num_labels]. Softmax normalizes 
          these logits into a probability distribution. This function visualizes the exact tokens 
          (including wordpiece prefix '##') to illustrate BERT's internal tokenization structure.
        """
        inputs = self.tokenizer(text, return_tensors="pt")
        # Move tensors to same device as model
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            
        logits = outputs.logits
        predictions = torch.argmax(logits, dim=2)[0].cpu().numpy()
        
        # Decode input IDs to subwords
        input_ids = inputs["input_ids"][0].cpu().numpy()
        tokens = self.tokenizer.convert_ids_to_tokens(input_ids)
        
        results = []
        for token, pred_id in zip(tokens, predictions):
            if token in [self.tokenizer.cls_token, self.tokenizer.sep_token, self.tokenizer.pad_token]:
                continue # Skip special formatting tokens
            results.append({
                "subword": token,
                "label": self.id2label[pred_id],
                "logit_distribution": logits[0, len(results)+1].cpu().numpy().tolist() # offset by [CLS]
            })
        return results

    def extract_entities(self, text: str) -> list[dict]:
        """
        Extracts named entities from text, automatically merging subword tokens and multi-token entities.
        
        EDUCATIONAL EXPLANATION:
        - What the code does: Uses Hugging Face's pipeline aggregation to reconstruct words from subwords
          and group sequential BIO tags (e.g., 'B-PER' followed by 'I-PER' is joined as a single 'PER' entity).
        - How self-attention helps: In the sentence "Steve Jobs founded Apple", the token "Steve" and "Jobs" 
          attend heavily to each other in early layers. In later layers, they attend to "founded" and "Apple".
          This bidirectional context allows BERT to understand that "Apple" represents an Organization (ORG)
          rather than a fruit, and "Steve Jobs" is a Person (PER).
        """
        pipeline_results = self.ner_pipeline(text)
        entities = []
        for ent in pipeline_results:
            entities.append({
                "entity_group": ent["entity_group"],
                "word": ent["word"],
                "score": float(ent["score"]),
                "start": ent["start"],
                "end": ent["end"]
            })
        return entities

def main():
    parser = argparse.ArgumentParser(description="Inference interface for fine-tuned BERT NER model.")
    parser.add_argument("--text", type=str, help="Text to extract named entities from.")
    parser.add_argument("--model_dir", type=str, default="saved_model", help="Path to saved model directory.")
    parser.add_argument("--raw", action="store_true", help="Display raw subword tokens and raw predictions.")
    args = parser.parse_args()
    
    try:
        agent = BERTAgentNER(args.model_dir)
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please train the model first by running: python src/train.py")
        sys.exit(1)
        
    if args.text:
        text_input = args.text
    else:
        print("\n--- BERT Named Entity Recognition Interactive CLI ---")
        print("Enter a sentence below to predict entities (or type 'exit' to quit):")
        text_input = input("\nText: ")
        if text_input.lower().strip() == "exit":
            sys.exit(0)
            
    if args.raw or not args.text: # Display both if in interactive shell
        print("\n[Raw Subword Token Predictions]")
        raw_preds = agent.predict_raw_tokens(text_input)
        for r in raw_preds:
            print(f"Token: {r['subword']:<15} -> Label: {r['label']}")
            
    print("\n[Aggregated Entities]")
    entities = agent.extract_entities(text_input)
    if not entities:
        print("No named entities detected.")
    for ent in entities:
        print(f"Entity: {ent['word']:<20} | Type: {ent['entity_group']:<5} | Score: {ent['score']:.4f} | Position: [{ent['start']}:{ent['end']}]")
        
if __name__ == "__main__":
    main()
