# Production-Ready Named Entity Recognition (NER) using BERT

This repository contains a production-grade, end-to-end Python project for fine-tuning a Bidirectional Encoder Representations from Transformers (BERT) model for **Named Entity Recognition (NER)** using the Hugging Face `transformers` and `datasets` libraries. It features an interactive **Streamlit UI**, CLI inference capability, and robust offline fallback data loader configurations.

---

## 📖 Theoretical Overview

### What is BERT?
**BERT** (Bidirectional Encoder Representations from Transformers), introduced by Google in 2018, is a transformer-based language representation model. Traditional language models (like LSTMs or standard GPT architectures) read text sequentially (left-to-right or right-to-left). BERT utilizes a **bidirectional encoder** mechanism to read the entire sequence of tokens at once. This enables each token to build contextual representations based on *both* its left and right context.

### What is Named Entity Recognition (NER)?
NER is a sequence labeling task (also called token classification) where the goal is to locate and classify spans of unstructured text representing named entities into pre-defined categories such as:
- **PER**: Persons (e.g., *Steve Jobs*, *Albert Einstein*)
- **ORG**: Organizations (e.g., *Google*, *United Nations*)
- **LOC**: Locations (e.g., *New York City*, *Japan*)
- **MISC**: Miscellaneous entities (e.g., *Windows 11*, *Java* programming language)

### How Contextual Embeddings Work
In static word embedding models (like Word2Vec or GloVe), a word has a single vector representation regardless of its context. In contrast, BERT generates **contextual embeddings**.
Using the **Self-Attention** mechanism, the representation of a word is computed dynamically as a weighted sum of the embeddings of all other words in the sentence. For example:
- *Context A:* "The bank lowered interest rates."
- *Context B:* "We walked along the river bank."

In Context A, the token `bank` attends heavily to `interest`, `rates`, and `lowered`, moving its embedding vector close to financial concepts. In Context B, it attends to `river` and `water`, moving its vector close to nature concepts. This allows the linear classifier on top of BERT to easily assign the correct entity label.

### Why `bert-base-cased` is Used?
For NER, capitalization is a highly predictive feature in English (e.g., "Apple" is typically a company, whereas "apple" is a fruit). Standard *uncased* models convert all text to lowercase, destroying this signal. `bert-base-cased` preserves case differences, providing a significant boost in NER accuracy.

### The BIO Tagging System
NER models use the **BIO** format to identify the boundaries of multi-word entities:
- **B- [Entity]** (Beginning): Denotes the first token of an entity span.
- **I- [Entity]** (Inside): Denotes subsequent tokens belonging to the same entity span.
- **O** (Outside): Denotes tokens that do not belong to any named entity.

For example, the phrase **"Steve Jobs founded Apple"** is represented as:
```text
Steve   -> B-PER
Jobs    -> I-PER
founded -> O
Apple   -> B-ORG
```

---

## 📐 Architecture Diagrams

### System Architecture
The diagram below illustrates the flow of raw text through BERT's layers down to the final predicted BIO tags.

```mermaid
graph TD
    Text["Raw Text: 'Steve Jobs founded Apple'"] --> Tokenizer["BERT WordPiece Tokenizer"]
    Tokenizer --> Tokens["Tokens: '[CLS]', 'Steve', 'Jobs', 'founded', 'Apple', '[SEP]'"]
    Tokenizer --> Inputs["Input IDs & Attention Mask Tensors"]
    Inputs --> BERT["BERT Encoder (12 Layers / 768 Hidden dims)"]
    BERT --> Embeddings["Contextual Token Embeddings (H_1, ..., H_N)"]
    Embeddings --> Classifier["Linear Classifier Layer (768 -> Num Labels)"]
    Classifier --> Logits["Logits Tensor [Batch, SeqLen, NumLabels]"]
    Logits --> Softmax["Softmax Activation"]
    Softmax --> Predictions["BIO Tags: 'B-PER', 'I-PER', 'O', 'B-ORG'"]
```

### Training Pipeline
The training pipeline coordinates dataset acquisition, subword label alignment, dynamic collated padding, and model saving.

```mermaid
graph LR
    Dataset["Hugging Face Dataset (conll2003 / Fallbacks)"] --> Loading["Robust Loader (Fallback to Synthetic)"]
    Loading --> Alignment["Subword Alignment (-100 mapping)"]
    Alignment --> Collator["Data Collator (Dynamic Padding)"]
    Collator --> Trainer["Hugging Face Trainer Loop"]
    Trainer --> Callbacks["Early Stopping (Patience = 2)"]
    Trainer --> Metrics["Evaluation (SeqEval Overall F1)"]
    Trainer --> Save["saved_model/ (Weights + Tokenizer)"]
```

---

## 🛠️ Project Structure

```text
bert_ner/
│
├── data/               # Local dataset cache
├── notebooks/          # Exploratory notebooks
├── saved_model/        # Saved model weights, tokenizer, and labels.json
├── src/
│   ├── __init__.py
│   ├── train.py        # Fine-tuning entry point using HF Trainer
│   ├── predict.py      # CLI / API inference classes
│   ├── dataset.py      # Data loading and token alignment
│   ├── utils.py        # Seeding, logging, and JSON utils
│   └── app.py          # Streamlit UI dashboard
├── requirements.txt    # Library dependencies
├── README.md           # Documentation
└── .gitignore          # Git exclusion rules
```

---

## 🚀 Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone <repository-url>
   cd BERT_NER
   ```

2. **Create a virtual environment (Python 3.11):**
   ```bash
   python3.11 -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

---

## 🏋️ Training the Model

To train the BERT model, run the training script:
```bash
python src/train.py
```

### Key Training Highlights:
- **Robust Dataset Fallback**: The script attempts to load `conll2003` from Hugging Face. If it fails due to network issues or rate limits, it falls back to `eriktks/conll2003`, then `wnut_17`. If all fail, it generates a high-quality local synthetic dataset on-the-fly to guarantee training success.
- **Label Alignment**: Uses a rust-based fast tokenizer to map wordpiece subwords to their corresponding word indexes. Subwords and special tokens are mapped to label ID `-100` so that PyTorch's `CrossEntropyLoss` ignores them.
- **Dynamic Padding**: Batches are padded dynamically to match the longest sequence in that batch instead of a static 512 length, yielding up to 3x speedups.
- **Early Stopping & Checkpoint Saving**: If validation F1 score does not improve for 2 consecutive epochs, training terminates and the best performing checkpoint is loaded and saved to `saved_model/`.

---

## 🔮 Inference & Streamlit UI

### CLI Inference
To test predictions in your terminal, run:
```bash
python src/predict.py --text "Elon Musk announced Tesla is expanding in Fremont."
```
Alternatively, run without the `--text` argument to start an interactive shell:
```bash
python src/predict.py
```

### Streamlit UI Web App
To run the visually polished web interface, execute:
```bash
streamlit run src/app.py
```

Features of the UI:
- **Visual Entity Highlighting**: Colors tokens based on their categories (PER, ORG, LOC, MISC) with beautiful tags.
- **Context Disambiguation Tab**: An interactive educational playground showcasing the 6 required word-disambiguation examples (Apple, Bank, Amazon, Java, Mercury, Jordan).
- **Tabular Report**: View entity locations, confidence scores, and raw token distributions in a neat table.

---

## 🎓 Interview Questions & Answers

### Q1: Why do we assign the label `-100` to special tokens and subwords during tokenization?
**A:** In PyTorch, the loss function used for classification is `CrossEntropyLoss`. By default, its parameter `ignore_index` is set to `-100`. Any token with a label of `-100` will be completely ignored in the loss calculation and gradient backpropagation. During BERT tokenization, words are split into subwords (e.g. "SpaceX" -> "Space", "##X") and special tokens like `[CLS]` and `[SEP]` are added. We only assign the target entity label to the *first* subword of a word, and set all subsequent subwords and special tokens to `-100`. This prevents subword fragmentation from artificially inflating the sequence length and penalizing the model's performance on word-level classification.

### Q2: How does the Self-Attention mechanism in BERT solve the problem of polysemy (words with multiple meanings)?
**A:** In traditional embeddings like Word2Vec, the word "bank" has a single static vector. In BERT, the input embedding of "bank" is passed through 12 Transformer layers. In each layer, the **Multi-Head Self-Attention** mechanism computes dot-product similarities between "bank" and all other tokens in the sentence (e.g., "river", "muddy" vs. "interest", "finance"). The representation of "bank" is updated at each layer as a weighted combination of these context words. By the 12th layer, the embedding of "bank" in "river bank" is completely different from "financial bank", allowing the final classifier head to easily assign correct labels.

### Q3: What is the difference between WordPiece tokenization and Byte-Pair Encoding (BPE)?
**A:** Both are subword tokenization algorithms, but they differ in how they merge tokens:
- **BPE** (used in GPT models) starts with individual characters and iteratively merges the most *frequent* adjacent token pair in the corpus to build its vocabulary.
- **WordPiece** (used in BERT) starts with individual characters but merges the adjacent pair that *maximizes the likelihood of the training data* according to a unigram language model. In other words, it merges pairs that are "surprising" when apart, prioritizing cohesion over raw frequency.

### Q4: Why is overall F1-score preferred over Accuracy when evaluating NER systems?
**A:** NER datasets are highly imbalanced. In a typical text sequence, over 90% of the tokens are non-entities (labeled `O`). If a model simply predicts `O` for every single token, it would achieve an accuracy of 90%+. However, it would have detected zero named entities. F1-score (harmonic mean of Precision and Recall) computed at the *entity-level* (using libraries like `seqeval`) ensures we only measure true positives, false positives, and false negatives of actual entity boundaries, providing a meaningful performance metric.

### Q5: What is the purpose of dynamic padding, and how is it implemented?
**A:** In standard training, inputs are padded to the maximum possible sequence length (e.g., 512). This wastefully computes self-attention matrix multiplications over thousands of padding tokens `[PAD]`. **Dynamic padding** pads each batch to the length of the *longest sequence in that specific batch*. It is implemented in Hugging Face using the `DataCollatorForTokenClassification` collator, which receives a list of varying-length samples, finds the maximum length of that batch, pads them to that length, and returns them as a tensor. This saves substantial memory and speeds up training.
