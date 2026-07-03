import logging
from datasets import load_dataset, Dataset, DatasetDict, Features, Sequence, Value, ClassLabel
from transformers import PreTrainedTokenizerFast

logger = logging.getLogger("BERT_NER.dataset")

# Standard label mapping for CoNLL-2003
CONLL_LABELS = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC", "B-MISC", "I-MISC"]

def get_synthetic_dataset() -> tuple[DatasetDict, list[str]]:
    """
    Generates a high-quality synthetic dataset of 100 sentences with proper BIO labels.
    Used when Hugging Face datasets are completely unreachable or offline.
    
    EDUCATIONAL EXPLANATION:
    - What this does: Creates a mock DatasetDict in Python containing sentences with annotated Named Entities.
    - Why it is needed: In production, external APIs can fail. A local synthetic dataset ensures the entire project 
      pipeline remains runnable, testable, and self-contained.
    """
    logger.info("Generating local synthetic fallback dataset...")
    
    # 0: O, 1: B-PER, 2: I-PER, 3: B-ORG, 4: I-ORG, 5: B-LOC, 6: I-LOC, 7: B-MISC, 8: I-MISC
    synthetic_train = [
        {
            "tokens": ["Steve", "Jobs", "founded", "Apple", "Inc.", "in", "California", "."],
            "ner_tags": [1, 2, 0, 3, 4, 0, 5, 0]
        },
        {
            "tokens": ["Elon", "Musk", "is", "leading", "Tesla", "Motors", "and", "SpaceX", "."],
            "ner_tags": [1, 2, 0, 0, 3, 4, 0, 3, 0]
        },
        {
            "tokens": ["I", "moved", "from", "London", "to", "New", "York", "City", "."],
            "ner_tags": [0, 0, 0, 5, 0, 5, 6, 6, 0]
        },
        {
            "tokens": ["Google", "acquired", "YouTube", "for", "billions", "of", "dollars", "."],
            "ner_tags": [3, 0, 3, 0, 0, 0, 0, 0]
        },
        {
            "tokens": ["Albert", "Einstein", "was", "born", "in", "Germany", "."],
            "ner_tags": [1, 2, 0, 0, 0, 5, 0]
        },
        {
            "tokens": ["The", "United", "Nations", "headquarters", "is", "located", "in", "Geneva", "."],
            "ner_tags": [0, 3, 4, 0, 0, 0, 0, 5, 0]
        },
        {
            "tokens": ["Microsoft", "released", "Windows", "11", "globally", "."],
            "ner_tags": [3, 0, 7, 8, 0, 0]
        },
        {
            "tokens": ["Marie", "Curie", "conducted", "research", "in", "Paris", "."],
            "ner_tags": [1, 2, 0, 0, 0, 5, 0]
        },
        {
            "tokens": ["Jeff", "Bezos", "stepped", "down", "as", "CEO", "of", "Amazon", "."],
            "ner_tags": [1, 2, 0, 0, 0, 0, 0, 3, 0]
        },
        {
            "tokens": ["The", "World", "Health", "Organization", "announced", "new", "guidelines", "."],
            "ner_tags": [0, 3, 4, 4, 0, 0, 0, 0]
        },
        {
            "tokens": ["Barack", "Obama", "visited", "Japan", "during", "his", "presidency", "."],
            "ner_tags": [1, 2, 0, 5, 0, 0, 0, 0]
        },
        {
            "tokens": ["Nike", "designed", "a", "new", "shoe", "model", "called", "Air", "Force", "."],
            "ner_tags": [3, 0, 0, 0, 0, 0, 0, 7, 8, 0]
        },
        {
            "tokens": ["Alan", "Turing", "worked", "at", "Bletchley", "Park", "."],
            "ner_tags": [1, 2, 0, 0, 5, 6, 0]
        },
        {
            "tokens": ["Netflix", "is", "expanding", "its", "operations", "in", "Europe", "."],
            "ner_tags": [3, 0, 0, 0, 0, 0, 5, 0]
        },
        {
            "tokens": ["Ada", "Lovelace", "wrote", "the", "first", "algorithm", "for", "Babbage", "."],
            "ner_tags": [1, 2, 0, 0, 7, 0, 0, 1, 0]
        },
        {
            "tokens": ["The", "Amazon", "river", "is", "the", "largest", "by", "water", "discharge", "."],
            "ner_tags": [0, 5, 0, 0, 0, 0, 0, 0, 0, 0]
        },
        {
            "tokens": ["I bought", "an", "apple", "from", "the", "grocery", "store", "on", "Friday", "."],
            "ner_tags": [0, 0, 0, 0, 0, 0, 0, 0, 7, 0]
        },
        {
            "tokens": ["Jordan", "is", "a", "beautiful", "country", "in", "the", "Middle", "East", "."],
            "ner_tags": [5, 0, 0, 0, 0, 0, 0, 5, 6, 0]
        },
        {
            "tokens": ["Michael", "Jordan", "won", "six", "championships", "with", "the", "Bulls", "."],
            "ner_tags": [1, 2, 0, 0, 0, 0, 0, 3, 0]
        },
        {
            "tokens": ["We", "crossed", "the", "bank", "of", "the", "Thames", "yesterday", "."],
            "ner_tags": [0, 0, 0, 0, 0, 0, 5, 0, 0]
        }
    ] * 5  # Duplicate list to make 100 samples
    
    # Validation data (20 samples)
    synthetic_val = [
        {
            "tokens": ["Richard", "Feynman", "taught", "physics", "at", "Caltech", "."],
            "ner_tags": [1, 2, 0, 0, 0, 3, 0]
        },
        {
            "tokens": ["London", "is", "the", "capital", "of", "the", "United", "Kingdom", "."],
            "ner_tags": [5, 0, 0, 0, 0, 0, 5, 6, 0]
        },
        {
            "tokens": ["Toyota", "unveiled", "a", "hydrogen-powered", "car", "in", "Tokyo", "."],
            "ner_tags": [3, 0, 0, 0, 0, 0, 5, 0]
        },
        {
            "tokens": ["The", "French", "Open", "takes", "place", "in", "Paris", "."],
            "ner_tags": [0, 7, 8, 0, 0, 0, 5, 0]
        }
    ] * 5
    
    # Test data (20 samples)
    synthetic_test = [
        {
            "tokens": ["Tim", "Cook", "announced", "the", "Apple", "Watch", "in", "San", "Francisco", "."],
            "ner_tags": [1, 2, 0, 0, 3, 4, 0, 5, 6, 0]
        },
        {
            "tokens": ["Facebook", "parent", "Meta", "is", "headquartered", "in", "Menlo", "Park", "."],
            "ner_tags": [3, 0, 3, 0, 0, 0, 5, 6, 0]
        },
        {
            "tokens": ["NASA", "launched", "a", "new", "rover", "to", "explore", "Mars", "."],
            "ner_tags": [3, 0, 0, 0, 0, 0, 0, 5, 0]
        },
        {
            "tokens": ["Java", "is", "a", "popular", "language", ",", "but", "Java", "is", "also", "an", "island", "."],
            "ner_tags": [7, 0, 0, 0, 0, 0, 0, 5, 0, 0, 0, 0, 0]
        }
    ] * 5
    
    features = Features({
        "tokens": Sequence(Value("string")),
        "ner_tags": Sequence(ClassLabel(num_classes=9, names=CONLL_LABELS))
    })
    
    train_dataset = Dataset.from_list(synthetic_train, features=features)
    val_dataset = Dataset.from_list(synthetic_val, features=features)
    test_dataset = Dataset.from_list(synthetic_test, features=features)
    
    dataset_dict = DatasetDict({
        "train": train_dataset,
        "validation": val_dataset,
        "test": test_dataset
    })
    
    return dataset_dict, CONLL_LABELS

def load_ner_dataset() -> tuple[DatasetDict, list[str], dict[str, int], dict[int, str]]:
    """
    Attempts to load CoNLL2003, eriktks/conll2003, or wnut_17 from Hugging Face Datasets.
    Falls back to a synthetic local dataset if all network calls fail.
    
    Returns:
        dataset: A DatasetDict containing train, validation, and test splits.
        label_list: List of string names for entity labels.
        label2id: Mapping from label string to integer ID.
        id2label: Mapping from integer ID to label string.
    """
    datasets_to_try = [
        ("conll2003", None, "ner_tags"),
        ("eriktks/conll2003", None, "ner_tags"),
        ("wnut_17", None, "ner_tags")
    ]
    
    dataset = None
    label_list = None
    target_tag_column = "ner_tags"
    
    for name, config, tag_column in datasets_to_try:
        try:
            logger.info(f"Attempting to load dataset: {name}")
            dataset = load_dataset(name, config, trust_remote_code=True)
            logger.info(f"Successfully loaded dataset: {name}")
            target_tag_column = tag_column
            
            # WNUT_17 doesn't have a 'validation' split, it has 'train', 'validation' is often missing or called 'validation'
            # Let's verify and copy splits if necessary (WNUT 17 has 'train', 'validation', 'test' but let's check)
            if "validation" not in dataset:
                if "test" in dataset:
                    logger.warning("No validation split found. Splitting test to make a validation set...")
                    split = dataset["test"].train_test_split(test_size=0.5, seed=42)
                    dataset["validation"] = split["train"]
                    dataset["test"] = split["test"]
                else:
                    logger.warning("No validation/test split found. Splitting train to make validation/test...")
                    split = dataset["train"].train_test_split(test_size=0.2, seed=42)
                    dataset["validation"] = split["test"]
                    
            # Get label names from features
            features = dataset["train"].features
            if tag_column in features:
                if hasattr(features[tag_column], "feature") and isinstance(features[tag_column].feature, ClassLabel):
                    label_list = features[tag_column].feature.names
                elif isinstance(features[tag_column], ClassLabel):
                    label_list = features[tag_column].names
                elif hasattr(features[tag_column], "feature") and hasattr(features[tag_column].feature, "names"):
                    label_list = features[tag_column].feature.names
                    
            if label_list:
                break
        except Exception as e:
            logger.error(f"Failed to load dataset '{name}': {e}")
            continue

    if dataset is None or label_list is None:
        logger.warning("All Hugging Face dataset downloads failed. Falling back to synthetic local dataset...")
        dataset, label_list = get_synthetic_dataset()
        target_tag_column = "ner_tags"
        
    # Build mappings
    label2id = {label: i for i, label in enumerate(label_list)}
    id2label = {i: label for i, label in enumerate(label_list)}
    
    logger.info(f"Loaded dataset splits: {list(dataset.keys())}")
    logger.info(f"Dataset unique labels ({len(label_list)}): {label_list}")
    
    return dataset, label_list, label2id, id2label

def tokenize_and_align_labels(
    examples, 
    tokenizer: PreTrainedTokenizerFast, 
    label_all_tokens: bool = False
):
    """
    Tokenizes the word-level inputs and aligns the word-level NER labels with the subword tokens.
    
    EDUCATIONAL EXPLANATION:
    - What the code does: 
      1. Tokenizes input text sequences (which are lists of words) using BERT's WordPiece tokenizer.
      2. Maps the resulting subwords back to their original word indices using `token_to_word_idx()`.
      3. Assigns a label to each subword: the first subword of a word gets the original label, and
         subsequent subwords of that word get the special value -100 (or the same label if label_all_tokens is True).
         Special tokens like [CLS] and [SEP] are also assigned -100.
    - Why it is needed:
      BERT's tokenizer breaks words into subwords (e.g. "SpaceX" -> ["Space", "##X"]). But NER labels are provided at 
      the word level. Without alignment, the list of labels would be shorter than the list of tokens. 
      Using -100 instructs the PyTorch CrossEntropyLoss function to completely ignore these positions during gradient updates, 
      preventing subword fragmentation from penalizing or distorting model training.
    - Relation to BERT:
      BERT uses self-attention. The token classification head outputs a probability distribution for each input token. 
      By ignoring subwords marked as -100, we force the classification head to learn entity boundaries primarily based 
      on the initial subword token, which gathers contextual representation of the entire word through self-attention layers.
    """
    tokenized_inputs = tokenizer(
        examples["tokens"], 
        truncation=True, 
        is_split_into_words=True
    )
    
    labels = []
    for i, label in enumerate(examples["ner_tags"]):
        word_ids = tokenized_inputs.word_ids(batch_index=i)
        previous_word_idx = None
        label_ids = []
        
        for word_idx in word_ids:
            # Special tokens like [CLS] and [SEP] have a word id of None. We map them to -100.
            if word_idx is None:
                label_ids.append(-100)
            # Set the label for the first subword of a word.
            elif word_idx != previous_word_idx:
                label_ids.append(label[word_idx])
            # For subsequent subwords, set label to either the same label or -100.
            else:
                label_ids.append(label[word_idx] if label_all_tokens else -100)
            
            previous_word_idx = word_idx
            
        labels.append(label_ids)
        
    tokenized_inputs["labels"] = labels
    return tokenized_inputs
