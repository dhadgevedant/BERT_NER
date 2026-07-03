import os
import sys
import streamlit as st
import pandas as pd

# Page Configuration
st.set_page_config(
    page_title="Contextual Word Identifier",
    page_icon="🤖",
    layout="centered"
)

# Load the highly accurate NER model
@st.cache_resource
def load_ner_model():
    from transformers import pipeline
    # We use dslim/bert-base-NER to dynamically understand context (e.g., fruit vs corporation)
    return pipeline("ner", model="dslim/bert-base-NER", ignore_labels=[])

ner_pipeline = load_ner_model()

# Dictionary to make the tags specifically address the fruit vs corporation distinction
NER_MAP = {
    "O": "Common Word (e.g., fruit, object, action)",
    "B-ORG": "Organization / Corporation",
    "I-ORG": "Organization / Corporation",
    "B-PER": "Person Name",
    "I-PER": "Person Name",
    "B-LOC": "Geographic Location",
    "I-LOC": "Geographic Location",
    "B-MISC": "Miscellaneous Entity",
    "I-MISC": "Miscellaneous Entity"
}

st.title("Contextual Meaning Identifier")
st.markdown("Type a sentence! The AI will use context to figure out what each word means (e.g., whether **Apple** refers to a fruit or a corporation).")

user_input = st.text_input("Enter your sentence:")

if user_input.strip():
    with st.spinner("Analyzing context..."):
        results = ner_pipeline(user_input)
        
    st.write("### Identified Words:")
    
    merged_data = []
    for res in results:
        word = res["word"]
        if word.startswith("##"):
            if merged_data:
                merged_data[-1]["Word"] += word[2:]
        else:
            raw_label = res["entity"]
            human_readable = NER_MAP.get(raw_label, raw_label)
            
            merged_data.append({
                "Word": word,
                "Contextual Meaning": human_readable,
                "Confidence": res["score"]
            })
            
    # Format the confidence as a percentage
    for data in merged_data:
        data["Confidence"] = f"{data['Confidence']:.2%}"
        
    # Display as a clean table
    df = pd.DataFrame(merged_data)
    st.dataframe(df, width="stretch", hide_index=True)
