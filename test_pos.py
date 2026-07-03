from transformers import pipeline

pos_pipeline = pipeline("token-classification", model="vblagoje/bert-english-uncased-finetuned-pos")
res = pos_pipeline("This apple has a crisp and sweet taste")
print(res)
