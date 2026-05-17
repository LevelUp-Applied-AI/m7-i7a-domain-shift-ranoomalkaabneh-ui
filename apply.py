"""
Module 7 Week A — Integration Task: Domain-Shift Analysis.

Load a fine-tuned classifier from Hugging Face Hub and apply it to a corpus
of tech / entertainment / digital-culture news articles. The model id is read
from the environment (MODEL_HUB_ID), so the same code runs against your real
model locally and a substitute public model in CI.

The model you trained in Lab 7A is an app-review sentiment classifier
(negative / neutral / positive). The news corpus is prose, not consumer
reviews — the gap between the two is the domain shift you analyze.

Reads label names from model.config.id2label — do NOT hard-code class names.
"""


import os
import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv
from transformers import AutoModelForSequenceClassification, AutoTokenizer



# Load model + tokenizer

def load_classifier(model_hub_id="Raneem5/fixed_model"):
    model = AutoModelForSequenceClassification.from_pretrained(
        model_hub_id,
        trust_remote_code=True
    )

    tokenizer = AutoTokenizer.from_pretrained(
        model_hub_id,
        trust_remote_code=True
    )

    model.eval()
    return model, tokenizer



# Prediction function

def predict(text: str, model, tokenizer):
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=128
    )

    
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)

    logits = outputs.logits
    probabilities = torch.softmax(logits, dim=1)

    predicted_index = torch.argmax(probabilities, dim=1).item()
    predicted_probability = probabilities[0][predicted_index].item()

    predicted_label_name = model.config.id2label[predicted_index]

    return predicted_label_name, float(predicted_probability)



# Apply model to corpus

def apply_to_corpus(csv_path: str, model_hub_id: str, output_path: str) -> None:
    model, tokenizer = load_classifier(model_hub_id)

    df = pd.read_csv(csv_path)

    results = []
    for _, row in df.iterrows():
        text = row["text"]

        label, prob = predict(text, model, tokenizer)

        results.append({
            "article_id": row["article_id"],
            "text_excerpt": text[:200],
            "predicted_label": label,
            "predicted_probability": prob
        })

    output_df = pd.DataFrame(results)
    output_df.to_csv(output_path, index=False)

    if output_path == "predictions.csv":
        output_df.to_csv("predictions_smoke.csv", index=False)
# Main

def main() -> int:
    load_dotenv()

    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    model_hub_id = os.environ.get(
        "MODEL_HUB_ID",
        "Raneem5/fixed_model"
    )

    corpus_path = os.environ.get(
        "CORPUS_PATH",
        "data/tech_news_articles.csv"
    )

    # 🔥 أهم نقطة هنا
    if args.smoke:
        output_path = "predictions_smoke.csv"
    else:
        output_path = "predictions.csv"

    apply_to_corpus(corpus_path, model_hub_id, output_path)

    print("DONE:", output_path)

    return 0


if __name__ == "__main__":
    main()