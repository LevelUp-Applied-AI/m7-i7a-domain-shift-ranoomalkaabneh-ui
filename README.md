# Module 7 Week A: Domain-Shift Analysis

This repository applies a fine-tuned app-review sentiment classifier to a tech,
entertainment, and digital-culture news corpus. The goal is not just to produce
predictions, but to inspect what happens when a model trained in one writing
domain is used in a different one.

Full assignment instructions are in the Integration Task 7A guide in TalentLMS.

## Model

The classifier used for the full run is hosted on Hugging Face Hub:

https://huggingface.co/Raneem5/m7-app-review-sentiment

The model was trained during Lab 7A on app-review sentiment examples. Those
examples are short, opinion-heavy consumer reviews labeled by sentiment. In that
setting, words about satisfaction, complaints, features, crashes, usability, or
recommendations are strong signals for negative, neutral, or positive labels.

This integration task intentionally applies that model to news articles instead.
The news corpus contains longer prose about technology, entertainment, and
digital culture. Articles may describe launches, lawsuits, layoffs, policy
changes, creator news, business results, or product updates without expressing
the same kind of first-person consumer sentiment found in app reviews. Comparing
the model's labels and confidence on this corpus exposes domain shift: the
input text looks different from the data the model learned from, so confident
predictions may be poorly calibrated or based on misleading cues.

## Repository Layout

- `apply.py`: loads the classifier, runs inference over the corpus, and writes
  a prediction CSV.
- `data/tech_news_articles.csv`: full 1,033-row corpus for the submitted run.
- `data/tech_news_articles_smoke.csv`: small fixture used by `make smoke`.
- `predictions.csv`: expected output from the full learner model run.
- `predictions_smoke.csv`: expected output from the smoke run.
- `domain-shift-analysis.md`: written analysis of distribution, confidence,
  qualitative examples, and production-readiness judgment.
- `tests/test_integration.py`: autograder checks for the integration task.

## Setup

Install dependencies in your Python environment:

```bash
pip install -r requirements.txt
```

Create a local environment file:

```bash
cp .env.example .env
```

Then set `MODEL_HUB_ID` in `.env` to the Hugging Face model id:

```text
MODEL_HUB_ID=ranoom/m7-app-review-sentiment
```

The script also supports optional environment variables:

- `CORPUS_PATH`: input CSV path, defaulting to `data/tech_news_articles.csv`.
- `OUTPUT_PATH`: output CSV path, defaulting to `predictions.csv`.

## Reproducibility

Run the smoke pipeline first. This uses a public substitute model and the small
fixture so the code path can be checked quickly:

```bash
make smoke
```

Run the full learner-model pipeline:

```bash
make apply
```

Equivalent direct command sequence:

```bash
cp .env.example .env
# confirm MODEL_HUB_ID=ranoom/m7-app-review-sentiment in .env
python apply.py
```

The full run reads `data/tech_news_articles.csv` and writes `predictions.csv`.
The output contains:

- `article_id`: stable article identifier from the corpus.
- `text_excerpt`: first 200 characters of the article text for inspection.
- `predicted_label`: label selected from `model.config.id2label`.
- `predicted_probability`: softmax probability for the selected label.

## Validation

After generating outputs, run:

```bash
pytest
```

The tests check that the smoke output exists, the submitted prediction files use
the required schema, probabilities are in range, `apply.py` reads
`MODEL_HUB_ID` from the environment, labels come from `model.config.id2label`,
and the written analysis files have been completed.

## Analysis Guidance

Use `predictions.csv` to complete `domain-shift-analysis.md`. At minimum,
summarize the label distribution, confidence distribution, five qualitative
examples, and whether this model should be used for news-domain sentiment
classification.

The key question is whether the model's app-review training transfers to news
text. A useful analysis should identify cases where predictions look reasonable,
cases where the model appears to overreact to isolated positive or negative
phrases, and cases where high confidence is suspicious because the article is
informational rather than opinionated.

## Submission

Open a PR from `integration-7a-domain-shift` into `main`. Paste the PR URL into
TalentLMS under Module 7, Integration Task 7A.

## License

This repository is provided for educational use only. See [LICENSE](LICENSE) for
terms.

You may clone and modify this repository for personal learning and practice, and
reference code you wrote here in your professional portfolio. Redistribution
outside this course is not permitted.
