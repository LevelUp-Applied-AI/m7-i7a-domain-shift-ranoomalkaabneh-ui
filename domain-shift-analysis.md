# Domain-Shift Analysis: App-Review Sentiment Classifier on Tech / Entertainment News

This document records how the Lab 7A app-review sentiment classifier behaves
when it is applied to a tech, entertainment, and digital-culture news corpus.
The central question is whether a model trained on short consumer app reviews
can produce reliable sentiment labels for longer journalistic prose.

Run the pipeline before completing the result fields:

```bash
make smoke
make apply
pytest
```

The full run should create `predictions.csv` with 1,033 rows and the columns
`article_id`, `text_excerpt`, `predicted_label`, and `predicted_probability`.

## Prediction Distribution

Use this section to summarize how often the model chose each sentiment label.
Large imbalances are important evidence: for example, a model that predicts
mostly positive or mostly negative labels may be reacting to isolated keywords
rather than measuring article-level sentiment.

Suggested command:

```python
import pandas as pd

df = pd.read_csv("predictions.csv")
print(df["predicted_label"].value_counts().sort_index())
```

| Label | Count |
|---|---:|
| negative | _fill after `make apply`_ |
| neutral | _fill after `make apply`_ |
| positive | _fill after `make apply`_ |

Interpretation notes:

- Compare the distribution with what would be plausible for news articles. A
  balanced distribution is not automatically correct, and an imbalanced
  distribution is not automatically wrong, but either pattern needs
  explanation.
- Check whether labels match the tone of the article as a whole, not just the
  polarity of individual words.
- If the model rarely predicts one class, note whether that class may have been
  underrepresented, poorly learned, or less natural for this domain.

## Confidence Distribution

The confidence distribution helps separate uncertain transfer from confidently
wrong transfer. High softmax scores on out-of-domain examples are especially
important because they can make a weak model look more trustworthy than it is.

Suggested command:

```python
import pandas as pd

df = pd.read_csv("predictions.csv")
probs = df["predicted_probability"]
print("mean:", probs.mean())
print("median:", probs.median())
print("probability > 0.90:", (probs > 0.90).mean())
print("probability < 0.60:", (probs < 0.60).mean())
```

Record the summary statistics:

| Metric | Value |
|---|---:|
| Mean predicted probability | _fill after `make apply`_ |
| Median predicted probability | _fill after `make apply`_ |
| Proportion above 0.90 | _fill after `make apply`_ |
| Proportion below 0.60 | _fill after `make apply`_ |

Interpretation notes:

- A high median probability does not prove good performance because the news
  corpus does not have ground-truth sentiment labels.
- If many predictions are above 0.90, inspect examples manually for
  overconfidence on factual or mixed-tone articles.
- If many predictions are below 0.60, the model may be signaling uncertainty
  caused by unfamiliar domain vocabulary, longer structure, or weaker sentiment
  cues.

## Five Qualitative Examples

Choose five rows that show different domain-shift behaviors. Prefer examples
that make the model's strengths and limits visible, rather than five similar
successes or failures.

Suggested sampling workflow:

```python
import pandas as pd

df = pd.read_csv("predictions.csv")
print(df.sort_values("predicted_probability", ascending=False).head(10))
print(df.sort_values("predicted_probability", ascending=True).head(10))
print(df.sample(10, random_state=7))
```

For each example, include:

- Article id.
- A short excerpt from `text_excerpt`.
- Predicted label and probability.
- Your judgment: reasonable, suspicious, or clearly wrong.
- The domain-shift pattern it illustrates.

### Example 1

- Article id: _fill after inspection_
- Excerpt: _fill after inspection_
- Prediction: _label_, probability _value_
- Interpretation: _explain whether this is reasonable, suspicious, or wrong._

### Example 2

- Article id: _fill after inspection_
- Excerpt: _fill after inspection_
- Prediction: _label_, probability _value_
- Interpretation: _explain whether this is reasonable, suspicious, or wrong._

### Example 3

- Article id: _fill after inspection_
- Excerpt: _fill after inspection_
- Prediction: _label_, probability _value_
- Interpretation: _explain whether this is reasonable, suspicious, or wrong._

### Example 4

- Article id: _fill after inspection_
- Excerpt: _fill after inspection_
- Prediction: _label_, probability _value_
- Interpretation: _explain whether this is reasonable, suspicious, or wrong._

### Example 5

- Article id: _fill after inspection_
- Excerpt: _fill after inspection_
- Prediction: _label_, probability _value_
- Interpretation: _explain whether this is reasonable, suspicious, or wrong._

## Engineering Judgment

I would not ship this app-review sentiment model directly as a production
classifier for news-domain sentiment. Even if some predictions look plausible,
the training data and target data have different language patterns, document
lengths, and sentiment signals. App reviews often contain direct user opinions
such as complaints, praise, feature requests, and recommendations. News articles
often describe events in a more factual style and may contain quoted opinions,
negative events, business outcomes, or mixed context without expressing a clear
article-level sentiment.

Before using this approach in production, I would require labeled news-domain
evaluation data, calibration checks, and an explicit decision about what
"sentiment" means for a news article. I would also avoid treating high softmax
probability as proof of correctness until the model is validated on the target
domain. If the system were used for ranking, moderation, analytics, or business
reporting, false positives could make neutral reporting look like endorsement
or criticism, while false negatives could hide genuinely negative coverage.

A safer production path would be to collect a representative news sentiment
dataset, define annotation guidelines for article-level tone, fine-tune or
evaluate models on that domain, and set confidence thresholds based on measured
precision and recall. Until then, this model is useful for a domain-shift
analysis exercise, not as a dependable news sentiment classifier.
