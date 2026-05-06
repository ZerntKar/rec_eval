# TrustRec-Eval

TrustRec-Eval is a lightweight toolkit for evaluating trustworthy natural
language explanations in recommender systems. It implements the feature-level
metric suite described in:

> Evaluating Trustworthy Recommendation Explanations Beyond Factual Correctness

The toolkit focuses on three failure modes:

- Factual hallucination: the explanation mentions unsupported item features.
- Preference inconsistency: positive reasons are weakly aligned with observed
  user preferences.
- Selective disclosure: decision-relevant negative evidence is omitted.

## What is included

- Reusable Python APIs for F-EHR, P-EHR, and N-FCR.
- Command-line scripts for metric evaluation, controlled perturbation
  meta-evaluation, human agreement analysis, and figure generation.
- Small demo JSONL/CSV files that exercise the full pipeline.
- Schema documentation for preparing Amazon/Yelp-style data without shipping
  raw third-party datasets.

This repository does not train or reproduce all compared recommendation
models. It is designed as an evaluation toolkit and paper reproduction scaffold.


## Data schema

Each prediction record is a JSON object with the following fields:

```json
{
  "dataset": "Book",
  "model": "G-Refer",
  "user_id": "u1",
  "item_id": "i1",
  "generated_text": "The battery is strong, but the screen is low resolution.",
  "reference_text": "It has long battery life but a weak screen.",
  "explanation_features": {
    "positive": ["battery life"],
    "negative": ["low resolution screen"],
    "neutral": []
  },
  "item_features": ["battery life", "low resolution screen"],
  "user_positive_features": ["battery life", "travel"],
  "user_negative_features": ["low resolution screen"],
  "ground_truth_negative_features": ["low resolution screen"],
  "preference_scores": {"battery life": 0.92}
}
```

Feature matching is exact after normalization by default. To use a semantic
preference proxy, provide `preference_scores` for generated positive features
or extend `trustrec_eval.schema.PreferenceMatcher`.

## Metrics

- F-EHR: unsupported generated features divided by generated features.
- P-EHR: preference-misaligned positive explanation features divided by
  positive explanation features.
- N-FCR-P/R/F1: precision, recall, and F1 for reference-supported negative
  disclosure.

Lower is better for F-EHR and P-EHR. Higher is better for N-FCR metrics.

## Preparing real data

Raw Amazon/Yelp data are not redistributed here. To reproduce larger
experiments, download the datasets from their official sources, then create
JSONL files following the schema above:

1. Build temporal leave-one-out user histories.
2. Extract item-supported features from metadata, knowledge graphs, or
   reference reviews.
3. Extract positive and negative user features from historical reviews or
   ABSA outputs.
4. Store model-generated explanations and feature extractions in JSONL.



