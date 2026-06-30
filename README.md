# Sentiment Analysis of Social Media Posts

A hybrid sentiment analysis system combining a **Naive Bayes** classifier with **VADER** (rule-based sentiment scoring) to classify text as positive, negative, or neutral.

## Overview

- Dataset: 1,200 labeled sentences (400 positive, 400 negative, 400 neutral)
- Text preprocessing: lowercasing, URL removal, punctuation/number/emoji stripping
- Feature extraction: TF-IDF vectorization
- Classification: Multinomial Naive Bayes
- Hybrid logic: VADER's compound score is used as the primary signal for clearly positive/negative text; the Naive Bayes prediction is used as a fallback for neutral-leaning cases

## How It Works

1. The dataset is cleaned and vectorized using `TfidfVectorizer`.
2. Data is split 70/30 into training and test sets (stratified by sentiment class).
3. A Naive Bayes model is trained and evaluated using accuracy, precision, recall, and F1 score.
4. For new posts, VADER's compound score determines sentiment if it's strongly positive or negative; otherwise the Naive Bayes prediction is used.

## Requirements

Install dependencies with:

```bash
pip install -r requirements.txt
```

## Usage

Run the script:

```bash
python final_project_AI.py
```

The script will:
1. Train and evaluate the Naive Bayes model, printing accuracy/precision/recall/F1.
2. Run sentiment predictions on a few sample test posts.
3. Prompt you to enter your own text for a live sentiment prediction.

## Example Output

```
Naive Bayes
Accuracy : 85.0 %
Precision: 85.2 %
Recall   : 85.0 %
F1 Score : 85.0 %

Sentiment Analysis Results:

Post: i am very excited for my exam result tomorrow
Predicted Sentiment: Positive
```

## Tech Stack

- Python
- pandas
- scikit-learn
- VADER Sentiment
