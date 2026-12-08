# ✈️ Aviation Safety Report Classifier (NLP)

Automatically classifying NASA aviation incident reports by their primary cause, comparing a keyword-based model with a pre-trained Hugging Face model.

**Course:** Introduction to Artificial Intelligence, University of Houston
**Tools:** Python, scikit-learn, Hugging Face (`sentence-transformers`), pandas, matplotlib, Google Colab

---

## 1. Problem Statement

NASA's **Aviation Safety Reporting System (ASRS)** collects voluntary reports from pilots, controllers and mechanics about safety incidents. It holds hundreds of thousands of reports, and each one is read and categorized by a human analyst (e.g. *aircraft* problem, *human factors*, *weather*, *procedure*).

Manual classification is slow, and analysts don't always agree on the category, which makes it hard to track safety trends consistently.

**Goal:** Can an NLP model read a short incident summary and predict its primary problem category accurately enough to support analysts?

## 2. Data

- **Dataset:** [`sookiemonster/asrs-summarization-classification`](https://huggingface.co/datasets/sookiemonster/asrs-summarization-classification) on Hugging Face, a subset of public NASA ASRS reports
- **Size:** 4,957 training and 4,083 validation synopses
- **Labels:** 17 original "primary problem" categories

**Data preparation:**
- The data is **highly imbalanced**: `humanfactors` and `procedure` make up ~51% of training data, while several categories have fewer than 50 examples.
- Categories with fewer than 75 training examples were grouped into **`other`**, leaving **12 classes**.
- I used `class_weight="balanced"` so the models don't just predict the largest classes.
- I report **Macro F1** (all classes weighted equally) alongside accuracy, since accuracy alone hides poor performance on small classes.

## 3. Solutions Presented

I compared two approaches, both using Logistic Regression as the classifier:

| Model | How it represents text | Accuracy | Macro F1 |
|---|---|---|---|
| **TF-IDF + Logistic Regression** | Word & two-word phrase frequencies (keywords) | **0.593** | **0.374** |
| MiniLM embeddings + Logistic Regression | Pre-trained Hugging Face sentence embeddings (`all-MiniLM-L6-v2`, meaning of the sentence) | 0.492 | 0.302 |

**Key finding: the simpler model won.** The general-purpose Hugging Face model was trained on everyday text and doesn't know aviation jargon (e.g. "RVSM", "MEL", "TCAS"). TF-IDF picks up exactly those domain-specific keywords that signal each category. A newer, more complex model is not automatically better on specialized data.

### Where the model works and where it fails

![Confusion matrix](confusion_matrix.png)

- **Strong:** `aircraft` (F1 0.84), `weather` (0.64) and `humanfactors` (0.61) have clear vocabulary such as "engine", "fire", "icing", "thunderstorm".
- **Weak:** `procedure` reports were correctly identified only **15%** of the time; **31%** were predicted as `humanfactors`.

**Error analysis:** Looking at misclassified `procedure` reports, many are full of technical terms ("Integrated Drive Generator", "flap track", "maintenance instruction"), so the keyword model labels them `aircraft`. Their real root cause is that a *procedure* wasn't followed, which only becomes clear from the story as a whole, not from individual words. Procedure and human-factor problems also overlap by nature: a person not following a procedure is both.

**Did it solve the problem?** Partially. The model is useful for clear-cut categories (aircraft, weather) and could pre-sort reports for analysts, but it is not reliable enough to replace human review for overlapping categories.

## 4. Limitations

- **No GPU available:** Colab's free tier had no GPU at the time, so I could not fine-tune a transformer (e.g. DistilBERT). I used *frozen* embeddings instead, which can't adapt to aviation vocabulary.
- **Distribution shift:** Label proportions differ a lot between the training and validation splits (e.g. `aircraft`: 763 train vs. 1,489 validation; `procedure`: 1,251 vs. 435), so the model is evaluated on a different mix than it learned from.
- **Overlapping, subjective labels:** Each report has one "primary" problem, but real incidents often have several causes, and even human analysts disagree.
- **Short text only:** I used the analyst-written synopsis, not the full narrative, which loses context.
- **Rare categories:** Grouping small classes into `other` keeps the model stable but means it can't recognize those categories individually.

## 5. Business Value

Even at its current accuracy, a model like this could support aviation safety teams as a **decision-support tool**, not a replacement for analysts:

- **Faster triage:** Automatically pre-sort incoming reports so clear-cut cases (e.g. aircraft or weather issues) reach the right specialists sooner.
- **Consistent labeling:** Apply the same rules to every report, reducing the analyst-to-analyst inconsistency NASA describes.
- **Trend monitoring:** Classify large volumes of reports quickly to spot rising problem categories over time.
- **Human-in-the-loop:** Low-confidence or overlapping cases (e.g. procedure vs. human factors) stay with human experts, where judgment matters most.

## 6. What I Learned

- How to build and evaluate a text classification pipeline end-to-end
- Why Macro F1 matters on imbalanced data
- How to read a confusion matrix to find *why* a model fails, not just *how often*
- That domain fit matters more than model complexity

## How to Run

Open `aviation_safety_classifier.ipynb` in Google Colab and select **Runtime → Run all**. The dataset loads automatically from Hugging Face.
