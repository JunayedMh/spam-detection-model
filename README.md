# Spam detection model

A Multinomial Naive Bayes classifier that labels SMS messages as spam or ham (not spam). The training workflow is in `model_train.ipynb`: load the data, remove duplicates, clean the text, turn it into TF-IDF features, train the model, choose a spam threshold, and save it. `app.py` is a Streamlit app that loads the saved model so anyone can paste a message and check it.

Live demo: https://spam-detection-model-yjqjmpxheakldlphqbq2ab.streamlit.app/

## Results

After removing duplicate messages, the model scores 96.52% accuracy on a held-out test set of 1,034 messages (20% of the data) with the default threshold of 0.5.

| Class | Precision | Recall | F1-score | Support |
| ----- | --------- | ------ | -------- | ------- |
| Ham   | 0.96      | 1.00   | 0.98     | 895     |
| Spam  | 1.00      | 0.74   | 0.85     | 139     |

The data is imbalanced, so accuracy alone says little: a model that always predicted ham would score about 87%. The spam numbers are the ones to watch. At 0.5, every message the model called spam really was spam, so no real message was blocked in the test set. The cost is recall: the model catches 74% of the spam and misses about one in four.

### Choosing a spam threshold

The model calls a message spam only when its spam probability reaches the threshold. 0.5 is the default for a two-class model, not a value picked for this data. Most of the dataset is ham, so the model rarely reaches 50% for spam. To fix that, I tried lower thresholds on the same test set:

| Threshold | Spam precision | Spam recall | Spam F1 |
| --------- | -------------- | ----------- | ------- |
| 0.5       | 1.00           | 0.74        | 0.85    |
| 0.4       | 0.98           | 0.82        | 0.89    |
| 0.3       | 0.94           | 0.86        | 0.90    |
| 0.2       | 0.82           | 0.92        | 0.87    |

The model uses 0.3. Spam recall rises from 0.74 to 0.86, spam precision falls from 1.00 to 0.94, and F1 is the highest of the four. At 0.2 the model catches more spam, but precision drops to 0.82, which would block too many real messages. I chose 0.3 by looking at the test set, so these scores are slightly optimistic.

## Dataset

`spam_data.csv` has 5,572 SMS messages. The notebook removes 403 duplicate messages, which leaves 5,169 unique ones:

- ham: 4,516 (about 87%)
- spam: 653 (about 13%)

The file uses two columns, `v1` (the label) and `v2` (the message text). Three more columns, `Unnamed: 2` to `Unnamed: 4`, are almost entirely empty, and the notebook drops them. The file is not valid UTF-8, so it has to be read with `encoding='latin-1'`.

## How it works

1. Load the CSV and keep only the label and message columns.
2. Rename the columns to `label` and `message`.
3. Drop duplicate messages, so repeated text does not end up in both the training and test sets.
4. Convert the labels to numbers: spam is 1, ham is 0.
5. Clean each message with `clean_text()`: lowercase it, remove digits, remove punctuation, and strip extra whitespace.
6. Turn the cleaned messages into TF-IDF vectors with `TfidfVectorizer`, using English stop word removal and a vocabulary capped at 5,000 words.
7. Split the data 80/20 into training and test sets with `random_state=43`.
8. Train a `MultinomialNB` model and evaluate it with accuracy and a classification report.
9. Compare spam thresholds of 0.5, 0.4, 0.3 and 0.2 on the test set and pick 0.3, which gives the best balance of precision and recall.
10. Check new messages with the `check_spam()` helper. It calls a message spam when the spam probability is 0.3 or higher, and prints the confidence for the label it chose.
11. Save the model and the vectorizer with `pickle` as `model.pkl` and `vectorizer.pkl`, which the Streamlit app loads.

### Example predictions

| Message                                             | Prediction | Probability |
| --------------------------------------------------- | ---------- | ----------- |
| Hey, are we still meeting tomorrow at 3pm?          | Not spam   | 99.28%      |
| URGENT: Your account has been compromised. Call us! | Spam       | 61.75%      |

## Streamlit app

`app.py` loads `model.pkl` and `vectorizer.pkl`, takes a pasted message, and shows whether it looks like spam along with the model's confidence. To run it locally:

```bash
streamlit run app.py
```

## Setup

You need Python 3. Install the packages listed in `requirements.txt` (streamlit, pandas, scikit-learn), plus Jupyter if you want to run the notebook:

```bash
pip install -r requirements.txt
pip install jupyter
```

Then open the notebook:

```bash
jupyter notebook model_train.ipynb
```

The data loading cell currently points to a local Windows path. Change it to the location of `spam_data.csv` on your machine, or to `spam_data.csv` if the notebook and the file sit in the same folder. The last cell of the notebook writes `model.pkl` and `vectorizer.pkl`.

## Project structure

```
spam-detection-model/
├── model_train.ipynb  # data prep, training, evaluation, saving the model
├── app.py             # Streamlit app
├── spam_data.csv      # labeled SMS messages
├── model.pkl          # saved Naive Bayes model
├── vectorizer.pkl     # saved TF-IDF vectorizer
├── requirements.txt   # packages for the deployed app
└── README.md
```

## Known limitations

- At the 0.3 threshold the model still misses about 14% of the spam in the test set (spam recall is 0.86), and about 6% of the messages it flags as spam are real. A lower threshold catches more spam but blocks more real messages.
- It was trained on one fixed dataset of English SMS messages, so it can miss spam written in newer styles. For example, a promotional message with local currency amounts and a betting site link was classified as not spam.
- A work-from-home scam ("Earn $500 daily working from home with zero experience...") got a spam probability of 4.27%, far below the threshold. Changing the threshold does not fix this. The Kaggle spam is mostly prize claims, premium-rate numbers and "call now" messages, so the model has not seen this style of spam.

## Planned work

- Add a second dataset with phishing and smishing messages, retrain on the combined data, and compare scores before and after on messages from outside the original dataset.
- Fine-tune a small pretrained transformer (DistilBERT) and compare it with the Naive Bayes baseline.
- More work on the model and notebook in this repo.
