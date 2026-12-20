import joblib
from pathlib import Path
import numpy as np

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences


import re
import html

# Clean tweet text (same as Colab)
def clean_tweet(text):
    text = html.unescape(text)
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"\brt\b", "", text)
    text = re.sub(r"^[\s:]+", "", text)
    text = text.replace("#", "")
    text = re.sub(r"\s+", " ", text).strip()
    return text


# RNN settings
MAX_LEN = 43
NUM_WORDS = 10000


import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("punkt_tab", quiet=True)

# Keep important negative words
stop_words = set(stopwords.words("english")) - {"no", "not", "nor"}

lemmatizer = WordNetLemmatizer()


def preprocess_ml(text):
    text = re.sub(r"\bcan't\b", "can not", text)
    text = re.sub(r"\bwon't\b", "will not", text)
    text = re.sub(r"n't\b", " not", text)
    text = re.sub(r"(?<=\d),(?=\d)", "", text)

    words = word_tokenize(text)

    filtered_words = []

    for w in words:
        if w[0].isalnum() and w not in stop_words:
            filtered_words.append(lemmatizer.lemmatize(w, pos="v"))

    return " ".join(filtered_words)

# Project folder
BASE_DIR = Path(__file__).resolve().parent

# Load preprocessing objects
tokenizer = joblib.load(
    BASE_DIR / "Preprocessing" / "tokenizer.pkl"
)

label_encoder = joblib.load(
    BASE_DIR / "Preprocessing" / "label_encoder.pkl"
)

tfidf = joblib.load(
    BASE_DIR / "Preprocessing" / "tfidf_vectorizer.pkl"
)

# Load Logistic Regression
lr_model = joblib.load(
    BASE_DIR / "models" / "LogisticRegression" / "logistic_regression.pkl"
)

# Load SimpleRNN
simple_rnn = load_model(
    BASE_DIR / "models" / "SimpleRNN" / "simple_rnn_config_6.keras"
)

# Load Bidirectional SimpleRNN
bi_simple_rnn = load_model(
    BASE_DIR / "models" / "BiSimpleRNN" / "bisimple_rnn_config_4.keras"
)
# Load LSTM
lstm_model = load_model(
    BASE_DIR / "models" / "LSTM" / "lstm_model.keras"
)

# Load BiLSTM
bi_lstm_model = load_model(
    BASE_DIR / "models" / "BiLSTM" / "bilstm_model.keras"
)

print("All models loaded successfully!")

def predict_tweet(tweet, model_name):

    cleaned = clean_tweet(tweet)

    if model_name == "Logistic Regression":
        ml_text = preprocess_ml(cleaned)
        X = tfidf.transform([ml_text])
        probabilities = lr_model.predict_proba(X)[0]

    elif model_name == "SimpleRNN":
        sequence = tokenizer.texts_to_sequences([cleaned])
        X = pad_sequences(sequence, maxlen=MAX_LEN, padding="post")
        probabilities = simple_rnn.predict(X, verbose=0)[0]

    elif model_name == "Bidirectional SimpleRNN":
        sequence = tokenizer.texts_to_sequences([cleaned])
        X = pad_sequences(sequence, maxlen=MAX_LEN, padding="post")
        probabilities = bi_simple_rnn.predict(X, verbose=0)[0]

    elif model_name == "LSTM":
        sequence = tokenizer.texts_to_sequences([cleaned])
        X = pad_sequences(sequence, maxlen=MAX_LEN, padding="post")
        probabilities = lstm_model.predict(X, verbose=0)[0]

    elif model_name == "BiLSTM":
        sequence = tokenizer.texts_to_sequences([cleaned])
        X = pad_sequences(sequence, maxlen=MAX_LEN, padding="post")
        probabilities = bi_lstm_model.predict(X, verbose=0)[0]
    else:
        raise ValueError("Invalid model name")

    predicted_index = np.argmax(probabilities)

    predicted_class = label_encoder.inverse_transform(
        [predicted_index]
    )[0]

    confidence = float(probabilities[predicted_index])

    class_probabilities = {
        label: float(probabilities[i])
        for i, label in enumerate(label_encoder.classes_)
    }

    return predicted_class, confidence, class_probabilities