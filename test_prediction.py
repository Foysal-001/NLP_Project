import joblib
from pathlib import Path
from prediction_utils import predict_tweet
from prediction_utils import clean_tweet, preprocess_ml, MAX_LEN

BASE_DIR = Path(__file__).resolve().parent

# Load preprocessing files
tokenizer = joblib.load(
    BASE_DIR / "Preprocessing" / "tokenizer.pkl"
)

label_encoder = joblib.load(
    BASE_DIR / "Preprocessing" / "label_encoder.pkl"
)

tfidf = joblib.load(
    BASE_DIR / "Preprocessing" / "tfidf_vectorizer.pkl"
)

# Load Logistic Regression model
lr_model = joblib.load(
    BASE_DIR / "models" / "LogisticRegression" / "logistic_regression.pkl"
)

# Sample tweet
tweet = "Flood victims urgently need food and clean water"

# Preprocess tweet
cleaned = clean_tweet(tweet)
ml_text = preprocess_ml(cleaned)

# Logistic Regression prediction
X = tfidf.transform([ml_text])
prediction = lr_model.predict(X)

predicted_class = label_encoder.inverse_transform(prediction)

print("Original Tweet:", tweet)
print("Cleaned Tweet:", cleaned)
print("ML Text:", ml_text)
print("Predicted Class:", predicted_class[0])
print("Logistic Regression test successful!")

from tensorflow.keras.models import load_model

# Load SimpleRNN model (Configuration 6)
simple_rnn = load_model(
    BASE_DIR / "models" / "SimpleRNN" / "simple_rnn_config_6.keras"
)

# Convert tweet into a sequence
sequence = tokenizer.texts_to_sequences([cleaned])

from tensorflow.keras.preprocessing.sequence import pad_sequences

X_rnn = pad_sequences(
    sequence,
    maxlen=MAX_LEN,
    padding="post"
)

# Make prediction
prediction_rnn = simple_rnn.predict(X_rnn, verbose=0)

predicted_index = prediction_rnn.argmax(axis=1)
predicted_class_rnn = label_encoder.inverse_transform(predicted_index)

print("\n--- SimpleRNN Test ---")
print("Predicted Class:", predicted_class_rnn[0])
print("SimpleRNN test successful!")

# Load Bidirectional SimpleRNN model (Configuration 4)
bi_simple_rnn = load_model(
    BASE_DIR / "models" / "BiSimpleRNN" / "bisimple_rnn_config_4.keras"
)

# Make prediction
prediction_bi = bi_simple_rnn.predict(X_rnn, verbose=0)

predicted_index_bi = prediction_bi.argmax(axis=1)
predicted_class_bi = label_encoder.inverse_transform(predicted_index_bi)

print("\n--- Bidirectional SimpleRNN Test ---")
print("Predicted Class:", predicted_class_bi[0])
print("Bidirectional SimpleRNN test successful!")

print("\n--- Testing New Prediction Function ---")

tweet = "Flood victims urgently need food and clean water"

for model_name in [
    "Logistic Regression",
    "SimpleRNN",
    "Bidirectional SimpleRNN"
]:
    predicted_class, confidence = predict_tweet(tweet, model_name)

    print(f"\nModel: {model_name}")
    print(f"Predicted Category: {predicted_class}")
    print(f"Confidence: {confidence * 100:.2f}%")