import joblib
import os

path = "preprocessing"

tokenizer = joblib.load(os.path.join(path, "tokenizer.pkl"))
le = joblib.load(os.path.join(path, "label_encoder.pkl"))
tfidf = joblib.load(os.path.join(path, "tfidf_vectorizer.pkl"))

print("All preprocessing objects loaded successfully!")

print("Number of classes:", len(le.classes_))
print("Classes:", le.classes_)
