import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
import pickle
from sklearn.metrics import accuracy_score
import re


data = pd.read_csv("datasets/sentiment_updated_again_new.csv")


data["text"] = data["text"].astype(str).str.lower().str.strip()
data["text"] = data["text"].apply(lambda x: re.sub(r'[^\w\s]', '', x))


encoder = LabelEncoder()
data["label"] = encoder.fit_transform(data["sentiment"])

print("Label Mapping:")
for i, label in enumerate(encoder.classes_):
    print(i, "=", label)

X = data["text"]
y = data["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

tfidf = TfidfVectorizer(ngram_range=(1,1), max_features=1000)
X_train_vec = tfidf.fit_transform(X_train)
X_test_vec = tfidf.transform(X_test)

model = LogisticRegression(max_iter=1000,C=0.3, class_weight="balanced")
model.fit(X_train_vec, y_train)


print("Train accuracy:", model.score(X_train_vec, y_train))
print("Test accuracy:", model.score(X_test_vec, y_test))


pickle.dump(model, open("model_sentiment.pkl", "wb"))
pickle.dump(tfidf, open("tfidf_sentiment.pkl", "wb"))
pickle.dump(encoder, open("sentiment_encoder.pkl", "wb"))

print("Sentiment Model trained with TF-IDF + LR & saved!")
