import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
import pickle
from sklearn.metrics import accuracy_score

data = pd.read_csv("datasets/fake_or_real_news_new.csv")

X = data["text"]
y = data["label"]

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)

tfidf = TfidfVectorizer(stop_words="english")
X_train_vec = tfidf.fit_transform(X_train)
X_test_vec = tfidf.transform(X_test)

model_svm = SVC(kernel="linear", C=0.5,  probability=True)
model_svm.fit(X_train_vec,y_train)


print("Train accuracy:", model_svm.score(X_train_vec, y_train))
print("Test accuracy:", model_svm.score(X_test_vec, y_test))


with open("model_svm.pkl","wb") as f:
    pickle.dump(model_svm,f)
with open("tfidf_fake.pkl","wb") as f:
    pickle.dump(tfidf,f)

print("Fake-Real News Model trained with TF-IDF+SVM & saved!")

