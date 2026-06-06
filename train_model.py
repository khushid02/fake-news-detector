import pandas as pd
import pickle

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load datasets
fake = pd.read_csv("dataset/Fake.csv")
true = pd.read_csv("dataset/True.csv")

# Add labels
fake["label"] = 0
true["label"] = 1

# Combine datasets
news_data = pd.concat([fake, true], axis=0)

# Shuffle dataset
news_data = news_data.sample(frac=1, random_state=42)

# Features and labels
x = news_data["text"]
y = news_data["label"]

# Split data
x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42
)

# Convert text into vectors
vectorizer = TfidfVectorizer(
    stop_words="english",
    max_df=0.7
)

xv_train = vectorizer.fit_transform(x_train)
xv_test = vectorizer.transform(x_test)

# Train model
model = LogisticRegression(max_iter=1000)

model.fit(xv_train, y_train)

# Accuracy
predictions = model.predict(xv_test)
score = accuracy_score(y_test, predictions)

print("Accuracy:", round(score * 100, 2), "%")

# Save trained files
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("Model and vectorizer saved successfully.")

