
%%writefile email_spam_classifier.py

import pandas as pd
import zipfile
import urllib.request
import io

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Load dataset
url = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
response = urllib.request.urlopen(url)
z = zipfile.ZipFile(io.BytesIO(response.read()))

df = pd.read_csv(
    z.open("SMSSpamCollection"),
    sep="\t",
    names=["label", "message"]
)

# Prepare data
df["label"] = df["label"].map({"ham": 0, "spam": 1})

X = df["message"]
y = df["label"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Convert text into numerical features
vectorizer = TfidfVectorizer(stop_words="english")

X_train = vectorizer.fit_transform(X_train)
X_test = vectorizer.transform(X_test)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Evaluate model
predictions = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, predictions) * 100, "%")

# Test a new message
message = ["Congratulations! You won a free prize!"]
result = model.predict(vectorizer.transform(message))

print("Prediction:", "Spam" if result[0] == 1 else "Not Spam")
