import pandas as pd

from sklearn.model_selection import train_test_split

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import accuracy_score

# Load datasets
fake = pd.read_csv("Fake.csv")
true = pd.read_csv("True.csv")

# Add labels
fake["label"] = 0
true["label"] = 1

# Combine datasets
data = pd.concat([fake, true])

# Input and output
x = data["text"]
y = data["label"]

# Split dataset
x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42
)

# Convert text into numbers
vectorizer = TfidfVectorizer(stop_words="english")

x_train = vectorizer.fit_transform(x_train)
x_test = vectorizer.transform(x_test)

# Train model
model = LogisticRegression()

model.fit(x_train, y_train)

# Prediction
prediction = model.predict(x_test)

accuracy = accuracy_score(y_test, prediction)

print("Accuracy:", accuracy)

# User input
user_input = input("Enter news text: ")

text = [user_input]

text_vector = vectorizer.transform(text)

result = model.predict(text_vector)

if result[0] == 0:
    print("Fake News")

else:
    print("Real News")