import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score


print("Loading dataset...")

# Load dataset
data = pd.read_csv("sms.tsv", sep='\t', names=['label', 'message'])

print("Dataset Loaded Successfully")


# Convert labels
data['label'] = data['label'].map({'ham': 0, 'spam': 1})

# Inputs and outputs
X = data['message']
y = data['label']


print("Splitting data...")

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2
)


print("Converting text into numbers...")

# TF-IDF
vectorizer = TfidfVectorizer()

X_train = vectorizer.fit_transform(X_train)
X_test = vectorizer.transform(X_test)


print("Training model...")

# Train model
model = MultinomialNB()

model.fit(X_train, y_train)


print("Checking accuracy...")

# Accuracy
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("Accuracy:", accuracy)


# Test message
msg = ["Win money now click here"]
print("Testing message:", msg[0])

# Convert message
msg_vector = vectorizer.transform(msg)

# Predict
result = model.predict(msg_vector)


# Output
if result[0] == 1:
    print("SPAM MESSAGE")
else:
    print("HAM MESSAGE")