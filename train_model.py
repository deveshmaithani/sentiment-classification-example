# train_model.py
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
from text_cleaner import TextCleaner  # ✅ Import from separate file

# Dataset
data = {
    'text': [
        "The product quality is excellent and delivery was fast.",
        "Worst customer service, I will never buy again.",
        "Good value for money, I recommend this seller.",
        "The packaging was poor and item arrived late.",
        "Absolutely loved the quality and quick delivery.",
        "Terrible experience, product broke in 2 days."
    ],
    'label': ['positive', 'negative', 'positive', 'negative', 'positive', 'negative']
}
df = pd.DataFrame(data)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(df['text'], df['label'], test_size=0.3, random_state=42)

# Pipeline
pipeline = Pipeline([
    ('cleaner', TextCleaner()),
    ('tfidf', TfidfVectorizer()),
    ('clf', LogisticRegression())
])

pipeline.fit(X_train, y_train)

# Evaluation
y_pred = pipeline.predict(X_test)
print(classification_report(y_test, y_pred))

# Save model
joblib.dump(pipeline, 'sentiment_model.pkl')
print("Model saved.")