import pandas as pd
import re
import nltk
import pickle
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split

# Download stopwords (only first time)
nltk.download('stopwords')

# 1. Load dataset
df = pd.read_csv("data/spam.csv", encoding="latin-1")

# 2. Keep only required columns
df = df[['v1', 'v2']]
df.columns = ['label', 'message']

# 3. Text cleaning function
def clean_text(text):
    text = text.lower()
    text = re.sub(r'\W+', ' ', text)
    text = re.sub(r'\d+', ' ', text)
    words = text.split()
    words = [w for w in words if w not in stopwords.words('english')]
    return ' '.join(words)

# Apply cleaning
df['clean_message'] = df['message'].apply(clean_text)

# 4. Convert text to numbers
vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(df['clean_message'])
y = df['label']

# 5. Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 6. Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# 7. Save model and vectorizer
with open("model/spam_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("model/vectorizer.pkl", "wb") as f:
    pickle.dump(vectorizer, f)

print("✅ Model training completed")
print("✅ Files saved in model/ folder")
