import numpy as np
import pandas as pd
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# ==========================================
# 1. HELPER FUNCTIONS FOR EXTRACTION
# ==========================================

def extract_features(df):
    """
    Feature Engineering: Extracts structural indicators from raw email text.
    These extra features vastly improve detection over text-only approaches.
    """
    # Count URLs in the text
    df['url_count'] = df['email_text'].apply(lambda x: len(re.findall(r'https?://\S+|www\.\S+', str(x))))
    
    # Count urgent/phishing keywords
    phishing_keywords = r'(urgent|action required|verify|account suspended|login|click here|bank|update password|security alert)'
    df['keyword_count'] = df['email_text'].apply(lambda x: len(re.findall(phishing_keywords, str(x).lower())))
    
    # Text length and exclamation marks
    df['text_length'] = df['email_text'].apply(lambda x: len(str(x)))
    df['exclamation_count'] = df['email_text'].apply(lambda x: str(x).count('!'))
    
    return df

# ==========================================
# 2. MOCK DATA GENERATION (For Demonstration)
# ==========================================
# In a real scenario, you would use: df = pd.read_csv("phishing_emails.csv")
raw_data = {
    'email_text': [
        "Dear customer, please click here http://secure-bank-login.com to verify your account immediately. Action required!",
        "URGENT: Your password has expired. Update password now at http://paypal-security-update.net.",
        "Hey, are we still meeting for lunch today at 12:30? Let me know.",
        "Your monthly invoice from Adobe is ready. View attached PDF for billing details.",
        "Congratulations! You won a $1000 Amazon gift card! Click http://free-rewards.biz to claim.",
        "Hi Team, attached are the project specifications for Q3. Please review by Friday.",
        "Security Alert: Suspicious login attempt detected on your Netflix account. Verify identity at http://netflix-auth.com",
        "Can you send over the updated spreadsheet whenever you get a chance? Thanks!"
    ],
    'label': [1, 1, 0, 0, 1, 0, 1, 0]  # 1 = Phishing, 0 = Safe
}

df = pd.DataFrame(raw_data)

# ==========================================
# 3. DATA PREPROCESSING & PIPELINE BUILD
# ==========================================

# Extract the extra engineered features
df = extract_features(df)

# Define feature columns and target variable
X = df[['email_text', 'url_count', 'keyword_count', 'text_length', 'exclamation_count']]
y = df['label']

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

# Build a composite processor: text goes to TF-IDF, numeric features pass through cleanly
preprocessor = ColumnTransformer(
    transformers=[
        ('text', TfidfVectorizer(stop_words='english', max_features=1000), 'email_text'),
        ('numeric', 'passthrough', ['url_count', 'keyword_count', 'text_length', 'exclamation_count'])
    ]
)

# Create the full pipeline with a Random Forest Classifier
pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42))
])

# ==========================================
# 4. TRAINING & EVALUATION
# ==========================================

print("Training Phishing Detection Model...")
pipeline.fit(X_train, y_train)
print("Training Complete.\n")

# Make predictions
y_pred = pipeline.predict(X_test)

# Calculate and display metrics
accuracy = accuracy_score(y_test, y_pred)
print(f"--- Model Accuracy: {accuracy * 100:.2f}% ---")
print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred, target_names=['Safe', 'Phishing']))

# Generate and plot confusion matrix
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Safe', 'Phishing'])

# Render the plot
disp.plot(cmap=plt.cm.Blues)
plt.title("Phishing Detection Confusion Matrix")
plt.show()

# ==========================================
# 5. TEST ON NEW SINGLE EMAIL (Predictor Function)
# ==========================================

def predict_email(new_email_text):
    # Wrap in DataFrame to match expected input schema
    single_df = pd.DataFrame({'email_text': [new_email_text]})
    single_df = extract_features(single_df)
    
    prediction = pipeline.predict(single_df)[0]
    probabilities = pipeline.predict_proba(single_df)[0]
    
    result = "Phishing" if prediction == 1 else "Safe"
    confidence = probabilities[prediction] * 100
    
    print(f"\nEvaluating Input Email: \"{new_email_text[:60]}...\"")
    print(f"Classification Verdict: **{result}** ({confidence:.2f}% confidence)")

# Test the inference engine
predict_email("URGENT: Unauthorized transaction on your account. Log in here to fix: http://bad-url.com!")