import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from src.preprocessing import clean_text

def load_data(path):
    # Try 'train combine.csv' first, else try to combine True/Fake
    if os.path.exists(os.path.join(path, 'train combine.csv')):
        df = pd.read_csv(os.path.join(path, 'train combine.csv'))
    else:
        # fallback: try Fake.csv and True.csv
        fake = pd.read_csv(os.path.join(path, 'Fake.csv'))
        true = pd.read_csv(os.path.join(path, 'True.csv'))
        fake['label'] = 0
        true['label'] = 1
        df = pd.concat([fake, true], ignore_index=True)
    return df

def prepare_dataframe(df):
    # Normalize column names and find text column
    df = df.copy()
    # Many datasets have columns 'text' or 'title' + 'text'
    if 'text' in df.columns:
        df['content'] = df['text']
    elif 'article' in df.columns:
        df['content'] = df['article']
    elif 'title' in df.columns and 'text' in df.columns:
        df['content'] = df['title'].fillna('') + ' ' + df['text'].fillna('')
    else:
        # fallback: take first string-like column
        for c in df.columns:
            if df[c].dtype == object:
                df['content'] = df[c]
                break
    # ensure label exists (check common names)
    if 'label' not in df.columns:
        if 'fake' in df.columns and 'true' in df.columns:
            # not a standard case; user dataset may already be combined
            pass
        else:
            # try to infer label from filename or presence of 'label' like columns
            # leave as-is and expect user to inspect
            df['label'] = df.get('label', df.get('label_num', None))
    # drop NA content
    df = df.dropna(subset=['content'])
    # clean content
    df['clean_content'] = df['content'].apply(clean_text)
    # If label is textual (e.g., 'FAKE'/'REAL'), map to 0/1
    if df['label'].dtype == object:
        df['label'] = df['label'].str.lower().map({'fake':0, 'false':0, 'true':1, 'real':1})
    # drop rows with missing labels if any
    df = df.dropna(subset=['label'])
    df['label'] = df['label'].astype(int)
    return df

def main():
    base = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'dataset')
    print('Loading data from', base)
    df = load_data(base)
    print('Initial shape:', df.shape)
    df = prepare_dataframe(df)
    print('After prepare shape:', df.shape)
    X = df['clean_content']
    y = df['label']

    # simple train/test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # TF-IDF vectorizer
    vect = TfidfVectorizer(max_features=10000, ngram_range=(1,2))
    X_train_tfidf = vect.fit_transform(X_train)
    X_test_tfidf = vect.transform(X_test)

    # Logistic Regression
    clf = LogisticRegression(max_iter=1000)
    clf.fit(X_train_tfidf, y_train)

    # Predictions & evaluation
    preds = clf.predict(X_test_tfidf)
    acc = accuracy_score(y_test, preds)
    print('Test accuracy:', acc)
    print(classification_report(y_test, preds))

    # Confusion matrix plot
    cm = confusion_matrix(y_test, preds)
    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'Confusion Matrix (acc={acc:.3f})')
    plt.xlabel('predicted')
    plt.ylabel('actual')
    img_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'notebooks', 'images', 'confusion_matrix.png')
    plt.savefig(img_path, bbox_inches='tight')
    print('Saved confusion matrix to', img_path)

    # Save model and vectorizer
    model_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models')
    os.makedirs(model_dir, exist_ok=True)
    joblib.dump(clf, os.path.join(model_dir, 'logreg_model.joblib'))
    joblib.dump(vect, os.path.join(model_dir, 'tfidf_vectorizer.joblib'))
    print('Saved model and vectorizer to', model_dir)

if __name__ == '__main__':
    main()
