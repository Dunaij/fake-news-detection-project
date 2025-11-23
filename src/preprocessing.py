import re
import string
import nltk
from nltk.corpus import stopwords

# Download NLTK data if needed
try:
    _ = stopwords.words('english')
except LookupError:
    nltk.download('stopwords')
    _ = stopwords.words('english')

STOPWORDS = set(stopwords.words('english'))

def clean_text(text):
    """Basic text cleaning: lowercasing, removing punctuation, removing stopwords."""
    if not isinstance(text, str):
        return ''
    text = text.lower()
    # remove urls
    text = re.sub(r'http\S+|www\.\S+', '', text)
    # remove html
    text = re.sub(r'<.*?>', '', text)
    # remove punctuation and numbers
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 1]
    return ' '.join(tokens)
