import re

def tokenize(text):
    """
    Convert text to lowercase, remove non-alphanumeric characters,
    and split into words.
    """
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    return text.split()
