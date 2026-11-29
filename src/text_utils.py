"""Text preprocessing shared by the notebooks and the app."""
import re

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

_NLTK_PACKAGES = {
    "stopwords": "corpora/stopwords",
    "wordnet": "corpora/wordnet",
    "omw-1.4": "corpora/omw-1.4",
    "punkt_tab": "tokenizers/punkt_tab",
}


def ensure_nltk() -> None:
    """Download the NLTK resources we need (only the first time)."""
    for package, path in _NLTK_PACKAGES.items():
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(package, quiet=True)


ensure_nltk()

# Keep negations: "not received" and "received" mean opposite things in support tickets.
STOPWORDS = set(stopwords.words("english")) - {"not", "no", "nor"}
LEMMATIZER = WordNetLemmatizer()

_PLACEHOLDER = re.compile(r"\{\{.*?\}\}")  # Bitext placeholders such as {{Order Number}}
_URL = re.compile(r"http\S+|www\.\S+")
_EMAIL = re.compile(r"\S+@\S+")
_NON_ALPHA = re.compile(r"[^a-z\s]")
_SPACES = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Lowercase and strip placeholders, URLs, e-mails, digits and punctuation."""
    text = str(text).lower()
    text = _PLACEHOLDER.sub(" ", text)
    text = _URL.sub(" ", text)
    text = _EMAIL.sub(" ", text)
    text = text.replace("'", "")  # don't -> dont, can't -> cant
    text = _NON_ALPHA.sub(" ", text)
    return _SPACES.sub(" ", text).strip()


def tokenize(text: str) -> list[str]:
    """Clean, then split into word tokens with NLTK."""
    return word_tokenize(clean_text(text))


def lemmatize(token: str) -> str:
    """Lemmatize as a noun first (orders -> order), then as a verb (cancelled -> cancel)."""
    return LEMMATIZER.lemmatize(LEMMATIZER.lemmatize(token, pos="n"), pos="v")


def preprocess(text: str, remove_stopwords: bool = True, do_lemmatize: bool = True,
               min_len: int = 2) -> list[str]:
    """Full pipeline: clean -> tokenize -> remove stopwords -> lemmatize."""
    tokens = tokenize(text)
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    if do_lemmatize:
        tokens = [lemmatize(t) for t in tokens]
    return [t for t in tokens if len(t) >= min_len]
