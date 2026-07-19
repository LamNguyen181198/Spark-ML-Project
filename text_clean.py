import pandas as pd

# Same cleaning steps as used to build the training set.
# IMPORTANT: keep this in sync everywhere text is cleaned (batch + streaming),
# otherwise the model sees different input distributions at train vs. predict time.


def clean_text(text_series: pd.Series) -> pd.Series:
    """Vectorized text cleaning identical to preprocess.py's pipeline.

    Accepts a pandas Series of raw tweet text and returns a Series of
    cleaned text, ready to be fed into the TF-IDF vectorizer.
    """
    s = text_series.astype(str)

    # URLs / emails / emoticons -> tokens
    s = s.str.replace(r"http\S+", "URL", regex=True)
    s = s.str.replace(r"\S+@\S+", "EMAIL", regex=True)
    s = s.str.replace(r"[:;=8][\-o\*\']?[\)\]\(\[dDpP/\:\}\{@\|\\]", "EMOTICON", regex=True)

    # @mentions -> USER token
    s = s.str.replace(r"@\w+", "USER", regex=True)
    # Keep hashtag content, drop the # symbol
    s = s.str.replace(r"#(\w+)", r"\1", regex=True)

    # Lowercase
    s = s.str.lower()

    # Reduce repeated characters to 2 (e.g. "goooood" -> "good")
    s = s.str.replace(r"(.)\1{2,}", r"\1\1", regex=True)

    # Strip anything that isn't a lowercase letter or whitespace
    s = s.str.replace(r"[^a-z\s]", "", regex=True)

    # Normalize whitespace
    s = s.str.strip().str.replace(r"\s+", " ", regex=True)

    return s