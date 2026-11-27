"""Türkçe yorum metinleri için hafif temizlik."""

import re

_URL = re.compile(r"https?://\S+|www\.\S+")
_HTML = re.compile(r"<[^>]+>")
_REPEAT = re.compile(r"(.)\1{3,}")  # "çoooook" -> "çooook" gibi aşırı tekrarları kısalt
_SPACE = re.compile(r"\s+")


def turkish_lower(text: str) -> str:
    """Python'un lower()'ı I/İ harflerini Türkçeye uygun dönüştürmez."""
    return text.replace("I", "ı").replace("İ", "i").lower()


def clean_text(text: str, lowercase: bool = False) -> str:
    text = _HTML.sub(" ", text)
    text = _URL.sub(" ", text)
    text = _REPEAT.sub(r"\1\1\1", text)
    text = _SPACE.sub(" ", text).strip()
    # BERTurk "cased" bir model; varsayılan olarak büyük/küçük harf korunur.
    return turkish_lower(text) if lowercase else text
