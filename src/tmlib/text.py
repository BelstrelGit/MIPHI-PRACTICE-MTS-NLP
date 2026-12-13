"""Text normalisation helpers shared by EDA and modelling notebooks."""

import re

_GREETING = re.compile(r"^(?:hi|hello|hey)[,! ]+")
_NAME = re.compile(r"\b(?:my name is|this is) [a-z]+")
_NUMBERS = re.compile(r"\b\d[\d,.#]*\b")
_SYMBOLS = re.compile(r"[^a-z# ]+")


def normalize_for_template(text):
    lowered = _GREETING.sub("", text.lower())
    lowered = _NAME.sub("name", lowered)
    lowered = _NUMBERS.sub("#", lowered)
    return " ".join(_SYMBOLS.sub(" ", lowered).split())


def truncate(text, limit=200):
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"
