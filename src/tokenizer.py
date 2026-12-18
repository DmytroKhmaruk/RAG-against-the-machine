"""Lexical tokenization preserving programming identifiers."""

import re

STOP = set("a an the is are was were be been to of in on for and or "
           "how what which where when does do did can could would should "
           "it its this that with by from as at you your i we they".split())


def tokenize(text: str) -> list[str]:
    """Keep whole identifiers and split snake_case and CamelCase."""
    result: list[str] = []
    for word in re.findall(r"[A-Za-z0-9_]+", text):
        whole = word.lower()
        if whole not in STOP:
            result.append(whole)
        split = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", word)
        split = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", split)
        for part in re.split(r"[_\s]+", split.lower()):
            if part and part != whole and part not in STOP:
                result.append(part)
    return result
