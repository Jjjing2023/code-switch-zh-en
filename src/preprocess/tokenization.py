"""
Tokenization utilities for mixed English-Chinese text.

This module will eventually handle:
- mixed-script tokenization
- social media normalization (hashtags, mentions, emojis)
- URL/number filtering
"""

from typing import List


def simple_char_tokenize(text: str) -> List[str]:
    """Placeholder tokenizer splitting on whitespace and returning characters for CJK spans."""
    tokens: List[str] = []
    for chunk in text.split():
        if all("\u4e00" <= ch <= "\u9fff" for ch in chunk):
            tokens.extend(list(chunk))
        else:
            tokens.append(chunk)
    return tokens


__all__ = ["simple_char_tokenize"]
