"""Rule-based code-switch detector for English-Chinese text."""

from typing import List, Literal, Tuple

Label = Literal["en", "zh", "other"]


def detect_token_language(token: str) -> Label:
    """Classify a token as English, Chinese, or other based on Unicode ranges."""
    has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in token)
    has_alpha = any(ch.isalpha() for ch in token)
    if has_cjk and not has_alpha:
        return "zh"
    if has_alpha and not has_cjk:
        return "en"
    if has_cjk and has_alpha:
        return "other"
    if token.isascii() and token.strip():
        return "en"
    return "other"


def label_tokens(tokens: List[str]) -> List[Tuple[str, Label]]:
    """Return tokens paired with detected labels."""
    return [(tok, detect_token_language(tok)) for tok in tokens]


def detect_segments(tokens: List[str]) -> List[Tuple[str, Label]]:
    """Collapse consecutive tokens with the same label into segments."""
    labeled = label_tokens(tokens)
    if not labeled:
        return []
    segments: List[Tuple[str, Label]] = []
    current_text, current_label = labeled[0][0], labeled[0][1]
    for tok, lbl in labeled[1:]:
        if lbl == current_label:
            current_text += f" {tok}"
        else:
            segments.append((current_text, current_label))
            current_text, current_label = tok, lbl
    segments.append((current_text, current_label))
    return segments


__all__ = ["detect_token_language", "label_tokens", "detect_segments", "Label"]
