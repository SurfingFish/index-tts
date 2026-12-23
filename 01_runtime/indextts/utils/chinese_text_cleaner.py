# -*- coding: utf-8 -*-
"""Chinese TTS speech text frontend cleaner.

Normalizes Chinese text before feeding it into WeText / IndexTTS normalizer:
- Strips invisible zero-width characters and Markdown formatting markers.
- Converts numeric ranges (5—7, 1990-2000, 3~5, 1.5~2.5) to spoken "到".
- Converts em-dashes, ellipsis, and non-range tildes to natural comma pauses
  (never turning them into ASCII minus '-' that WeText reads as "减").
- Strips book title marks, quotes, and brackets (never turning them into "'").
- Unwraps parenthetical notes into comma-delimited natural speech clauses.
- Converts common Chinese math, comparison, arrow, and temperature unit symbols
  to spoken Chinese words while protecting negative numbers, decimals, and
  IndexTTS pinyin tone overrides (e.g. XUAN4, GAN3).
"""

import re

# Zero-width and invisible formatting characters
_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff\u00ad]")

# Markdown block prefixes (multiline)
_MD_HEADING_RE = re.compile(r"(?m)^[ \t]*#{1,6}[ \t]*")
_MD_BLOCKQUOTE_RE = re.compile(r"(?m)^[ \t]*>[ \t]*")
# Note: require whitespace after '-' or '*' so negative numbers like '-5' are preserved
_MD_BULLET_RE = re.compile(r"(?m)^[ \t]*(?:[-•●▪▫◦‣⁃]+|\*+)[ \t]+")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((?:https?://|mailto:|/)[^)]+\)")

# Numeric ranges
_NUM_RANGE_WIDE_RE = re.compile(
    r"(\d+(?:\.\d+)?%?)\s*(?:——|—|–|－|~|～)\s*(\d+(?:\.\d+)?)"
)
# Single ASCII hyphen range, avoiding ISO dates like 2024-05-01
_NUM_RANGE_HYPHEN_RE = re.compile(
    r"(?<!\d-)(\d+(?:\.\d+)?%?)\s*-\s*(\d+(?:\.\d+)?)(?!-\d)"
)

# Parenthetical notes (innermost pair)
_PAREN_RE = re.compile(r"[（(]([^（）()]*)[）)]")
_SPEAKABLE_RE = re.compile(r"[\u4e00-\u9fffA-Za-z0-9]")

# Quotes, book titles, brackets that should be removed rather than read or turned into "'"
_STRIP_ENCLOSURES_RE = re.compile(r"[《》〈〉“”‘’\"【】\[\]「」『』〔〕]")

# Stray ASCII single quotes not inside an English contraction (e.g. don't)
_STRAY_APOSTROPHE_RE = re.compile(r"(?<![A-Za-z])'|'(?![A-Za-z])")

# Plus sign between readable operands (digits, CJK, letters, or parenthesized chunks)
_PLUS_BETWEEN_RE = re.compile(
    r"(?<=[\u4e00-\u9fffA-Za-z0-9）)])\s*(?<!\+)\+(?!\+)\s*(?=[\u4e00-\u9fffA-Za-z0-9（(])"
)


def _replace_parentheses(text: str) -> str:
    """Convert (content) / （content） into comma-paused speech when readable."""

    def _repl(match: re.Match) -> str:
        inner = match.group(1).strip()
        if not inner or not _SPEAKABLE_RE.search(inner):
            return ""
        return f"，{inner}，"

    prev = None
    cur = text
    for _ in range(4):
        if cur == prev:
            break
        prev = cur
        cur = _PAREN_RE.sub(_repl, cur)
    # Remove any remaining unmatched parentheses
    cur = re.sub(r"[（）()]", "", cur)
    return cur


def preprocess_chinese_speech_text(text: str) -> str:
    """Clean and normalize raw text for natural Chinese TTS pronunciation."""
    if not text:
        return ""
    if not isinstance(text, str):
        text = str(text)

    original_stripped = text.strip()
    orig_ended_with_comma = original_stripped.endswith(("，", ","))

    # 1. Remove zero-width characters and normalize line breaks / spaces
    s = _ZERO_WIDTH_RE.sub("", text)
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = s.replace("\u00a0", " ").replace("\u3000", " ")

    # 2. Strip Markdown formatting markers
    s = _MD_LINK_RE.sub(r"\1", s)
    s = _MD_HEADING_RE.sub("", s)
    s = _MD_BLOCKQUOTE_RE.sub("", s)
    s = _MD_BULLET_RE.sub("", s)
    s = s.replace("```", "").replace("`", "")
    s = s.replace("**", "").replace("__", "").replace("~~", "")
    # Inline decorative bullets -> comma pause
    s = re.sub(r"[•●▪▫◦‣⁃]+", "，", s)
    # Table pipes -> comma pause when separating cells
    s = re.sub(r"\s*\|\s*", "，", s)
    # Underscores between alphanumerics -> space; stray underscores/asterisks/hashes -> remove
    s = re.sub(r"(?<=[A-Za-z0-9])_(?=[A-Za-z0-9])", " ", s)
    s = re.sub(r"[#*_]", "", s)

    # 3. Numeric ranges -> "到" (must run before dashes/tildes/arrows; protects negative numbers like -5)
    s = _NUM_RANGE_WIDE_RE.sub(r"\1到\2", s)
    s = _NUM_RANGE_HYPHEN_RE.sub(r"\1到\2", s)

    # 4. Math, comparison, arrow, and temperature unit symbols (multi-char before single-char)
    s = re.sub(r"\s*(?:>=|≥)\s*", "大于等于", s)
    s = re.sub(r"\s*(?:<=|≤)\s*", "小于等于", s)
    s = re.sub(r"\s*(?:!=|≠)\s*", "不等于", s)
    s = re.sub(r"\s*(?:→|⇒|➜|➡|->|=>)\s*", "到", s)
    s = re.sub(r"\s*(?:==|=)\s*", "等于", s)
    s = re.sub(r"\s*×\s*", "乘以", s)
    s = re.sub(r"\s*÷\s*", "除以", s)
    s = re.sub(r"\s*±\s*", "正负", s)
    s = re.sub(r"(?:℃|°[Cc])", "摄氏度", s)
    s = re.sub(r"(?:℉|°[Ff])", "华氏度", s)
    s = _PLUS_BETWEEN_RE.sub("加", s)

    # 5. Parenthetical notes -> comma-delimited spoken clauses
    s = _replace_parentheses(s)

    # 6. Book titles, quotes, brackets -> remove (never turn into ASCII "'")
    s = _STRIP_ENCLOSURES_RE.sub("", s)
    s = _STRAY_APOSTROPHE_RE.sub("", s)

    # 7. Ellipsis, em-dashes, double hyphens, and non-range tildes -> natural comma pause
    s = re.sub(r"…+|\.{3,}", "，", s)
    s = re.sub(r"[—–－]+|--+", "，", s)
    s = re.sub(r"[～~]+", "，", s)
    # Single ASCII hyphen between CJK characters or surrounded by spaces -> comma pause
    # (negative numbers like -5 / -0.5 and hyphenated English words remain intact)
    s = re.sub(r"(?<=[\u4e00-\u9fff])\s*-\s*(?=[\u4e00-\u9fff])", "，", s)
    s = re.sub(r"(?<=\s)-(?=\s)", "，", s)

    # 8. Merge duplicate punctuation and clean stray leading/trailing pauses
    s = re.sub(r"[，,、]{2,}", "，", s)
    s = re.sub(r"[，,]+([。！？；.!?;])", r"\1", s)
    s = re.sub(r"([。！？；：.!?;:])[，,]+", r"\1", s)
    s = re.sub(r"(?m)^[ \t]*[，,]+[ \t]*", "", s)
    s = re.sub(r"[ \t]{2,}", " ", s)
    s = s.strip()

    if not orig_ended_with_comma:
        s = re.sub(r"[，,]+$", "", s).strip()

    return s
