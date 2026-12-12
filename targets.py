"""Target variants: parsing and transcript matching helpers for VocalSwap AI.

A target can appear under several forms (a nickname, a plural, an alternative phrasing).
These helpers keep the list of variants (the first one is the canonical target) and find
any of them in a list of WhisperX words. They are pure Python so they can be tested without
the audio stack; the word cleaning and phonetic functions are passed in by the caller.
"""
import difflib
import re


def parse_target_text(text):
    """Parses the contents of a target file into a list of variants.

    Input: the file text. One variant per line; blank lines and lines starting with '#'
    are ignored; surrounding whitespace is stripped. A variant may contain several words.
    Output: list of unique variants in file order (case-insensitive dedup); the first one is
    the canonical target. Empty list if nothing remains.
    """
    lines = [l.strip() for l in text.splitlines()]
    return merge_variants([l for l in lines if l and not l.startswith("#")])


def split_alt(alt):
    """Splits a --target-alt value ("variant1|variant2") into a list of non-empty variants."""
    return [p.strip() for p in (alt or "").split("|") if p.strip()]


def merge_variants(*groups):
    """Joins strings and lists of variants into one ordered, case-insensitively unique list.

    Input: any mix of strings (one variant each) and iterables of strings; None is skipped.
    Output: list of variants with internal whitespace collapsed, first occurrence kept.
    """
    out, seen = [], set()
    for g in groups:
        if g is None:
            continue
        for v in ([g] if isinstance(g, str) else g):
            v = " ".join(str(v).split())
            if v and v.lower() not in seen:
                seen.add(v.lower())
                out.append(v)
    return out


def as_variants(target):
    """Normalises a target argument (a string or a list of variants) into a list of variants."""
    return merge_variants(target)


def variant_label(variants, index, hidden):
    """Text used to name a matched variant in logs and the report.

    Input: the variant list, the matched index (or None), and whether the target is hidden.
    Output: the variant itself, "variant <n>" (1-based) when hidden, or None for no index.
    """
    if index is None:
        return None
    return f"variant {index + 1}" if hidden else variants[index]


def find_variants_in_words(words, variants, clean, phonetic=None, fuzzy=None, log=None, hidden=False):
    """Finds every variant in a sequence of aligned words.

    Inputs:
        words: WhisperX word dicts ("word", "start", "end", optional "score").
        variants: list of target variants (each may be multi-word).
        clean: function normalising one word (VocalSwapAI._clean_word).
        phonetic: function giving a phonetic key (VocalSwapAI._phonetic); needed for fuzzy.
        fuzzy: optional similarity threshold (0-1). When set, a transcript word also matches a
            variant token if both have at least 4 characters and their phonetic keys reach
            this difflib ratio. Every fuzzy hit is reported through log.
        log: callable receiving one message per fuzzy hit (default print).
        hidden: mask the variant and the heard word in fuzzy-hit messages.
    Output: list of {"start", "end", "score", "variant", "fuzzy"} sorted by start; hits of
        different variants that overlap in time are merged into one (the one covering more
        words wins, then the earlier variant). Overlapping hits of the same variant are kept,
        as before variants existed.
    """
    log = log or print
    hits = []
    for vi, variant in enumerate(variants):
        tokens = [clean(t) for t in variant.split()]
        tokens = [t for t in tokens if t]
        if not tokens:
            continue
        keys = [phonetic(t) if (fuzzy and phonetic) else None for t in tokens]
        for i in range(len(words) - len(tokens) + 1):
            fuzzy_pairs, ok = [], True
            for j, tok in enumerate(tokens):
                w = clean(words[i + j].get("word", ""))
                if w == tok:
                    continue
                if fuzzy and phonetic and len(w) >= 4 and len(tok) >= 4 and \
                        difflib.SequenceMatcher(None, phonetic(w), keys[j]).ratio() >= fuzzy:
                    fuzzy_pairs.append(w)
                    continue
                ok = False
                break
            if not ok:
                continue
            start, end = words[i].get("start"), words[i + len(tokens) - 1].get("end")
            if start is None or end is None:
                continue
            score = min(words[i + k].get("score", 1.0) for k in range(len(tokens)))
            hits.append({"start": start, "end": end, "score": score, "variant": vi,
                         "fuzzy": bool(fuzzy_pairs), "n_words": len(tokens)})
            if fuzzy_pairs:
                heard = "<hidden>" if hidden else " ".join(fuzzy_pairs)
                log(f"  - [Fuzzy variant] {variant_label(variants, vi, hidden)!s} matched '{heard}' "
                    f"at {start:.2f}s (threshold {fuzzy})")
    return dedup_variant_hits(hits)


def dedup_variant_hits(hits):
    """Merges time-overlapping hits that come from different variants.

    Input: list of hit dicts with "start", "end", "variant" and optionally "n_words".
    Output: new list sorted by start. Of two overlapping hits of different variants, the one
    with more words (then the longer span, then the lower variant index, then exact over
    fuzzy) is kept. Hits of the same variant never remove each other.
    """
    rank = lambda h: (-h.get("n_words", 1), -(h["end"] - h["start"]), h.get("variant") or 0, h.get("fuzzy", False))
    kept = []
    for h in sorted(hits, key=rank):
        if any(k.get("variant") != h.get("variant") and h["start"] < k["end"] and h["end"] > k["start"]
               for k in kept):
            continue
        kept.append(h)
    for h in kept:
        h.pop("n_words", None)
    return sorted(kept, key=lambda h: h["start"])


def match_variant_at(words, pos, variants, clean):
    """Checks whether any variant starts at words[pos] (exact match after cleaning).

    Inputs: aligned word dicts, the start position, the variant list, the cleaning function.
    Output: (variant index, number of words) for the longest matching variant, or None.
    """
    best = None
    for vi, v in enumerate(variants):
        toks = [t for t in (clean(x) for x in v.split()) if t]
        if not toks or pos + len(toks) > len(words):
            continue
        if all(clean(words[pos + j].get("word", "")) == toks[j] for j in range(len(toks))):
            if best is None or len(toks) > best[1]:
                best = (vi, len(toks))
    return best


def mask_variants(text, variants, mask="***"):
    """Replaces every variant in a text (case-insensitive, longest first) with a mask."""
    for v in sorted(variants, key=len, reverse=True):
        text = re.sub(re.escape(v), mask, text, flags=re.I)
    return text
