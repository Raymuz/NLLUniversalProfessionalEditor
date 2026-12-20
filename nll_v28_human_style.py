"""V28 bounded, non-generative human-style refinement.

This is a conservative style filter, not a universal paraphraser or a semantic
entailment model. All rewrites are optional and source-based. High-risk material
is preserved. Designed to run before the separately accepted V27 proofreading.
"""
from __future__ import annotations
import re
from collections import Counter

# Only phrase-level replacements with stable meanings. Do not change negation,
# quantities, citations, protected terminology, or factual content.
PHRASES = (
 (r"\bin today's rapidly evolving technological landscape\b", "as technology changes"),
 (r"\bhas emerged as a transformative force that is fundamentally reshaping\b", "is changing"),
 (r"\bhas emerged as a transformative force\b", "has become an important influence"),
 (r"\bby leveraging\b", "by using"),
 (r"\bleveraging cutting-edge\b", "using modern"),
 (r"\bcutting-edge\b", "modern"),
 (r"\badvanced data-driven methodologies\b", "data-based methods"),
 (r"\bunprecedented opportunities\b", "new opportunities"),
 (r"\benhance operational efficiency\b", "work more efficiently"),
 (r"\bstreamline complex workflows\b", "simplify complex processes"),
 (r"\bdrive sustainable growth\b", "support long-term growth"),
 (r"\bmake informed decisions\b", "make better-informed decisions"),
 (r"\bfoster a culture of continuous innovation\b", "encourage ongoing improvement"),
 (r"\bstrategic imperative\b", "priority"),
 (r"\bin an increasingly dynamic digital ecosystem\b", "as technology continues to change"),
 (r"\bultimately,\s*", ""),
 (r"\bfurthermore,\s*", ""),
 (r"\bmoreover,\s*", ""),
 (r"\bit is important to note that\s*", ""),
)
COMPILED = [(re.compile(p, re.I), v) for p, v in PHRASES]
# Use one source of truth for triggering AND applying audited transformations.
# This eliminates trigger-rule drift, including the 3 missed style test cases.
AI_STYLE = re.compile("|".join("(?:"+pattern+")" for pattern, _ in PHRASES), re.I)
NEGATIONS = re.compile(r"\b(?:not|never|no|none|without|cannot|can't|won't|shouldn't|mustn't)\b", re.I)
MODALS = re.compile(r"\b(?:must|shall|should|may|might|cannot|can|will|would|could)\b", re.I)
NUMBERS = re.compile(r"(?<!\w)\d+(?:[.,]\d+)*(?:\s*(?:%|mg|kg|ml|mm|cm|days?|years?))?\b",re.I)
TOKENS = re.compile(r"\b[A-Za-z][A-Za-z0-9_-]*\b")
RISK = re.compile(r"\b(?:shall|must|not|never|without|except|unless|prohibited|liable|dosage|diagnosis|patient|medication|contractor|confidential|encryption|password|production key)\b",re.I)

def _inventory(pattern, text):
    return Counter(m.group().casefold() for m in pattern.finditer(text))

def _punctuation_ok(original, revised):
    # Incomplete sentence endings are never accepted.
    if not revised.strip() or re.search(r"\b(?:seeking|including|such as|for|to|with|by|and|or|the|a|an)\s*[.!?]?$", revised.strip(), re.I):
        return False
    return original.strip()[-1:] == revised.strip()[-1:]

def _protected_ok(original, revised, protected_terms=()):
    if not _punctuation_ok(original, revised):
        return False
    for pattern in (NUMBERS, NEGATIONS, MODALS):
        if _inventory(pattern,original) != _inventory(pattern,revised):
            return False
    for term in protected_terms:
        if term and len(re.findall(r"(?<!\w)" + re.escape(term) + r"(?!\w)", original, re.I)) != len(re.findall(r"(?<!\w)" + re.escape(term) + r"(?!\w)", revised,re.I)):
            return False
    return True

def _case_starts(original,revised):
    if not revised:return revised
    if original[:1].isupper() and revised[:1].islower():return revised[:1].upper()+revised[1:]
    if original[:1].islower() and revised[:1].isupper():return revised[:1].lower()+revised[1:]
    return revised

def reduce_formulaic_style(source, protected_terms=()):
    """Conservatively simplify exact AI-style phrases in the *source* text."""
    if not AI_STYLE.search(source):
        return source, {"status":"NO_STYLE_TRIGGER", "applied": []}
    if RISK.search(source):
        return source, {"status":"HIGH_RISK_PRESERVED", "applied": []}
    current=source
    applied=[]
    for regex, replacement in COMPILED:
        updated, count = regex.subn(replacement,current)
        if count and _protected_ok(source, updated, protected_terms):
            applied.append(regex.pattern)
            current=updated
    current = re.sub(r"\s{2,}", " ", current).strip()
    current = _case_starts(source,current)
    if not applied or not _protected_ok(source,current,protected_terms):
        return source,{"status":"PRESERVED", "applied": []}
    # Reject if an unanticipated increase in AI-style marker density occurs.
    if len(AI_STYLE.findall(current)) >= len(AI_STYLE.findall(source)):
        return source,{"status":"NO_STYLE_IMPROVEMENT", "applied": []}
    return current,{"status":"BOUNDED_STYLE_REDUCTION","applied":applied}

def choose_rewrite(source, candidate, workflow, protected_terms=()):
    """Compare legacy candidate with safe source-based style simplification.

    A legacy candidate with structural errors is not allowed to override a safer
    style-only rewrite. A non-formulaic source otherwise keeps legacy behavior.
    """
    if workflow == "Scan Only":
        return source,{"status":"SCAN_ONLY_UNCHANGED"}
    refined,info=reduce_formulaic_style(source,protected_terms)
    if refined != source:
        return refined,info
    # For strongly formulaic source, a legacy transform must not be forced.
    if AI_STYLE.search(source):
        return source,{"status":"UNSAFE_OR_UNSUPPORTED_STYLE_PRESERVED"}
    # Neutralization is not a mandate to rearrange already-natural writing.
    # Other workflows may retain the existing validated paraphrase mechanism.
    if workflow == "Scan & Neutralize":
        return source,{"status":"NATURAL_TEXT_PRESERVED"}
    # Reject obviously corrupt legacy candidates. Remaining legacy behavior
    # continues to be governed by the existing engine validator.
    if candidate != source and not _protected_ok(source,candidate,protected_terms):
        return source,{"status":"UNSAFE_LEGACY_REWRITE_BLOCKED"}
    return candidate,{"status":"LEGACY_VALIDATED_RESULT"}
