"""Conservative non-generative natural-writing gate: reject-only, no new content."""
import re
from collections import Counter

# These are diagnostic indicators, not proof of AI authorship.
FORMULAIC = (
    r"\bin today's (?:increasingly )?(?:dynamic|rapidly evolving)",
    r"\brapidly evolving (?:business|technological) (?:environment|landscape)",
    r"\bunprecedented opportunities\b",
    r"\bcutting[- ]edge technolog(?:y|ies)\b",
    r"\bseamless integration\b",
    r"\bstrategic imperative\b",
    r"\bcritical catalyst\b",
    r"\boverarching strategic objectives\b",
    r"\bincreasingly (?:dynamic|interconnected) (?:digital ecosystem|global marketplace)\b",
    r"\bunlock (?:new |unprecedented )?opportunities\b",
)
BROKEN = (
    r"\btransformation power of\b",
    r"\borganizations that embraces\b",
    r"\b(?:a|an) (?:important priority|unique opportunity)\b" if False else r"\ba important\b",
    r"\b(?:furthermore|ultimately)\s*,\s*,\s*",
    r"\bserves\s*,\s*(?:facilitating|driving)\b",
)
ORPHAN_END=re.compile(r"\b(?:seeking|including|for|to|by|with|and|or|a|an|the)\s*[.!?]\s*$",re.I)
NUM=re.compile(r"(?<!\w)\d+(?:[.,]\d+)*(?:%|\s*(?:mg|ml|kg|USD))?(?!\w)",re.I)
NEG=re.compile(r"\b(?:not|never|without|unless|except|no)\b",re.I)
MODAL=re.compile(r"\b(?:shall|must|may|might|should|would|can|could)\b",re.I)

def diagnostics(text):
    if not isinstance(text,str): return {'issues':['not_text'],'formulaic_count':0,'matches':[]}
    hits=[m.group(0) for p in FORMULAIC for m in re.finditer(p,text,re.I)]
    issues=[]
    if any(re.search(p,text,re.I) for p in BROKEN):issues.append('awkward_or_ungrammatical_phrase')
    if ORPHAN_END.search(text):issues.append('dangling_sentence_ending')
    if text.count('(')!=text.count(')'):issues.append('unbalanced_parentheses')
    return {'issues':issues,'formulaic_count':len(hits),'matches':hits[:20]}

def content_guard(source,result):
    issues=[]
    for label,p in [('numbers',NUM),('negation',NEG),('modality',MODAL)]:
        a=Counter(x.group(0).lower() for x in p.finditer(source))
        b=Counter(x.group(0).lower() for x in p.finditer(result))
        if a!=b:issues.append(label+'_changed')
    return issues

def evaluate(source,candidate,stage):
    before=diagnostics(source);after=diagnostics(candidate)
    issues=content_guard(source,candidate)+after['issues']
    # Refuse formulaic regressions; preserve original if no safe improvement.
    if after['formulaic_count']>before['formulaic_count']:issues.append('formulaic_worsening')
    return {'stage':stage,'accepted':not issues,'issues':issues,
            'before_formulaic':before['formulaic_count'],'after_formulaic':after['formulaic_count'],
            'remaining_formulaic':after['matches']}
