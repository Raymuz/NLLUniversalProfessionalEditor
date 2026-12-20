"""V28.6 shared non-generative rewrite finalizer.

The production EnglishFiniteEditor is a *token-editing classifier*, not a
text generator. All output comes from original bounded rewrite proposals and
from this existing proofreader. No new substantive material is authored.
"""
from collections import Counter
import re

_WORDBOUND = re.compile(r"\b(?:not|never|none|neither|nor|without|unless|except|cannot|can't|won't|mustn't|shouldn't)\b",re.I)
_MODAL = re.compile(r"\b(?:shall|must|may|might|can|could|should|would|will)\b",re.I)
_NUM = re.compile(r"(?<!\w)\d+(?:[.,]\d+)*(?:%|\s*(?:mg|kg|g|ml|mm|cm|m|km|USD|EUR|GBP))?(?!\w)",re.I)
_END = re.compile(r"[.!?][\"'’)]*\s*$")
_BAD_END = re.compile(r"\b(?:seeking|including|such as|for|to|with|by|and|or|the|a|an)\s*[.!?]\s*$",re.I)
_WORDS = re.compile(r"\b[\w'-]+\b")

def _inventory(pattern,text):
    return Counter(m.group(0).lower() for m in pattern.finditer(text))

def _protected_terms(terms):
    return [s.strip() for s in re.split(r'[\n,;]+',str(terms or '')) if s.strip()]

def validate(original, text, protected_terms=''):
    """Conservative structural/critical-content checks; not semantic equivalence."""
    issues=[]
    if not isinstance(text,str) or not text.strip(): return ['empty_output']
    if len(text)>max(12000,round(len(original)*1.4)+160): issues.append('unsupported_expansion')
    for pattern,name in ((_WORDBOUND,'negation'),(_MODAL,'modality'),(_NUM,'number')):
        if _inventory(pattern,original)!=_inventory(pattern,text): issues.append(name+'_changed')
    for term in _protected_terms(protected_terms):
        p=re.compile(r'(?<!\w)'+re.escape(term)+r'(?!\w)',re.I)
        if len(p.findall(original))!=len(p.findall(text)): issues.append('protected_term_changed:'+term[:32])
    if original.rstrip().endswith('.') and text.rstrip().endswith('?'):
        issues.append('declarative_to_question')
    if not _END.search(text): issues.append('incomplete_punctuation')
    if _BAD_END.search(text): issues.append('incomplete_clause')
    if text.count('(')!=text.count(')'): issues.append('parenthesis_imbalance')
    if text.count('[')!=text.count(']'): issues.append('bracket_imbalance')
    return issues

def _v288_finalize(original,revised,workflow,protected_terms='',proofreader=None):
    """One finalization result shared by UI and both API routes.

    A failed proofreading call does not silently count as success; it preserves
    the rewritten source and marks the result as incomplete for release gates.
    """
    if workflow=='Scan Only':
        return {'final_revised':original,'proofreading_applied':False,
                'proofreading':{'original':original,'corrected':original,'changes':[],'skipped':[]},
                'validation':{'accepted':True,'reason':'scan_only_original_unchanged','issues':[]}}
    if proofreader is None:
        from nll_english_addon import process
        proofreader=process
    base=revised if isinstance(revised,str) and revised.strip() else original
    from nll_v28_human_quality import evaluate
    quality_trace={'rewrite':evaluate(original,base,'rewritten_candidate')}
    quality_issues=list(quality_trace['rewrite']['issues'])
    if quality_issues:
        base=original
    preliminary=validate(original,base,protected_terms)+quality_issues
    if preliminary:
        base=original  # unsafe paraphrase; proofread original rather than output broken text
    if len(base)>12000:
        return {'final_revised':base,'proofreading_applied':False,
                'proofreading':{'original':base,'corrected':base,'changes':[],
                 'skipped':[{'reason':'exceeds_proofreading_limit'}]},
                'validation':{'accepted':False,'reason':'proofreading_limit','issues':preliminary}}
    try:
        proof=proofreader(base)
        corrected=proof.get('corrected') if isinstance(proof,dict) else None
        if not isinstance(corrected,str):raise ValueError('missing proofreader output')
    except Exception as exc:
        return {'final_revised':base,'proofreading_applied':False,
                'proofreading':{'original':base,'corrected':base,'changes':[],
                 'skipped':[{'reason':'proofreading_unavailable','error_type':type(exc).__name__}]},
                'validation':{'accepted':False,'reason':'proofreading_unavailable','issues':preliminary}}
    quality_trace['proofread']=evaluate(original,corrected,'after_v27_proofreading')
    post=validate(original,corrected,protected_terms)
    if not quality_trace['proofread']['accepted']:
        post=list(post)+list(quality_trace['proofread']['issues'])
    if post:
        # Never accept unsafe edits silently, but keep a valid rewrite if present.
        final=base
        return {'final_revised':final,'proofreading_applied':True,'proofreading':proof,
                'validation':{'accepted':False,'reason':'proofread_result_rejected','issues':post,
                              'rewrite_was_rejected':bool(preliminary),'human_quality':quality_trace}}
    return {'final_revised':corrected,'proofreading_applied':True,'proofreading':proof,
            'validation':{'accepted':not bool(preliminary),
              'reason':'accepted' if not preliminary else 'unsafe_rewrite_rejected_original_proofread',
              'issues':preliminary,'human_quality':quality_trace}}


def finalize(original,revised,workflow,protected_terms='',proofreader=None):
    """One source-driven English authority for UI and both API endpoints."""
    if workflow=='Scan Only':
        return _v288_finalize(original,original,workflow,protected_terms,proofreader)
    if proofreader is None:
        from nll_english_addon import process
        proofreader=process
    from nll_v28_source_grounded_english import choose
    return choose(original,revised,workflow,protected_terms,_v288_finalize,validate,proofreader)
