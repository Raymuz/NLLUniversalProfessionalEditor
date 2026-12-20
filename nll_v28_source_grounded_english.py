"""Source-grounded non-generative English candidate selector, V28.10.

No free-form generation. New output can only come from the original text,
existing rewrite engine, bounded phrase mappings, and existing V27 corrector.
The lexical mapping is intentionally conservative, not a universal paraphraser.
"""
import re
from collections import Counter

# Phrase pairs encode bounded, conventional English simplifications.
# Order longer patterns first. Do not edit legal obligations or quantities.
SIMPLIFY = (
 (r"\bin today's increasingly dynamic and rapidly evolving business environment\b", "In today's changing business environment"),
 (r"\bin an era characterized by increasingly complex operational requirements\b", "As project requirements become more complex"),
 (r"\bin order to facilitate\b", "To support"),
 (r"\bcontinuously seeking innovative ways to leverage\b", "looking for ways to use"),
 (r"\bseeking innovative ways to leverage\b", "looking for ways to use"),
 (r"\bseeks to leverage innovative approaches to facilitate seamless collaboration and optimize overall efficiency\b", "is looking for practical ways to improve teamwork and efficiency"),
 (r"\bthe transformative power of artificial intelligence\b", "artificial intelligence"),
 (r"\bthe transformation power of artificial intelligence\b", "artificial intelligence"),
 (r"\bimplementing robust, data-driven strategies\b", "using data to guide decisions"),
 (r"\bseamlessly (?:streamline|simplify) complex (?:workflows|processes)\b", "simplify complicated tasks"),
 (r"\benhance organizational productivity\b", "improve productivity"),
 (r"\bfoster a culture of continuous improvement\b", "encourage ongoing improvement"),
 (r"\bthe strategic integration of intelligent automation solutions serves as a critical catalyst for\b", "Using automation can help with"),
 (r"\boptimizing resource allocation\b", "managing resources"),
 (r"\bfacilitating informed decision-making\b", "making informed decisions"),
 (r"\bdriving long-term competitive advantage\b", "staying competitive over time"),
 (r"\boverarching strategic objectives\b", "goals"),
 (r"\bin an increasingly interconnected global marketplace\b", "in a connected global market"),
 (r"\bcutting-edge technologies\b", "modern technology"),
 (r"\bunprecedented opportunities\b", "new opportunities"),
 (r"\bgroundbreaking technological advancements\b", "new technology"),
 (r"\bleverage a comprehensive evaluation framework\b", "use a comprehensive evaluation framework"),
 (r"\bensure optimal alignment with\b", "support"),
 (r"\bproactively harness cutting-edge cybersecurity capabilities\b", "use modern cybersecurity tools"),
 (r"\benhance their overall security posture\b", "improve their security"),
)
# Target syntax problems; this is a last-resort bounded grammatical guard,
# not a claim to cover all English grammar.
BAD_GRAMMAR = (
 (r"\b(?:will|shall|can|could|would|should|might|may|must)\s+(?:covers|reviews|finishes|uses|embraces)\b", 'modal_verb_agreement'),
 (r"\bhelp\s+(?:the\s+)?(?:group|team|organization|business|company)\s+(?:finishes|completes|achieves)\b", 'help_infinitive'),
 (r"\borganizations\s+that\s+embraces\b", 'plural_agreement'),
 (r"\btransformation\s+power\s+of\b", 'word_form'),
 (r"\bwill\s+covers\b", 'modal_inflection'),
)
FORMULAIC = tuple(p for p,v in SIMPLIFY if any(t in p for t in ('leverage','critical catalyst','strategic','groundbreaking','cutting','seamless','unprecedented','proactively','transformative')))
_WORD=re.compile(r"[A-Za-z][A-Za-z'-]*")
SENTENCE=re.compile(r"(?<=[.!?])\s+(?=[A-Z])")

def defects(text):
 return [name for p,name in BAD_GRAMMAR if re.search(p,text,re.I)]

def simplify_source(source):
 """Conservative edits ONLY to words occurring in original source."""
 out=source
 for pattern,replacement in SIMPLIFY:
  out=re.sub(pattern,lambda m:replacement if m.group(0)[0].isupper() else replacement[0].lower()+replacement[1:],out,flags=re.I)
 return out

def token_overlap(a,b):
 x=Counter(w.lower() for w in _WORD.findall(a) if len(w)>3)
 y=Counter(w.lower() for w in _WORD.findall(b) if len(w)>3)
 return sum((x&y).values())/max(1,sum(x.values()))

def style_cost(text):
 hits=sum(len(re.findall(p,text,re.I)) for p in FORMULAIC)
 awkward=len(defects(text))
 long_sentences=sum(max(0,len(_WORD.findall(s))-28) for s in SENTENCE.split(text))
 return hits*8+awkward*40+long_sentences*.12

def candidates(source,engine):
 opts=[('engine',engine),('source_simplified',simplify_source(source)),('original',source)]
 seen=set()
 for label,s in opts:
  if not isinstance(s,str) or not s.strip() or s in seen:continue
  seen.add(s);yield label,s

def choose(source,engine,workflow,protected_terms,finalize_fn,validate_fn,proofreader):
 """Use existing V27 finalization for each candidate; rank only safe outputs.

 Validity is determined by original-source invariants and finalizer validation.
 If no candidate earns a valid rewrite, retain proofread original with warnings.
 """
 if workflow=='Scan Only':return finalize_fn(source,source,workflow,protected_terms,proofreader)
 audit=[];accepted=[]
 for label,candidate in candidates(source,engine):
  result=finalize_fn(source,candidate,workflow,protected_terms,proofreader)
  final=result.get('final_revised','')
  issues=list(validate_fn(source,final,protected_terms))
  issues.extend(defects(final))
  # Strictly protect original factual content. The inherited gate already
  # checks critical numbers, modalities, negative commands and terms.
  existing=result.get('validation') or {}
  is_accepted=bool(existing.get('accepted')) and not issues
  cost=style_cost(final)
  # Source-grounded simplification wins on reduced style cost. Ties prefer
  # least edited output; do not reward edits merely for being different.
  score=cost+(0 if label=='source_simplified' else .05 if label=='engine' else .1)
  audit.append({'candidate':label,'accepted':is_accepted,'issues':list(dict.fromkeys(issues+list(existing.get('issues') or []))),
                'quality_cost':round(cost,3),'changed':final!=source,'reason':existing.get('reason')})
  if is_accepted:accepted.append((score,result,label))
 if accepted:
  _,best,label=min(accepted,key=lambda r:r[0]);best=dict(best)
  best['source_grounded']={'selected':label,'candidates':audit,'source':'original + V27 models + bounded existing linguistic rules'}
  best['validation']=dict(best['validation'],source_grounded_selected=label,source_grounded_candidates=audit)
  # Unchanged fallback must not claim successful neutralization.
  if best['final_revised']==source and workflow=='Scan & Neutralize':
   best['validation']=dict(best['validation'],reason='no_safe_natural_rewrite_available')
  return best
 # Never return an 'accepted' broken rewrite. Explicitly record hold.
 fallback=finalize_fn(source,source,workflow,protected_terms,proofreader)
 fallback=dict(fallback);fallback['final_revised']=source
 fallback['validation']={'accepted':False,'reason':'no_safe_source_grounded_candidate','issues':list(dict.fromkeys(x for row in audit for x in row['issues']))}
 fallback['source_grounded']={'selected':'original_fallback','candidates':audit}
 fallback['validation']['source_grounded_selected']='original_fallback'
 fallback['validation']['source_grounded_candidates']=audit
 return fallback


# V28.11 grammar-safe, source-grounded alternatives.
# Keep the original V28.10 selector and API shape; replace its weak proposals.
from nll_v28_11_english_quality import defects as _v2811_defects, style_cost as _v2811_style_cost

_SAFE_SPANS=(
 (r"\bIn today's increasingly dynamic and rapidly evolving business environment\b", "In today's changing business environment"),
 (r"\bcontinuously seeking innovative ways to leverage\b", "looking for ways to use"),
 (r"\bseeking innovative ways to leverage\b", "looking for ways to use"),
 (r"\bcutting-edge technologies\b", "modern technology"),
 (r"\bto unlock unprecedented opportunities for sustainable growth and operational excellence\b", "to support long-term growth and improve operations"),
 (r"\bharnessing the transformative power of artificial intelligence and implementing robust, data-driven strategies\b", "using artificial intelligence and data to guide decisions"),
 (r"\bharnessing the transformative power of artificial intelligence\b", "using artificial intelligence"),
 (r"\bimplementing robust, data-driven strategies\b", "using data to guide decisions"),
 (r"\bseamlessly streamline complex workflows\b", "simplify complicated tasks"),
 (r"\bseamlessly simplify complex processes\b", "simplify complicated tasks"),
 (r"\benhance organizational productivity\b", "improve productivity"),
 (r"\bfoster a culture of continuous improvement\b", "encourage ongoing improvement"),
 (r"\bthe strategic integration of intelligent automation solutions serves as a critical catalyst for\b", "automation helps with"),
 (r"\boptimizing resource allocation\b", "managing resources"),
 (r"\bfacilitating informed decision-making\b", "making informed decisions"),
 (r"\bdriving long-term competitive advantage\b", "staying competitive over time"),
 (r"\borganizations that embrace these groundbreaking technological advancements are uniquely positioned to\b", "organizations that use these new technologies are well prepared to"),
 (r"\bnavigate emerging challenges\b", "handle new challenges"),
 (r"\bmaximize operational efficiency\b", "work efficiently"),
 (r"\bachieve their overarching strategic objectives\b", "achieve their goals"),
 (r"\bin an increasingly interconnected global marketplace\b", "in a connected global market"),
 (r"\bseeks to leverage innovative approaches to facilitate seamless collaboration and optimize overall efficiency\b", "is looking for practical ways to improve teamwork and efficiency"),
 (r"\bIn an era characterized by increasingly complex operational requirements\b", "As requirements become more complex"),
 (r"\bproactively harness modern cybersecurity capabilities\b", "use modern cybersecurity tools"),
 (r"\benhance their overall security posture\b", "improve their security"),
 (r"\bensure optimal alignment with\b", "support"),
 (r"\bleverage a comprehensive evaluation framework\b", "use a comprehensive evaluation framework"),
)

def _v2811_normalize_inflection(text):
    """Conservatively normalize verb forms, using existing English lemmas.

    Do not alter negation, quantities, modality, obligations, or arbitrary prose.
    Only act on explicit modal+inflected verb and help+object+inflected verb.
    """
    from nll_v28_11_english_quality import _base
    modal = re.compile(r"\b(will|would|shall|should|must|may|might|can|could)(\s+)([A-Za-z]+)\b", re.I)
    helper = re.compile(r"\b(help|helps|helped)(\s+)(the\s+)?([A-Za-z][A-Za-z-]*)(\s+)([A-Za-z]+)\b", re.I)
    def correct_modal(m):
        word = m.group(3)
        base = _base(word)
        return m.group(1)+m.group(2)+(base if base and base != word.lower() and word.lower() not in {'been','being'} else word)
    def correct_help(m):
        word = m.group(6)
        base = _base(word)
        if base and base != word.lower() and word.lower().endswith(('s','es')):
            return ''.join((m.group(1),m.group(2),m.group(3) or '',m.group(4),m.group(5),base))
        return m.group(0)
    return helper.sub(correct_help,modal.sub(correct_modal,text))

def _v2811_source_simplify(original):
    text = original
    for pattern, replacement in _SAFE_SPANS:
        text=re.sub(pattern,lambda m:replacement if m.group(0)[0].isupper() else replacement[0].lower()+replacement[1:],text,flags=re.I)
    return text

# The old choose() rejected every candidate when the source's own defects
# survived proofreading, and could misattribute faults to already-correct text.
# Here, decisions use the actual post-V27 text and preserve fallback diagnostics.
def choose(source,engine,workflow,protected_terms,finalize_fn,validate_fn,proofreader):
    if workflow == 'Scan Only':
        return finalize_fn(source,source,workflow,protected_terms,proofreader)
    from nll_v28_12_style_registry import suggest as _v2812_style_suggest
    registry_candidate, registry_hits = _v2812_style_suggest(source)
    proposals=[('contextual_style_registry',_v2811_normalize_inflection(registry_candidate)),
               ('source_simplified',_v2811_normalize_inflection(_v2811_source_simplify(source))),
               ('engine',engine),('original',source)]
    seen=set();audits=[];accepted=[]
    for label,proposal in proposals:
        if not isinstance(proposal,str) or not proposal.strip() or proposal in seen:continue
        seen.add(proposal)
        # Baseline: check the candidate WITHOUT proofreading. This separates a
        # malformed rewrite from a correct rewrite damaged by postprocessing.
        def _identity_proofreader(text):
            return {'original':text,'corrected':text,'changes':[],'skipped':[]}
        pre=finalize_fn(source,proposal,workflow,protected_terms,_identity_proofreader)
        pre_validation=pre.get('validation') or {}
        pre_final=pre.get('final_revised','')
        pre_issues=list(dict.fromkeys(validate_fn(source,pre_final,protected_terms)+_v2811_defects(pre_final)))
        pre_ok=bool(pre_validation.get('accepted')) and pre_final==proposal and not pre_issues
        out=finalize_fn(source,proposal,workflow,protected_terms,proofreader)
        final=out.get('final_revised','')
        inherited=out.get('validation') or {}
        proof_output=(out.get('proofreading') or {}).get('corrected')
        post_issues=list(dict.fromkeys(validate_fn(source,proof_output,protected_terms)+_v2811_defects(proof_output))) if isinstance(proof_output,str) else ['no_proofreader_text']
        quality_post_issues=((inherited.get('human_quality') or {}).get('proofread') or {}).get('issues') or []
        post_issues=list(dict.fromkeys(post_issues+list(quality_post_issues)))
        # Narrow repair: when the proposal is demonstrably valid but V27's
        # attempted correction violates a hard invariant, preserve the valid
        # proposal instead of reverting all the way to the original.
        # The proofreader WAS called; its unsafe changes were not adopted.
        # The finalizer's reason is not the authority for the grammar check:
        # it may report 'accepted' while a downstream independent validator
        # detects an unsafe correction. Preserve a separately validated
        # pre-proof candidate only if the proofreader changed that candidate
        # and introduced a post-proof defect. Never waive the source checks.
        if (pre_ok and isinstance(proof_output,str)
            and bool(post_issues) and proof_output!=proposal):
            out=dict(out)
            out['final_revised']=pre_final
            out['proofreading_applied']=True
            out['validation']={
                'accepted':True,
                'reason':'source_validated__unsafe_proofreader_edits_rejected',
                'issues':[],
                'proofreading_correction_accepted':False,
                'proofreading_correction_issues':post_issues,
                'source_candidate_validation':pre_validation,
            }
            final=pre_final
            inherited=out['validation']
        issues=list(dict.fromkeys(validate_fn(source,final,protected_terms)+_v2811_defects(final)))
        ok=bool(inherited.get('accepted')) and not issues
        # Do not pretend a malformed rewrite improved merely because the
        # earlier finalizer reverted it to the original source.
        if inherited.get('reason')=='unsafe_rewrite_rejected_original_proofread':ok=False
        cost=_v2811_style_cost(final)
        audits.append({'candidate':label,'accepted':ok,'reason':inherited.get('reason'),
                       'issues':list(dict.fromkeys(issues+list(inherited.get('issues') or []))),
                       'changed':final!=source,'quality_cost':round(cost,3),
                       'preproof_accepted':pre_ok,
                       'preproof_reason':pre_validation.get('reason'),
                       'preproof_issues':pre_issues,
                       'postproof_reason':(out.get('validation') or {}).get('reason'),
                       'postproof_issues':post_issues,
                       'proofreader_changed_candidate':isinstance(proof_output,str) and proof_output!=proposal})
        if ok:
            # Prefer genuine simplifications over unchanged source on a tie.
            preference={'contextual_style_registry':0,'source_simplified':0.1,'engine':0.25,'original':0.5}[label]
            accepted.append((cost+preference,label,out))
    if accepted:
        _,label,result=min(accepted,key=lambda item:item[0])
        result=dict(result);val=dict(result.get('validation') or {})
        val['source_grounded_selected']=label;val['source_grounded_candidates']=audits
        if result['final_revised']==source and workflow=='Scan & Neutralize':
            val['reason']='no_safe_natural_rewrite_available'
        result['validation']=val
        result['source_grounded']={'selected':label,'candidates':audits}
        return result
    # Fallback is an explicit hold, not a phantom successful neutralization.
    fallback=finalize_fn(source,source,workflow,protected_terms,proofreader)
    fallback=dict(fallback);fallback['final_revised']=source
    fallback['validation']={'accepted':False,'reason':'no_safe_natural_rewrite',
                            'issues':list(dict.fromkeys(i for a in audits for i in a['issues'])),
                            'source_grounded_selected':'original_fallback',
                            'source_grounded_candidates':audits}
    fallback['source_grounded']={'selected':'original_fallback','candidates':audits}
    return fallback
