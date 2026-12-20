"""Conservative, bounded subject-verb agreement repair for present-tense finite editor.
Only acts on unambiguous single-clause patterns; is not a general grammar solver.
"""
import re

_SIMPLE = re.compile(r"^(?P<prefix>\s*)(?P<subject>He|She|It|The\s+[A-Za-z][A-Za-z'-]*|A\s+[A-Za-z][A-Za-z'-]*|An\s+[A-Za-z][A-Za-z'-]*)(?P<gap>\s+)(?P<verb>have|go|contain)(?P<tail>\s+(?:[^\n.!?]+))(?P<end>[.!?]?)(?P<space>\s*)$", re.IGNORECASE)
# Restrict generic noun phrases to a small explicitly reviewed singular-subject set.
_VERIFIED_NOUNS = {'report','document','proposal','contract','patient','system','application','model','file','record','invoice','letter','student','teacher','company','device','server','book','child','person'}
_REPLACE = {'have':'has','go':'goes','contain':'contains'}

def correct_agreement(text):
    if not isinstance(text, str) or '\n' in text or any(c in text for c in ('`','"','“','”',';')):
        return text, []
    match=_SIMPLE.fullmatch(text)
    if not match:
        return text, []
    subj=match.group('subject')
    if subj.lower().startswith(('the ','a ','an ')) and subj.split()[-1].lower() not in _VERIFIED_NOUNS:
        return text, []
    verb=match.group('verb')
    # Keep the fallback deliberately narrow; do not infer tense across clauses.
    tail=match.group('tail')
    if re.search(r'\b(?:who|which|that|if|unless|although|because|while|and|or)\b',tail,re.I):
        return text, []
    replacement=_REPLACE[verb.lower()]
    if verb[0].isupper(): replacement=replacement.capitalize()
    start=match.start('verb')
    out=text[:start]+replacement+text[match.end('verb'):]
    return out,[{'offset':start,'before':verb,'after':replacement,'reason':'conservative_subject_verb_agreement'}]

def wrap_editor_class(editor_cls):
    original=editor_cls.edit
    if getattr(original,'_nll_agreement_guard',False):
        return
    def edit_with_agreement(self, text, *args, **kwargs):
        result=original(self,text,*args,**kwargs)
        if not isinstance(result,dict) or not isinstance(result.get('corrected'),str):
            return result
        # Never override edits already selected by the model. Only attempt correction
        # on unchanged text after the original confidence gate declined an edit.
        if result['corrected']!=text or result.get('changes'):
            return result
        corrected, changes=correct_agreement(text)
        if not changes:
            return result
        result=dict(result)
        result['corrected']=corrected
        result['changes']=list(result.get('changes') or [])+changes
        return result
    edit_with_agreement._nll_agreement_guard=True
    editor_cls.edit=edit_with_agreement
