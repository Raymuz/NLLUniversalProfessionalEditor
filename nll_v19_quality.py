"""Conservative final English typography. Not a general grammar certification."""
import re
_PROTECTED = re.compile(r'`|https?://|www\.|@|\n|[{}\[\]<>]|(?:^|\s)[#*•\-]\s|\b[A-Z]{2,}(?:[-_/][A-Z0-9]+)+\b')

def finish_text(text):
    if not isinstance(text,str): raise TypeError('text must be string')
    if not text.strip() or len(text)>500 or _PROTECTED.search(text):
        return text, []
    stripped=text.strip()
    if stripped.endswith(('.', '?', '!', ':',';')): end_ok=True
    else: end_ok=False
    # avoid fragments, titles and ambiguous long documents
    words=re.findall(r"\b[A-Za-z]+(?:'[A-Za-z]+)?\b",stripped)
    # A final punctuation mark added by the model is not an internal sentence boundary.
    # Previous V19 mistakenly rejected such text BEFORE capitalization.
    interior = stripped[:-1] if stripped.endswith(('.', '?', '!')) else stripped
    if len(words)<4 or len(words)>45 or any(mark in interior for mark in ('.', '?', '!')):
        return text, []
    if re.search(r'\b(?:Dr|Mr|Mrs|Ms|Prof|etc|vs|e\.g|i\.e)\.$',stripped,re.I):
        return text, []
    out=text
    edits=[]
    at=re.search('[A-Za-z]',out)
    if at and out[at.start()].islower():
        before=out[at.start()]; out=out[:at.start()]+before.upper()+out[at.start()+1:]
        edits.append({'reason':'initial_capital','before':before,'after':before.upper()})
    if not end_ok and stripped[-1].isalnum():
        out=out.rstrip()+'.'+out[len(out.rstrip()):]
        edits.append({'reason':'terminal_period','before':'','after':'.'})
    return out,edits

def finish_proof_result(proof, revised):
    if not isinstance(proof,dict) or not isinstance(proof.get('corrected'),str):
        raise ValueError('Invalid proofread contract')
    draft=proof['corrected']
    final, punctuation=finish_text(draft)
    # Never change numbers, acronyms, nor pre-existing protected content.
    if re.findall(r'\b\d+(?:\.\d+)?(?:%|\s*(?:mg|mL|kg))?\b',revised) != re.findall(r'\b\d+(?:\.\d+)?(?:%|\s*(?:mg|mL|kg))?\b',final):
        return {'corrected':revised,'changes':[],'skipped':[{'reason':'numeric_preservation'}]}
    return {**proof,'corrected':final,'changes':list(proof.get('changes') or [])+punctuation}
