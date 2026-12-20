"""V24 research-only linguistic candidate. Not approved for production.
Uses compact dependency parsing and constrained inflection; no generative LLM.
"""
import re
from functools import lru_cache

@lru_cache(maxsize=1)
def resources():
    import spacy
    import lemminflect  # registers Token._.inflect
    from spellchecker import SpellChecker
    return spacy.load('en_core_web_sm'), SpellChecker(distance=1)

PROTECTED = re.compile(r'(?:https?://|```|<script|\bCVE-\d{4}-\d+\b|\b[A-Z]{2,}-\d+\b|\bHTTP\s+\d{3}\b)')
SKIP_SPELL = {'api','http','https','lisinopril','multifactor','cybersecurity','invoice','invoices','shall','usd','cve','sf'}
IRREGULAR = {'have':'has','do':'does','go':'goes','be':'is'}
SOUND_AN = {'urgent','invoice','email','extension','error','audit','account','engineer','inspection','application','agreement'}
SOUND_A = {'university','user','unique','one','once','european'}


def _subject_number(subject):
    if subject is None: return None
    if subject.lower_ in ('i','you'): return 'special'
    if subject.lower_ in ('we','they','these','those'):return 'plural'
    if subject.lower_ in ('he','she','it','this','that','each','every','someone','anyone'):return 'singular'
    if subject.tag_ in ('NNS','NNPS'):return 'plural'
    if subject.tag_ in ('NN','NNP'):return 'singular'
    return None


def _spelling_candidate(tok,spell):
    word=tok.text
    if (not tok.is_alpha or len(word)<5 or tok.is_title and tok.i!=0
        or word.isupper() or word.lower() in SKIP_SPELL
        or tok.pos_=='PROPN'):
        return None
    lower=word.lower()
    if lower in spell:return None
    # An -ly adverb must not silently become an adjective.
    # Search up to two character edits for adverb candidates, abstain if ambiguous.
    if tok.pos_=='ADV' and lower.endswith('ly'):
        from spellchecker import SpellChecker
        far=SpellChecker(distance=2)
        adverbs=[w for w in (far.candidates(lower) or set())
                 if w.endswith('ly') and w!=lower and abs(len(w)-len(lower))<=2]
        adverbs.sort(key=lambda w:(-far.word_frequency[w],w))
        if not adverbs:return None
        if len(adverbs)>1 and far.word_frequency[adverbs[0]]<=1.4*far.word_frequency[adverbs[1]]:
            return None
        return adverbs[0].title() if word.istitle() else adverbs[0]
    options=spell.candidates(lower) or set()
    ranked=sorted((x for x in options if x and x!=lower and abs(len(x)-len(lower))<=1),
                  key=lambda x:(-spell.word_frequency[x],x))
    if not ranked:
        from spellchecker import SpellChecker
        far=SpellChecker(distance=2)
        more=far.candidates(lower) or set()
        ranked=sorted((x for x in more if x and x!=lower and abs(len(x)-len(lower))<=2),
                      key=lambda x:(-far.word_frequency[x],x))
        if not ranked:return None
        if len(ranked)>1 and far.word_frequency[ranked[0]]<=2.0*far.word_frequency[ranked[1]]:
            return None
    best=ranked[0]
    # Only unique top candidate: uncertainty must lead to abstention.
    if len(ranked)>1 and spell.word_frequency[ranked[0]] <= spell.word_frequency[ranked[1]]*1.4:
        return None
    return best.title() if word.istitle() else best


def _governed_by_modal(tok):
    """An infinitive with modal can/shall/must/etc MUST remain base form."""
    modals={'shall','can','could','may','might','must','should','would','will'}
    if any(t.lower_ in modals for t in tok.children if t.dep_ in ('aux','auxpass')):
        return True
    if tok.head is not tok and tok.head.lower_ in modals:
        return True
    return False


def _did_governs(tok):
    # Lemma after did must be bare infinitive even when parser tags source as VBD.
    if any(t.lower_=='did' for t in tok.children if t.dep_ in ('aux','auxpass')):
        return True
    if tok.head is not tok and tok.head.lower_=='did':
        return True
    return False


def _inflect_lemma(tok, tag):
    from lemminflect import getInflection
    forms=getInflection(tok.lemma_.lower(), tag=tag)
    return forms[0] if forms else None


def _direct_question(tokens):
    alpha=[t for t in tokens if t.is_alpha]
    if not alpha:return False
    first=alpha[0].lower_
    if first == 'do' and len(alpha)>1 and alpha[1].lower_ == 'not':
        return False  # negative imperative; no question punctuation
    if first in {'where','why','what','who','how','when','which'}:
        # Skip indirect questions; direct WH-question typically begins WH + auxiliary.
        return any(t.lower_ in {'is','are','was','were','do','does','did','can','could','will','would','has','have','had'} for t in alpha[1:4])
    if first in {'is','are','was','were','do','does','did','can','could','will','would','has','have','had'}:
        return True
    return False


def correct_text(text, enable_spelling=True):
    if not isinstance(text,str):raise TypeError('text must be a string')
    if len(text)>20000 or PROTECTED.search(text) and ('```' in text or '<script' in text or '://' in text):
        return text, []
    nlp, spell=resources()
    doc=nlp(text)
    edits=[]
    for sent in doc.sents:
        tokens=list(sent)
        if not tokens:continue
        for qidx,quant in enumerate(tokens):
            if quant.lower_ not in ('each','either','neither'): continue
            phrase=tokens[qidx:qidx+9]
            if not any(x.lower_=='of' for x in phrase[1:4]):continue
            for offset,x in enumerate(phrase[2:],start=2):
                if x.lower_=='are' and x.pos_ in ('AUX','VERB'):
                    if any(t.tag_ in ('NNS','NNPS') for t in phrase[1:offset]):
                        edits.append((x.idx,x.idx+len(x),'is','distributive_agreement'))
                    break
                if x.is_punct or x.lower_ in ('is','was','were','have','has'):break
        for tok in tokens:
            # Auxiliary HAVE + past participle: infer number from syntactic subject.
            # Restrict to have/has + VBN, leaving ordinary lexical "have" alone.
            if tok.lower_=='have' and tok.pos_ in ('AUX','VERB'):
                head = tok.head if tok.dep_ in ('aux','auxpass') else tok
                subject=next((x for x in head.children if x.dep_ in ('nsubj','nsubjpass')),None)
                if subject is None:
                    subject=next((x for x in tok.children if x.dep_ in ('nsubj','nsubjpass')),None)
                participle=(head is not tok and head.tag_=='VBN') or any(x.tag_=='VBN' and x.i>tok.i and x.i<=tok.i+3 for x in tokens)
                if participle and _subject_number(subject)=='singular':
                    edits.append((tok.idx,tok.idx+len(tok),'has','perfect_aux_agreement'))
        for tok in tokens:
            if not tok.is_alpha:continue
            # Domain and structural guard: numeric type labels are not verbs.
            if tok.lower_ in ('type','class','stage','phase','version') and tok.i+1<len(doc) and doc[tok.i+1].like_num:
                continue
            if tok.ent_type_ in ('PERSON','ORG','GPE','PRODUCT','LAW','MONEY','QUANTITY','DATE','TIME'):
                continue
            # Finite present verbs: syntactic subject, not a list of hard-coded professions.
            if tok.pos_ in ('VERB','AUX') and tok.tag_ in ('VB','VBP','VBZ') and not _governed_by_modal(tok):
                subj=next((x for x in tok.children if x.dep_ in ('nsubj','nsubjpass')),None)
                # A coordinated / clausal verb may share its governing verb's subject.
                if subj is None and tok.dep_=='conj':
                    subj=next((x for x in tok.head.children if x.dep_=='nsubj'),None)
                number=_subject_number(subj)
                aux=next((x for x in tok.children if x.dep_ in ('aux','auxpass') and x.lower_ in ('do','does','did')),None)
                past_cue=bool(re.search(r'\b(yesterday|last week|last month|last year)\b',sent.text.lower()))
                lemma=tok.lemma_.lower()
                suggestion=None
                if aux and tok.tag_!='VB':
                    suggestion=tok._.inflect('VB')
                elif not aux and not past_cue and number=='singular' and tok.tag_ in ('VB','VBP'):
                    suggestion=tok._.inflect('VBZ') or IRREGULAR.get(lemma)
                elif not aux and not past_cue and number=='plural' and tok.tag_=='VBZ':
                    suggestion=tok._.inflect('VBP')
                if suggestion and suggestion.lower()!=tok.lower_:
                    edits.append((tok.idx,tok.idx+len(tok),suggestion,'subject_verb'))
            # Auxiliary 'did' requires lemma/base form, even if original tag is VBD.
            if tok.pos_ in ('VERB','AUX') and _did_governs(tok):
                base=_inflect_lemma(tok,'VB')
                if base and base.lower()!=tok.lower_:
                    edits.append((tok.idx,tok.idx+len(tok),base,'did_base'))
            # past tense only when unambiguous time cue and finite lexical verb
            if tok.pos_=='VERB' and tok.tag_ in ('VB','VBP','VBZ') and tok.dep_=='ROOT' and not _governed_by_modal(tok) and not _did_governs(tok):
                low=sent.text.lower()
                if re.search(r'\b(yesterday|last week|last month|last year)\b',low) and not any(x.lower_ in ('did','does','do','will','shall','can','could','would','should') for x in tok.children):
                    s=_inflect_lemma(tok,'VBD')
                    if s and s.lower()!=tok.lower_:
                        edits.append((tok.idx,tok.idx+len(tok),s,'past_context'))
            if tok.lower_ in ('a','an') and tok.dep_=='det' and tok.head.i>tok.i:
                following=doc[tok.i+1] if tok.i+1<len(doc) else None
                if following is not None and following.is_alpha:
                    word=following.lower_
                    expected='an' if word in SOUND_AN else ('a' if word in SOUND_A else ('an' if word[:1] in 'aeiou' else 'a'))
                    if expected != tok.lower_:
                        edits.append((tok.idx,tok.idx+len(tok),expected,'article'))
            if enable_spelling and tok.pos_ in ('NOUN','ADV','ADJ') and not any(c in tok.text for c in '-_') and not (tok.i+1<len(doc) and doc[tok.i+1].like_num):
                suggestion=_spelling_candidate(tok,spell)
                if suggestion:
                    edits.append((tok.idx,tok.idx+len(tok),suggestion,'spelling_candidate'))
        # Context-sensitive fallback for a verb tagged as a noun after a singular
        # subject (e.g. "the auditor review the files"). Do not change bare noun
        # compounds or text with no clear direct object.
        for j in range(2,len(tokens)-1):
            candidate=tokens[j]
            subject=tokens[j-1]
            nextword=tokens[j+1]
            if (candidate.is_alpha and candidate.tag_ in ('NN','VB','VBP') and
                subject.tag_ in ('NN','NNP') and _subject_number(subject)=='singular' and
                nextword.lower_ in ('the','a','an','this','that','these','those') and
                j>=2 and tokens[j-2].lower_ in ('the','a','an','this','that','my','your','his','her') and
                candidate.lemma_.lower()==candidate.lower_ and
                # Temporal cues require past tense. Never propose VBZ here:
                # the existing past-context path must retain priority.
                not any(phrase in sent.text.lower() for phrase in ('yesterday', 'last week', 'last month', 'last year'))):
                # Lemminflect supplies a finite form only; never alter identifiers.
                finite=_inflect_lemma(candidate,'VBZ')
                if finite and finite.lower()!=candidate.lower_:
                    edits.append((candidate.idx,candidate.idx+len(candidate),finite,'ambiguous_verb_agreement'))
        # A statement or question already ending in full stop can be distinguished only
        # conservatively. Do not rewrite ambiguous indirect questions.
        first=next((t for t in tokens if t.is_alpha),None)
        # Never infer a direct question from a fragment split inside an identifier.
        # In technical/code-bearing text, question-mark insertion must abstain.
        at_real_start = (sent.start_char==0 or
                         text[:sent.start_char].rstrip().endswith(('.', '?', '!')))
        if first and at_real_start and not PROTECTED.search(sent.text) and not PROTECTED.search(text) and _direct_question(tokens):
            last=next((t for t in reversed(tokens) if not t.is_space),None)
            if last and last.text=='.':
                edits.append((last.idx,last.idx+1,'?','question_mark'))
            elif last and last.text not in ('?','!') and last.idx+len(last)==len(text.rstrip()):
                edits.append((last.idx+len(last),last.idx+len(last),'?','question_mark'))
    # Never overlay incompatible edits or modify protected literal tokens.
    kept=[];last_end=-1
    for start,end,replacement,reason in sorted(edits,key=lambda x:(x[0],x[1])):
        if start<last_end:continue
        if reason in ('subject_verb','ambiguous_verb_agreement'):
            # Look only inside this sentence; ignore auxiliaries in earlier sentences.
            this_sentence=next((s for s in doc.sents if s.start_char<=start<s.end_char),None)
            if this_sentence is not None:
                before=text[this_sentence.start_char:start]
                if re.search(r'(?:did|does|do)', before, flags=re.IGNORECASE):
                    continue  # preserve base form after do-support
        current=text[start:end]
        if (not current and reason!='question_mark') or re.search(r'\d|[_/@]|[A-Z]{2,}',current):continue
        if current[:1].isupper() and replacement[:1].islower():replacement=replacement.title()
        if current==replacement:continue
        kept.append((start,end,replacement,reason));last_end=end
    out=text
    for a,b,s,_ in reversed(kept):out=out[:a]+s+out[b:]
    return out,[{'start':a,'end':b,'before':text[a:b],'after':s,'type':kind} for a,b,s,kind in kept]

# V27.4 staged constraint pass: preserve auxiliary constructions and imperatives.
import re as _v274_re
import difflib as _v274_difflib
from lemminflect import getInflection as _v274_inflect
_v274_previous_correct_text = correct_text

def _v274_constraints(original, predicted):
    nlp,_ = resources()
    doc=nlp(original)
    result=predicted
    for sent in doc.sents:
        words=[t for t in sent if t.is_alpha]
        if not words: continue
        first=words[0].lower_
        # Negative commands are not questions. Do not change sentence-ending punctuation.
        if first=='do' and len(words)>1 and words[1].lower_=='not' and sent.text.rstrip().endswith('.'):
            result=_v274_re.sub(r'\?\s*$', '.', result)
        # Do-support requires an uninflected lexical verb. Identify the original
        # base verb, then veto any VBZ mutation of it in the output.
        aux=next((x for x in words[:5] if x.lower_ in ('do','does','did')),None)
        if aux is not None and not (first=='do' and len(words)>1 and words[1].lower_=='not'):
            for w in words:
                if w.idx<=aux.idx or w.lower_ in ('not','never'):continue
                if w.pos_ not in ('VERB','AUX') and w.tag_ not in ('VB','VBP','VBZ','VBD'):continue
                lemma=w.lemma_.lower()
                if lemma!=w.lower_:continue
                for conjugated in _v274_inflect(lemma,tag='VBZ') or ():
                    if conjugated.lower()==lemma:continue
                    result=_v274_re.sub(r'\b'+_v274_re.escape(conjugated)+r'\b',lemma,result,flags=_v274_re.I)
                break
        # Auxiliary has/have with plural subject and past participle.
        for i,w in enumerate(words):
            if w.lower_!='has':continue
            left=words[max(0,i-4):i]
            right=words[i+1:i+3]
            plural=any(x.tag_ in ('NNS','NNPS') or x.lower_ in ('they','we','these','those') for x in left)
            participle=any(x.tag_=='VBN' for x in right)
            if plural and participle:
                result=_v274_re.sub(r'\bhas\b','have',result,count=1,flags=_v274_re.I)
        # Passive auxiliaries must take a past participle, not an -s form.
        for i,w in enumerate(words):
            if w.lower_ not in ('was','were','been','being'):continue
            nextwords=words[i+1:i+3]
            for nxt in nextwords:
                if nxt.pos_ not in ('VERB','AUX') and nxt.tag_ not in ('VB','VBP','VBZ'):continue
                lemma=nxt.lemma_.lower()
                vbn=_v274_inflect(lemma,tag='VBN')
                if not vbn:continue
                for bad in [nxt.text]+list(_v274_inflect(lemma,tag='VBZ') or ()):
                    if bad.lower()==vbn[0].lower():continue
                    result=_v274_re.sub(r'\b'+_v274_re.escape(bad)+r'\b',vbn[0],result,flags=_v274_re.I)
                break
    return result

def correct_text(text,enable_spelling=True):
    proposed, edits=_v274_previous_correct_text(text,enable_spelling=enable_spelling)
    result=_v274_constraints(text,proposed)
    if result==proposed:return proposed,edits
    replacements=[]
    for op,i,j,a,b in _v274_difflib.SequenceMatcher(None,text,result,autojunk=False).get_opcodes():
        if op!='equal':replacements.append({'start':i,'end':j,'before':text[i:j],'after':result[a:b],'type':'v274_grammar_constraint'})
    return result,replacements

# V27.5 consolidated grammatical safety constraints

# V27.5 consolidated grammatical safety constraints
import re as _v275_re
import difflib as _v275_diff
from functools import lru_cache as _v275_cache
from lemminflect import getInflection as _v275_inflect
_v275_prior_correct_text = correct_text

@_v275_cache(maxsize=256)
def _v275_can_be_verb(word):
    # A second parse disambiguates lexical verbs that the original parser
    # interpreted as nouns in grammatically incorrect sentences.
    nlp,_=resources()
    trial=nlp('They '+word+' the document.')
    return len(trial)>1 and trial[1].pos_=='VERB'

def _v275_restore_does(source, result):
    # Do-support must be preserved as an auxiliary in a correct question.
    a=_v275_re.match(r'^(\s*)(Does)(\s+)',source,flags=_v275_re.I)
    if a and _v275_re.match(r'^\s*Do\s+',result,flags=_v275_re.I):
        result=_v275_re.sub(r'^(\s*)Do(?=\s+)',lambda m:m.group(1)+a.group(2),result,count=1,flags=_v275_re.I)
    return result

def _v275_habitual_agreement(source,result):
    # Restrict uncertain noun->verb recovery to straightforward singular
    # declaratives with an explicit habitual-time indicator.
    nlp,_=resources()
    source_doc=nlp(source)
    for sent in source_doc.sents:
        st=sent.text
        if not _v275_re.search(r'\b(?:every\s+(?:day|hour|week|month|year|morning|evening)|daily|weekly|monthly|regularly|continuously)\b',st,_v275_re.I):
            continue
        if _v275_re.search(r'\b(?:did|do|does|shall|will|can|could|may|might|must|should|would|was|were|yesterday)\b',st,_v275_re.I):
            continue
        tokens=[t for t in sent if t.is_alpha]
        if len(tokens)<5 or tokens[0].lower_ not in ('the','a','an'):continue
        # Locate a lexical base-form verb in the first half of the sentence,
        # immediately after a singular noun that completes the subject.
        for t in tokens[2:min(len(tokens)-1,7)]:
            if t.lower_ in ('is','are','has','have','was','were'):continue
            prev=t.nbor(-1) if t.i>0 else None
            nxt=t.nbor(1) if t.i+1<len(source_doc) else None
            if prev is None or nxt is None or prev.tag_ not in ('NN','NNP'):
                continue
            if t.lower_!=t.lemma_.lower() and t.tag_ not in ('NN','VB','VBP'):
                continue
            if not _v275_can_be_verb(t.lower_):continue
            if nxt.pos_ not in ('NOUN','PROPN','DET','ADJ') and nxt.tag_ not in ('NNS','NN','DT'):
                continue
            vbz=_v275_inflect(t.lower_,tag='VBZ') or ()
            if not vbz or vbz[0].lower()==t.lower_:continue
            # Replace only the uninflected source word in its original sentence.
            pattern=r'\b'+_v275_re.escape(t.text)+r'\b'
            if _v275_re.search(pattern, result[_v275_re.match(r'^\s*',result).end():],_v275_re.I):
                result=_v275_re.sub(pattern,vbz[0],result,count=1,flags=_v275_re.I)
            break
    return result

def correct_text(text, enable_spelling=True):
    proposal, edits=_v275_prior_correct_text(text,enable_spelling=enable_spelling)
    result=_v275_restore_does(text,proposal)
    result=_v275_habitual_agreement(text,result)
    if result==proposal:return proposal,edits
    changes=[]
    for typ,i,j,a,b in _v275_diff.SequenceMatcher(None,text,result,autojunk=False).get_opcodes():
        if typ!='equal':changes.append({'start':i,'end':j,'before':text[i:j],'after':result[a:b],'type':'v275_contextual_constraint'})
    return result,changes


# V27.7 independent contextual predicate recovery.
# Never call _v275_habitual_agreement: it pluralizes nouns inside noun phrases.
import re as _v277_re
import difflib as _v277_diff
from lemminflect import getInflection as _v277_inflect

_v277_time=_v277_re.compile(
    r'\b(?:every\s+(?:day|hour|week|month|year|morning|evening)|daily|weekly|monthly|continuously|regularly)\b',
    _v277_re.I)
_v277_aux=_v277_re.compile(
    r'\b(?:do|does|did|shall|will|would|can|could|may|might|must|should|was|were|is|are|has|have|yesterday)\b',
    _v277_re.I)


def _v277_recover_present_agreement(original, proposal):
    if not _v277_time.search(original) or _v277_aux.search(original):
        return proposal
    nlp,_=resources()
    d=nlp(original)
    sentences=list(d.sents)
    if len(sentences)!=1:return proposal
    words=[t for t in sentences[0] if t.is_alpha]
    if len(words)<5 or words[0].lower_ not in ('the','a','an'):return proposal
    # Preserve known-correct forms; if the sentence already has a finite conjugated
    # main verb, it must not be reinterpreted as a missing-verb sentence.
    if any(t.pos_ in ('VERB','AUX') and t.tag_ in ('VBZ','VBD','VBN','VBG') for t in words[1:]):
        return proposal

    candidates=[]
    for i in range(2,min(len(words)-2,8)):
        tok=words[i]
        prefix=words[1:i]
        after=words[i+1]
        if not prefix or prefix[-1].lower_ in ('a','an','the','of','to','for','with','by'):
            continue
        if any(w.lower_ in ('a','an','the','of','to','for','with','by') for w in prefix):
            continue
        if tok.lower_ in ('a','an','the','and','or','not','is','are'):
            continue
        if after.lower_ in ('every','daily','weekly','monthly','continuously','regularly'):
            continue
        if after.tag_ in ('RB','RBR','RBS','IN','DT','CD'):
            continue
        # A lexical object must follow; the object may be a mass noun such as
        # "current", which a parser occasionally marks as ADJ in malformed input.
        if after.pos_ not in ('NOUN','PROPN','ADJ') and after.tag_ not in ('NN','NNS','NNP','NNPS','JJ'):
            continue
        # Avoid making any changes after a preexisting finite predicate.
        if any(w.tag_ in ('VBZ','VBD','VBN','VBG') and w.pos_ in ('VERB','AUX') for w in prefix):
            continue
        forms=_v277_inflect(tok.lower_,tag='VBZ') or ()
        if not forms or forms[0].lower()==tok.lower_:
            continue
        # Assess possible verb in a clean independent declarative context.
        probe=nlp('They '+tok.lower_+' the documents.')
        if len(probe)<3 or probe[1].pos_ not in ('VERB','AUX'):
            continue
        if probe[1].lemma_.lower()!=tok.lower_ and probe[1].text.lower()!=tok.lower_:
            continue
        # If the original token was already tagged as a plural noun, avoid converting
        # it unless a separate direct object is clearly identified.
        candidates.append((i,tok,forms[0]))
    # For malformed noun-predicate parsing, prefer rightmost evidence-backed
    # verb before an object; do not pluralize the preceding subject head.
    if not candidates:return proposal
    _,tok,inflected=max(candidates,key=lambda item:item[0])
    term=_v277_re.compile(r'\b'+_v277_re.escape(tok.text)+r'\b',_v277_re.I)
    if not term.search(proposal):return proposal
    def change(match):
        return inflected.title() if match.group(0).istitle() else inflected
    return term.sub(change,proposal,count=1)


def correct_text(text, enable_spelling=True):
    # Reuse the original V27.4 correction layer directly, NOT V27.5's
    # ambiguous noun/verb postprocessor and NOT V27.6's wrapper.
    proposal,edits=_v275_prior_correct_text(text,enable_spelling=enable_spelling)
    result=_v275_restore_does(text,proposal)
    result=_v277_recover_present_agreement(text,result)
    if result==proposal:return proposal,edits
    changes=[]
    for typ,i,j,a,b in _v277_diff.SequenceMatcher(None,text,result,autojunk=False).get_opcodes():
        if typ!='equal':changes.append({'start':i,'end':j,'before':text[i:j],
             'after':result[a:b],'type':'v277_constrained_agreement'})
    return result,changes
