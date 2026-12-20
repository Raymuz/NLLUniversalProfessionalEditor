# NLL Universal Professional Editor - optional finite-edit integration
import json,re,torch
from pathlib import Path
from transformers import AutoTokenizer,AutoModelForTokenClassification

MODEL_DIR=Path(__file__).resolve().parent/'model'
raw=json.loads((MODEL_DIR/'edit_labels.json').read_text())
labels=raw['labels'] if isinstance(raw,dict) and 'labels' in raw else raw
if isinstance(labels,dict):
    labels=[labels[str(i)] for i in range(len(labels))] if all(str(k).isdigit() for k in labels) else [k for k,v in sorted(labels.items(),key=lambda kv:int(kv[1]))]
labels=list(map(str,labels))
TOKEN_RE=re.compile(r"\b\w+(?:['’]\w+)*\b|[^\w\s]",re.UNICODE)
PROTECTED=re.compile('|'.join('(?:'+p+')' for p in [
    r'https?://\S+|www\.\S+',r'\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b',
    r'\[[0-9]+(?:\s*[,;-]\s*[0-9]+)*\]',r'\([^)]*\b(?:19|20)\d{2}\b[^)]*\)',
    r'\b\d+(?:[.,]\d+)*(?:\s*(?:%|USD|kg|km|mg|mL|°C))?\b',
    r'\b[A-Z]{2,}(?:[-_/][A-Z0-9]+)*\b',r'\b\w+\s*(?:=|≠|≤|≥|\+|×|÷)\s*\w+\b']))

def parse_label(label):
    if label in ('KEEP','$KEEP'): return 'KEEP',[]
    if label in ('DELETE','$DELETE'): return 'DELETE',[]
    if '::' not in label: return 'UNSUPPORTED',[]
    op,payload=label.split('::',1); op=op.lstrip('$').upper()
    if op not in ('REPLACE','APPEND','INSERT','DELETE'): return 'UNSUPPORTED',[]
    try: items=json.loads(payload)
    except (ValueError,TypeError): return 'UNSUPPORTED',[]
    if not isinstance(items,list) or any(not isinstance(v,str) for v in items) or len(items)>4:
        return 'UNSUPPORTED',[]
    if op=='DELETE' and not items: return 'DELETE',[]
    if not items or any(len(v)>40 or not re.fullmatch(r"[A-Za-z][A-Za-z'’-]*|[.,;:!?]",v) for v in items):
        return 'UNSUPPORTED',[]
    return op,items

class EnglishFiniteEditor:
    def __init__(self):
        self.tokenizer=AutoTokenizer.from_pretrained(str(MODEL_DIR),use_fast=True,add_prefix_space=True)
        self.model=AutoModelForTokenClassification.from_pretrained(str(MODEL_DIR)).eval()
        if self.model.config.num_labels!=len(labels): raise ValueError('Label vocabulary mismatch')
        self.device='cuda' if torch.cuda.is_available() else 'cpu'
        self.model.to(self.device)

    def edit(self,text,threshold=0.85,max_changes=8):
        if not isinstance(text,str): raise TypeError('text must be str')
        tokens=list(TOKEN_RE.finditer(text)); spans=[m.span() for m in PROTECTED.finditer(text)]
        edits=[]; skipped=[]
        for start in range(0,len(tokens),64):
            window=tokens[start:start+64]
            if not window: continue
            words=[m.group() for m in window]
            enc=self.tokenizer(words,is_split_into_words=True,return_tensors='pt',truncation=False)
            if enc['input_ids'].shape[1]>192:
                skipped.append({'window':start,'reason':'too_long'}); continue
            ids=enc.word_ids(0)
            with torch.inference_mode():
                probs=self.model(**{k:v.to(self.device) for k,v in enc.items()}).logits.softmax(-1)[0]
            seen=set()
            for j,wi in enumerate(ids):
                if wi is None or wi in seen: continue
                seen.add(wi)
                score,idx=probs[j].max(-1); label=labels[int(idx)]
                op,values=parse_label(label)
                if op=='KEEP': continue
                m=window[wi]; a,b=m.span(); old=m.group()
                reason=None
                if float(score)<threshold: reason='low_confidence'
                elif op=='UNSUPPORTED': reason='unsupported_label'
                elif any(a<end and b>begin for begin,end in spans): reason='protected_span'
                elif op=='INSERT': reason='insertion_anchor_unverified'
                elif op=='APPEND' and (len(values)!=1 or values[0] not in '.,;:!?'):
                    reason='word_append_requires_spacing_validation'
                elif op=='DELETE' and (old.isalpha() or old.isdigit()):
                    reason='word_deletion_requires_grammar_validation'
                elif op=='REPLACE' and len(values)>1:
                    reason='multiword_replacement_requires_context_validation'
                elif op=='REPLACE' and old[:1].isupper() and old[1:].islower():
                    reason='capitalized_term_requires_context_validation'
                if reason:
                    skipped.append({'offset':a,'label':label,'reason':reason}); continue
                if len(edits)>=max_changes:
                    skipped.append({'offset':a,'label':label,'reason':'max_changes'}); continue
                if op=='REPLACE': new=values[0]
                elif op=='DELETE': new=''
                elif op=='APPEND': new=old+values[0]
                else: continue
                if new==old: continue
                edits.append({'start':a,'end':b,'before':old,'after':new,'confidence':round(float(score),4),'label':label})
        result=text
        for e in sorted(edits,key=lambda v:v['start'],reverse=True):
            result=result[:e['start']]+e['after']+result[e['end']:]
        if any(m.group() not in result for m in PROTECTED.finditer(text)):
            return {'original':text,'corrected':text,'changes':[],
                    'skipped':skipped+[{'reason':'protected_round_trip_failure'}]}
        return {'original':text,'corrected':result,'changes':edits,'skipped':skipped}

# Additive conservative finite agreement fallback.
from nll_agreement_guard import wrap_editor_class as _nll_wrap_agreement
_nll_wrap_agreement(EnglishFiniteEditor)
