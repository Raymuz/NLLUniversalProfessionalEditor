"""V28.11 English-aware quality policy; no generation, no network."""
import re
from collections import Counter
try:
 from lemminflect import getLemma
except ImportError:
 getLemma=None
_MODAL=re.compile(r"\b(will|would|shall|should|must|may|might|can|could)\s+([A-Za-z]+)\b",re.I)
_HELP=re.compile(r"\b(help|helps|helped)\s+(the\s+)?([A-Za-z][A-Za-z-]*)\s+([A-Za-z]+)\b",re.I)
_BAD_STYLE=(r'\bcritical catalyst\b',r'\boverarching strategic objectives\b',
 r'\buniquely positioned\b',r'\bincreasingly interconnected global marketplace\b',
 r'\bseamlessly\b',r'\bleverage\b',r'\brobust (?:strategies|framework)\b',
 r'\bstrategic integration\b',r'\bgroundbreaking\b')
def _base(word):
 if getLemma is None:return None
 try:
  forms=getLemma(word,upos='VERB') or ()
  return str(forms[0]).lower() if forms else None
 except Exception:return None
def defects(text):
 issues=[]
 for match in _MODAL.finditer(text):
  word=match.group(2); base=_base(word)
  # Only reject when verified non-base inflection, avoiding "will discuss" false positives.
  if base is not None and base!=word.lower() and word.lower() not in {'been','being'}:
   issues.append('modal_requires_base_verb')
 for match in _HELP.finditer(text):
  verb=match.group(4); base=_base(verb)
  # 'help the team finish' is legal, 'help the team finishes' is not.
  if base is not None and base!=verb.lower() and verb.lower().endswith(('s','es')):
   issues.append('help_object_requires_base_verb')
 if re.search(r'\borganizations\s+that\s+(?:embraces|adopts)\b',text,re.I):issues.append('plural_subject_agreement')
 if re.search(r'\btransformation\s+power\s+of\b',text,re.I):issues.append('incorrect_word_form')
 return list(dict.fromkeys(issues))
def style_cost(text):
 hits=sum(len(re.findall(p,text,re.I)) for p in _BAD_STYLE)
 # Long, dense sentences are a preference penalty, not a hard rejection.
 sentences=re.split(r'(?<=[.!?])\s+(?=[A-Z])',text)
 length=sum(max(0,len(re.findall(r"\b\w+\b",s))-32) for s in sentences)
 return 7*hits+.12*length
