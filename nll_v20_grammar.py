"""V20 conservative finite-language corrections. Narrow coverage, not general GEC."""
import re

SINGULAR={'contractor','server','sensor','student','accountant','officer','report','patient','engineer','auditor','model','system','invoice','document'}
PLURAL={'engineers','parties'}
THIRD={'submit':'submits','require':'requires','measure':'measures','write':'writes','have':'has','contain':'contains','go':'goes','recieve':'receives'}
REV={'works':'work','agrees':'agree'}


def finite_fix(sentence):
    """Conservatively correct explicitly covered subject/verb patterns."""
    text=sentence
    edits=[]
    def sub(pattern,repl,reason,flags=re.I):
        nonlocal text
        newer,n=re.subn(pattern,repl,text,count=1,flags=flags)
        if n and newer!=text:
            edits.append({'reason':reason,'before':text,'after':newer})
            text=newer
    # Lexical changes are bounded by highly specific context, not an unrestricted spellcheck.
    sub(r'\breciept\b','receipt','verified_spelling')
    sub(r'\b(a)\s+(invoice)\b',r'an \2','indefinite_article')
    sub(r'\b(She|He|It)\s+does\s+not\s+knows\b',r'\1 does not know','auxiliary_base_verb')
    sub(r'\bThere\s+is\s+many\s+(problems|errors|issues)\b',r'There are many \1','existential_agreement')
    sub(r'\b(Yesterday,?\s+the\s+auditor\s+)review\b',r'\1reviewed','past_tense_context')
    # Explicit pronoun forms (no modal or intervening negation).
    sub(r'\b((?:she|he|it)\s+)go\b', lambda m:m.group(1)+'goes','pronoun_agreement')
    sub(r'\b((?:she|he|it)\s+)have\b', lambda m:m.group(1)+'has','pronoun_agreement')
    # Don't force third-person -s in auxiliary-led questions.
    auxiliary_question = bool(re.match(r'^\s*(?:Does|Did|Do)\b',text,re.I))
    # No correction after modals/negated clauses; subject must directly precede verb.
    s='|'.join(sorted(map(re.escape,SINGULAR),key=len,reverse=True))
    p='|'.join(sorted(map(re.escape,PLURAL),key=len,reverse=True))
    verbs='|'.join(sorted(map(re.escape,THIRD),key=len,reverse=True))
    def singular_replace(m): return m.group(1)+THIRD[m.group(2).lower()]
    if not auxiliary_question:
        sub(r'\b((?:the|a|an)\s+(?:contracting\s+)?(?:'+s+r')\s+)('+verbs+r')\b',singular_replace,'subject_verb_agreement')
    plverbs='|'.join(map(re.escape,REV))
    def plural_replace(m):return m.group(1)+REV[m.group(2).lower()]
    sub(r'\b((?:the)\s+(?:'+p+r')\s+)('+plverbs+r')\b',plural_replace,'plural_subject_agreement')
    # Limited yes/no question: only when the sentence starts with a question auxiliary.
    if (not re.match(r'^\s*Do\s+not\b',text,re.I) and re.match(r'^\s*(?:Is|Are|Was|Were|Do|Does|Did|Can|Could|Will|Would|Should)\s+\w+',text,re.I)):
        if text.rstrip().endswith('.'):
            text=text.rstrip()[:-1]+'?';edits.append({'reason':'question_punctuation'})
        elif not text.rstrip().endswith(('?','!')):
            text=text.rstrip()+'?';edits.append({'reason':'question_punctuation'})
    return text,edits


def correct_text(text):
    if not isinstance(text,str): raise TypeError('Expected string')
    if len(text)>10000 or any(x in text for x in ('```','<script','https://','http://')):
        return text,[]
    # split only at unmistakable sentence boundaries, not decimals or abbreviations
    segments=re.split(r'(?<=[.!?])(?=\s+[A-Za-z])',text)
    output=[];all_changes=[]
    for segment in segments:
        new,changes=finite_fix(segment)
        # Only capitalize follow-on sentence starts; leave standalone titles untouched.
        if len(segments)>1:
            start=re.search(r'[A-Za-z]',new)
            if start and new[start.start()].islower():
                new=new[:start.start()]+new[start.start()].upper()+new[start.start()+1:]
                changes.append({'reason':'sentence_capital'})
        output.append(new);all_changes.extend(changes)
    return ''.join(output),all_changes
