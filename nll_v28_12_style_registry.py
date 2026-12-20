"""Auditable, non-generative contextual style registry.
This measures formulaic language patterns, not authorship or AI provenance.
Entries are candidate suggestions, NOT unconditional global substitutions.
"""
import re
from dataclasses import dataclass
from typing import Optional

@dataclass(frozen=True)
class StyleEntry:
    key:str
    pattern:str
    replacement:str
    category:str
    domain:str='general'
    priority:int=1
    note:str=''

# Complete grammatical spans are safer than isolated word swaps.
ENTRIES=(
 StyleEntry('business_environment',r"\bIn today's increasingly dynamic and rapidly evolving business environment\b","In today's changing business environment",'inflated_opening'),
 StyleEntry('technology_search',r"\bcontinuously seeking innovative ways to leverage\b","looking for ways to use",'corporate_formula'),
 StyleEntry('technology_search2',r"\bseeking innovative ways to leverage\b","looking for ways to use",'corporate_formula'),
 StyleEntry('cutting_edge',r'\bcutting-edge technologies\b','modern technology','hype'),
 StyleEntry('growth_excellence',r'\bunlock (?:new|unprecedented) opportunities for sustainable growth and operational excellence\b','support long-term growth and improve operations','corporate_formula'),
 StyleEntry('complex_process',r'\bseamlessly (?:streamline complex workflows|simplify complex processes)\b','simplify complicated tasks','corporate_formula'),
 StyleEntry('productivity',r'\benhance organizational productivity\b','improve productivity','corporate_formula'),
 StyleEntry('continuous_improvement',r'\bfoster a culture of continuous improvement\b','encourage ongoing improvements','corporate_formula'),
 StyleEntry('ai_strategy',r'\bharnessing the transformative power of artificial intelligence and implementing robust, data-driven strategies\b','using artificial intelligence and data to guide decisions','corporate_formula'),
 StyleEntry('automation_catalyst',r'\bthe strategic integration of intelligent automation solutions serves as a critical catalyst for\b','automation helps with','corporate_formula'),
 StyleEntry('resource_allocation',r'\boptimizing resource allocation\b','managing resources','corporate_formula'),
 StyleEntry('informed_decisions',r'\bfacilitating informed decision-making\b','making informed decisions','corporate_formula'),
 StyleEntry('competitive_advantage',r'\bdriving long-term competitive advantage\b','remaining competitive over time','corporate_formula'),
 StyleEntry('tech_advancement',r'\borganizations that embrace these groundbreaking technological advancements are uniquely positioned to\b','organizations that adopt these technologies are better prepared to','corporate_formula'),
 StyleEntry('emerging_challenges',r'\bnavigate emerging challenges\b','handle new challenges','corporate_formula'),
 StyleEntry('operational_efficiency',r'\bmaximize operational efficiency\b','work more efficiently','corporate_formula'),
 StyleEntry('overarching_goals',r'\bachieve their overarching strategic objectives\b','achieve their goals','corporate_formula'),
 StyleEntry('global_marketplace',r'\bin an increasingly interconnected global marketplace\b','in a connected global market','corporate_formula'),
 StyleEntry('teamwork',r'\bseeks to leverage innovative approaches to facilitate seamless collaboration and optimize overall efficiency\b','is looking for practical ways to improve teamwork and efficiency','corporate_formula'),
 StyleEntry('operational_requirements',r'\bIn an era characterized by increasingly complex operational requirements\b','As operational requirements become more complex','inflated_opening'),
 StyleEntry('cyber_capabilities',r'\bproactively harness modern cybersecurity capabilities\b','use modern cybersecurity tools','corporate_formula','cybersecurity'),
 StyleEntry('security_posture',r'\benhance their overall security posture\b','improve their security','corporate_formula','cybersecurity'),
 StyleEntry('acquisition_outcomes',r'\bIn order to facilitate robust acquisition outcomes\b','To support acquisition objectives','corporate_formula','contracting'),
 StyleEntry('acquisition_framework',r'\bleverage a comprehensive evaluation framework\b','use a comprehensive evaluation framework','corporate_formula','contracting'),
)
PATTERNS=[(entry,re.compile(entry.pattern,re.I)) for entry in ENTRIES]

def inspect(text:str,domain:str='general'):
    """List formulaic-language signals. No AI-authorship assertion."""
    findings=[]
    for entry,pattern in PATTERNS:
        if entry.domain not in ('general',domain):continue
        for hit in pattern.finditer(text):
            findings.append({'id':entry.key,'category':entry.category,'span':[hit.start(),hit.end()], 'original':hit.group(0),'suggested':entry.replacement})
    return sorted(findings,key=lambda x:x['span'][0])

def suggest(text:str,domain:str='general'):
    """Rewrite only complete licensed phrases; preserve all unmatched material."""
    result=text;applied=[]
    for entry,pattern in PATTERNS:
        if entry.domain not in ('general',domain):continue
        def _replace(m):
            replacement=entry.replacement
            if m.group(0)[0].islower():replacement=replacement[0].lower()+replacement[1:]
            applied.append(entry.key)
            return replacement
        result=pattern.sub(_replace,result)
    return result,applied
