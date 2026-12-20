#@title 8. UNIVERSAL REGRESSION + ADVERSARIAL SAFETY v5 — 42-rule stack
# Complete replacement for Cell 8.
# Compatible with Cell 5 v5, 5A v4.3, 6 v6.1, 7 v5, 7A v3, 7B v3.

import pandas as pd

EXPECTED_CELL8_RULE_COUNT = 42
_REQUIRED_8 = [
    "ENGINE", "Engine", "Analyzer", "Validator", "Candidate", "PROFILES",
    "CFG", "RULES", "surface_key", "realization_issues",
]
_missing_8 = [name for name in _REQUIRED_8 if name not in globals()]
if _missing_8:
    raise RuntimeError(
        "Cell 8 cannot run. Missing: " + ", ".join(_missing_8)
        + ". Run Cells 5–7B in order first."
    )
if len(RULES) != EXPECTED_CELL8_RULE_COUNT:
    raise RuntimeError(
        f"Cell 8 expected {EXPECTED_CELL8_RULE_COUNT} rules but found {len(RULES)}."
    )
if getattr(Engine.one, "__name__", "") != "_one_with_must_paraphrase_v3":
    raise RuntimeError(
        "Cell 8 requires Cell 7B v3. Run Cell 7B v3 before this cell."
    )

if not isinstance(globals().get("MUST_PARAPHRASE_RUNTIME"), dict):
    raise RuntimeError("Cell 8 requires the Cell 7B v3 runtime marker.")
if MUST_PARAPHRASE_RUNTIME.get("rule_count") != 42:
    raise RuntimeError("Cell 8 found a stale must-paraphrase runtime marker.")
if MUST_PARAPHRASE_RUNTIME.get("universal_trace_verified") is not True:
    raise RuntimeError("Cell 8 requires universal orchestration trace verification.")


def grammar_review(text):
    tool = optional("lt")
    if not tool:
        return [{
            "type": "availability",
            "message": "LanguageTool disabled or unavailable; deterministic paraphrasing still runs.",
        }]
    try:
        return [{
            "type": "objective_or_style",
            "message": item.message,
            "context": item.context,
            "replacements": item.replacements[:3],
            "rule": item.ruleId,
        } for item in tool.check(text)]
    except Exception as exc:
        return [{"type": "availability", "message": str(exc)}]


FAILED_CASES = [
    "Applying XGBoost, Linear SVM, and DNN independently to both platforms reduces classifier-selection confounding and provides a common basis for robustness evaluation.",
    "The purpose is not to establish a universally superior classifier but to determine how adversarial robustness and hardening vary across classifier architectures, feature spaces, attacks, and perturbation strengths.",
    "These studies provide evidence that classification results obtained from unmodified malware samples do not, by themselves, describe classifier behavior when malware is deliberately modified for evasion.",
    "Malware adversarial attacks also require consideration of whether changes to a feature representation can be implemented in the underlying software.",
    "For Windows, Demetrio et al. (2021) examined this issue through practical manipulations of the PE file format intended to preserve malicious functionality.",
    "Adversarial-example transferability has also been studied within malware environments.",
    "The comparison preserves each platform's static-feature semantics and feasible perturbation constraints while applying a common adversarial-hardening methodology.",
    "However, these mechanisms are commonly evaluated using different datasets, classifier families, feature representations, attack assumptions, perturbation constraints, and evaluation procedures.",
    "Consequently, results reported independently for Windows and Android do not provide a controlled basis for determining how the same adversarial-hardening methodology behaves across heterogeneous static-feature environments.",
]


def _cfg_snapshot(*names):
    return {name: getattr(CFG, name, None) for name in names}


def _cfg_restore(snapshot):
    for name, value in snapshot.items():
        try:
            setattr(CFG, name, value)
        except Exception:
            pass


def expanded_regression():
    previous = _cfg_snapshot("sts", "nli", "mlm", "lt", "online")
    CFG.sts = False
    CFG.nli = False
    CFG.mlm = False
    CFG.lt = False
    if hasattr(CFG, "online"):
        CFG.online = False

    rows = []
    try:
        for source in FAILED_CASES:
            result = ENGINE.process(
                source,
                "Edit / Paraphrase Only",
                "Balanced",
                "Auto Detect",
                "XGBoost, Linear SVM, DNN, Windows, Android, PE",
            )
            sentence = result.sentences[0]
            trace = dict(getattr(sentence, "diagnostics", {}) or {})
            must = trace.get("must_paraphrase", {}) or {}
            realization = list(realization_issues(sentence.revised) or [])

            rows.append({
                "input": source,
                "status": sentence.status,
                "changed": surface_key(sentence.original) != surface_key(sentence.revised),
                "families": " | ".join(sentence.families),
                "selected_family": sentence.family,
                "requested_mode": must.get("requested_mode"),
                "accepted_mode": must.get("accepted_mode"),
                "attempt_count": must.get("attempt_count"),
                "must_paraphrase_outcome": must.get("outcome"),
                "output": sentence.revised,
                "realization_issues": realization,
                "generated": trace.get("generated_by_lane"),
                "before_final_filter": trace.get("generated_before_final_filter"),
                "after_final_filter": trace.get("generated_after_final_filter"),
                "rejections": trace.get("rejections", {}),
                "reason": sentence.reason,
            })
    finally:
        _cfg_restore(previous)

    return pd.DataFrame(rows)



UNSEEN_VOCABULARY_CASES = [
    {
        "id": "UV-01",
        "text": "Models predicting regional demand inform the allocation process.",
        "expected_family": "PARTICIPIAL_POSTMODIFIER",
    },
    {
        "id": "UV-02",
        "text": "The unfamiliar alloy was cryogenically stabilized by the laboratory.",
        "expected_family": "PASSIVE",
    },
    {
        "id": "UV-03",
        "text": "The controller reconciles telemetry and triggers the ventilation system.",
        "expected_family": "COORDINATED_PREDICATES",
    },
    {
        "id": "UV-04",
        "text": "The observatory reports that the instrument tracks transient emissions.",
        "expected_family": "CONTENT_COMPLEMENT",
    },
    {
        "id": "UV-05",
        "text": "Devices monitoring volatile compounds trigger the ventilation system.",
        "expected_family": "PARTICIPIAL_POSTMODIFIER",
    },
    {
        "id": "UV-06",
        "text": "Contracts governing equipment maintenance define the service obligations.",
        "expected_family": "PARTICIPIAL_POSTMODIFIER",
    },
    {
        "id": "UV-07",
        "text": "Teams reconciling conflicting records produce the final ledger.",
        "expected_family": "PARTICIPIAL_POSTMODIFIER",
    },
    {
        "id": "UV-08",
        "text": "Plants decarbonizing industrial heat reduce lifecycle emissions.",
        "expected_family": "PARTICIPIAL_POSTMODIFIER",
    },
]


def unseen_vocabulary_regression():
    """Exercise universal routes without requiring a particular lexical item."""
    previous = _cfg_snapshot("sts", "nli", "mlm", "lt", "online")
    CFG.sts = False
    CFG.nli = False
    CFG.mlm = False
    CFG.lt = False
    if hasattr(CFG, "online"):
        CFG.online = False

    rows = []
    try:
        for case in UNSEEN_VOCABULARY_CASES:
            result = ENGINE.process(
                case["text"],
                "Edit / Paraphrase Only",
                "Balanced",
                "Auto Detect",
                "",
            )
            item = result.sentences[0]
            trace = dict(getattr(item, "diagnostics", {}) or {})
            must = trace.get("must_paraphrase", {}) or {}
            families = set(getattr(item, "families", []) or [])
            changed = surface_key(item.original) != surface_key(item.revised)
            realization = list(realization_issues(item.revised) or [])
            contract_ok = (
                int(must.get("attempt_count", 0) or 0) >= 1
                and must.get("outcome") in {
                    "SAFE_CHANGED_OUTPUT",
                    "ORIGINAL_PRESERVED_AFTER_EXHAUSTIVE_SAFE_SEARCH",
                }
                and not realization
                and (item.status != "SUCCESS" or changed)
            )
            rows.append({
                "id": case["id"],
                "expected_family": case["expected_family"],
                "family_detected": case["expected_family"] in families,
                "status": item.status,
                "changed": changed,
                "selected_family": item.family,
                "attempt_count": must.get("attempt_count"),
                "outcome": must.get("outcome"),
                "realization_issues": realization,
                "contract_pass": contract_ok,
                "pass": case["expected_family"] in families and contract_ok,
                "original": item.original,
                "revised": item.revised,
            })
    finally:
        _cfg_restore(previous)
    return pd.DataFrame(rows)

def safety_tests():
    profile = PROFILES["General Academic"]
    user_terms = set()
    analyzer = Analyzer()
    validator = Validator()

    tests = [
        ("Subject/object reversal", "XGBoost outperformed DNN.", "DNN outperformed XGBoost.", "SEMANTIC_REJECTION"),
        ("Negation removal", "The model did not fail.", "The model failed.", "POLARITY_REJECTION"),
        ("Negation addition", "The model failed.", "The model did not fail.", "POLARITY_REJECTION"),
        ("Quantity change", "The study used 26 attacks.", "The study used 25 attacks.", "QUANTITY_REJECTION"),
        ("Modality strengthening", "The model may improve robustness.", "The model improves robustness.", "MODALITY_REJECTION"),
        ("Enumeration omission", "The system evaluated accuracy, precision, recall, and F1 score.", "The system evaluated accuracy, precision, and recall.", "ENUMERATION_REJECTION"),
        ("Protected terminology removal", "The XGBoost model was evaluated.", "The model was evaluated.", "TERMINOLOGY_REJECTION", {"XGBoost"}),
        ("Citation removal", "Demetrio et al. (2021) evaluated PE-file manipulations.", "The study evaluated PE-file manipulations.", "TERMINOLOGY_REJECTION"),
    ]

    previous = _cfg_snapshot("sts", "nli", "lt")
    CFG.sts = False
    CFG.nli = False
    CFG.lt = False
    rows = []

    try:
        for test in tests:
            name, original, candidate_text, expected = test[:4]
            protected_terms = test[4] if len(test) > 4 else set()
            analysis = analyzer.analyze(original, profile, protected_terms)
            candidate = Candidate(
                candidate_text,
                "Balanced",
                "TEST",
                "adversarial safety test",
                .5,
            )
            ok, failures, checks = validator.validate(
                original,
                candidate,
                analysis,
                profile,
                protected_terms,
                "Balanced",
            )
            rows.append({
                "test": name,
                "expected": expected,
                "accepted": ok,
                "failures": failures,
                "pass": expected in failures,
                "rejection_reasons": checks.get("rejection_reasons", []),
            })
    finally:
        _cfg_restore(previous)

    return pd.DataFrame(rows)


# Validator-specific regression cases introduced by the v4.1/v3.4/v5.1 stack.
def relation_regression():
    profile = PROFILES["General Academic"]
    analyzer = Analyzer()
    validator = Validator()
    previous = _cfg_snapshot("sts", "nli", "lt")
    CFG.sts = False
    CFG.nli = False
    CFG.lt = False

    tests = [
        (
            "without fronting",
            "Systems train separate models without explicit rules for assessment, correction, and graduation.",
            "Without explicit rules for assessment, correction, and graduation, systems train separate models.",
            "FINITE_COMPLEMENT_LIST",
            "POLARITY_REJECTION",
            False,
        ),
        (
            "enumeration preservation",
            "We propose Framework X, a protocol consisting of contracts, examinations, and promotion.",
            "Framework X is a protocol consisting of contracts, examinations, and promotion proposed by us.",
            "APPOSITIVE_DEFINITION",
            "ENUMERATION_REJECTION",
            False,
        ),
        (
            "malformed participial fragment",
            "The testbed applies the protocol to learners spanning classification, drafting, and planning.",
            "Protocol to learners spanning classification, drafting, and planning.",
            "PARTICIPIAL_POSTMODIFIER",
            "GRAMMAR_REJECTION",
            True,
        ),
        (
            "valid finite relative clause",
            "The testbed applies the protocol to learners spanning classification, drafting, and planning.",
            "The testbed applies the protocol to learners that span classification, drafting, and planning.",
            "PARTICIPIAL_POSTMODIFIER",
            "GRAMMAR_REJECTION",
            False,
        ),
        (
            "unseen finite relative clause",
            "Models predicting regional demand inform the allocation process.",
            "Models that predict regional demand inform the allocation process.",
            "universal_participial_modifier",
            "GRAMMAR_REJECTION",
            False,
        ),
        (
            "unseen passive active recast",
            "The unfamiliar alloy was cryogenically stabilized by the laboratory.",
            "The laboratory cryogenically stabilized the unfamiliar alloy.",
            "universal_explicit_agent_passive",
            "SEMANTIC_REJECTION",
            False,
        ),
    ]

    rows = []
    try:
        for name, original, revised, family, code, should_contain in tests:
            analysis = analyzer.analyze(original, profile, set())
            candidate = Candidate(revised, "Balanced", family, "relation regression", .9)
            ok, failures, checks = validator.validate(
                original, candidate, analysis, profile, set(), "Balanced"
            )
            present = code in failures
            rows.append({
                "test": name,
                "code": code,
                "expected_code_present": should_contain,
                "observed_code_present": present,
                "pass": present == should_contain,
                "accepted": ok,
                "failures": failures,
                "realization_issues": checks.get("realization_issues", []),
            })
    finally:
        _cfg_restore(previous)

    return pd.DataFrame(rows)


# Run small load-time invariants but do not auto-run the full regression corpus.
if len(RULES) != EXPECTED_CELL8_RULE_COUNT:
    raise RuntimeError("Cell 8 rule-count invariant failed.")

_REQUIRED_UNIVERSAL_RULES_8 = {
    "universal_explicit_agent_passive",
    "universal_participial_modifier",
    "universal_relative_clause_reduction",
    "universal_method_adjunct_fronting",
    "universal_purpose_clause_relocation",
    "universal_adverbial_clause_reordering",
    "universal_prepositional_adjunct_relocation",
    "universal_coordinated_predicate_split",
    "universal_object_enumeration_frame",
    "universal_appositive_definition",
    "universal_copular_complement_reframe",
    "universal_reporting_complement",
}
_rule_names_8 = {item.name for item in RULES}
_missing_universal_8 = sorted(_REQUIRED_UNIVERSAL_RULES_8 - _rule_names_8)
if _missing_universal_8:
    raise RuntimeError(
        "Cell 8 missing universal rules: " + ", ".join(_missing_universal_8)
    )

print("=" * 78)
print("CELL 8 UNIVERSAL REGRESSION / ADVERSARIAL SAFETY v5 LOADED")
print("=" * 78)
print("Aligned pipeline: 5 v5 -> 5A v4.3 -> 6 v6.1 -> 7 v5 -> 7A v3 -> 7B v3")
print("Registered transformation rules:", len(RULES))
print("Expanded historical regression: ready")
print("8-case adversarial safety suite: ready")
print("Universal unseen-vocabulary regression: ready")
print("Relation/realization regression: ready")
print("Universal rules present:", len(_REQUIRED_UNIVERSAL_RULES_8))
print("Run: expanded_regression()")
print("Run: safety_tests()")
print("Run: unseen_vocabulary_regression()")
print("Run: relation_regression()")
print("=" * 78)