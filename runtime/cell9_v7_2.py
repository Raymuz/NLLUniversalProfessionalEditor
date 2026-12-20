#@title 9. PROFESSIONAL GRADIO UI v6 — BLUE HEADER + FLAGGED WRITING-PATTERN REVIEW
# Complete replacement for Cell 9.
# Compatible with Cell 5 v4.1, Cell 5A v3.4, Cell 6 v5.1,
# Cell 7 v4, Cell 7A v2, Cell 7B v3, Cell 8 v4, and Cell 8A v2.

import json
import html
import re
import tempfile
import time
import uuid
from collections import Counter
from pathlib import Path
from dataclasses import asdict, is_dataclass

import pandas as pd
import gradio as gr


# =====================================================================
# 1. PREFLIGHT
# =====================================================================

EXPECTED_RULE_COUNT = 42

_REQUIRED_CELL9 = [
    "ENGINE", "Engine", "Analyzer", "Generator", "Validator", "Ranker",
    "RULES", "PROFILES", "realization_issues",
]

_missing_cell9 = [name for name in _REQUIRED_CELL9 if name not in globals()]
if _missing_cell9:
    raise RuntimeError(
        "Cell 9 cannot run. Missing: " + ", ".join(_missing_cell9)
        + ". Run Cells 1–8A in order first."
    )

if len(RULES) != EXPECTED_RULE_COUNT:
    raise RuntimeError(
        f"Cell 9 expected {EXPECTED_RULE_COUNT} registered transformation "
        f"rules, but found {len(RULES)}. Rerun Cells 5, 5A, 6, 7, 7A, "
        "and 7B in order."
    )

MUST_PARAPHRASE_ACTIVE = (
    getattr(Engine.one, "__name__", "") == "_one_with_must_paraphrase_v3"
)

if not MUST_PARAPHRASE_ACTIVE:
    raise RuntimeError(
        "Cell 9 requires the Cell 7B v3 must-paraphrase orchestrator. "
        "Run Cell 7B v3 before Cell 9."
    )

if not isinstance(globals().get("MUST_PARAPHRASE_RUNTIME"), dict):
    raise RuntimeError("Cell 9 v6 requires MUST_PARAPHRASE_RUNTIME from Cell 7B v3.")
if MUST_PARAPHRASE_RUNTIME.get("rule_count") != 42:
    raise RuntimeError("Cell 9 v6 detected a stale must-paraphrase runtime marker.")


# =====================================================================
# 2. DETERMINISTIC SETTINGS
# =====================================================================

def _set_cfg_flag(name, value):
    if "CFG" in globals():
        try:
            setattr(CFG, name, bool(value))
        except Exception:
            pass


def _apply_ui_settings(use_stanza, use_language_tool):
    # No generative/model-assisted candidate production in this UI.
    _set_cfg_flag("mlm", False)
    _set_cfg_flag("sts", False)
    _set_cfg_flag("nli", False)
    _set_cfg_flag("online", False)

    # Optional read-only analysis resources.
    _set_cfg_flag("stanza", use_stanza)
    _set_cfg_flag("lt", use_language_tool)


# =====================================================================
# 3. GENERAL HELPERS
# =====================================================================

def _json_safe(value):
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if is_dataclass(value):
        return _json_safe(asdict(value))
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if hasattr(value, "tolist"):
        try:
            return _json_safe(value.tolist())
        except Exception:
            pass
    if hasattr(value, "item"):
        try:
            return _json_safe(value.item())
        except Exception:
            pass
    if hasattr(value, "__dict__"):
        try:
            return _json_safe(vars(value))
        except Exception:
            pass
    return str(value)


def _file_path(uploaded_file):
    if uploaded_file is None:
        return None
    if isinstance(uploaded_file, str):
        return uploaded_file
    return getattr(uploaded_file, "name", None) or str(uploaded_file)


def _read_input_text(typed_text, uploaded_file):
    typed_text = str(typed_text or "")
    if typed_text.strip():
        return typed_text.strip(), "typed_text"

    path_value = _file_path(uploaded_file)
    if not path_value:
        raise gr.Error("Enter text or upload a TXT, DOCX, or text-based PDF.")

    path = Path(path_value)
    if not path.exists():
        raise gr.Error("The uploaded file could not be found.")

    suffix = path.suffix.lower()
    if suffix == ".txt":
        return path.read_text(encoding="utf-8", errors="replace").strip(), path.name

    if suffix == ".docx":
        from docx import Document
        document = Document(str(path))
        text = "\n\n".join(p.text for p in document.paragraphs).strip()
        return text, path.name

    if suffix == ".pdf":
        try:
            import fitz
        except Exception as exc:
            raise gr.Error("PyMuPDF is unavailable: " + str(exc))
        pdf = fitz.open(str(path))
        try:
            text = "\n\n".join(page.get_text("text") for page in pdf).strip()
        finally:
            pdf.close()
        if not text:
            raise gr.Error(
                "The PDF contains no extractable text. Scanned PDFs require OCR."
            )
        return text, path.name

    raise gr.Error("Unsupported file type. Use TXT, DOCX, or text-based PDF.")


def _trace(item):
    value = getattr(item, "diagnostics", None)
    if value is None:
        value = getattr(item, "trace", None)
    return dict(value or {})


def _checks(item):
    return dict(getattr(item, "checks", None) or {})


def _changed(item):
    return str(getattr(item, "original", "")) != str(getattr(item, "revised", ""))


# =====================================================================
# WRITING-PATTERN FLAGGING / HIGHLIGHTING
# =====================================================================
# IMPORTANT: These flags describe observable writing patterns only. They are
# not an authorship detector and must never be presented as proof that a human
# or an LLM produced the text.

_PATTERN_FAMILY_LABELS = {
    "LONG_MULTI_CLAUSE": "Long / multi-clause construction",
    "NOMINALIZATION": "Nominalized construction",
    "DISCOURSE_FRONTING": "Formulaic discourse transition",
    "EVIDENTIAL_COMPLEMENT": "Evidential framing",
    "CONTENT_COMPLEMENT": "Content-complement framing",
    "GERUND_SUBJECT": "Gerund-led sentence opening",
    "PARTICIPIAL_POSTMODIFIER": "Participial postmodifier",
    "REDUCED_RELATIVE_OR_NP_MODIFIER": "Dense reduced modifier",
    "COORDINATED_OBJECTS_OR_ENUMERATION": "List-dense coordination",
    "ENUMERATION": "Enumeration / parallel listing",
    "COORDINATED_PREDICATES": "Coordinated predicates",
    "COPULAR_ACTION_FRAME": "Copular action frame",
    "FRONTED_ADJUNCT": "Fronted adjunct",
    "PURPOSE_INFINITIVE_FRONTING": "Fronted purpose construction",
}


def _pattern_flags_for_item(item):
    """Return neutral observable-pattern flags for one source sentence."""
    flags = []
    seen = set()
    families = list(getattr(item, "families", []) or [])
    text = str(getattr(item, "original", "") or "")

    for family in families:
        label = _PATTERN_FAMILY_LABELS.get(family)
        if label and label not in seen:
            seen.add(label)
            flags.append(label)

    words = re.findall(r"[^\W\d_]+(?:[-’'][^\W\d_]+)*", text, flags=re.UNICODE)
    if len(words) >= 32 and "Long sentence" not in seen:
        flags.append("Long sentence")
        seen.add("Long sentence")
    if text.count(",") >= 4 and "High comma density" not in seen:
        flags.append("High comma density")
        seen.add("High comma density")
    return flags


def _flagged_source_html(result):
    """Underline source sentences containing observable flagged patterns."""
    sentences = list(getattr(result, "sentences", []) or [])
    if not sentences:
        return '<div class="nll-flag-empty">No sentence-level review is available.</div>'

    blocks = []
    flagged = 0
    for number, item in enumerate(sentences, 1):
        original = str(getattr(item, "original", "") or "")
        flags = _pattern_flags_for_item(item)
        escaped = html.escape(original)
        if flags:
            flagged += 1
            chips = "".join(
                f'<span class="nll-flag-chip">{html.escape(flag)}</span>'
                for flag in flags
            )
            blocks.append(
                f'<div class="nll-flag-row">'
                f'<div class="nll-flag-number">Sentence {number}</div>'
                f'<div class="nll-flag-text"><span class="nll-underlined">{escaped}</span></div>'
                f'<div class="nll-flag-chips">{chips}</div>'
                f'</div>'
            )
        else:
            blocks.append(
                f'<div class="nll-clean-row">'
                f'<div class="nll-flag-number">Sentence {number}</div>'
                f'<div class="nll-flag-text">{escaped}</div>'
                f'<div class="nll-clean-chip">No flagged structural pattern</div>'
                f'</div>'
            )

    return (
        '<div class="nll-pattern-review">'
        f'<div class="nll-pattern-summary"><strong>{flagged}</strong> of '
        f'<strong>{len(sentences)}</strong> sentences contain one or more '
        'observable writing-pattern flags.</div>'
        '<div class="nll-pattern-disclaimer">Flags identify structural or stylistic '
        'features only. They do not determine whether text was written by a person or generated by an LLM.</div>'
        + "".join(blocks)
        + '</div>'
    )

# =====================================================================
# 4. DIAGNOSTIC TABLES
# =====================================================================

def _sentence_rows(result):
    rows = []
    for number, item in enumerate(list(getattr(result, "sentences", []) or []), 1):
        trace = _trace(item)
        selected = trace.get("selected") or {}
        generated = trace.get("generated_by_lane", {}) or {}
        must = trace.get("must_paraphrase", {}) or {}
        attempts = must.get("attempts", []) or []
        rows.append({
            "Sentence": number,
            "Status": getattr(item, "status", ""),
            "Changed": _changed(item),
            "Requested mode": must.get("requested_mode", getattr(result, "mode", "")),
            "Accepted mode": must.get("accepted_mode", ""),
            "Attempts": must.get("attempt_count", len(attempts)),
            "Must-paraphrase outcome": must.get("outcome", ""),
            "Detected families": " | ".join(list(getattr(item, "families", []) or [])),
            "Observable pattern flags": " | ".join(_pattern_flags_for_item(item)),
            "Selected family": getattr(item, "family", None) or selected.get("family") or "",
            "Selected lane": selected.get("lane", ""),
            "Selected score": selected.get("score"),
            "Minimal candidates": generated.get("Minimal", 0),
            "Balanced candidates": generated.get("Balanced", 0),
            "Structural candidates": generated.get("Structural", 0),
            "Before final filter": trace.get("generated_before_final_filter"),
            "After final filter": trace.get("generated_after_final_filter"),
            "Original": getattr(item, "original", ""),
            "Revised": getattr(item, "revised", ""),
            "Reason": getattr(item, "reason", ""),
        })
    return rows


def _routing_rows(result):
    rows = []
    for number, item in enumerate(list(getattr(result, "sentences", []) or []), 1):
        trace = _trace(item)
        applicable = trace.get("applicable", {}) or {}
        generated = trace.get("generated_by_lane", {}) or {}
        rows.append({
            "Sentence": number,
            "Status": getattr(item, "status", ""),
            "Detected families": " | ".join(
                trace.get("detected_families", [])
                or list(getattr(item, "families", []) or [])
            ),
            "Minimal rules": " | ".join(applicable.get("Minimal", []) or []),
            "Balanced rules": " | ".join(applicable.get("Balanced", []) or []),
            "Structural rules": " | ".join(applicable.get("Structural", []) or []),
            "Minimal generated": generated.get("Minimal", 0),
            "Balanced generated": generated.get("Balanced", 0),
            "Structural generated": generated.get("Structural", 0),
            "Before final filter": trace.get("generated_before_final_filter"),
            "After final filter": trace.get("generated_after_final_filter"),
            "Rule errors": json.dumps(_json_safe(trace.get("rule_errors", [])), ensure_ascii=False),
            "Terminal rejections": json.dumps(_json_safe(trace.get("rejections", {})), ensure_ascii=False),
        })
    return rows


def _realization_rows(result):
    rows = []
    for sentence_number, item in enumerate(list(getattr(result, "sentences", []) or []), 1):
        for rejection_number, rejection in enumerate(
            list(_trace(item).get("realization_rejections", []) or []), 1
        ):
            rows.append({
                "Sentence": sentence_number,
                "Rejection": rejection_number,
                "Stage": rejection.get("stage", ""),
                "Lane": rejection.get("lane", ""),
                "Family/rule": rejection.get("rule", ""),
                "Issues": " | ".join(rejection.get("issues", []) or []),
                "Rejected text": rejection.get("text", ""),
            })
    if not rows:
        rows.append({
            "Sentence": 0, "Rejection": 0, "Stage": "", "Lane": "",
            "Family/rule": "", "Issues": "None", "Rejected text": "",
        })
    return rows


def _candidate_rows(result):
    rows = []
    for sentence_number, item in enumerate(list(getattr(result, "sentences", []) or []), 1):
        candidates = list(_trace(item).get("candidate_traces", []) or [])
        if not candidates:
            rows.append({
                "Sentence": sentence_number,
                "Candidate": 0,
                "Lane": "",
                "Family": "",
                "Accepted": False,
                "Score": None,
                "Change": None,
                "Failures": "",
                "Rejection reasons": "No candidate trace available",
                "Candidate text": "",
            })
            continue
        for candidate_number, candidate in enumerate(candidates, 1):
            rows.append({
                "Sentence": sentence_number,
                "Candidate": candidate_number,
                "Lane": candidate.get("lane", ""),
                "Family": candidate.get("family", ""),
                "Accepted": candidate.get("accepted", False),
                "Score": candidate.get("score"),
                "Change": candidate.get("change"),
                "Failures": " | ".join(candidate.get("failures", []) or []),
                "Rejection reasons": json.dumps(
                    _json_safe(candidate.get("rejection_reasons", [])),
                    ensure_ascii=False,
                ),
                "Candidate text": candidate.get("text", ""),
            })
    return rows


def _attempt_rows(result):
    rows = []
    for sentence_number, item in enumerate(list(getattr(result, "sentences", []) or []), 1):
        must = _trace(item).get("must_paraphrase", {}) or {}
        attempts = must.get("attempts", []) or []
        if not attempts:
            rows.append({
                "Sentence": sentence_number, "Attempt": 0, "Mode": "",
                "Status": "", "Changed": False, "Selected family": "",
                "Failures": "", "Realization issues": "",
                "Generated after filter": None, "Revised": "",
            })
            continue
        for attempt_number, attempt in enumerate(attempts, 1):
            rows.append({
                "Sentence": sentence_number,
                "Attempt": attempt_number,
                "Mode": attempt.get("attempted_mode", ""),
                "Status": attempt.get("status", ""),
                "Changed": attempt.get("changed", False),
                "Selected family": attempt.get("selected_family", ""),
                "Failures": " | ".join(attempt.get("failures", []) or []),
                "Realization issues": " | ".join(attempt.get("realization_issues", []) or []),
                "Generated after filter": attempt.get("generated_after_final_filter"),
                "Revised": attempt.get("revised", ""),
            })
    return rows


def _finding_rows(result):
    rows = []
    for finding in list(getattr(result, "findings", []) or []):
        safe = _json_safe(finding)
        rows.append(safe if isinstance(safe, dict) else {"Finding": safe})
    return rows


# =====================================================================
# 5. SUMMARY AND FULL PAYLOAD
# =====================================================================

def _summary_markdown(result):
    sentences = list(getattr(result, "sentences", []) or [])
    total = len(sentences)
    successes = sum(getattr(item, "status", "") == "SUCCESS" for item in sentences)
    changed = sum(_changed(item) for item in sentences)
    statuses = Counter(getattr(item, "status", "UNKNOWN") for item in sentences)
    attempts = sum(
        int((_trace(item).get("must_paraphrase", {}) or {}).get("attempt_count", 0) or 0)
        for item in sentences
    )
    preserved = sum(
        (_trace(item).get("must_paraphrase", {}) or {}).get("outcome")
        == "ORIGINAL_PRESERVED_AFTER_EXHAUSTIVE_SAFE_SEARCH"
        for item in sentences
    )
    flagged = sum(bool(_pattern_flags_for_item(item)) for item in sentences)
    status_text = ", ".join(f"{name}: {count}" for name, count in sorted(statuses.items()))
    warnings = list(getattr(result, "warnings", []) or [])
    warning_text = "<br>".join(html.escape(str(x)) for x in warnings) if warnings else "None"

    return f"""
### Processing summary

- **Discipline:** {getattr(result, 'discipline', '')}
- **Routing evidence:** {', '.join(map(str, getattr(result, 'evidence', []) or [])) or 'default profile'}
- **Writing Pattern Score:** {getattr(result, 'pattern_score', '')} — **{getattr(result, 'band', '')}**
- **Registered transformation rules:** {len(RULES)}
- **Must-paraphrase orchestrator:** {'Active' if MUST_PARAPHRASE_ACTIVE else 'Inactive'}
- **Sentences processed:** {total}
- **Successful selections:** {successes}
- **Changed sentences:** {changed}
- **Unchanged sentences:** {total - changed}
- **Total bounded attempts:** {attempts}
- **Preserved after exhaustive safe search:** {preserved}
- **Terminal statuses:** {status_text or 'None'}
- **Sentences with observable writing-pattern flags:** {flagged}
- **Warnings:** {warning_text}

> The Writing Pattern Score describes observable structural and stylistic characteristics only. It does not identify authorship.
"""


def _full_payload(result, source_name):
    sentences = []
    for number, item in enumerate(list(getattr(result, "sentences", []) or []), 1):
        sentences.append({
            "sentence": number,
            "status": getattr(item, "status", ""),
            "original": getattr(item, "original", ""),
            "revised": getattr(item, "revised", ""),
            "families": _json_safe(getattr(item, "families", [])),
            "observable_pattern_flags": _pattern_flags_for_item(item),
            "selected_family": getattr(item, "family", None),
            "reason": getattr(item, "reason", ""),
            "checks": _json_safe(_checks(item)),
            "trace": _json_safe(_trace(item)),
        })

    return {
        "source_name": source_name,
        "workflow": getattr(result, "workflow", ""),
        "mode": getattr(result, "mode", ""),
        "discipline": getattr(result, "discipline", ""),
        "routing_evidence": _json_safe(getattr(result, "evidence", [])),
        "writing_pattern_score": getattr(result, "pattern_score", None),
        "writing_pattern_band": getattr(result, "band", ""),
        "warnings": _json_safe(getattr(result, "warnings", [])),
        "stats": _json_safe(getattr(result, "stats", {})),
        "registered_rule_count": len(RULES),
        "must_paraphrase_active": MUST_PARAPHRASE_ACTIVE,
        "must_paraphrase_wrapper": getattr(Engine.one, "__name__", ""),
        "rewrite_configuration": {
            "deterministic_rules": True,
            "masked_language_model": False,
            "sts_model": False,
            "nli_model": False,
            "online_lexicon": False,
            "language_tool_optional": bool(getattr(globals().get("CFG", object()), "lt", False)),
        },
        "registered_rules": [
            {
                "name": registered.name,
                "lanes": sorted(registered.lanes),
                "families": sorted(registered.families),
                "priority": registered.priority,
            }
            for registered in RULES
        ],
        "sentences": sentences,
    }


# =====================================================================
# 6. REPORTS
# =====================================================================

def _write_reports(result, source_name, payload):
    folder = Path(tempfile.mkdtemp(prefix="nll_review_"))
    stem = Path(source_name or "nll_input").stem
    token = time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]

    txt_path = folder / f"{stem}_{token}_revised.txt"
    json_path = folder / f"{stem}_{token}_diagnostics.json"
    docx_path = folder / f"{stem}_{token}_review.docx"
    html_path = folder / f"{stem}_{token}_review.html"

    revised = str(getattr(result, "revised", ""))
    txt_path.write_text(revised, encoding="utf-8")
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    from docx import Document
    document = Document()
    document.add_heading("NLL Universal Professional Editor — Review", level=0)
    document.add_paragraph("Discipline: " + str(getattr(result, "discipline", "")))
    document.add_paragraph(
        "Writing Pattern Score: " + str(getattr(result, "pattern_score", ""))
        + " — " + str(getattr(result, "band", ""))
    )
    document.add_paragraph(
        "The Writing Pattern Score describes observable structural and stylistic "
        "characteristics only. It does not identify authorship."
    )
    document.add_heading("Revised text", level=1)
    for paragraph in re.split(r"\n\s*\n", revised):
        document.add_paragraph(paragraph)

    document.add_heading("Sentence review", level=1)
    for number, item in enumerate(list(getattr(result, "sentences", []) or []), 1):
        trace = _trace(item)
        document.add_heading(f"Sentence {number}: {getattr(item, 'status', '')}", level=2)
        document.add_paragraph("Original: " + str(getattr(item, "original", "")))
        document.add_paragraph("Revised: " + str(getattr(item, "revised", "")))
        document.add_paragraph("Reason: " + str(getattr(item, "reason", "")))
        document.add_paragraph(
            "Must-paraphrase: "
            + json.dumps(_json_safe(trace.get("must_paraphrase", {})), ensure_ascii=False)
        )
    document.save(str(docx_path))

    rows = _sentence_rows(result)
    body = "".join(
        "<tr>"
        f"<td>{row['Sentence']}</td>"
        f"<td>{html.escape(str(row['Status']))}</td>"
        f"<td>{html.escape(str(row['Accepted mode']))}</td>"
        f"<td>{html.escape(str(row['Detected families']))}</td>"
        f"<td>{html.escape(str(row['Original']))}</td>"
        f"<td>{html.escape(str(row['Revised']))}</td>"
        f"<td>{html.escape(str(row['Reason']))}</td>"
        "</tr>"
        for row in rows
    )
    html_path.write_text(
        f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<title>NLL Review</title><style>
body{{font-family:Arial,sans-serif;max-width:1500px;margin:30px auto;color:#172033}}
h1,h2{{color:#123b66}}table{{border-collapse:collapse;width:100%}}
th,td{{border:1px solid #cbd5e1;padding:8px;vertical-align:top;text-align:left}}
th{{background:#eaf2fb}}pre{{white-space:pre-wrap;background:#f8fafc;padding:12px}}
</style></head><body>
<h1>NLL Universal Professional Editor — Review</h1>
<p><strong>Rules:</strong> {len(RULES)} | <strong>Must paraphrase:</strong> {MUST_PARAPHRASE_ACTIVE}</p>
<h2>Revised text</h2><pre>{html.escape(revised)}</pre>
<h2>Sentence review</h2><table><thead><tr><th>#</th><th>Status</th><th>Mode</th>
<th>Families</th><th>Original</th><th>Revised</th><th>Reason</th></tr></thead>
<tbody>{body}</tbody></table>
<h2>Full diagnostics</h2><pre>{html.escape(json.dumps(payload, ensure_ascii=False, indent=2))}</pre>
</body></html>""",
        encoding="utf-8",
    )

    return [str(txt_path), str(docx_path), str(json_path), str(html_path)]


# =====================================================================
# 7. MAIN CALLBACK
# =====================================================================

def run_ui_with_full_diagnostics(
    typed_text,
    uploaded_file,
    workflow,
    mode,
    discipline,
    protected_terms,
    use_stanza,
    use_language_tool,
    progress=gr.Progress(),
):
    source_text, source_name = _read_input_text(typed_text, uploaded_file)
    if not source_text.strip():
        raise gr.Error("No readable text was provided.")

    _apply_ui_settings(use_stanza, use_language_tool)
    progress(0.02, desc="Preparing request")

    try:
        result = ENGINE.process(
            source_text, workflow, mode, discipline, protected_terms, progress
        )
    except TypeError:
        result = ENGINE.process(
            text=source_text,
            workflow=workflow,
            mode=mode,
            discipline=discipline,
            terms_text=protected_terms,
            progress=progress,
        )

    # V28.6: same finalization controller as both HTTP endpoints.
    # Finalize BEFORE reports and tables, rather than silently changing only
    # the textbox after report generation.
    from nll_v28_unified_pipeline import finalize
    _unified = finalize(source_text, getattr(result, 'revised', source_text),
                        workflow, protected_terms)
    result.revised = _unified['final_revised']
    progress(0.86, desc="Building diagnostics")
    payload = _full_payload(result, source_name)
    payload['v28_unified'] = {k:_unified[k] for k in ('validation','proofreading_applied')}
    payload['final_revised'] = _unified['final_revised']
    files = _write_reports(result, source_name, payload)
    progress(1.0, desc="Complete")

    return (
        getattr(result, "revised", source_text),
        _flagged_source_html(result),
        _summary_markdown(result),
        pd.DataFrame(_sentence_rows(result)),
        pd.DataFrame(_routing_rows(result)),
        pd.DataFrame(_attempt_rows(result)),
        pd.DataFrame(_realization_rows(result)),
        pd.DataFrame(_candidate_rows(result)),
        pd.DataFrame(_finding_rows(result)),
        payload,
        files,
    )


# =====================================================================
# 8. NLL STUDIO — PROFESSIONAL WORKSPACE UI v7
# Visual/layout upgrade only. Original processing, validators and 11-output
# callback remain untouched. Launch separately after executing this cell.
# =====================================================================

CELL9_CSS = """
:root { --nll-navy:#0d2137; --nll-blue:#205c96; --nll-mint:#bdebd0;
        --nll-ink:#152c44; --nll-border:#dbe5ed; --nll-soft:#f3f7fa; }
.gradio-container {max-width: 1720px !important; margin:auto !important;
    background:var(--nll-soft) !important; font-family:Inter,'Segoe UI',Arial,sans-serif !important;}
#nll-shell {background:#10283f; border-radius:20px; padding:25px 30px;
    color:#e4f4ff; box-shadow:0 12px 34px rgba(12,37,66,.14); margin-bottom:14px;
    position:relative; overflow:hidden;}
#nll-shell:after {content:'';width:260px;height:260px;border-radius:50%;
    border:60px solid rgba(180,236,209,.07);position:absolute;right:-115px;top:-150px;pointer-events:none;}
#nll-shell .nll-eyebrow {font-size:11px;letter-spacing:2.3px;font-weight:800;
    color:#b5e9ce;text-transform:uppercase;margin-bottom:13px;}
#nll-shell .nll-headline {font-size:clamp(26px,3vw,40px);font-weight:800;
    line-height:1.13;color:#fff;letter-spacing:-.9px;margin-bottom:10px;}
#nll-shell .nll-headline em {font-style:normal;color:#bdebd0;}
#nll-shell .nll-sub {max-width:840px;color:#cfdeea;font-size:14px;line-height:1.7;}
#nll-shell .nll-brand {display:flex;align-items:center;gap:12px;margin-bottom:25px;}
#nll-shell .nll-logo {display:grid;place-items:center;background:#bdebd0;color:#122d42;
    border-radius:12px;width:40px;height:40px;font-size:23px;font-weight:900;}
#nll-shell .nll-brand-title {font-size:14px;color:#fff;font-weight:800;}
#nll-shell .nll-brand-sub {color:#b9ccdc;font-size:10px;letter-spacing:1.3px;}
.nll-statusbar {display:flex;flex-wrap:wrap;gap:9px;padding:5px 1px 15px;}
.nll-pill {display:inline-flex;align-items:center;gap:7px;padding:7px 12px;
    background:#e8f5ee;border:1px solid #c5e7d1;border-radius:999px;
    color:#275744;font-size:12px;font-weight:700;}
.nll-pill.neutral {background:#edf3f9;border-color:#d9e5f0;color:#48647c;}
.nll-panel {border:1px solid var(--nll-border);border-radius:17px;padding:17px;
    background:#fff;box-shadow:0 5px 20px rgba(16,50,78,.055);}
.nll-panel h2, .nll-panel h3 {color:var(--nll-ink) !important;letter-spacing:-.35px;}
.nll-section-title {margin:0 0 4px;font-size:17px;font-weight:800;color:#173550;}
.nll-section-kicker {font-size:11px;color:#657f92;letter-spacing:1.2px;font-weight:800;
    text-transform:uppercase;margin:0 0 8px;}
#nll-run {background:#215c8f !important;border:1px solid #215c8f !important;
    box-shadow:0 5px 13px rgba(33,92,143,.2);font-weight:800 !important;}
#nll-reset {border-radius:12px !important;}
#nll-source textarea, #nll-revised textarea {line-height:1.8 !important;font-size:14px !important;}
.nll-instruction {border-left:3px solid #64a58d;background:#eef7f3;border-radius:8px;
    padding:11px 13px;font-size:12px;color:#365a51;line-height:1.65;}
.nll-footnote {font-size:12px;color:#63798e;line-height:1.6;}
.nll-pattern-review {border:1px solid #dce7ee;border-radius:13px;padding:12px;background:#fff;}
.nll-pattern-summary {color:#1d445f;font-size:14px;margin-bottom:8px;}
.nll-pattern-disclaimer {background:#edf4fa;border-left:3px solid #3b7aa5;color:#405970;
    border-radius:6px;padding:8px 11px;margin-bottom:10px;font-size:12px;}
.nll-flag-row,.nll-clean-row {padding:12px;margin:8px 0;border-radius:10px;}
.nll-flag-row {background:#fff9ed;border:1px solid #f0dbad;}
.nll-clean-row {background:#f7fafc;border:1px solid #e4eaf0;}
.nll-flag-number {font-size:11px;color:#587286;font-weight:800;text-transform:uppercase;margin-bottom:6px;}
.nll-flag-text {line-height:1.8;color:#1e3549;}
.nll-underlined {text-decoration:underline 3px #dc9d34;text-underline-offset:5px;}
.nll-flag-chips {margin-top:9px;display:flex;gap:5px;flex-wrap:wrap;}
.nll-flag-chip {padding:4px 9px;border-radius:999px;background:#f9e9c4;color:#81550e;font-size:11px;font-weight:700;}
.nll-clean-chip {font-size:11px;margin-top:6px;color:#658176;}
footer {display:none !important;}
@media(max-width:760px){#nll-shell{padding:20px 17px;border-radius:12px;}
    .nll-panel{padding:10px;border-radius:12px;}#nll-shell .nll-brand{margin-bottom:17px;}}
"""

# Avoid global mutations / reinitialization of the existing NLP engine.
# Existing NLL_APP can be closed only if a previous UI server is running.
if "NLL_APP" in globals():
    try:
        if getattr(NLL_APP, "is_running", False):
            NLL_APP.close()
    except Exception:
        pass

def _nll_v6_finalize_english(draft, enabled, workflow):
    # Original eleven NLL callback outputs stay untouched; only textbox updated.
    if not enabled or workflow == 'Scan Only' or not isinstance(draft, str) or not draft.strip():
        return draft, 'Final proofreading skipped; original output retained.'
    if len(draft) > 12000:
        return draft, 'Proofreading skipped: text exceeds 12,000 characters.'
    try:
        from nll_english_addon import process
        result = process(draft)
        revised = result.get('corrected')
        if not isinstance(revised, str):
            return draft, 'Invalid model output; original revised text retained.'
        return revised, 'Final proofreading completed. Main revised text is corrected; existing downloadable reports may still contain pre-proofreading content.'
    except Exception:
        import logging
        logging.exception('Optional final proofreading failed')
        return draft, 'Proofreading unavailable; original revised text retained.'


with gr.Blocks(title="NLL Universal Professional Editor") as NLL_APP:
    gr.HTML("""
    <section id="nll-shell">
      <div class="nll-brand"><div class="nll-logo">N.</div>
        <div><div class="nll-brand-title">NLL Universal Professional Editor</div>
        <div class="nll-brand-sub">NON-GENERATIVE WRITING WORKSPACE</div></div></div>
      <div class="nll-eyebrow">PRECISION EDITING · EXPLAINABLE REVIEW</div>
      <div class="nll-headline">Make every sentence <em>count.</em></div>
      <div class="nll-sub">A focused professional writing studio for academic,
      technical, policy and business text. Review changes, examine candidate decisions,
      and preserve critical meaning and terminology.</div>
    </section>""")
    gr.HTML(
        '<div class="nll-statusbar">'
        f'<span class="nll-pill">● Engine loaded · {len(RULES)} rules</span>'
        '<span class="nll-pill">● Must-paraphrase orchestration loaded</span>'
        '<span class="nll-pill neutral">Deterministic editing</span>'
        '<span class="nll-pill neutral">Review-first safeguards</span>'
        '</div>'
    )

    # Shared application workspace navigation.
    gr.HTML('<nav aria-label="Application workspaces" style="display:flex;flex-wrap:wrap;gap:10px;margin:12px 0 18px 0;"><a href="/" aria-current="page" style="display:inline-block;padding:11px 18px;border-radius:10px;background:#173B63;color:#ffffff;text-decoration:none;font-weight:700;">NLL Editor</a><a href="/raymuz/" style="display:inline-block;padding:11px 18px;border-radius:10px;background:#ffffff;border:1px solid #b8cad9;color:#173B63;text-decoration:none;font-weight:700;">Raymuz Academic Studio</a></nav>')
    with gr.Tabs():
      with gr.Tab("Writing studio"):
        with gr.Row(equal_height=False):
          with gr.Column(scale=5, min_width=340, elem_classes="nll-panel"):
            gr.HTML('<div class="nll-section-kicker">01 / Compose</div><div class="nll-section-title">Source document</div>')
            input_text = gr.Textbox(label="Original text", lines=16, elem_id="nll-source",
                placeholder="Paste your paragraph, report, proposal or research excerpt…")
            input_file = gr.File(label="Or upload a document", file_types=[".txt", ".docx", ".pdf"], type="filepath")
            gr.Markdown("#### Editing controls")
            workflow_control = gr.Radio(
                choices=["Scan Only", "Scan & Neutralize", "Edit / Paraphrase Only"],
                value="Edit / Paraphrase Only", label="Workflow")
            mode_control = gr.Radio(choices=["Minimal", "Balanced", "Structural"],
                value="Balanced", label="Revision strength")
            discipline_control = gr.Dropdown(
                choices=["Auto Detect"] + list(PROFILES.keys()), value="Auto Detect", label="Discipline")
            protected_terms_control = gr.Textbox(label="Protected terms", lines=2,
                placeholder="AE/DAE, Windows PE, Android APK, Attack Success Rate (ASR)…")
            with gr.Accordion("Optional analysis resources", open=False):
                stanza_control = gr.Checkbox(
                    value=bool(getattr(globals().get("CFG", object()), "stanza", False)),
                    label="Stanza parsing support")
                language_tool_control = gr.Checkbox(
                    value=bool(getattr(globals().get("CFG", object()), "lt", False)),
                    label="Local LanguageTool comparison")
            with gr.Row():
                analyze_button = gr.Button("Analyze & revise", variant="primary", size="lg", elem_id="nll-run")
                sample_button = gr.Button("Load example", variant="secondary", elem_id="nll-example")
                reset_button = gr.Button("Clear workspace", variant="secondary", elem_id="nll-reset")
            gr.HTML('<div class="nll-instruction">Your requested mode is attempted first. If no safe candidate is selected, the existing bounded retry mechanism may try other modes. The source is preserved when no safe revision is available.</div>')

          with gr.Column(scale=6, min_width=360, elem_classes="nll-panel"):
            gr.HTML('<div class="nll-section-kicker">02 / Refine</div><div class="nll-section-title">Edited document</div>')
            revised_output = gr.Textbox(label="Revised text", lines=16, elem_id="nll-revised", buttons=["copy"])
            with gr.Tabs():
              with gr.Tab("Processing summary"):
                summary_output = gr.Markdown(value="Run an analysis to view the summary and safety decisions.")
              with gr.Tab("Source highlights"):
                flagged_source_output = gr.HTML(value="<div class='nll-pattern-review'>Observable structural/style highlights will appear here after analysis.</div>")
            gr.HTML('<div class="nll-footnote">Style flags describe observable writing patterns. They cannot reliably determine whether a person or AI wrote a passage.</div>')

      with gr.Tab("Sentence review"):
        gr.Markdown("### Side-by-side revision audit")
        gr.Markdown("Inspect every sentence, accepted transformation, and reason a sentence was retained.")
        sentence_table = gr.Dataframe(label="Sentence comparisons", interactive=False, wrap=True)
        gr.Markdown("### Writing-pattern findings")
        findings_table = gr.Dataframe(label="Observable writing patterns", interactive=False, wrap=True)

      with gr.Tab("Engine diagnostics"):
        gr.Markdown("### Transparent candidate decisions")
        gr.Markdown("Advanced technical review of routing, retry attempts and validation rejections.")
        with gr.Tabs():
          with gr.Tab("Routing"):
            routing_table = gr.Dataframe(label="Detected families and applicable rules", interactive=False, wrap=True)
          with gr.Tab("Must-paraphrase"):
            attempt_table = gr.Dataframe(label="Mode attempts and outcomes", interactive=False, wrap=True)
          with gr.Tab("Realization gate"):
            realization_table = gr.Dataframe(label="Grammatical realization rejections", interactive=False, wrap=True)
          with gr.Tab("Candidates"):
            candidate_table = gr.Dataframe(label="Candidate validations and scores", interactive=False, wrap=True)
          with gr.Tab("Raw audit"):
            diagnostic_json = gr.JSON(label="Full diagnostic payload")

      with gr.Tab("Export & guidance"):
        gr.Markdown("### Your revision, ready to review")
        gr.Markdown("After processing, download the revised text, Word review, HTML report, or complete JSON audit.")
        download_output = gr.File(label="Available report files", file_count="multiple")
        gr.Markdown("### How to use NLL")
        gr.Markdown("**Scan Only** identifies observable writing patterns without editing. **Scan & Neutralize** targets findings with safe changes. **Edit / Paraphrase Only** attempts independent grammatical restructuring, subject to scientific and terminology safeguards. **Minimal**, **Balanced** and **Structural** control the preferred revision strength; accepted changes depend on validation.")
        gr.Markdown("**File support:** TXT, DOCX and text-based PDF. Scanned PDFs require OCR. Downloads are generated per request in temporary storage. Academic authorship cannot be inferred from style scores.")

    # PRESERVED: original 8-input / 11-output API, no engine rewrite.
    inputs = [input_text, input_file, workflow_control, mode_control,
        discipline_control, protected_terms_control,
        stanza_control, language_tool_control]
    outputs = [revised_output, flagged_source_output, summary_output,
        sentence_table, routing_table, attempt_table, realization_table,
        candidate_table, findings_table, diagnostic_json, download_output]
    # V6 opt-in post-processing, chained to the existing NLL callback.
    final_english = gr.Checkbox(label='English proofreading integrated into every rewrite', value=True, interactive=False)
    final_english_status = gr.Markdown('Automatic proofreading and validation enabled for rewrites. Scan Only remains unchanged.')
    original_event = analyze_button.click(
        fn=run_ui_with_full_diagnostics,
        inputs=inputs, outputs=outputs,
        show_progress="full", concurrency_limit=1)
    # One shared finalization runs inside run_ui_with_full_diagnostics.

    # All actions are genuine Gradio events. No demonstration-only handlers.
    # Load example never invokes the engine; the Analyze button does.
    _NLL_EXAMPLE = (
        "Android features differ fundamentally from Windows PE representations. "
        "Many Android indicators are binary or discrete, meaning adversarial "
        "perturbations must preserve feature semantics and valid ranges."
    )

    def _nll_load_example():
        return _NLL_EXAMPLE, None, "Edit / Paraphrase Only", "Balanced", "Auto Detect", ""

    sample_button.click(
        fn=_nll_load_example,
        inputs=[],
        outputs=[input_text, input_file, workflow_control, mode_control,
                 discipline_control, protected_terms_control],
        concurrency_limit=1, show_progress="hidden")

    # Reset ALL customer-visible inputs, controls and eleven outputs.
    # Does not clear shared engine state or other users' sessions.
    def _nll_clear_workspace():
        empty_outputs = (
            "", "<div class='nll-pattern-review'>Workspace cleared.</div>",
            "Workspace cleared.", pd.DataFrame(), pd.DataFrame(), pd.DataFrame(),
            pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), {}, []
        )
        return (
            "", None, "Edit / Paraphrase Only", "Balanced", "Auto Detect", "",
            False, False, *empty_outputs
        )

    reset_button.click(
        fn=_nll_clear_workspace,
        inputs=[],
        outputs=[*inputs, *outputs],
        concurrency_limit=1, show_progress="hidden")

NLL_APP.queue(default_concurrency_limit=1, max_size=8)
print("[READY] NLL Studio UI v7.2 / Gradio 6 constructed")
print("[WIRED] Analyze, Load example, Clear workspace, Copy revised, report downloads, native tabs and controls")
print("[PRESERVED] Engine, rules, validator, analysis function, 8 inputs / 11 outputs")
print("[RULES]", len(RULES), "[MUST PARAPHRASE]", MUST_PARAPHRASE_ACTIVE)
print("[NEXT] Run the existing launch cell separately; don't launch the old Cell 9 UI.")
