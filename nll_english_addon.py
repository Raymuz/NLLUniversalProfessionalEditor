"""Additive English correction endpoints and Gradio view."""
import logging
from threading import Lock
from flask import Blueprint, jsonify, request
import gradio as gr

bp = Blueprint('nll_english', __name__, url_prefix='/english')
_lock = Lock()
_editor = None

def process(text):
    global _editor
    if _editor is None:
        with _lock:
            if _editor is None:
                from nll_finite_editor import EnglishFiniteEditor
                _editor = EnglishFiniteEditor()
    from nll_v19_quality import finish_proof_result
    from nll_agreement_guard import correct_agreement
    from nll_v24_8_linguistic import correct_text as linguistic_correct_text
    from nll_v20_grammar import correct_text
    # Apply bounded context-aware edits before the model, preserving the
    # current V19.2 agreement guard and model confidence filtering.
    # V24 grammar analyzes original text before bounded V20 grammar and DeBERTa.
    # No direct rewriting/neutralization logic or interface changes.
    linguistic_text, linguistic_changes = linguistic_correct_text(text)
    grammar_text, grammar_changes = correct_text(linguistic_text)
    grammar_changes = list(linguistic_changes or []) + list(grammar_changes or [])
    agreement_text, agreement_changes = correct_agreement(grammar_text)
    agreement_changes = grammar_changes + agreement_changes
    original_result = _editor.edit(agreement_text, threshold=0.85, max_changes=8)
    if agreement_changes:
        original_result = dict(original_result)
        original_result['changes'] = agreement_changes + list(original_result.get('changes') or [])
    return finish_proof_result(original_result, text)

@bp.get('/health')
def health():
    return jsonify(service='nll-english', loaded=_editor is not None)

@bp.post('/correct')
def correct():
    body = request.get_json(silent=True)
    if not isinstance(body, dict) or not isinstance(body.get('text'), str):
        return jsonify(error='text must be a string'), 400
    text = body['text']
    if len(text) > 12000:
        return jsonify(error='text too long'), 413
    if not text.strip():
        return jsonify(original=text, corrected=text, changes=[], skipped=[])
    try:
        return jsonify(process(text))
    except Exception:
        logging.exception('Proofreading failed')
        return jsonify(error='Proofreading unavailable', original=text, corrected=text), 503

@bp.post('/rewrite-and-correct')
def rewrite_and_correct():
    """Opt-in rewrite then proofreading; old /api/rewrite is untouched."""
    body = request.get_json(silent=True)
    if not isinstance(body, dict) or not isinstance(body.get('text'), str) or not body['text'].strip():
        return jsonify(error='nonempty text required'), 400
    if len(body['text']) > 12000:
        return jsonify(error='text too long'), 413
    workflow = body.get('workflow', 'Edit / Paraphrase Only')
    mode = body.get('mode', 'Balanced')
    discipline = body.get('discipline', 'Auto Detect')
    terms = body.get('protected_terms', '')
    if workflow not in ('Scan Only', 'Scan & Neutralize', 'Edit / Paraphrase Only') or mode not in ('Minimal', 'Balanced', 'Structural') or not isinstance(terms, str):
        return jsonify(error='invalid options'), 400
    try:
        from dataclasses import asdict, is_dataclass
        from runtime import engine as nll
        try:
            r = nll.ENGINE.process(body['text'], workflow, mode, discipline, terms, None)
        except TypeError:
            r = nll.ENGINE.process(text=body['text'], workflow=workflow, mode=mode, discipline=discipline, terms_text=terms, progress=None)
        data = asdict(r) if is_dataclass(r) else r
        revised = getattr(r, 'revised', None)
        if revised is None and isinstance(data, dict):
            revised = data.get('revised')
        if not isinstance(revised, str):
            return jsonify(error='rewrite has no revised text'), 422
        from nll_v28_unified_pipeline import finalize
        final = finalize(body['text'], revised, workflow, terms, proofreader=process)
        if isinstance(data, dict):
            data = dict(data)
            data['revised'] = final['final_revised']
        return jsonify(rewrite=data, proofreading=final['proofreading'],
                       final_revised=final['final_revised'],
                       proofreading_applied=final['proofreading_applied'],
                       validation=final['validation'])
    except Exception:
        logging.exception('Rewrite failed')
        return jsonify(error='rewrite unavailable'), 503

def create_english_ui():
    def proofread(text):
        if not text.strip():
            return text, 'Enter text first.'
        try:
            result = process(text)
            return result['corrected'], 'Applied %s edits; skipped %s. Review output.' % (len(result['changes']), len(result['skipped']))
        except Exception:
            logging.exception('Proofreading unavailable')
            return text, 'Proofreading unavailable; draft preserved.'
    with gr.Blocks(title='NLL English Proofreading') as ui:
        gr.Markdown('## Optional English proofreading — review all edits')
        draft = gr.Textbox(lines=8, label='English text or output from NLL Editor')
        go = gr.Button('Proofread English')
        result = gr.Textbox(lines=8, label='Proofread output')
        status = gr.Markdown()
        go.click(proofread, inputs=draft, outputs=[result, status])
    return ui
