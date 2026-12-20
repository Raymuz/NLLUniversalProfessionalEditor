"""NLL V7.2 production: FastAPI + Flask API + professional Gradio 6 UI."""
from pathlib import Path
import gradio as gr
from fastapi import FastAPI
from starlette.middleware.wsgi import WSGIMiddleware
from runtime import engine as nll

# Cell 9 was authored for the notebook's shared globals. Construct it in the
# SAME namespace as the original engine so callbacks receive real functions.
_ui_file = Path(__file__).resolve().parent / "runtime" / "cell9_v7_2.py"
exec(compile(_ui_file.read_text(encoding="utf-8"), str(_ui_file), "exec"), nll.__dict__)
assert len(nll.RULES) == 42
assert nll.Engine.one.__name__ == "_one_with_must_paraphrase_v3"
assert nll.MUST_PARAPHRASE_RUNTIME.get("rule_count") == 42
assert isinstance(nll.NLL_APP, gr.Blocks)

from api.flask_api import flask_app
app = FastAPI(title="NLL Universal Professional Editor V7.2")

@app.get("/health")
def health():
    import hashlib as _rh, os as _ro, shutil as _rs, subprocess as _rp
    from pathlib import Path as _Path
    _engine_path = _Path(__file__).resolve().parent / "raymuz_studio/native/raymuz/r7_g812_fidelity.py"
    _post_path = _Path(__file__).resolve().parent / "raymuz_studio/native/raymuz/r7_g8_postprocess.py"
    _live_engine_hash = _rh.sha256(_engine_path.read_bytes()).hexdigest() if _engine_path.is_file() else None
    _live_post_hash = _rh.sha256(_post_path.read_bytes()).hexdigest() if _post_path.is_file() else None
    _lo_exe = _rs.which("libreoffice") or _rs.which("soffice")
    return {
        "raymuz_g81220_runtime": _ro.environ.get("RAYMUZ_G81220_RUNTIME_SIGNATURE"),
        "raymuz_g81220_engine_sha256": _live_engine_hash,
        "raymuz_g81220_post_sha256": _live_post_hash,
        "raymuz_g81220_libreoffice": bool(_lo_exe),
        "status": "ok",
        "release": "7.2",
        "rules": len(nll.RULES),
        "must_paraphrase": nll.Engine.one.__name__ == "_one_with_must_paraphrase_v3",
    }


# G8.12.31: live runtime source attestation (no secrets or user files exposed).
@app.get("/_raymuz_g81227_attest")
def _raymuz_g81227_attest():
    import hashlib as _hashlib
    base = Path(__file__).resolve().parent / "raymuz_studio/native/raymuz"
    post = base / "r7_g8_postprocess.py"
    cite = base / "r7_g812_citation_engine.py"
    return {"release": "G8_12_31_INDENT_SAFE_BOUNDARY_RUNTIME_ATTESTED",
            "postprocess_sha256": _hashlib.sha256(post.read_bytes()).hexdigest(),
            "citation_sha256": _hashlib.sha256(cite.read_bytes()).hexdigest(),
            "source_path_normalizer_active": "G8_12_31_INDENT_SAFE_BOUNDARY_RUNTIME_ATTESTED" in post.read_text(),
            "path_boundary_no_os_dependency": "source = Path(source)  # G8_12_31_INDENT_SAFE_BOUNDARY_RUNTIME_ATTESTED" in post.read_text()}

# G81241_RUNTIME_SOURCE_ATTESTATION
@app.get('/_raymuz_g81241_attest')
def _raymuz_g81241_attest():
    import hashlib as _h
    root = Path(__file__).resolve().parent / 'raymuz_studio' / 'native' / 'raymuz'
    ui = root / 'studio_ui.py'
    parity = root / 'r7_g81234_export_parity.py'
    return {'release':'G81241_RUNTIME_SOURCE_ATTESTATION',
            'studio_sha256': _h.sha256(ui.read_bytes()).hexdigest(),
            'parity_sha256': _h.sha256(parity.read_bytes()).hexdigest(),
            'receipt_handoff_active': 'G81241_FINAL_RECEIPT' in ui.read_text(encoding='utf8'),
            'preview_generation_active': 'finalize_export_parity' in parity.read_text(encoding='utf8')}

from nll_english_addon import bp as english_bp
flask_app.register_blueprint(english_bp)
app.mount("/api", WSGIMiddleware(flask_app))
# Gradio 6 CSS must be passed to mount_gradio_app, not Blocks().
# Raymuz Academic Presentation Studio, mounted INSIDE this existing FastAPI app.
# The NLL root route and existing Gradio 6 CSS handling are unchanged.
from raymuz_studio.ui import create_raymuz_ui
raymuz_app = create_raymuz_ui()
from raymuz_studio.corporate_theme import CORPORATE_CSS
from raymuz_studio.native.raymuz import studio_ui as _raymuz_ui_theme
app = gr.mount_gradio_app(
    app, raymuz_app, path="/raymuz",
    css=getattr(_raymuz_ui_theme, "RAYMUZ_MOUNT_CSS", "") + "\n" + CORPORATE_CSS
)

from nll_english_addon import create_english_ui
app = gr.mount_gradio_app(app, create_english_ui(), path="/english")
app = gr.mount_gradio_app(app, nll.NLL_APP, path="/", css=nll.CELL9_CSS)
