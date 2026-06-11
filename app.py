# -*- coding: utf-8 -*-
"""Tildes AI inference backend.

Serves the project's own models on CPU (Railway Hobby, 8 GB replica):
- POST /translate — NLLB-200-600M + project LoRA (Russian <-> Southern Altai)
- POST /tts       — Meta MMS-TTS Southern Altai (facebook/mms-tts-alt)
- GET  /health

Southern Altai rides on NLLB's kir_Cyrl tag (closest relative in the model);
the LoRA adapter (./lora) was fine-tuned on Lil-Graver/small-altai-corpus-plus.
"""
import io
import os

import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

app = FastAPI(title="Tildes AI backend")
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.environ.get("CORS_ORIGINS", "*").split(","),
    allow_methods=["*"],
    allow_headers=["*"],
)

ALT_TAG = "kir_Cyrl"  # proxy tag used during fine-tuning
RUS_TAG = "rus_Cyrl"

# Altai ӧ/ӱ/ҥ are <unk> to the NLLB tokenizer, so the LoRA was trained in the
# Kyrgyz charset (ө/ү/ң). Map on the way in, restore on the way out.
TO_MODEL = str.maketrans({"ӧ": "ө", "Ӧ": "Ө", "ӱ": "ү", "Ӱ": "Ү", "ҥ": "ң", "Ҥ": "Ң"})
FROM_MODEL = str.maketrans({"ө": "ӧ", "Ө": "Ӧ", "ү": "ӱ", "Ү": "Ӱ", "ң": "ҥ", "Ң": "Ҥ"})

_models: dict = {}


def get_translator():
    if "nmt" not in _models:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        from peft import PeftModel

        base = "facebook/nllb-200-distilled-600M"
        tok = AutoTokenizer.from_pretrained(base)
        model = AutoModelForSeq2SeqLM.from_pretrained(base)
        lora_dir = os.path.join(os.path.dirname(__file__), "lora")
        if os.path.isdir(lora_dir):
            model = PeftModel.from_pretrained(model, lora_dir)
            model = model.merge_and_unload()
        model.eval()
        _models["nmt"] = (tok, model)
    return _models["nmt"]


def get_tts():
    if "tts" not in _models:
        from transformers import VitsModel, AutoTokenizer

        tok = AutoTokenizer.from_pretrained("facebook/mms-tts-alt")
        model = VitsModel.from_pretrained("facebook/mms-tts-alt")
        model.eval()
        _models["tts"] = (tok, model)
    return _models["tts"]


class TranslateIn(BaseModel):
    text: str
    direction: str = "ru2alt"  # ru2alt | alt2ru


class TtsIn(BaseModel):
    text: str


@app.get("/health")
def health():
    return {"ok": True, "loaded": list(_models.keys())}


@app.post("/translate")
def translate(inp: TranslateIn):
    text = inp.text.strip()
    if not text:
        raise HTTPException(400, "text required")
    if len(text) > 2000:
        raise HTTPException(400, "text too long")
    tok, model = get_translator()
    src, tgt = (RUS_TAG, ALT_TAG) if inp.direction == "ru2alt" else (ALT_TAG, RUS_TAG)
    if inp.direction != "ru2alt":
        text = text.translate(TO_MODEL)
    tok.src_lang = src
    enc = tok(text, return_tensors="pt", truncation=True, max_length=256)
    with torch.no_grad():
        out = model.generate(
            **enc,
            forced_bos_token_id=tok.convert_tokens_to_ids(tgt),
            max_new_tokens=256,
            num_beams=4,
        )
    result = tok.batch_decode(out, skip_special_tokens=True)[0]
    if inp.direction == "ru2alt":
        result = result.translate(FROM_MODEL)
    return {"translation": result}


@app.post("/tts")
def tts(inp: TtsIn):
    text = inp.text.strip()
    if not text:
        raise HTTPException(400, "text required")
    if len(text) > 500:
        raise HTTPException(400, "text too long")
    tok, model = get_tts()
    enc = tok(text, return_tensors="pt")
    with torch.no_grad():
        wav = model(**enc).waveform[0].cpu().numpy()
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, wav, model.config.sampling_rate, format="WAV")
    buf.seek(0)
    return StreamingResponse(buf, media_type="audio/wav")
