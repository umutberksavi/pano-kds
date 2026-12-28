#!/usr/bin/env python3
"""
Pano-KDS: panoramik dental röntgen için klinik karar destek prototipi (Flask).

Çalıştırma (yalnızca kendi bilgisayarınızda; internet gerekmez):
    Windows: baslat.bat dosyasına çift tıklayın
    Mac/Linux: ./baslat.sh
    ya da: pip install -r requirements.txt && python app.py      # http://127.0.0.1:7860
    Aynı Wi-Fi'deki başka bir cihazdan açmak için: python app.py --lan
"""
import json
import os
import re
import shutil
import uuid
from datetime import datetime

import cv2
from flask import Flask, abort, jsonify, request, send_file, send_from_directory

from pipeline.analyze import analyze
from pipeline.config import CASES_DIR, SAMPLES_DIR
from pipeline.io_utils import ImageLoadError, load_image_bytes, panoramik_oran_duzelt
from pipeline.models import ModelUnavailable, load_registry
from pipeline.report import build_pdf

ROOT = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__, static_folder=os.path.join(ROOT, "static"), static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 30 * 1024 * 1024
os.makedirs(CASES_DIR, exist_ok=True)

REGISTRY = load_registry()
SAMPLES = json.load(open(os.path.join(SAMPLES_DIR, "samples.json"), encoding="utf-8"))
SAMPLE_IDS = {s["id"]: s for s in SAMPLES}
CASE_RE = re.compile(r"^[a-f0-9]{12}$")
DECISIONS_TR = {"pending": "Beklemede", "confirmed": "Onaylandı", "revised": "Düzeltme gerekli",
                "rejected": "Reddedildi"}


def _case_dir(case_id):
    if not CASE_RE.match(case_id or ""):
        abort(404)
    d = os.path.join(CASES_DIR, case_id)
    if not os.path.isdir(d):
        abort(404)
    return d


def _err(msg, code=400):
    return jsonify(error=msg), code


@app.get("/")
@app.get("/case/<case_id>")
def index(case_id=None):
    return send_from_directory(app.static_folder, "index.html")


@app.get("/api/config")
def config():
    # --lan ile açıldıysa paylaşım bağlantıları ağdaki diğer cihazların açabileceği adresle verilir
    return jsonify(share_base=app.config.get("SHARE_BASE"))


@app.get("/api/models")
def models():
    out = {}
    for task, items in REGISTRY.items():
        out[task] = [dict(id=m.id, method=m.method, available=m.available(), note=getattr(m, "note", ""))
                     for m in items.values()]
    return jsonify(out)


@app.get("/api/samples")
def samples():
    return jsonify([dict(s, image_url=f"/samples/{s['id']}.png", thumb_url=f"/samples/{s['id']}_thumb.jpg")
                    for s in SAMPLES])


@app.get("/samples/<path:name>")
def sample_file(name):
    if not re.match(r"^ornek_\d+(_thumb\.jpg|\.png)$", name):
        abort(404)
    return send_from_directory(SAMPLES_DIR, name)


@app.post("/api/analyze")
def api_analyze():
    tooth_id = request.form.get("tooth_model", "demo")
    lesion_id = request.form.get("lesion_model", "classic")
    sample_id = request.form.get("sample")
    px = request.form.get("px_per_mm")
    try:
        px_per_mm = float(px) if px else None
        if px_per_mm is not None and not (1.0 <= px_per_mm <= 100.0):
            return _err("px/mm değeri 1 ile 100 arasında olmalı.")
    except ValueError:
        return _err("px/mm sayısal olmalı.")

    tooth_model = REGISTRY["teeth"].get(tooth_id)
    lesion_model = REGISTRY["lesions"].get(lesion_id) if lesion_id != "none" else None
    if tooth_model is None:
        return _err("Bilinmeyen diş modeli.")
    if lesion_id != "none" and lesion_model is None:
        return _err("Bilinmeyen lezyon modeli.")

    ctx, source = {}, {}
    try:
        if sample_id:
            s = SAMPLE_IDS.get(sample_id)
            if s is None:
                return _err("Bilinmeyen örnek vaka.")
            img = cv2.imread(os.path.join(SAMPLES_DIR, f"{sample_id}.png"), 0)
            ctx = dict(sample_teeth=os.path.join(SAMPLES_DIR, f"{sample_id}_teeth.png"),
                       sample_rest=os.path.join(SAMPLES_DIR, f"{sample_id}_rest.png"))
            source = dict(kind="sample", id=sample_id, title=s["title"], synthetic=True)
        else:
            f = request.files.get("file")
            if f is None:
                return _err("Bir görüntü yükleyin ya da örnek vaka seçin.")
            img = load_image_bytes(f.read(), f.filename)
            img, goruntu_notu = panoramik_oran_duzelt(img)
            source = dict(kind="upload", filename=os.path.basename(f.filename or "goruntu"), synthetic=False)
        result = analyze(img, tooth_model, lesion_model, ctx, px_per_mm)
        if not sample_id and goruntu_notu:
            result["image_note"] = goruntu_notu
    except ImageLoadError as e:
        return _err(str(e))
    except ModelUnavailable as e:
        return _err(str(e), 422)

    case_id = uuid.uuid4().hex[:12]
    d = os.path.join(CASES_DIR, case_id)
    os.makedirs(d)
    cv2.imwrite(os.path.join(d, "image.png"), img)
    result.update(case_id=case_id, source=source, created_at=datetime.now().isoformat(timespec="seconds"),
                  image_url=f"/cases/{case_id}/image.png")
    json.dump(result, open(os.path.join(d, "result.json"), "w", encoding="utf-8"), ensure_ascii=False)
    return jsonify(result)


@app.get("/cases/<case_id>/image.png")
def case_image(case_id):
    return send_file(os.path.join(_case_dir(case_id), "image.png"), mimetype="image/png")


def _load_case(case_id):
    d = _case_dir(case_id)
    result = json.load(open(os.path.join(d, "result.json"), encoding="utf-8"))
    rp = os.path.join(d, "review.json")
    review = json.load(open(rp, encoding="utf-8")) if os.path.exists(rp) else None
    return d, result, review


@app.get("/api/cases/<case_id>")
def get_case(case_id):
    _, result, review = _load_case(case_id)
    return jsonify(dict(result=result, review=review))


@app.post("/api/cases/<case_id>/review")
def save_review(case_id):
    d, _, old = _load_case(case_id)
    data = request.get_json(silent=True) or {}
    decision = data.get("decision", "pending")
    if decision not in DECISIONS_TR:
        return _err("Geçersiz karar.")
    review = dict(reviewer=str(data.get("reviewer", ""))[:120], note=str(data.get("note", ""))[:4000],
                  decision=decision, decision_tr=DECISIONS_TR[decision],
                  updated_at=datetime.now().strftime("%d.%m.%Y %H:%M"))
    history = (old or {}).get("history", [])
    if old:
        history.append({k: old[k] for k in ("reviewer", "note", "decision", "updated_at") if k in old})
    review["history"] = history[-20:]
    json.dump(review, open(os.path.join(d, "review.json"), "w", encoding="utf-8"), ensure_ascii=False)
    return jsonify(review)


@app.get("/api/cases/<case_id>/report.pdf")
def report(case_id):
    d, result, review = _load_case(case_id)
    img = cv2.imread(os.path.join(d, "image.png"), 0)
    pdf = build_pdf(img, result, case_id, review)
    from io import BytesIO
    return send_file(BytesIO(pdf), mimetype="application/pdf", as_attachment=True,
                     download_name=f"pano-kds-rapor-{case_id}.pdf")


@app.delete("/api/cases/<case_id>")
def delete_case(case_id):
    shutil.rmtree(_case_dir(case_id))
    return jsonify(ok=True)


@app.errorhandler(413)
def too_large(e):
    return _err("Dosya 30 MB sınırını aşıyor.", 413)


def _lan_ip():
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))  # paket gönderilmez; yalnızca yerel IP öğrenilir
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


if __name__ == "__main__":
    import argparse
    import threading
    import webbrowser

    ap = argparse.ArgumentParser(description="Pano-KDS yerel sunucu")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 7860)))
    ap.add_argument("--lan", action="store_true",
                    help="aynı Wi-Fi ağındaki başka cihazların (ör. hekimin telefonu) erişmesine izin ver")
    ap.add_argument("--no-browser", action="store_true", help="tarayıcıyı otomatik açma")
    a = ap.parse_args()
    host = "0.0.0.0" if a.lan else "127.0.0.1"
    url = f"http://127.0.0.1:{a.port}"
    print(f"\nPano-KDS çalışıyor: {url}")
    if a.lan:
        app.config["SHARE_BASE"] = f"http://{_lan_ip()}:{a.port}"
        print(f"Aynı ağdaki cihazlardan: {app.config['SHARE_BASE']}")
    print("Kapatmak için bu pencerede Ctrl+C.\n")
    if not a.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    app.run(host=host, port=a.port, debug=False)
