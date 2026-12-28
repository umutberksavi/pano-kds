"""Analiz akışı: diş segmentasyonu -> kemik kaybı ölçümü -> lezyonlar -> füzyon (diş başına bulgu)."""
import time

import cv2
import numpy as np

from . import bone_loss
from .config import (CLASS_TO_FDI, FDI_ORDER, LESION_CLASSES, LESION_NAMES_TR, STAGE_NAMES_TR,
                     tooth_label)
from .models import ModelUnavailable

MIN_LESION_AREA = 12  # piksel
UST_SIRA = [18, 17, 16, 15, 14, 13, 12, 11, 21, 22, 23, 24, 25, 26, 27, 28]  # görüntüde soldan sağa
ALT_SIRA = [48, 47, 46, 45, 44, 43, 42, 41, 31, 32, 33, 34, 35, 36, 37, 38]


def _implant_fdi(comp, teeth_map):
    """İmplantın yerini tahmin eder. Bileşenin en az %30'u bir dişin içindeyse o diş (diş modeli implant kronunu
    diş saymış olabilir); değilse aynı çenedeki komşu dişlerin arasındaki eksik diş konumu, x ekseninde ara değerle.
    Bulunamazsa None."""
    m = comp > 0
    ic = teeth_map[m]
    ic = ic[ic > 0]
    if ic.size and ic.size >= 0.3 * m.sum():
        return CLASS_TO_FDI[int(np.bincount(ic).argmax())]
    ys, xs = np.nonzero(m)
    cx, cy = float(xs.mean()), float(ys.mean())
    merk = {}
    for c in np.unique(teeth_map):
        if c:
            yy, xx = np.nonzero(teeth_map == c)
            merk[CLASS_TO_FDI[int(c)]] = (float(xx.mean()), float(yy.mean()))
    ust = [y for f, (_, y) in merk.items() if f // 10 in (1, 2)]
    alt = [y for f, (_, y) in merk.items() if f // 10 in (3, 4)]
    if not ust and not alt:
        return None
    if ust and alt:
        sira = UST_SIRA if cy < (np.mean(ust) + np.mean(alt)) / 2 else ALT_SIRA
    else:
        sira = UST_SIRA if ust else ALT_SIRA
    mevcut = sorted((sira.index(f), x) for f, (x, _) in merk.items() if f in sira)
    if not mevcut:
        return None
    adim = [(x2 - x1) / (i2 - i1) for (i1, x1), (i2, x2) in zip(mevcut, mevcut[1:]) if i2 > i1]
    gen = float(np.median(adim)) if adim else teeth_map.shape[1] / 16
    sol = max((p for p in mevcut if p[1] <= cx), default=None, key=lambda p: p[1])
    sag = min((p for p in mevcut if p[1] > cx), default=None, key=lambda p: p[1])
    i0 = sol[0] + 1 if sol else 0
    i1 = sag[0] - 1 if sag else len(sira) - 1
    adaylar = [i for i in range(i0, i1 + 1) if sira[i] not in merk]
    if not adaylar:
        return None
    if sol and sag:
        hedef = sol[0] + (cx - sol[1]) / max(1e-6, sag[1] - sol[1]) * (sag[0] - sol[0])
    elif sol:
        hedef = sol[0] + (cx - sol[1]) / max(1e-6, gen)
    else:
        hedef = sag[0] - (sag[1] - cx) / max(1e-6, gen)
    return sira[min(adaylar, key=lambda i: abs(i - hedef))]


KEMIK_MIN_DIS = 4  # hasta evresi için en az bu kadar dişte kemik ölçülebilmeli


def _polygon(mask, eps=1.0):
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys = []
    for c in cnts:
        if cv2.contourArea(c) < 4:
            continue
        c = cv2.approxPolyDP(c, eps, True).reshape(-1, 2)
        polys.append([[int(x), int(y)] for x, y in c])
    return polys


def _r(v, n=1):
    return None if v is None else round(float(v), n)


def analyze(img, tooth_model, lesion_model, ctx=None, px_per_mm=None):
    ctx = dict(ctx or {})
    t0 = time.time()
    timings = {}

    # 1) dişler
    teeth_map, scores = tooth_model.predict(img, ctx)
    timings["dis_segmentasyonu"] = time.time() - t0

    # 2) kemik kaybı (klasik ölçüm, diş maskesi üzerinden)
    t1 = time.time()
    bone_neden = {}
    bone_res, scale = bone_loss.measure_image(img, teeth_map, px_per_mm, neden=bone_neden)
    scale_source = "kullanıcı" if px_per_mm else "kök uzunluğundan tahmin"
    bone_by_fdi = {b["fdi"]: b for b in bone_res}
    timings["kemik_kaybi"] = time.time() - t1

    # 3) lezyonlar / restorasyonlar
    t2 = time.time()
    lesion_map = None
    lesion_error = None
    if lesion_model is not None:
        ctx.update(teeth_map=teeth_map, bone_results=bone_res)
        try:
            lesion_map = lesion_model.predict(img, ctx)
        except ModelUnavailable as e:
            lesion_error = str(e)
    timings["lezyonlar"] = time.time() - t2

    # 4) füzyon
    t3 = time.time()
    kernel = np.ones((5, 5), np.uint8)
    lesions_out = []
    if lesion_map is not None:
        for lid, name in LESION_CLASSES.items():
            m = (lesion_map == lid).astype(np.uint8)
            if m.sum() == 0:
                continue
            n, cc, stats, _ = cv2.connectedComponentsWithStats(m, 8)
            for k in range(1, n):
                if stats[k, cv2.CC_STAT_AREA] < MIN_LESION_AREA:
                    continue
                comp = (cc == k).astype(np.uint8)
                if name == "implant":  # implant çoğunlukla eksik dişin yerindedir: konumdan tahmin
                    fdi = _implant_fdi(comp, teeth_map)
                else:  # bileşeni en çok örttüğü TEK dişe ata (komşu dişlere taşmasın)
                    near = cv2.dilate(comp, kernel) > 0
                    tooth_cls = teeth_map[near]
                    tooth_cls = tooth_cls[tooth_cls > 0]
                    fdi = CLASS_TO_FDI[int(np.bincount(tooth_cls).argmax())] if tooth_cls.size else None
                lesions_out.append(dict(type=name, name=LESION_NAMES_TR[name], fdi=fdi,
                                        area=int(stats[k, cv2.CC_STAT_AREA]),
                                        polygon=_polygon(comp, 0.8)))

    teeth_out = []
    present = set()
    for c in np.unique(teeth_map):
        if c == 0:
            continue
        fdi = CLASS_TO_FDI[int(c)]
        present.add(fdi)
        m = (teeth_map == c).astype(np.uint8)
        ys, xs = np.nonzero(m)
        findings = {}
        for les in lesions_out:
            if les["fdi"] == fdi:
                findings[les["type"]] = findings.get(les["type"], 0) + les["area"]
        b = bone_by_fdi.get(fdi)
        bone, bone_note = None, bone_neden.get(fdi)
        if b and ("crown" in findings or "implant" in findings):  # kron/implantta mine-sement sınırı görünmez
            b, bone_note = None, "kron/implant: mine-sement sınırı görünmüyor"
        if b:
            bone = dict(mesial=_r(b["rbl_stage"].get("mesial")), distal=_r(b["rbl_stage"].get("distal")),
                        max=_r(b["rbl_stage_max"]), raw_max=_r(b["rbl_max"]),
                        raw_mesial=_r(b["rbl"].get("mesial")), raw_distal=_r(b["rbl"].get("distal")),
                        stage=int(b["stage"]), stage_name=STAGE_NAMES_TR[int(b["stage"])],
                        keypoints={k: [_r(v[0]), _r(v[1])] for k, v in b["kp"].items()},
                        note="; ".join(f"{'mezial' if k == 'mesial' else 'distal'}: {v}"
                                       for k, v in b.get("olculemeyen", {}).items()) or None)
        teeth_out.append(dict(
            fdi=fdi, name=tooth_label(fdi), confidence=_r(scores.get(fdi, 1.0), 3),
            polygon=_polygon(m), bbox=[int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
            findings=findings, bone=bone, bone_note=None if bone else (bone_note or "ölçülemedi")))
    teeth_out.sort(key=lambda t: FDI_ORDER.index(t["fdi"]))

    missing = [f for f in FDI_ORDER if f not in present]
    stages = [t["bone"]["stage"] for t in teeth_out if t["bone"]]
    stage_counts = {STAGE_NAMES_TR[s]: stages.count(s) for s in range(4)}
    # hasta düzeyi: en az iki dişte görülen en ileri evre; çok az diş ölçülebildiyse evre verilmez
    max_stage = bone_loss.hasta_evresi(stages) if len(stages) >= KEMIK_MIN_DIS else None
    count = {name: sum(1 for t in teeth_out if name in t["findings"]) for name in LESION_CLASSES.values()}
    implantlar = [les for les in lesions_out if les["type"] == "implant"]
    implant_fdi = sorted({les["fdi"] for les in implantlar if les["fdi"]}, key=FDI_ORDER.index)
    summary = dict(
        n_teeth=len(teeth_out), missing=missing, n_implant=len(implantlar), implant_fdi=implant_fdi,
        missing_wisdom=[f for f in missing if f % 10 == 8],
        lesion_tooth_counts=count,
        bone_stage_counts=stage_counts,
        max_stage=max_stage, max_stage_name=STAGE_NAMES_TR.get(max_stage),
        bone_measured=len(stages), bone_unmeasured=sum(1 for t in teeth_out if not t["bone"]),
        bone_rule=f"ölçülen dişlerin en az %{round(100 * bone_loss.HASTA_EVRE_ORAN)}'inde görülen en ileri evre",
        mean_bone_loss=_r(np.mean([t["bone"]["max"] for t in teeth_out if t["bone"]]) if stages else None),
        px_per_mm=_r(scale, 3), scale_source=scale_source,
        text=_summary_text(teeth_out, missing, count, max_stage, len(implantlar), implant_fdi, len(stages)))
    timings["fuzyon"] = time.time() - t3
    timings["toplam"] = time.time() - t0
    return dict(
        image=dict(width=int(img.shape[1]), height=int(img.shape[0])),
        models=dict(teeth=dict(id=tooth_model.id, method=tooth_model.method),
                    lesions=dict(id=lesion_model.id, method=lesion_model.method) if lesion_model else None),
        teeth=teeth_out, lesions=lesions_out, summary=summary, lesion_error=lesion_error,
        timings={k: round(v, 3) for k, v in timings.items()},
        disclaimer=("Bu sonuçlar bir karar destek prototipine aittir ve tanı yerine geçmez. "
                    "Tüm bulgular diş hekimi tarafından doğrulanmalıdır."))


def _summary_text(teeth, missing, count, max_stage, n_implant=0, implant_fdi=(), n_bone=None):
    parts = [f"{len(teeth)} diş tespit edildi"]
    non_wisdom = [f for f in missing if f % 10 != 8]
    if non_wisdom:
        parts.append(f"20'lik dişler dışında {len(non_wisdom)} diş eksik görünüyor ({', '.join(map(str, non_wisdom))})")
    if n_implant:
        parts.append(f"{n_implant} implant" + (f" ({', '.join(map(str, implant_fdi))} konumunda)" if implant_fdi else ""))
    les = [f"{v} dişte {LESION_NAMES_TR[k].lower()}" for k, v in count.items() if v and k != "implant"]
    if les:
        parts.append(", ".join(les) + " şüphesi")
    if max_stage is not None:
        if max_stage == 0:
            parts.append("radyografik kemik seviyesi genel olarak sınırlar içinde (deneysel ölçüm)")
        else:
            parts.append(f"dişlerin en az dörtte birinde radyografik kemik kaybı {STAGE_NAMES_TR[max_stage]} "
                         f"düzeyinde (deneysel ölçüm)")
        ileri = [t["fdi"] for t in teeth if t["bone"] and t["bone"]["stage"] > max_stage]
        if ileri:
            parts.append(f"{', '.join(map(str, ileri[:6]))}{'…' if len(ileri) > 6 else ''} numaralı "
                         f"{'dişte' if len(ileri) == 1 else 'dişlerde'} daha ileri kayıp şüphesi")
    elif n_bone is not None:
        parts.append("kemik seviyesi yeterli sayıda dişte güvenilir ölçülemedi")
    return "; ".join(parts) + ". Hekim değerlendirmesi gereklidir."
