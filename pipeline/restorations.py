"""
Klasik görüntü işleme ile restorasyon (dolgu, kron, kanal dolgusu) tespiti.

Restorasyonlar metal / kompozit içerdikleri için röntgende dişten belirgin şekilde daha parlaktır
(radyoopak). Yöntem:
  1. Eşik: diş piksellerinin en parlak %10'luk kısmına Otsu uygulanır (alt sınır T_MIN).
     Sabit yüzdelik kullanılmaz; çünkü çok restorasyonlu ağızlarda yüzdelik eşiği yukarı iter.
     T_MIN cihaza bağlıdır (görüntünün parlaklık ölçeği). models/restorasyon_ayar.json varsa
     (degerlendir.py dolgu-ayar ile gerçek veride seçilir) değerler oradan okunur.
     Ek koşul (DELTA): bileşen, ait olduğu dişin ortanca parlaklığından en az DELTA daha parlak olmalı.
  2. Eşik üstü pikseller -> morfolojik açma -> bağlı bileşenler (küçükler atılır)
  3. Her bileşen, ait olduğu dişin CEJ çizgisine göre sınıflanır:
       kök tarafında ve uzunsa              -> kanal dolgusu
       kuron tarafında ve kuronun çoğunu kaplıyorsa -> kron
       kuron tarafında, küçükse              -> dolgu
"""
import json
import os

import cv2
import numpy as np

from .config import CLASS_TO_FDI, MODELS_DIR

T_MIN = 232   # varsayılan (sentetik veriye göre); gerçek cihaz için restorasyon_ayar.json
DELTA = 0
MIN_AREA = 30


def ayar():
    """(t_min, delta): models/restorasyon_ayar.json varsa ondan, yoksa varsayılan."""
    p = os.path.join(MODELS_DIR, "restorasyon_ayar.json")
    if os.path.exists(p):
        try:
            d = json.load(open(p, encoding="utf-8"))
            return float(d.get("t_min", T_MIN)), float(d.get("delta", DELTA))
        except Exception:
            pass
    return float(T_MIN), float(DELTA)


def _tooth_frame(mask_pts, fdi, bone):
    """Diş için (merkez, apikal yön, CEJ seviyesi v) döndürür."""
    c = mask_pts.mean(0)
    kp = bone["kp"] if bone else {}
    yanlar = [y for y in ("mesial", "distal") if f"cej_{y}" in kp and f"apex_{y}" in kp]  # ölçülemeyen taraf olabilir
    if yanlar:
        cej = np.mean([np.array(kp[f"cej_{y}"]) for y in yanlar], axis=0)
        apex = np.mean([np.array(kp[f"apex_{y}"]) for y in yanlar], axis=0)
        a = apex - cej
        a /= np.linalg.norm(a) + 1e-9
        return cej, a, 0.0
    # yedek: PCA ekseni, CEJ diş boyunun %40'ında varsayılır
    w, V = np.linalg.eigh(np.cov((mask_pts - c).T))
    a = V[:, 1]
    if (a[1] > 0) == (fdi < 30):
        a = -a
    v = (mask_pts - c) @ a
    v_cej = v.min() + 0.4 * (v.max() - v.min())
    return c, a, v_cej


def otsu_esigi(img, teeth_map):
    """Diş piksellerinin en parlak %10'una uygulanan Otsu eşiği (diş yoksa None)."""
    tooth_px = img[teeth_map > 0]
    if tooth_px.size == 0:
        return None
    upper = tooth_px[tooth_px >= np.percentile(tooth_px, 90)].astype(np.uint8).reshape(-1, 1)
    otsu, _ = cv2.threshold(upper, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(otsu)


def adaylar(img, teeth_map, bone_results, T, onbellek=None):
    """T eşiğinin üstündeki bileşenler ve özellikleri: ys, xs, ort (ortalama parlaklık), dis_ort (dişin
    ortanca parlaklığı), etiket (2 dolgu, 3 kanal dolgusu, 4 kron). onbellek: aynı görüntüde farklı eşikler
    denenirken diş koordinatlarını tekrar hesaplamamak için sözlük."""
    onbellek = {} if onbellek is None else onbellek
    bright = ((img >= T) & (teeth_map > 0)).astype(np.uint8)
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    bone_by_fdi = {b["fdi"]: b for b in bone_results}
    n, cc, stats, _ = cv2.connectedComponentsWithStats(bright, 8)
    sonuc = []
    for k in range(1, n):
        if stats[k, cv2.CC_STAT_AREA] < MIN_AREA:
            continue
        x0, y0, w, h = stats[k, :4]
        alt = cc[y0:y0 + h, x0:x0 + w] == k
        cy, cx = np.nonzero(alt)
        cy, cx = cy + y0, cx + x0
        ort = float(img[cy, cx].mean())
        if ort < T + 2:
            continue
        cls_vals, counts = np.unique(teeth_map[cy, cx], return_counts=True)
        cls = int(cls_vals[np.argmax(counts)])
        if cls == 0:
            continue
        if cls not in onbellek:
            ys, xs = np.nonzero(teeth_map == cls)
            onbellek[cls] = (np.stack([xs, ys], 1).astype(np.float64), float(np.median(img[ys, xs])))
        tpts, dis_ort = onbellek[cls]
        fdi = CLASS_TO_FDI[cls]
        origin, a, v_cej = _tooth_frame(tpts, fdi, bone_by_fdi.get(fdi))
        cpts = np.stack([cx, cy], 1).astype(np.float64)
        v = (cpts - origin) @ a - v_cej
        root_frac = float((v > 0).mean())
        if len(cpts) >= 5:  # bileşenin uzunluk/genişlik oranı
            ev = np.linalg.eigvalsh(np.cov((cpts - cpts.mean(0)).T))
            elong = float(np.sqrt(max(ev[1], 1e-6) / max(ev[0], 1e-6)))
        else:
            elong = 1.0
        if root_frac > 0.6 and elong > 2.2:
            label = 3
        else:
            crown_area = float((((tpts - origin) @ a - v_cej) < 0).sum())
            label = 4 if len(cpts) > 0.45 * max(crown_area, 1.0) else 2
        sonuc.append(dict(ys=cy, xs=cx, ort=ort, dis_ort=dis_ort, etiket=label))
    return sonuc


def detect_restorations(img, teeth_map, bone_results=(), t_min=None, delta=None):
    if t_min is None or delta is None:
        a_t, a_d = ayar()
        t_min = a_t if t_min is None else t_min
        delta = a_d if delta is None else delta
    out = np.zeros(img.shape, np.uint8)
    otsu = otsu_esigi(img, teeth_map)
    if otsu is None:
        return out
    for c in adaylar(img, teeth_map, bone_results, max(t_min, otsu)):
        if c["ort"] - c["dis_ort"] >= delta:
            out[c["ys"], c["xs"]] = c["etiket"]
    return out
