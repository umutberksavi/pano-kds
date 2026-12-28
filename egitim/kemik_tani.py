"""
Diş tespiti ve kemik kaybı tanısı (gerçek röntgende). Model eğitmez; uygulamanın modellerini kullanır.

Tek görüntü (uygulamada sorun görülen röntgen):
    python kemik_tani.py --goruntu "C:\\yol\\rontgen.jpg"
  - diş modelinin ham tespitleri: bulunan (yeşil), eşiğin altında kalan (turuncu, skoruyla),
    numaralamada elenen (kırmızı) dişler; eşik düşürülse kaç diş bulunacağı
  - kemik ölçümü: her diş için ilk sürüm ve yeni kurallarla evre, ölçülemeyenlerin nedeni

Toplu (yeni kemik kurallarının etkisi):
    python kemik_tani.py --set dentex --n 40
  set: dentex, mopg7, restorasyon_pk
  - ilk sürüm / yeni kurallarla hasta evresi dağılımı, ölçülemeyen diş nedenleri
  - ilk 6 görüntünün kemik noktaları (yeşil: mine-sement sınırı, kırmızı: kret, mavi: kök ucu)

Çıktılar: egitim\\veri\\onizleme\\kemik_tani\\
"""
import argparse
import os
import sys
from collections import Counter

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from pipeline import bone_loss as B  # noqa: E402
from pipeline import numaralama as N  # noqa: E402
from pipeline.config import CLASS_TO_FDI, NUMARA_BOSLUK, STAGE_NAMES_TR  # noqa: E402

CIKTI = os.path.join(HERE, "veri", "onizleme", "kemik_tani")
EVRE = {0: "Sağlıklı", 1: "Evre I", 2: "Evre II", 3: "Evre III/IV"}


def dis_modeli():
    from pipeline.models import load_registry
    reg = load_registry()
    tm = reg["teeth"].get("maskrcnn")
    if tm is None or not tm.available():
        sys.exit("Mask R-CNN diş modeli bulunamadı (models klasörü).")
    return tm


def kucult(v, en=1800):
    s = en / max(v.shape[:2])
    return cv2.resize(v, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else v


def kemik_ciz(img, lbl, res):
    v = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    renk = {0: (80, 200, 80), 1: (60, 220, 230), 2: (40, 150, 250), 3: (60, 60, 240)}
    olcum = {r["fdi"]: r for r in res}
    lw = max(2, img.shape[1] // 900)
    for c in np.unique(lbl):
        if c == 0:
            continue
        fdi = CLASS_TO_FDI[int(c)]
        m = (lbl == c).astype(np.uint8)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        r = olcum.get(fdi)
        cv2.drawContours(v, cnts, -1, renk[r["stage"]] if r else (150, 150, 150), lw, cv2.LINE_AA)
        x, y, w, h = cv2.boundingRect(m)
        yazi = f"{fdi}:{EVRE[r['stage']].replace('Evre ', '')}" if r else f"{fdi}:-"
        cv2.putText(v, yazi.replace("ğ", "g").replace("ı", "i"), (x, y - 6 if fdi < 30 else y + h + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        if not r:
            continue
        for side in r["rbl"]:
            p = {k: tuple(int(round(t)) for t in r["kp"][k + "_" + side]) for k in ("cej", "crest", "apex")}
            cv2.line(v, p["cej"], p["crest"], (0, 0, 255), lw, cv2.LINE_AA)
            for k, col in (("cej", (0, 255, 0)), ("crest", (0, 0, 255)), ("apex", (255, 120, 0))):
                cv2.circle(v, p[k], lw + 3, col, -1, cv2.LINE_AA)
    return v


def tek_goruntu(yol):
    from pipeline.io_utils import load_image_bytes, panoramik_oran_duzelt
    img = load_image_bytes(open(yol, "rb").read(), yol)
    img, notu = panoramik_oran_duzelt(img)  # uygulamadaki gibi
    if notu:
        print("Not: " + notu)
    tm = dis_modeli()
    ad = os.path.splitext(os.path.basename(yol))[0][:40]
    print(f"Görüntü: {yol}  ({img.shape[1]}x{img.shape[0]}, parlaklık ortalaması {img.mean():.0f}, "
          f"kontrast (std) {img.std():.0f})")
    boxes, std, scores, masks = tm.ham(img)
    lbl, skor = tm.predict(img, {})
    bulunan = {CLASS_TO_FDI[int(c)] for c in np.unique(lbl) if c}
    print(f"\nDiş tespiti (Mask R-CNN, eşik {tm.score_thr:.2f}): {len(bulunan)} diş bulundu")
    # eşik altı adaylar: bulunan dişlerle örtüşmeyenler (gözden kaçmış olabilir)
    bul_kutu = []
    for c in np.unique(lbl):
        if c:
            ys, xs = np.nonzero(lbl == c)
            bul_kutu.append((xs.min(), ys.min(), xs.max(), ys.max()))
    v = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    lw = max(2, img.shape[1] // 900)
    aday = []
    for i in np.argsort(-scores):
        if scores[i] < 0.1:
            continue
        b = boxes[i]
        ortusen = max((N._iou(b, k) for k in bul_kutu), default=0.0)
        if ortusen > 0.4:
            durum, col = "bulundu", (80, 200, 80)
        elif scores[i] < tm.score_thr:
            durum, col = "eşik altı", (0, 165, 255)
            if all(N._iou(b, boxes[j]) < 0.4 for j, _ in aday):
                aday.append((i, float(scores[i])))
        else:
            durum, col = "numaralamada elendi", (40, 40, 255)
        x0, y0, x1, y1 = [int(t) for t in b]
        cv2.rectangle(v, (x0, y0), (x1, y1), col, lw if durum != "bulundu" else 1)
        if durum != "bulundu":
            fdi = CLASS_TO_FDI.get(int(std[i]), 0)
            cv2.putText(v, f"{fdi} {scores[i]:.2f}", (x0, y0 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2, cv2.LINE_AA)
    if aday:
        print(f"    eşiğin altında kalan, bulunan dişlerle örtüşmeyen {len(aday)} aday (turuncu): "
              + ", ".join(f"{CLASS_TO_FDI.get(int(std[i]), 0)} ({s:.2f})" for i, s in aday[:20]))
    for e in (0.3, 0.2):
        b, _ = N.duzelt_ve_boya(N.bolgeler_maskrcnn(boxes, std, scores, masks, img.shape, e), img.shape, NUMARA_BOSLUK)
        print(f"    eşik {e:.2f} olsaydı: {sum(1 for x in b if x.yeni)} diş")
    # numaralama ayrıntısı: modelin verdiği numara, örtüşme (aynı dişin ikinci tespiti mi), görünürlük, son numara
    b, l2 = N.duzelt_ve_boya(N.bolgeler_maskrcnn(boxes, std, scores, masks, img.shape, tm.score_thr),
                             img.shape, NUMARA_BOSLUK)
    print("\n    Numaralama ayrıntısı (soldan sağa; örtüşme: daha emin bir tespitle aynı yeri kaplama oranı)")
    for ust in (True, False):
        print("    " + ("üst çene:" if ust else "alt çene:"))
        for x in sorted([x for x in b if x.ust == ust], key=lambda x: x.cx):
            model = CLASS_TO_FDI[int(np.argmax(x.p)) + 1]
            gor = float((l2[x.ys, x.xs] == x.yeni).mean()) if x.yeni else 0.0
            son = str(CLASS_TO_FDI[x.yeni]) if x.yeni else (
                f"{CLASS_TO_FDI[x.birlesti.yeni]} ile birleştirildi (aynı dişin parçası)"
                if getattr(x, "birlesti", None) is not None and x.birlesti.yeni else "silindi")
            print(f"      x={int(x.cx):5d}  model {model} ({x.skor:.2f})  örtüşme %{100 * x.ortusme:3.0f}  "
                  f"görünür %{100 * gor:3.0f}  ->  {son}")
    os.makedirs(CIKTI, exist_ok=True)
    cv2.imwrite(os.path.join(CIKTI, f"{ad}_dis.jpg"), kucult(v), [cv2.IMWRITE_JPEG_QUALITY, 85])

    # kırpılmış/yakın çekim görüntü denemesi: kenarlara boşluk eklenince dişler eğitimdeki panoramiklerin
    # boyutuna yaklaşır ve kenara değen dişler bütün görünür
    H, W = img.shape
    kenar = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]])
    dolgu = int(np.median(kenar))
    ys, xs = np.nonzero(lbl)
    if len(xs):
        print(f"    dişlerin kapladığı alan: genişliğin %{100 * (xs.max() - xs.min()) / W:.0f}'i, yüksekliğin "
              f"%{100 * (ys.max() - ys.min()) / H:.0f}'i (tam panoramikte genelde %46-61 ve %39-49)")
    en_iyi = (len(bulunan), 0.0, lbl)
    for pay in (0.15, 0.3, 0.5):
        py, px = int(pay * H), int(pay * W)
        g = cv2.copyMakeBorder(img, py, py, px, px, cv2.BORDER_CONSTANT, value=dolgu)
        l2, _ = tm.predict(g, {})
        l2 = l2[py:py + H, px:px + W]
        b2 = {CLASS_TO_FDI[int(c)] for c in np.unique(l2) if c}
        print(f"    kenarlara %{int(pay * 100)} boşluk eklenince: {len(b2)} diş"
              + (f"  (yeni: {', '.join(map(str, sorted(b2 - bulunan)))})" if b2 - bulunan else "")
              + (f"  (kaybolan: {', '.join(map(str, sorted(bulunan - b2)))})" if bulunan - b2 else ""))
        if len(b2) > en_iyi[0]:
            en_iyi = (len(b2), pay, l2)
    if en_iyi[1]:
        v2 = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        for c in np.unique(en_iyi[2]):
            if not c:
                continue
            m = (en_iyi[2] == c).astype(np.uint8)
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(v2, cnts, -1, (80, 220, 80), lw)
            x, y, w, h = cv2.boundingRect(m)
            f = CLASS_TO_FDI[int(c)]
            cv2.putText(v2, str(f), (x, y - 5 if f < 30 else y + h + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        cv2.imwrite(os.path.join(CIKTI, f"{ad}_dis_bosluklu.jpg"), kucult(v2), [cv2.IMWRITE_JPEG_QUALITY, 85])
        print(f"    en çok diş: %{int(en_iyi[1] * 100)} boşlukla -> {ad}_dis_bosluklu.jpg")

    print("\nKemik ölçümü (diş başına):")
    neden = {}
    yeni, sc = B.measure_image(img, lbl, neden=neden)
    eski, _ = B.measure_image(img, lbl, kurallar=False)
    y = {r["fdi"]: r for r in yeni}
    e = {r["fdi"]: r for r in eski}
    print(f"    ölçek tahmini {sc:.2f} px/mm" if sc else "    ölçek tahmin edilemedi")
    print("    diş  ilk sürüm            yeni kurallar")
    for fdi in sorted(bulunan):
        a = e.get(fdi)
        b = y.get(fdi)
        sa = f"{EVRE[a['stage']]:12s} %{a['rbl_stage_max']:5.1f}" if a else "ölçülemedi        "
        sb = f"{EVRE[b['stage']]:12s} %{b['rbl_stage_max']:5.1f}" if b else f"ölçülmedi: {neden.get(fdi, '-')}"
        ek = ""
        if b and b.get("olculemeyen"):
            ek = "  (" + "; ".join(f"{k}: {v}" for k, v in b["olculemeyen"].items()) + ")"
        print(f"    {fdi:3d}  {sa}   {sb}{ek}")
    ev_e = [r["stage"] for r in eski]
    ev_y = [r["stage"] for r in yeni]
    print(f"\n    hasta evresi: ilk sürüm (en kötü diş) {EVRE.get(max(ev_e)) if ev_e else '-'}  ->  "
          f"yeni (dişlerin en az %25'inde) {EVRE.get(B.hasta_evresi(ev_y)) if len(ev_y) >= 4 else 'ölçülemedi (çok az diş)'}")
    cv2.imwrite(os.path.join(CIKTI, f"{ad}_kemik.jpg"), kucult(kemik_ciz(img, lbl, yeni)), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"\nResimler: egitim\\veri\\onizleme\\kemik_tani\\{ad}_dis.jpg ve {ad}_kemik.jpg")


def toplu(set_adi, n):
    import dis_test as T
    setler = T.veri_setleri(n)
    if set_adi not in setler or not setler[set_adi]["ornekler"]:
        sys.exit(f"'{set_adi}' seti bulunamadı. Seçenekler: " + ", ".join(k for k, v in setler.items() if v["ornekler"]))
    ornekler = setler[set_adi]["ornekler"][:n] if n > 0 else setler[set_adi]["ornekler"]
    tm = dis_modeli()
    os.makedirs(CIKTI, exist_ok=True)
    h_e, h_y, d_e, d_y, nedenler, n_dis = [], [], Counter(), Counter(), Counter(), 0
    for k, o in enumerate(ornekler):
        img = T.goruntu_oku(o)
        if img is None:
            continue
        lbl, _ = tm.predict(img, {})
        neden = {}
        yeni, _ = B.measure_image(img, lbl, neden=neden)
        eski, _ = B.measure_image(img, lbl, kurallar=False)
        n_dis += len([c for c in np.unique(lbl) if c])
        for r in eski:
            d_e[r["stage"]] += 1
        for r in yeni:
            d_y[r["stage"]] += 1
            for v in r.get("olculemeyen", {}).values():
                nedenler["bir taraf: " + v] += 1
        for v in neden.values():
            nedenler[v] += 1
        if eski:
            h_e.append(max(r["stage"] for r in eski))
        ev = [r["stage"] for r in yeni]
        h_y.append(B.hasta_evresi(ev) if len(ev) >= 4 else -1)
        if k < 6:
            cv2.imwrite(os.path.join(CIKTI, f"{set_adi}_{k + 1}_kemik.jpg"), kucult(kemik_ciz(img, lbl, yeni), 1600),
                        [cv2.IMWRITE_JPEG_QUALITY, 82])
        print(f"\r    {k + 1}/{len(ornekler)}", end="", flush=True)
    print()

    def dag(liste):
        c = Counter(liste)
        return ", ".join(f"{EVRE.get(s, 'ölçülemedi')} {c.get(s, 0)}" for s in (0, 1, 2, 3, -1) if c.get(s, 0) or s >= 0)

    print(f"\n{set_adi}: {len(h_y)} görüntü, {n_dis} diş")
    print(f"    hasta evresi, ilk sürüm (en kötü diş):     {dag(h_e)}")
    print(f"    hasta evresi, yeni kurallar (dişlerin %25'i): {dag(h_y)}")
    print(f"    diş evresi, ilk sürüm:   " + ", ".join(f"{EVRE[s]} {d_e[s]}" for s in range(4)))
    print(f"    diş evresi, yeni:        " + ", ".join(f"{EVRE[s]} {d_y[s]}" for s in range(4))
          + f"  (ölçülen {sum(d_y.values())} / {n_dis})")
    print("    ölçülmeyen diş/taraf nedenleri: " + ", ".join(f"{k} {v}" for k, v in nedenler.most_common()))
    print(f"\nÖrnek resimler: egitim\\veri\\onizleme\\kemik_tani\\{set_adi}_1_kemik.jpg ... _6_kemik.jpg")


def main():
    ap = argparse.ArgumentParser(description="Diş tespiti ve kemik kaybı tanısı")
    ap.add_argument("--goruntu", help="tek bir röntgen dosyası")
    ap.add_argument("--set", help="toplu: dentex, mopg7, restorasyon_pk")
    ap.add_argument("--n", type=int, default=40)
    a = ap.parse_args()
    if a.goruntu:
        tek_goruntu(a.goruntu)
    elif a.set:
        toplu(a.set, a.n)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
