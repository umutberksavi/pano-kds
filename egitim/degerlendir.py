"""
Son değerlendirme: eğitilmiş modellerin uygulamadaki hâliyle (ONNX, CPU) test setlerinde ölçülmesi.

  python degerlendir.py hepsi           # aşağıdakilerin hepsi (~1 saat), sonunda özet tablo
  python degerlendir.py benzerlik       # test görüntüleri eğitimdekilerin kopyası mı? (~1 dk)
  python degerlendir.py numara          # FDI numara düzeltmesi: önce / sonra, diş sayısına göre (~15 dk)
  python degerlendir.py curuk           # çürük son işlemi ve topluluk (nnU-Net + Swin-Unet) (~40 dk)
  python degerlendir.py dolgu           # klasik restorasyon yöntemi, DentalOPG-1550 test kutularıyla (~8 dk)
  python degerlendir.py dolgu-ayar      # parlaklık eşiğini DentalOPG doğrulama bölümünde seçer, sonra testte ölçer (~30 dk)
                                        # (models içinde restorasyon tespit modeli varsa o da aynı ölçütle ölçülür)

Seçenekler: --n 20 (her bölümde yalnızca ilk 20 görüntü, hızlı deneme için)
Sonuçlar: veri/sonuclar/degerlendirme_*.json ve veri/sonuclar/degerlendirme_ozet.md (rapor için tablolar)
Örnek görüntüler: veri/onizleme/degerlendirme/
Ekran kartı kullanmaz; eğitim sürerken de çalışır (biraz yavaşlar).
"""
import argparse
import glob
import json
import os
import re
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
VERI = os.path.join(HERE, "veri")
SONUC = os.path.join(VERI, "sonuclar")
ONIZ = os.path.join(VERI, "onizleme", "degerlendirme")
ONBELLEK = os.path.join(VERI, "onbellek")
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from export_onnx import dice, dis_metrik  # noqa: E402
from pipeline import numaralama as N  # noqa: E402
from pipeline.config import CLASS_TO_FDI, NUMARA_BOSLUK  # noqa: E402
from pipeline.models import OnnxMaskRCNNTeethModel, keep_largest_per_class, load_registry  # noqa: E402

YONTEM_ADI = {"nnunet": "nnU-Net", "maskrcnn": "Mask R-CNN", "swinunet": "Swin-Unet"}
GRUPLAR = [("tam (28+ diş)", 28, 99), ("kısmi (16-27)", 16, 27), ("az (15 ve altı)", 0, 15)]


def hata(msg):
    print("\nHATA: " + msg + "\n")
    sys.exit(1)


def kaydet(ad, veri):
    os.makedirs(SONUC, exist_ok=True)
    json.dump(veri, open(os.path.join(SONUC, f"degerlendirme_{ad}.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)


def oku(kaynak, cid):
    img = cv2.imread(os.path.join(VERI, kaynak, "images", cid + ".png"), cv2.IMREAD_GRAYSCALE)
    gt = cv2.imread(os.path.join(VERI, kaynak, "labels", cid + ".png"), cv2.IMREAD_UNCHANGED)
    return img, gt


def splits(kaynak):
    p = os.path.join(VERI, kaynak, "splits.json")
    if not os.path.exists(p):
        hata(f"{p} yok. Önce prepare_data.py ile veriyi hazırlayın.")
    return json.load(open(p))


def ilerleme(i, n, t0, on=""):
    gecen = time.time() - t0
    kalan = gecen / (i + 1) * (n - i - 1)
    print(f"\r    {on}{i + 1}/{n}  (kalan ~{kalan / 60:.0f} dk)   ", end="", flush=True)
    if i + 1 == n:
        print()


def cizim(img, lbl, yazi, renkli=True):
    """Diş etiketlerini renkli ve FDI numaralı çizer; 1400 piksel genişliğe ölçekler."""
    vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    over = vis.copy()
    cols = np.random.default_rng(3).integers(60, 255, size=(64, 3))
    for c in np.unique(lbl):
        if c:
            over[lbl == c] = cols[c % 64] if renkli else (40, 40, 255)
    vis = cv2.addWeighted(over, 0.45, vis, 0.55, 0)
    fs = max(0.5, img.shape[0] / 1400)
    if renkli:
        for c in np.unique(lbl):
            if c:
                ys, xs = np.nonzero(lbl == c)
                cv2.putText(vis, str(CLASS_TO_FDI[int(c)]), (int(xs.mean()) - 12, int(ys.mean()) + 8),
                            cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), max(1, int(fs * 2)), cv2.LINE_AA)
    s = 1400 / vis.shape[1]
    vis = cv2.resize(vis, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    cv2.putText(vis, yazi, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2, cv2.LINE_AA)
    return vis


# ============================================================================ benzerlik
def parmak_izi(yol):
    img = cv2.imread(yol, cv2.IMREAD_GRAYSCALE)
    x = cv2.resize(img, (128, 64), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    return (x - x.mean()) / (x.std() + 1e-6) / np.sqrt(x.size)


def cmd_benzerlik(a):
    print("Benzerlik kontrolü: her test görüntüsü, eğitim + doğrulama görüntülerinin en benzeriyle karşılaştırılıyor")
    sonuc = {}
    for kaynak, ad in (("teeth", "Diş (HITL)"), ("caries", "Çürük (DC1000)")):
        if not os.path.exists(os.path.join(VERI, kaynak, "splits.json")):
            continue
        sp = splits(kaynak)
        tr_ids, te_ids = sp["train"] + sp["val"], sp["test"]
        TR = np.stack([parmak_izi(os.path.join(VERI, kaynak, "images", c + ".png")) for c in tr_ids])
        TE = np.stack([parmak_izi(os.path.join(VERI, kaynak, "images", c + ".png")) for c in te_ids])
        K = TE @ TR.T  # normalleştirilmiş çapraz korelasyon (1 = aynı görüntü)
        en = K.max(1)
        # karşılaştırma için: eğitim görüntülerinin kendi aralarındaki en yüksek benzerlik (kendisi hariç)
        KK = TR @ TR.T
        np.fill_diagonal(KK, -1)
        tr_en = KK.max(1)
        sira = np.argsort(-en)[:5]
        r = dict(test=len(te_ids), egitim=len(tr_ids),
                 test_en_benzer_ortanca=float(np.median(en)), test_en_benzer_max=float(en.max()),
                 egitim_ici_en_benzer_ortanca=float(np.median(tr_en)),
                 esik_099_ustu=int((en > 0.99).sum()), esik_097_ustu=int((en > 0.97).sum()),
                 en_benzer_ciftler=[dict(test=te_ids[i], egitim=tr_ids[int(K[i].argmax())], benzerlik=float(en[i]))
                                    for i in sira])
        sonuc[kaynak] = r
        print(f"  {ad}: {len(te_ids)} test / {len(tr_ids)} eğitim. En yakın eşin benzerliği: ortanca {r['test_en_benzer_ortanca']:.3f}, "
              f"en yüksek {r['test_en_benzer_max']:.3f} (eğitim içinde ortanca {r['egitim_ici_en_benzer_ortanca']:.3f}). "
              f"0,99 üstü: {r['esik_099_ustu']}, 0,97 üstü: {r['esik_097_ustu']}")
        os.makedirs(ONIZ, exist_ok=True)
        i = sira[0]
        t = cv2.imread(os.path.join(VERI, kaynak, "images", te_ids[i] + ".png"), 0)
        e = cv2.imread(os.path.join(VERI, kaynak, "images", tr_ids[int(K[i].argmax())] + ".png"), 0)
        e = cv2.resize(e, (t.shape[1], t.shape[0]))
        v = cv2.resize(np.vstack([t, e]), None, fx=900 / t.shape[1], fy=900 / t.shape[1])
        cv2.putText(v, f"ust: test, alt: en benzer egitim goruntusu ({en[i]:.3f})", (10, 30), 0, 0.8, 255, 2)
        cv2.imwrite(os.path.join(ONIZ, f"benzerlik_{kaynak}.jpg"), v, [cv2.IMWRITE_JPEG_QUALITY, 80])
    kaydet("benzerlik", sonuc)
    return sonuc


# ============================================================================ numara düzeltmesi
def cmd_numara(a):
    reg = load_registry()
    sp = splits("teeth")
    ids = sp["test"] if a.n < 0 else sp["test"][:a.n]
    yontemler = [y for y in ("nnunet", "maskrcnn", "swinunet") if y in reg["teeth"] and reg["teeth"][y].available()]
    if not yontemler:
        hata("models klasöründe diş modeli yok.")
    print(f"Numara düzeltmesi: {len(ids)} test görüntüsü, yöntemler: {', '.join(YONTEM_ADI[y] for y in yontemler)}")
    varyant = [("model", None), ("sira", 0.0), ("sira+bosluk", NUMARA_BOSLUK)]
    sonuc = {}
    os.makedirs(ONIZ, exist_ok=True)
    for y in yontemler:
        model = reg["teeth"][y]
        satir = []
        t0 = time.time()
        for i, cid in enumerate(ids):
            img, gt = oku("teeth", cid)
            if isinstance(model, OnnxMaskRCNNTeethModel):
                ham = model.ham(img)
                once = _maskrcnn_once(model, ham, img.shape)  # predict ile aynı son işlem, ONNX'i tekrar çalıştırmadan
                bolgeler = N.bolgeler_maskrcnn(*ham, img.shape, model.score_thr)
            else:
                prob = model.olasilik(img)
                once = keep_largest_per_class(prob.argmax(0).astype(np.uint8), 32)
                bolgeler = N.bolgeler_semantik(prob)
                del prob
            r = dict(id=cid, dis_sayisi=int(len([c for c in np.unique(gt) if c])))
            haritalar = {"model": once}
            for ad, lam in varyant[1:]:
                N.duzelt(bolgeler, lam)
                haritalar[ad] = keep_largest_per_class(N.etiket_haritasi(bolgeler, img.shape), 32)
            for ad, h in haritalar.items():
                r[ad] = dis_metrik(h, gt)
            satir.append(r)
            kazanc = r["sira+bosluk"]["numara_dogru"] - r["model"]["numara_dogru"]
            if kazanc != 0 and sum(1 for f in os.listdir(ONIZ) if f.startswith(f"numara_{y}_")) < 4:
                v = np.vstack([cizim(img, once, f"{YONTEM_ADI[y]} - once: {r['model']['numara_dogru']}/{r['model']['numara_toplam']} dogru"),
                               cizim(img, haritalar["sira+bosluk"], f"sonra: {r['sira+bosluk']['numara_dogru']}/{r['sira+bosluk']['numara_toplam']} dogru"),
                               cizim(img, gt.astype(np.uint8), "uzman etiketi")])
                cv2.imwrite(os.path.join(ONIZ, f"numara_{y}_{cid}.jpg"), v, [cv2.IMWRITE_JPEG_QUALITY, 80])
            ilerleme(i, len(ids), t0, YONTEM_ADI[y] + ": ")
        sonuc[y] = dict(goruntuler=satir, ozet=_numara_ozet(satir, [v for v, _ in varyant]))
        _numara_yaz(YONTEM_ADI[y], sonuc[y]["ozet"])
    kaydet("numara", sonuc)
    return sonuc


def _maskrcnn_once(model, ham, shape):
    """OnnxMaskRCNNTeethModel.predict'in düzeltmesiz yolu, ham çıktıdan (ONNX'i ikinci kez çalıştırmadan)."""
    boxes, std, scores, masks = ham
    best = {}
    for i in range(len(scores)):
        c = int(std[i])
        if c == 0 or scores[i] < model.score_thr:
            continue
        if c not in best or scores[i] > scores[best[c]]:
            best[c] = i
    lbl = np.zeros(shape, np.uint8)
    conf = np.zeros(shape, np.float32)
    for c, i in best.items():
        m = masks[i, 0]
        if m.shape != tuple(shape):
            m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
        sel = (m > 0.5) & (scores[i] > conf)
        lbl[sel] = c
        conf[sel] = scores[i]
    return keep_largest_per_class(lbl, 32)


def _numara_ozet(satir, varyantlar):
    oz = {}
    for grup, lo, hi in [("hepsi", 0, 99)] + GRUPLAR:
        s = [r for r in satir if lo <= r["dis_sayisi"] <= hi]
        if not s:
            continue
        oz[grup] = {"goruntu": len(s)}
        for v in varyantlar:
            oz[grup][v] = dict(
                fdi_dice=float(np.mean([r[v]["sinif_dice"] for r in s])),
                dis_dice=float(np.mean([r[v]["dis_dice"] for r in s])),
                numara=sum(r[v]["numara_dogru"] for r in s) / max(1, sum(r[v]["numara_toplam"] for r in s)))
    return oz


def _numara_yaz(ad, oz):
    print(f"  {ad}:")
    for grup, d in oz.items():
        parcalar = [f"{v}: FDI {d[v]['fdi_dice']:.3f}, numara %{d[v]['numara'] * 100:.1f}"
                    for v in ("model", "sira", "sira+bosluk")]
        print(f"    {grup:16s} ({d['goruntu']:2d})  " + " | ".join(parcalar))


# ============================================================================ çürük
def _onbellekli(yol, hesapla):
    if os.path.exists(yol):
        return cv2.imread(yol, cv2.IMREAD_UNCHANGED)
    x = hesapla()
    os.makedirs(os.path.dirname(yol), exist_ok=True)
    cv2.imwrite(yol, x)
    return x


def parcalar(m, min_alan=1):
    """Bağlı bileşen etiket haritası; min_alan'dan küçük parçalar 0 yapılır. (etiketler, geçerli etiket listesi)"""
    n, cc, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    gecerli = np.nonzero(st[:, cv2.CC_STAT_AREA] >= min_alan)[0]
    gecerli = gecerli[gecerli > 0]
    if len(gecerli) < n - 1:
        tut = np.zeros(n, bool)
        tut[gecerli] = True
        cc = np.where(tut[cc], cc, 0)
    return cc, gecerli


def ortalama_parca(cc, n, deger):
    """Her parça için 'deger' haritasının ortalaması (vektörel)."""
    alan = np.bincount(cc.ravel(), minlength=n)
    top = np.bincount(cc.ravel(), weights=deger.ravel().astype(np.float64), minlength=n)
    return top / np.maximum(alan, 1)


def son_islem(m, dis, min_alan):
    """Küçük parçaları ve diş bölgesinin (genişletilmiş) dışına düşen parçaları siler."""
    cc, gecerli = parcalar(m, min_alan)
    if len(gecerli) == 0:
        return np.zeros_like(m, bool)
    tut = np.zeros(cc.max() + 1, bool)
    if dis is None:
        tut[gecerli] = True
    else:
        oran = ortalama_parca(cc, len(tut), dis)
        tut[gecerli] = oran[gecerli] >= 0.5
    return tut[cc]


def dokunan(cc, gecerli, hedef):
    """'hedef' maskesine en az bir pikseliyle değen parça sayısı."""
    return len(np.intersect1d(np.unique(cc[hedef]), gecerli))


def cmd_curuk(a):
    reg = load_registry()
    sp = splits("caries")
    ids = sp["test"] if a.n < 0 else sp["test"][:a.n]
    yontemler = [y for y in ("nnunet", "swinunet") if y in reg["lesions"] and reg["lesions"][y].available()]
    if not yontemler:
        hata("models klasöründe çürük modeli yok.")
    dis_model_id = a.dis_modeli if a.dis_modeli in reg["teeth"] and reg["teeth"][a.dis_modeli].available() else None
    print(f"Çürük: {len(ids)} test görüntüsü, yöntemler: {', '.join(YONTEM_ADI[y] for y in yontemler)}; "
          f"diş maskesi: {YONTEM_ADI.get(dis_model_id, 'yok')}")
    print("    (olasılık haritaları veri/onbellek klasörüne kaydedilir; ikinci çalıştırma çok daha hızlıdır)")
    varyantlar = [y for y in yontemler] + [y + "+son" for y in yontemler]
    if len(yontemler) == 2:
        varyantlar += ["topluluk", "topluluk+son"]
    say = {v: dict(tp=0, fp=0, fn=0, dice=[], gt_lez=0, gt_bulunan=0, tahmin_lez=0, tahmin_dogru=0) for v in varyantlar}
    t0 = time.time()
    for i, cid in enumerate(ids):
        img, gt = oku("caries", cid)
        gt = gt > 0
        P = {}
        for y in yontemler:
            P[y] = _onbellekli(os.path.join(ONBELLEK, "curuk", y, cid + ".png"),
                               lambda: (reg["lesions"][y].olasilik(img)[1] * 255).round().astype(np.uint8)).astype(np.float32) / 255
        dis = None
        if dis_model_id:
            d = _onbellekli(os.path.join(ONBELLEK, "curuk", "dis_" + dis_model_id, cid + ".png"),
                            lambda: (reg["teeth"][dis_model_id].predict(img, {"numara_duzeltme": False})[0] > 0).astype(np.uint8) * 255)
            r = max(3, int(0.008 * img.shape[1]))  # çürük diş kenarında olabilir: maske biraz genişletilir
            dis = cv2.dilate(d, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
        min_alan = max(10, int(80 * img.size / (1435 * 2943)))
        maskeler = {}
        for y in yontemler:
            maskeler[y] = P[y] > 0.5
            maskeler[y + "+son"] = son_islem(maskeler[y], dis, min_alan)
        if len(yontemler) == 2:
            maskeler["topluluk"] = (P[yontemler[0]] + P[yontemler[1]]) / 2 > 0.5
            maskeler["topluluk+son"] = son_islem(maskeler["topluluk"], dis, min_alan)
        gcc, ggec = parcalar(gt, 20)
        for v, m in maskeler.items():
            s = say[v]
            s["tp"] += int((m & gt).sum())
            s["fp"] += int((m & ~gt).sum())
            s["fn"] += int((~m & gt).sum())
            s["dice"].append(dice(m, gt))
            s["gt_lez"] += len(ggec)
            s["gt_bulunan"] += dokunan(gcc, ggec, m)
            tcc, tgec = parcalar(m, 5)  # tahmin edilen her parça sayılır: son işlemsiz yöntemlerin küçük yanlış alarmları da
            s["tahmin_lez"] += len(tgec)
            s["tahmin_dogru"] += dokunan(tcc, tgec, gt)
        if i < 3:
            v = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            ov = v.copy()
            ov[maskeler[varyantlar[-1]]] = (40, 40, 255)
            v = cv2.addWeighted(ov, 0.5, v, 0.5, 0)
            cs, _ = cv2.findContours(gt.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(v, cs, -1, (60, 220, 60), 3)
            if dis is not None:
                cs, _ = cv2.findContours(dis.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(v, cs, -1, (255, 200, 0), 1)
            v = cv2.resize(v, None, fx=1400 / v.shape[1], fy=1400 / v.shape[1], interpolation=cv2.INTER_AREA)
            cv2.putText(v, f"{varyantlar[-1]} (kirmizi), uzman (yesil), dis bolgesi (mavi)", (15, 35), 0, 0.9, (0, 255, 255), 2)
            os.makedirs(ONIZ, exist_ok=True)
            cv2.imwrite(os.path.join(ONIZ, f"curuk_{cid}.jpg"), v, [cv2.IMWRITE_JPEG_QUALITY, 80])
        ilerleme(i, len(ids), t0)
    oz = {}
    for v, s in say.items():
        duy = s["gt_bulunan"] / max(1, s["gt_lez"])
        kes = s["tahmin_dogru"] / max(1, s["tahmin_lez"])
        oz[v] = dict(goruntu_dice=float(np.mean(s["dice"])), toplam_dice=2 * s["tp"] / max(1, 2 * s["tp"] + s["fp"] + s["fn"]),
                     lezyon_duyarlilik=duy, lezyon_kesinlik=kes, lezyon_f1=2 * duy * kes / max(1e-9, duy + kes),
                     gt_lezyon=s["gt_lez"], tahmin_lezyon=s["tahmin_lez"])
    print(f"  {'yöntem':16s} görüntü Dice  toplam Dice  lezyon duyarlılık  kesinlik    F1")
    for v, d in oz.items():
        print(f"  {v:16s}    {d['goruntu_dice']:.3f}        {d['toplam_dice']:.3f}         {d['lezyon_duyarlilik']:.3f}        "
              f"{d['lezyon_kesinlik']:.3f}   {d['lezyon_f1']:.3f}")
    sonuc = dict(goruntu=len(ids), dis_maskesi=dis_model_id, ozet=oz)
    kaydet("curuk", sonuc)
    return sonuc


# ============================================================================ DentalOPG restorasyon
SINIF_TUR = {5: "filling", 2: "crown", 11: "root_canal", 1: "bridge"}  # data.yaml: Filling, Cap, Rootcanel, Bridge
TUR_ID = {"filling": 2, "root_canal": 3, "crown": 4, "bridge": 4}       # uygulamanın lezyon kodları
TUR_TR = {"filling": "Dolgu", "crown": "Kron", "root_canal": "Kanal dolgusu", "bridge": "Köprü"}


def _anahtar(s):
    return re.sub(r"[^a-z0-9]", "", s.lower())


def dopg_liste(bolum, n=-1):
    """DentalOPG etiket dosyaları ve tam çözünürlüklü orijinalleri: [(etiket, orijinal)], eşleşmeyen sayısı."""
    kok = os.path.join(HERE, "ham", "dentalopg")
    yolo = [d for d in glob.glob(os.path.join(kok, "**", "data.yaml"), recursive=True)]
    if not yolo:
        hata(f"{kok} içinde data.yaml bulunamadı. DentalOPG-1550'yi indirip açın.")
    yolo = os.path.dirname(yolo[0])
    orj_dir, en_cok = None, 0
    for d, _, f in os.walk(kok):  # orijinaller: YOLO klasörü dışında en çok görüntü içeren klasör
        if d.startswith(yolo):
            continue
        k = sum(x.lower().endswith((".jpg", ".png", ".bmp", ".jpeg")) for x in f)
        if k > en_cok:
            orj_dir, en_cok = d, k
    if orj_dir is None:
        hata("Orijinal (tam çözünürlüklü) görüntü klasörü bulunamadı.")
    orj, zaman = {}, {}
    for f in os.listdir(orj_dir):
        st = os.path.splitext(f)[0]
        orj[_anahtar(st)] = os.path.join(orj_dir, f)
        m = re.search(r"(\d{14})", st)
        if m:
            zaman.setdefault(m.group(1), []).append(os.path.join(orj_dir, f))
    bolumler = ["train", "valid", "test"] if bolum == "hepsi" else [bolum]
    etiketler = []
    for b in bolumler:
        etiketler += sorted(glob.glob(os.path.join(yolo, b, "labels", "*.txt")))
    if n > 0:
        etiketler = etiketler[:n]
    liste, eslesmeyen = [], 0
    for lp in etiketler:
        st = os.path.splitext(os.path.basename(lp))[0]
        temel = re.split(r"_(bmp|jpg|jpeg|png)_|\.rf\.", st)[0]
        yol = orj.get(_anahtar(temel))
        if yol is None:
            m = re.search(r"(\d{14})", temel)
            if m and len(zaman.get(m.group(1), [])) == 1:
                yol = zaman[m.group(1)][0]
        if yol is None:
            eslesmeyen += 1
        else:
            liste.append((lp, yol))
    return liste, eslesmeyen


def dopg_hazirla(lp, yol, reg, dm):
    """Görüntü, diş haritası, kemik ölçümleri (önbellekli) ve uzman kutuları."""
    from pipeline import bone_loss
    img = cv2.imread(yol, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    H, W = img.shape
    kutular = []
    for satir in open(lp).read().split("\n"):
        p = satir.split()
        if len(p) == 5 and int(p[0]) in SINIF_TUR:
            c, x, y, w, h = int(p[0]), *map(float, p[1:])
            kutular.append((SINIF_TUR[c], max(0, int((x - w / 2) * W)), max(0, int((y - h / 2) * H)),
                            min(W, int((x + w / 2) * W) + 1), min(H, int((y + h / 2) * H) + 1)))
    ad = os.path.splitext(os.path.basename(lp))[0][:80]
    tp = os.path.join(ONBELLEK, "dolgu", dm, ad + ".png")
    bp = os.path.join(ONBELLEK, "dolgu", dm, ad + ".json")
    if os.path.exists(tp) and os.path.exists(bp):
        teeth = cv2.imread(tp, cv2.IMREAD_UNCHANGED)
        bone = json.load(open(bp))
    else:
        teeth = reg["teeth"][dm].predict(img, {"numara_duzeltme": False})[0]
        bone, _ = bone_loss.measure_image(img, teeth)
        os.makedirs(os.path.dirname(tp), exist_ok=True)
        cv2.imwrite(tp, teeth)
        json.dump(bone, open(bp, "w"), default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return img, teeth, bone, kutular


def _bos_sayac():
    return dict(kutu={t: dict(toplam=0, bulunan=0, tur_dogru=0) for t in SINIF_TUR.values()},
                bil=dict(toplam=0, dogru=0), gor=dict(rest_var=0, rest_var_bulundu=0, rest_yok=0, rest_yok_temiz=0))


def _say(sayac, rest, kutular):
    H, W = rest.shape
    kutu_maske = np.zeros((H, W), bool)
    for tur, x0, y0, x1, y1 in kutular:
        kutu_maske[y0:y1, x0:x1] = True
        ic = rest[y0:y1, x0:x1]
        k = sayac["kutu"][tur]
        k["toplam"] += 1
        if (ic > 0).sum() >= max(30, 0.05 * ic.size):
            k["bulunan"] += 1
            vals, cnt = np.unique(ic[ic > 0], return_counts=True)
            k["tur_dogru"] += int(vals[np.argmax(cnt)] == TUR_ID[tur])
    rcc, rgec = parcalar(rest > 0, 30)
    if len(rgec):
        oran = ortalama_parca(rcc, rcc.max() + 1, kutu_maske)
        sayac["bil"]["toplam"] += len(rgec)
        sayac["bil"]["dogru"] += int((oran[rgec] >= 0.3).sum())
    g = sayac["gor"]
    if kutular:
        g["rest_var"] += 1
        g["rest_var_bulundu"] += int(len(rgec) > 0)
    else:
        g["rest_yok"] += 1
        g["rest_yok_temiz"] += int(len(rgec) == 0)


def _ozetle(sayac):
    k = sayac["kutu"]
    top = sum(x["toplam"] for x in k.values())
    bul = sum(x["bulunan"] for x in k.values())
    duy = bul / max(1, top)
    kes = sayac["bil"]["dogru"] / max(1, sayac["bil"]["toplam"])
    g = sayac["gor"]
    return dict(duyarlilik=duy, kesinlik=kes, f1=2 * duy * kes / max(1e-9, duy + kes), bolge=sayac["bil"]["toplam"],
                gor_duyarlilik=g["rest_var_bulundu"] / max(1, g["rest_var"]),
                ozgulluk=g["rest_yok_temiz"] / max(1, g["rest_yok"]), rest_var=g["rest_var"], rest_yok=g["rest_yok"],
                tur={t: dict(kutu=x["toplam"], duyarlilik=x["bulunan"] / x["toplam"],
                             tur_dogrulugu=x["tur_dogru"] / max(1, x["bulunan"])) for t, x in k.items() if x["toplam"]})


def dopg_olc(liste, reg, dm, ayarlar, onizle=None, etiket="", dedektor=None):
    """Her ayar (t_min, delta) için ölçüm. Aynı görüntüde eşik başına adaylar bir kez hesaplanır.
    dedektor verilirse eğitilmiş tespit modeli de aynı ölçütle "dedektor" anahtarıyla ölçülür."""
    from pipeline.restorations import adaylar, otsu_esigi
    sayac = {a_: _bos_sayac() for a_ in ayarlar}
    if dedektor is not None:
        sayac["dedektor"] = _bos_sayac()
    tani = dict(dis_sayisi=[], dolgu_kutu_dis_icinde=[], dolgu_kutu_parlaklik=[])
    t0, ciz = time.time(), 0
    for i, (lp, yol) in enumerate(liste):
        h = dopg_hazirla(lp, yol, reg, dm)
        if h is None:
            continue
        img, teeth, bone, kutular = h
        tani["dis_sayisi"].append(len([c for c in np.unique(teeth) if c]))
        for tur, x0, y0, x1, y1 in kutular:
            if tur == "filling":
                tani["dolgu_kutu_dis_icinde"].append(float((teeth[y0:y1, x0:x1] > 0).mean()))
                tani["dolgu_kutu_parlaklik"].append(float(np.percentile(img[y0:y1, x0:x1], 95)))
        otsu = otsu_esigi(img, teeth)
        onb, aday_esik = {}, {}
        for (tm, dl) in ayarlar:
            rest = np.zeros(img.shape, np.uint8)
            if otsu is not None:
                T = max(tm, otsu)
                if T not in aday_esik:
                    aday_esik[T] = adaylar(img, teeth, bone, T, onb)
                for c in aday_esik[T]:
                    if c["ort"] - c["dis_ort"] >= dl:
                        rest[c["ys"], c["xs"]] = c["etiket"]
            _say(sayac[(tm, dl)], rest, kutular)
            if onizle == (tm, dl) and ciz < 6 and kutular:
                _dolgu_ciz(img, teeth, rest, kutular, os.path.join(ONIZ, f"dolgu_{ciz}.jpg"))
                if dedektor is None:
                    ciz += 1
        if dedektor is not None:
            rest = dedektor.predict(img)
            _say(sayac["dedektor"], rest, kutular)
            if ciz < 6 and kutular:
                _dolgu_ciz(img, teeth, rest, kutular, os.path.join(ONIZ, f"dolgu_dedektor_{ciz}.jpg"),
                           "yesil kutu: uzman | kirmizi dolgu, turuncu kron, mavi kanal: Faster R-CNN + Otsu")
                ciz += 1
        ilerleme(i, len(liste), t0, etiket)
    td = {}
    if tani["dis_sayisi"]:
        td["ortalama_dis"] = float(np.mean(tani["dis_sayisi"]))
    if tani["dolgu_kutu_dis_icinde"]:
        td["dolgu_kutusu_dis_icinde"] = float(np.mean(tani["dolgu_kutu_dis_icinde"]))
        td["dolgu_kutusu_parlaklik_ortanca"] = float(np.median(tani["dolgu_kutu_parlaklik"]))
    return {a_: _ozetle(s_) for a_, s_ in sayac.items()}, td


def _dolgu_ciz(img, teeth, rest, kutular, yol, yazi="yesil kutu: uzman | kirmizi dolgu, turuncu kron, mavi kanal: klasik yontem"):
    H, W = img.shape
    v = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    ov = v.copy()
    for kod, rk in {2: (40, 40, 255), 3: (255, 120, 0), 4: (0, 200, 255)}.items():
        ov[rest == kod] = rk
    v = cv2.addWeighted(ov, 0.6, v, 0.4, 0)
    cs, _ = cv2.findContours((teeth > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(v, cs, -1, (230, 230, 230), 1)
    for tur, x0, y0, x1, y1 in kutular:
        cv2.rectangle(v, (x0, y0), (x1, y1), (60, 220, 60), 3)
        cv2.putText(v, TUR_TR[tur], (x0, y0 - 6), 0, 0.9, (60, 220, 60), 2)
    v = cv2.resize(v, None, fx=1400 / W, fy=1400 / W, interpolation=cv2.INTER_AREA)
    cv2.putText(v, yazi, (15, 30), 0, 0.75, (0, 255, 255), 2)
    os.makedirs(os.path.dirname(yol), exist_ok=True)
    cv2.imwrite(yol, v, [cv2.IMWRITE_JPEG_QUALITY, 80])


def _dolgu_yaz(baslik, oz):
    print(f"  {baslik}: kutu duyarlılığı %{100 * oz['duyarlilik']:.1f}, kesinlik %{100 * oz['kesinlik']:.1f}, F1 {oz['f1']:.3f}; "
          f"görüntü düzeyinde duyarlılık %{100 * oz['gor_duyarlilik']:.1f}, özgüllük %{100 * oz['ozgulluk']:.1f}")
    for t, x in oz["tur"].items():
        print(f"      {TUR_TR[t]:14s} {x['kutu']:4d} kutu   bulunan %{100 * x['duyarlilik']:5.1f}   türü doğru %{100 * x['tur_dogrulugu']:5.1f}")


def cmd_dolgu(a):
    """Test bölümünde: varsayılan eşik (sentetik veriye göre) ve geçerli ayar (restorasyon_ayar.json)."""
    from pipeline.restorations import DELTA, T_MIN, ayar
    reg = load_registry()
    dm = a.dis_modeli if a.dis_modeli in reg["teeth"] and reg["teeth"][a.dis_modeli].available() else None
    if dm is None:
        hata(f"Diş modeli '{a.dis_modeli}' bulunamadı (models klasörü).")
    liste, esl = dopg_liste("test", a.n)
    varsayilan, gecerli = (float(T_MIN), float(DELTA)), ayar()
    ayarlar = [varsayilan] + ([gecerli] if gecerli != varsayilan else [])
    ded = reg.get("restorations", {}).get("dedektor")
    ded = ded if ded is not None and ded.available() else None
    print(f"DentalOPG restorasyon ölçümü: {len(liste)} test görüntüsü, diş modeli {YONTEM_ADI[dm]}"
          + (", tespit modeli (Faster R-CNN) dahil" if ded else ""))
    sonuc, td = dopg_olc(liste, reg, dm, ayarlar, onizle=gecerli, dedektor=ded)
    _dolgu_yaz(f"varsayılan eşik ({varsayilan[0]:.0f})", sonuc[varsayilan])
    if gecerli != varsayilan:
        _dolgu_yaz(f"kalibre eşik ({gecerli[0]:.0f}, fark {gecerli[1]:.0f})", sonuc[gecerli])
    if ded:
        _dolgu_yaz("Faster R-CNN + Otsu", sonuc["dedektor"])
    if td:
        print(f"  Tanı: diş modeli görüntü başına ortalama {td.get('ortalama_dis', 0):.1f} diş buldu; uzman dolgu kutularının "
              f"%{100 * td.get('dolgu_kutusu_dis_icinde', 0):.0f}'i diş maskesinde; kutulardaki parlak piksellerin ortancası "
              f"{td.get('dolgu_kutusu_parlaklik_ortanca', 0):.0f}.")
    if esl:
        print(f"  Not: {esl} etiket dosyasının orijinal görüntüsü bulunamadı, atlandı.")
    kayit = dict(goruntu=len(liste), eslesmeyen=esl, dis_modeli=dm, bolum="test", tani=td,
                 varsayilan=dict(t_min=varsayilan[0], delta=varsayilan[1], **sonuc[varsayilan]))
    if gecerli != varsayilan:
        kayit["kalibre"] = dict(t_min=gecerli[0], delta=gecerli[1], **sonuc[gecerli])
    if ded:
        kayit["dedektor"] = dict(sonuc["dedektor"])
    eski = os.path.join(SONUC, "degerlendirme_dolgu.json")
    if os.path.exists(eski):
        try:
            k = json.load(open(eski, encoding="utf-8")).get("kalibrasyon")
            if k:
                kayit["kalibrasyon"] = k
        except Exception:
            pass
    kaydet("dolgu", kayit)
    return kayit


def cmd_dolgu_ayar(a):
    """Eşiği DentalOPG doğrulama (valid) bölümünde seçer, models/restorasyon_ayar.json'a yazar, testte ölçer."""
    from pipeline.config import MODELS_DIR
    reg = load_registry()
    dm = a.dis_modeli if a.dis_modeli in reg["teeth"] and reg["teeth"][a.dis_modeli].available() else None
    if dm is None:
        hata(f"Diş modeli '{a.dis_modeli}' bulunamadı (models klasörü).")
    liste, _ = dopg_liste("valid", a.n)
    izgara = [(float(t), float(d)) for t in (120, 135, 150, 165, 180, 200, 215, 232) for d in (0, 20, 40, 60)]
    print(f"Restorasyon eşiği kalibrasyonu: DentalOPG doğrulama bölümü, {len(liste)} görüntü, {len(izgara)} ayar")
    print("    (diş haritaları önbelleğe alınır; ilk geçiş uzun, sonrakiler hızlıdır)")
    sonuc, _ = dopg_olc(liste, reg, dm, izgara)
    sira = sorted(izgara, key=lambda k: (sonuc[k]["f1"], sonuc[k]["ozgulluk"]), reverse=True)
    # F1'i en iyiye 0,01'den yakın olanlar arasında yanlış alarmı en az olanı (özgüllüğü en yüksek) seç
    en_iyi_f1 = sonuc[sira[0]]["f1"]
    yakin = [k for k in sira if sonuc[k]["f1"] >= en_iyi_f1 - 0.01]
    en = max(yakin, key=lambda k: (sonuc[k]["ozgulluk"], sonuc[k]["f1"]))
    print("  En iyi 8 ayar (doğrulama):   eşik  fark   duyarlılık  kesinlik   F1    özgüllük")
    for k in sira[:8]:
        o = sonuc[k]
        print(f"                              {k[0]:4.0f}  {k[1]:4.0f}     %{100 * o['duyarlilik']:5.1f}    %{100 * o['kesinlik']:5.1f}  "
              f"{o['f1']:.3f}   %{100 * o['ozgulluk']:5.1f}")
    json.dump(dict(t_min=en[0], delta=en[1], kaynak=f"DentalOPG-1550 valid ({len(liste)} görüntü)",
                   dogrulama_f1=sonuc[en]["f1"]), open(os.path.join(MODELS_DIR, "restorasyon_ayar.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(f"  Seçilen: eşik {en[0]:.0f}, fark {en[1]:.0f} (F1 en iyiye 0,01'den yakın ayarlar içinde özgüllüğü en yüksek)"
          f"  ->  models\\restorasyon_ayar.json (uygulama bunu kullanır)")
    kaydet("dolgu", dict(kalibrasyon=dict(goruntu=len(liste), izgara=[dict(t_min=k[0], delta=k[1], **{x: sonuc[k][x] for x in
                                                                                                    ("duyarlilik", "kesinlik", "f1", "ozgulluk")})
                                                                          for k in izgara], secilen=dict(t_min=en[0], delta=en[1]))))
    return cmd_dolgu(a)


# ============================================================================ özet (rapor tabloları)
def ozet_yaz():
    def yukle(ad):
        p = os.path.join(SONUC, f"degerlendirme_{ad}.json")
        return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None
    md = ["# Değerlendirme özeti", ""]
    n = yukle("numara")
    if n:
        md += ["## Diş segmentasyonu ve FDI numaralama (HITL test seti)", "",
               "| Yöntem | Son işlem | Diş Dice | FDI Dice | Numara doğruluğu |", "|---|---|---|---|---|"]
        for y, d in n.items():
            for v, ad in (("model", "yok"), ("sira", "sıra kısıtı"), ("sira+bosluk", "sıra + boşluk")):
                h = d["ozet"]["hepsi"][v]
                md.append(f"| {YONTEM_ADI[y]} | {ad} | {h['dis_dice']:.3f} | {h['fdi_dice']:.3f} | %{100 * h['numara']:.1f} |")
        md += ["", "Diş sayısına göre numara doğruluğu (önce → sıra + boşluk):", "",
               "| Yöntem | " + " | ".join(g for g, _, _ in GRUPLAR) + " |", "|---" * (len(GRUPLAR) + 1) + "|"]
        for y, d in n.items():
            hucre = []
            for g, _, _ in GRUPLAR:
                x = d["ozet"].get(g)
                hucre.append(f"%{100 * x['model']['numara']:.1f} → %{100 * x['sira+bosluk']['numara']:.1f} ({x['goruntu']})" if x else "-")
            md.append(f"| {YONTEM_ADI[y]} | " + " | ".join(hucre) + " |")
        md.append("")
    c = yukle("curuk")
    if c:
        md += [f"## Çürük segmentasyonu (DC1000 test seti, {c['goruntu']} görüntü)", "",
               "| Yöntem | Görüntü başına Dice | Toplam Dice | Lezyon duyarlılığı | Lezyon kesinliği | F1 |", "|---|---|---|---|---|---|"]
        for v, d in c["ozet"].items():
            ad = v.replace("nnunet", "nnU-Net").replace("swinunet", "Swin-Unet").replace("+son", " + son işlem")
            md.append(f"| {ad} | {d['goruntu_dice']:.3f} | {d['toplam_dice']:.3f} | {d['lezyon_duyarlilik']:.3f} | "
                      f"{d['lezyon_kesinlik']:.3f} | {d['lezyon_f1']:.3f} |")
        md.append("")
    d = yukle("dolgu")
    if d and "varsayilan" in d:
        md += [f"## Restorasyon tespiti (DentalOPG-1550 test bölümü, {d['goruntu']} görüntü)", "",
               "| Yöntem | Tür | Uzman kutusu | Duyarlılık | Tür doğruluğu |", "|---|---|---|---|---|"]
        for anahtar, ad in (("varsayilan", "klasik, varsayılan eşik"), ("kalibre", "klasik, kalibre eşik"), ("dedektor", "Faster R-CNN + Otsu")):
            x = d.get(anahtar)
            if not x:
                continue
            ad = f"{ad} ({x['t_min']:.0f})" if "t_min" in x else ad
            for t, y in x["tur"].items():
                md.append(f"| {ad} | {TUR_TR[t]} | {y['kutu']} | %{100 * y['duyarlilik']:.1f} | %{100 * y['tur_dogrulugu']:.1f} |")
        md.append("")
        for anahtar, ad in (("varsayilan", "Varsayılan eşik"), ("kalibre", "Kalibre eşik"), ("dedektor", "Faster R-CNN + Otsu")):
            x = d.get(anahtar)
            if x:
                ayar_ = f" ({x['t_min']:.0f}, fark {x['delta']:.0f})" if "t_min" in x else ""
                md.append(f"- {ad}{ayar_}: kutu duyarlılığı %{100 * x['duyarlilik']:.1f}, "
                          f"kesinlik %{100 * x['kesinlik']:.1f}, F1 {x['f1']:.3f}; görüntü düzeyinde duyarlılık "
                          f"%{100 * x['gor_duyarlilik']:.1f}, özgüllük %{100 * x['ozgulluk']:.1f}.")
        if d.get("kalibrasyon"):
            k = d["kalibrasyon"]
            md.append(f"- Eşik, doğrulama bölümünde ({k['goruntu']} görüntü) F1'e göre seçildi: {k['secilen']['t_min']:.0f} "
                      f"(fark {k['secilen']['delta']:.0f}).")
        md.append("")
    b = yukle("benzerlik")
    if b:
        md += ["## Test / eğitim benzerlik kontrolü", ""]
        for k, x in b.items():
            md.append(f"- {k}: en yakın eğitim görüntüsüne benzerlik ortanca {x['test_en_benzer_ortanca']:.3f}, en yüksek "
                      f"{x['test_en_benzer_max']:.3f} (eğitim görüntülerinin kendi arasında ortanca {x['egitim_ici_en_benzer_ortanca']:.3f}); "
                      f"0,99 üstü {x['esik_099_ustu']} görüntü.")
        md.append("")
    os.makedirs(SONUC, exist_ok=True)
    open(os.path.join(SONUC, "degerlendirme_ozet.md"), "w", encoding="utf-8").write("\n".join(md))
    print(f"\nÖzet tablolar: egitim\\veri\\sonuclar\\degerlendirme_ozet.md")


def main():
    ap = argparse.ArgumentParser(description="Pano-KDS son değerlendirme")
    ap.add_argument("komut", choices=["hepsi", "benzerlik", "numara", "curuk", "dolgu", "dolgu-ayar", "ozet"])
    ap.add_argument("--n", type=int, default=-1, help="her bölümde en fazla bu kadar görüntü (-1 = hepsi)")
    ap.add_argument("--dis-modeli", default=None, help="çürük ve dolgu için diş maskesi veren model")
    ap.add_argument("--bolum", default="test", choices=["test", "valid", "train", "hepsi"], help="DentalOPG bölümü")
    a = ap.parse_args()
    t0 = time.time()
    if a.komut in ("hepsi", "benzerlik"):
        cmd_benzerlik(a)
    if a.komut in ("hepsi", "numara"):
        cmd_numara(a)
    if a.komut in ("hepsi", "curuk"):
        a.dis_modeli = a.dis_modeli or "swinunet"
        cmd_curuk(a)
    if a.komut in ("hepsi", "dolgu", "dolgu-ayar"):
        a.dis_modeli = a.dis_modeli if a.komut != "hepsi" and a.dis_modeli else "maskrcnn"
        cmd_dolgu_ayar(a) if a.komut == "dolgu-ayar" else cmd_dolgu(a)
    ozet_yaz()
    print(f"Toplam süre: {(time.time() - t0) / 60:.0f} dk")


if __name__ == "__main__":
    main()
