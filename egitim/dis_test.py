"""
Dış test: modeller, eğitimde hiç görmedikleri başka ülke ve cihazlardan gelen panoramik röntgenlerde ölçülür.

  python dis_test.py numara curuk --cekirdek 6   # ekran kartında eğitim sürerken: numaralama ve çürük
  python dis_test.py restorasyon                 # dolgu/kron/kanal (tespit modeli eğitildikten sonra)
  python dis_test.py                             # hepsi

Seçenekler:
  --curuk-modelleri swinunet,nnunet   sırayla ölçülür; ikisi de ölçülünce birleşimi de hesaplanır
                                      (Swin-Unet ~5 sn/görüntü, nnU-Net ~15-20 sn/görüntü)
  --dis-modeli maskrcnn               numaralama ve klasik yöntem için diş modeli (uygulamanın varsayılanı)
  --cekirdek 6                        işlemci çekirdeği sınırı (ekran kartında eğitim sürerken önerilir)
  --n 20                              her veri setinden ilk 20 görüntü (hızlı deneme)
Tahminler veri/onbellek/dis altına kaydedilir: yarıda kesilirse aynı komut kaldığı yerden hızla devam eder.

Veri setleri (egitim/ham altında) ve ölçülen bulgular:
  dentex          Türkiye, 3 kurum: çürük (çürük + derin çürük, diş düzeyinde) ve FDI numaralama  [doğrulama 50 + test 250]
  mopg7           Bangladeş, 4 klinik: kron, kanal dolgusu, çürük                                   [test bölümü]
  restorasyon_pk  Pakistan + Tayland: dolgu, kron/köprü, kanal dolgusu                              [doğrulama + test]
  dentalopg       DentalOPG test bölümü: çürük (çürük modeli bu veriyle eğitilmedi)

Ölçüt (her bulgu türü ayrı):
  duyarlılık  uzman bölgelerinden (kutu/poligon) bulunanların oranı. Bölgenin içinde o türden yeterli tahmin pikseli varsa
              bulunmuş sayılır: restorasyonda bölgenin %5'i, çürükte %1'i (DENTEX çürük etiketi dişin tamamını çevreler).
  kesinlik    tahmin edilen bölgelerden (bağlı bileşen) en az %30'u aynı türden bir uzman bölgesine düşenlerin oranı.
  F1          ikisinin harmonik ortalaması. Hedef: her türde F1 >= 0,70.
  Bir veri setinin etiketlemediği türler o sette ölçülmez (ör. MOPG-7'de dolgu etiketi yok: dolgu tahminleri sayılmaz).
Eğitim görüntülerinin kopyası olabilecek görüntüler (benzerlik >= 0,985) ölçümden çıkarılır ve raporlanır.
Sonuçlar: veri/sonuclar/dis_test.json ve dis_test_ozet.md; örnek görüntüler: veri/onizleme/dis_test/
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
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

import degerlendir as D  # noqa: E402
from pipeline.config import CLASS_TO_FDI  # noqa: E402
from pipeline.dis_kirp import bolge_disi  # noqa: E402

KOD = {"filling": 2, "root_canal": 3, "crown": 4, "implant": 5}   # uygulamanın lezyon haritası kodları
REST = ("filling", "crown", "root_canal")
TR = {"filling": "Dolgu", "crown": "Kron", "root_canal": "Kanal dolgusu", "caries": "Çürük", "implant": "İmplant",
      "restorasyon": "Restorasyon (türden bağımsız)"}
YONTEM = {"dedektor": "Faster R-CNN", "dedektor_test": "Faster R-CNN (yalnız test bölümü)",
          "dedektor_kal": "Faster R-CNN, türe özel eşik (Pakistan/Tayland doğrulamasında seçildi; orada yalnız test)",
          "dedektor_kron": "Faster R-CNN, kron/dolgu kuralıyla (Pakistan/Tayland doğrulamasında seçildi; orada yalnız test)",
          "klasik": "Klasik eşik", "nnunet": "nnU-Net", "swinunet": "Swin-Unet",
          "dis": "Diş sınıflandırıcı", "dis_dentex": "Diş sınıflandırıcı (DENTEX ile eğitilmiş)",
          "topluluk": "nnU-Net + Swin-Unet", "maskrcnn": "Mask R-CNN"}
KAYNAK = {"dentex": "DENTEX (Türkiye)", "mopg7": "MOPG-7 (Bangladeş)", "restorasyon_pk": "Pakistan + Tayland",
          "dentalopg": "DentalOPG test"}
BOLUMLER = ("train", "val", "valid", "test")
GORUNTU = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
KOPYA_ESIGI = 0.985
HEDEF = 0.70


def ham():
    return os.path.join(D.HERE, "ham")


def asc(s):
    """OpenCV yazıları için Türkçe harfler ASCII'ye."""
    return s.translate(str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU"))


def onb(*p):
    return os.path.join(D.ONBELLEK, "dis", *p)


def oniz():
    return os.path.join(D.VERI, "onizleme", "dis_test")


# ============================================================================ etiketler
def tur_bul(ad):
    """Veri setinin sınıf adından bizim bulgu türümüz (None: ölçülmez)."""
    a = str(ad).lower()
    if "implant" in a:
        return "implant"   # yalnızca model implantı tanıyorsa ölçülür; tanımıyorsa bölgesi sayılmaz
    if "post" in a:
        return None
    if re.search(r"carie|carious|cavit|decay", a):
        return "caries"
    if "fill" in a:
        return "filling"
    if re.search(r"crown|bridge|prosth|\bcap\b", a):
        return "crown"
    if re.search(r"root|\brct\b|endodon", a):
        return "root_canal"
    return None


def yaml_adlar(yol):
    s = open(yol, encoding="utf-8", errors="replace").read()
    m = re.search(r"^names:\s*\[(.*?)\]", s, re.M | re.S)
    if m:
        return {i: x.strip().strip("'\"") for i, x in enumerate(m.group(1).split(","))}
    m = re.search(r"^names:[ \t]*\n((?:(?:[ \t]+\S|- ).*(?:\n|$))+)", s, re.M)
    out = {}
    if m:
        for satir in m.group(1).splitlines():
            satir = satir.strip()
            k = re.match(r"(\d+)\s*:\s*(.*)", satir)
            if k:
                out[int(k.group(1))] = k.group(2).strip().strip("'\"")
            elif satir.startswith("- "):
                out[len(out)] = satir[2:].strip().strip("'\"")
    return out


def eslesme(yaml_yol, izinli):
    adlar = yaml_adlar(yaml_yol)
    es = {i: tur_bul(a) for i, a in adlar.items()}
    es = {i: t for i, t in es.items() if t in izinli}
    return adlar, es


YOKSAY_ADI = r"implant|post"   # modelin tanımadığı restorasyon türleri: bu bölgelere düşen tahminler sayılmaz


def yolo_bolgeler(lp, W, H, es, yoksay=()):
    out = []
    if not lp or not os.path.exists(lp):
        return out
    for satir in open(lp, encoding="utf-8", errors="replace").read().splitlines():
        p = satir.split()
        if len(p) < 5:
            continue
        sinif = int(float(p[0]))
        tur = es.get(sinif) or ("yoksay" if sinif in yoksay else None)
        if tur is None:
            continue
        v = list(map(float, p[1:]))
        if len(v) == 4:
            x, y, w, h = v
            x0, y0, x1, y1 = (x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H
        else:  # YOLO poligon biçimi
            xs, ys = np.array(v[0::2]) * W, np.array(v[1::2]) * H
            x0, y0, x1, y1 = xs.min(), ys.min(), xs.max(), ys.max()
        x0, y0, x1, y1 = max(0, int(x0)), max(0, int(y0)), min(W, int(np.ceil(x1))), min(H, int(np.ceil(y1)))
        if x1 - x0 >= 2 and y1 - y0 >= 2:
            out.append(dict(tur=tur, kutu=(x0, y0, x1, y1)))
    return out


def yolo_seti(kok, bolumler):
    """(bölüm, ad) anahtarıyla görüntü ve etiket dosyaları eşlenir."""
    def bolum(p):
        for parca in reversed(os.path.relpath(p, kok).replace("\\", "/").split("/")[:-1]):
            if parca.lower() in BOLUMLER:
                return parca.lower()
        return None
    etiket = {}
    for p in glob.glob(os.path.join(kok, "**", "*.txt"), recursive=True):
        etiket[(bolum(p), os.path.splitext(os.path.basename(p))[0])] = p
    out = []
    for p in sorted(glob.glob(os.path.join(kok, "**", "*"), recursive=True)):
        if not p.lower().endswith(GORUNTU) or ".ipynb_checkpoints" in p:
            continue
        b = bolum(p)
        if b in bolumler:
            st = os.path.splitext(os.path.basename(p))[0]
            out.append((b, st, p, etiket.get((b, st))))
    return out


# DENTEX: category_id_1 çeyrek (0-3 -> 1-4), category_id_2 diş (0-7 -> 1-8),
# category_id_3 tanı: 0 gömülü, 1 çürük, 2 periapikal lezyon, 3 derin çürük
def _dentex_not(a):
    q, n, t = a.get("category_id_1"), a.get("category_id_2"), a.get("category_id_3")
    seg = a.get("segmentation")
    if isinstance(seg, list) and seg and isinstance(seg[0], list) and len(seg[0]) >= 6:
        pts = np.array(seg[0], np.float32).reshape(-1, 2)
    else:
        x, y, w, h = a["bbox"]
        pts = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], np.float32)
    fdi = (int(q) + 1) * 10 + int(n) + 1 if q is not None and n is not None else None
    return fdi, (int(t) if t is not None else None), pts


SOZLUK = {}  # DENTEX test etiketlerinde görülen (no, ad) -> adet; kullanıcıya gösterilir
# DENTEX test etiketleri hekimlerin Türkçe adlarıyla gelir ("1-çürük-36"); numaralar resmi 4 sınıflı şemadan farklıdır,
# bu yüzden ada göre eşlenir. "kanal" (kanal tedavisi gerektiren derin çürük) resmi şemadaki "Deep Caries"e karşılık
# gelir: görüntü başına sıklığı doğrulama setindeki derin çürükle aynıdır. Diğerleri yalnızca numaralamada kullanılır.
TR_TANI = {"curuk": 1, "kanal": 3, "lezyon": 2, "gomulu": 0}
TR_ANLAM = {1: "çürük", 3: "derin çürük -> çürük", 2: "periapikal lezyon", 0: "gömülü"}


def _ad_tani(ad):
    a = ad.lower()
    if "deep" in a or "derin" in a:
        return 3
    if "carie" in a or "curuk" in a or "çürük" in a:
        return 1
    if "periapical" in a or "periapikal" in a or "apikal" in a:
        return 2
    if "impact" in a or "gomulu" in a or "gömülü" in a:
        return 0
    return None


def _etiket_coz(ad):
    """'3-kanal-36' biçimi: (tanı no, ad, FDI). DENTEX tanı numaraları: 0 gömülü, 1 çürük, 2 periapikal, 3 derin çürük."""
    m = re.match(r"^\s*(\d+)\s*[-_]\s*(.*?)\s*[-_]\s*([1-4][1-8])\s*$", ad)
    if m:
        return int(m.group(1)), m.group(2), int(m.group(3))
    return None


def dentex_dosya(lp):
    """Görüntü başına DENTEX etiket dosyası; tanınan birkaç biçim denenir. Okunamazsa None."""
    d = json.load(open(lp, encoding="utf-8"))
    if isinstance(d, dict) and "annotations" in d:
        return [_dentex_not(a) for a in d["annotations"]]
    nesneler = None
    if isinstance(d, dict):
        for k in ("boxes", "shapes", "objects", "labels"):
            if isinstance(d.get(k), list):
                nesneler = d[k]
                break
    elif isinstance(d, list):
        nesneler = d
    if nesneler is None:
        return None
    out = []
    for o in nesneler:
        if not isinstance(o, dict):
            continue
        if "category_id_3" in o:
            out.append(_dentex_not(o))
            continue
        ad = " ".join(str(o.get(k, "")) for k in ("name", "label", "class", "category")).strip()
        coz = _etiket_coz(ad)
        if coz:
            no, isim, fdi = coz
            SOZLUK[(no, isim)] = SOZLUK.get((no, isim), 0) + 1
            tani = TR_TANI.get(asc(isim).lower())  # None: tanısı ölçülmez, diş numaralamada kullanılır
        else:
            tani = _ad_tani(ad)
            m = re.search(r"(?<!\d)([1-4][1-8])(?!\d)", ad)
            fdi = int(m.group(1)) if m else None
        pts = o.get("corners") or o.get("points") or o.get("polygon")
        if pts is not None:
            pts = np.array([p[:2] for p in pts], np.float32)
            if len(pts) == 2:  # dikdörtgen: iki köşe
                (x0, y0), (x1, y1) = pts.min(0), pts.max(0)
                pts = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)
        elif "bbox" in o:
            x, y, w, h = o["bbox"]
            pts = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]], np.float32)
        if pts is None or len(pts) < 3 or (tani is None and fdi is None):
            continue
        out.append((fdi, tani, pts))
    return out if out else None


# ============================================================================ veri setleri
def _bantli(img):
    """Kareye sığdırılırken üst/alt siyah bant eklenmiş mi (Roboflow 'fit')."""
    h = max(2, img.shape[0] // 20)
    return all(b.mean() < 8 and b.std() < 6 for b in (img[:h], img[-h:]))


def goruntu_oku(o):
    """Gri görüntü. Kareye sıkıştırılmış (ör. 640x640) panoramikler veri setini yayınlayanın işlemini geri almak
    için verilen en/boy oranına açılır; YOLO etiketleri oransal olduğu için kutular aynen geçerlidir."""
    img = cv2.imread(o["yol"], cv2.IMREAD_GRAYSCALE)
    eb = o.get("en_boy")
    if img is not None and eb and img.shape[0] == img.shape[1] and not _bantli(img):
        H = img.shape[0]
        img = cv2.resize(img, (int(round(H * eb)), H), interpolation=cv2.INTER_LINEAR)
    return img


def ornek(kaynak, ad, yol, **kw):
    return dict(kaynak=kaynak, ad=re.sub(r"[^A-Za-z0-9_.-]", "_", ad)[:90], yol=yol, **kw)


def dentex_ornekleri(n):
    kok = os.path.join(ham(), "dentex")
    out, okunamayan = [], []
    if not os.path.isdir(kok):
        return out, okunamayan
    pngler = {}
    for p in glob.glob(os.path.join(kok, "**", "*.png"), recursive=True):
        if ".ipynb_checkpoints" in p:
            continue
        ad = os.path.basename(p)
        if ad not in pngler or ("validation" in p.lower() and "validation" not in pngler[ad].lower()):
            pngler[ad] = p
    for js in glob.glob(os.path.join(kok, "**", "validation_triple.json"), recursive=True):
        d = json.load(open(js, encoding="utf-8"))
        notlar = {}
        for a in d["annotations"]:
            notlar.setdefault(a["image_id"], []).append(_dentex_not(a))
        for im in sorted(d["images"], key=lambda x: x["file_name"]):
            if im["file_name"] in pngler:
                out.append(ornek("dentex", os.path.splitext(im["file_name"])[0], pngler[im["file_name"]], tip="dentex",
                                 notlar=notlar.get(im["id"], [])))
    for lp in sorted(glob.glob(os.path.join(kok, "**", "label", "*.json"), recursive=True)):
        st = os.path.splitext(os.path.basename(lp))[0]
        yol = os.path.join(os.path.dirname(os.path.dirname(lp)), "input", st + ".png")
        if not os.path.exists(yol):
            yol = pngler.get(st + ".png")
        if not yol:
            continue
        try:
            notlar = dentex_dosya(lp)
        except Exception:
            notlar = None
        if notlar is None:
            okunamayan.append(lp)
        out.append(ornek("dentex", st, yol, tip="dentex", notlar=notlar))
    return (out[:n] if n > 0 else out), okunamayan


def dentex_egitim():
    """DENTEX eğitim bölümü (tam etiketli alt küme, ~705 görüntü): category_id_3 içeren COCO dosyası ve onun
    klasöründeki görüntüler. Dönüş: [(ad, görüntü yolu, notlar)]"""
    kok = os.path.join(ham(), "dentex")
    out = []
    for js in sorted(glob.glob(os.path.join(kok, "**", "*.json"), recursive=True)):
        if os.path.basename(js) == "validation_triple.json" or os.path.basename(os.path.dirname(js)) == "label":
            continue
        try:
            d = json.load(open(js, encoding="utf-8"))
        except Exception:
            continue
        if not (isinstance(d, dict) and d.get("annotations") and "category_id_3" in d["annotations"][0]):
            continue
        pngler = {os.path.basename(p): p for p in glob.glob(os.path.join(os.path.dirname(js), "**", "*.png"),
                                                           recursive=True) if ".ipynb_checkpoints" not in p}
        notlar = {}
        for a in d["annotations"]:
            notlar.setdefault(a["image_id"], []).append(_dentex_not(a))
        for im in sorted(d["images"], key=lambda x: x["file_name"]):
            if im["file_name"] in pngler:
                out.append(("egitim_" + os.path.splitext(im["file_name"])[0], pngler[im["file_name"]],
                            notlar.get(im["id"], [])))
    return out


def yolo_ornekleri(kaynak, kok, bolumler, izinli, n, en_boy=None):
    yamlar = glob.glob(os.path.join(kok, "**", "data.yaml"), recursive=True)
    if not yamlar:
        return [], None
    adlar, es = eslesme(yamlar[0], izinli)
    yoksay = {i for i, a in adlar.items() if i not in es and re.search(YOKSAY_ADI, a.lower())} \
        if izinli & set(REST) else set()
    out = [ornek(kaynak, f"{b}_{st}", p, tip="yolo", lp=lp, es=es, en_boy=en_boy, yoksay=yoksay)
           for b, st, p, lp in yolo_seti(kok, bolumler)]
    return (out[:n] if n > 0 else out), (adlar, es)


def dopg_ornekleri(n):
    if not os.path.isdir(os.path.join(ham(), "dentalopg")):
        return [], None
    yamlar = glob.glob(os.path.join(ham(), "dentalopg", "**", "data.yaml"), recursive=True)
    adlar, es = eslesme(yamlar[0], {"caries"})
    liste, _ = D.dopg_liste("test", n)
    return [ornek("dentalopg", "test_" + os.path.splitext(os.path.basename(lp))[0], yol, tip="yolo", lp=lp, es=es)
            for lp, yol in liste], (adlar, es)


def veri_setleri(n, pk_en_boy=2.0, implant=False):
    s = {}
    dx, okunamayan = dentex_ornekleri(n)
    s["dentex"] = dict(ornekler=dx, turler=["caries"], okunamayan=okunamayan)
    for kaynak, alt, bol, izinli, eb in (("mopg7", "mopg7", ("test",), {"crown", "root_canal", "caries"}, None),
                                         ("restorasyon_pk", "restorasyon_pk", ("val", "valid", "test"),
                                          set(REST) | ({"implant"} if implant else set()), pk_en_boy)):
        o, es = yolo_ornekleri(kaynak, os.path.join(ham(), alt), bol, izinli, n, eb)
        s[kaynak] = dict(ornekler=o, turler=sorted(set(es[1].values())) if es else [], eslesme=es)
    o, es = dopg_ornekleri(n)
    s["dentalopg"] = dict(ornekler=o, turler=["caries"] if o else [], eslesme=es)
    return s


def etiketler(o, H, W):
    """(bölgeler, dişler). Bölge: dict(tur, kutu[, poligon]). Diş: (fdi, poligon, tanılar) yalnızca DENTEX."""
    if o["tip"] == "yolo":
        return yolo_bolgeler(o["lp"], W, H, o["es"], o.get("yoksay", ())), []
    if o["notlar"] is None:
        return None, None
    disler, bolgeler = {}, {}
    for i, (fdi, tani, pts) in enumerate(o["notlar"]):
        anahtar = fdi if fdi is not None else f"x{i}"
        if anahtar not in disler:
            disler[anahtar] = [fdi, pts, set()]
        disler[anahtar][2].add(tani)
        if tani in (1, 3) and anahtar not in bolgeler:
            x0, y0 = np.floor(pts.min(0)).astype(int)
            x1, y1 = np.ceil(pts.max(0)).astype(int)
            x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1 + 1), min(H, y1 + 1)
            if x1 - x0 >= 2 and y1 - y0 >= 2:
                bolgeler[anahtar] = dict(tur="caries", kutu=(x0, y0, x1, y1), poligon=pts)
    return list(bolgeler.values()), [tuple(v) for v in disler.values() if v[0] is not None]


def bolge_maskesi(b):
    x0, y0, x1, y1 = b["kutu"]
    if "poligon" not in b:
        return np.ones((y1 - y0, x1 - x0), bool)
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(m, [np.round(b["poligon"] - [x0, y0]).astype(np.int32)], 1)
    return m > 0


# ============================================================================ kopya kontrolü
def _iz(yol):
    img = cv2.imread(yol, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    x = cv2.resize(img, (128, 64), interpolation=cv2.INTER_AREA).astype(np.float32)

    def norm(a):
        a = a.ravel()
        return (a - a.mean()) / (a.std() + 1e-6) / np.sqrt(a.size)
    return norm(x), norm(x[:, ::-1])


def izler(yollar, ad):
    p = onb("parmak", ad + ".npz")
    if os.path.exists(p):
        z = np.load(p, allow_pickle=True)
        if list(z["yollar"]) == list(yollar):
            return z["a"].astype(np.float32), z["b"].astype(np.float32)
    a, b = np.zeros((len(yollar), 8192), np.float32), np.zeros((len(yollar), 8192), np.float32)
    t0 = time.time()
    for i, y in enumerate(yollar):
        r = _iz(y)
        if r is not None:
            a[i], b[i] = r
        if len(yollar) > 50:
            D.ilerleme(i, len(yollar), t0, f"parmak izi ({ad}): ")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    np.savez(p, a=a.astype(np.float16), b=b.astype(np.float16), yollar=np.array(yollar, dtype=object))
    return a, b


def egitim_yollari():
    out = []
    for kaynak in ("teeth", "caries"):
        sp = os.path.join(D.VERI, kaynak, "splits.json")
        if os.path.exists(sp):
            s = json.load(open(sp))
            for b in ("train", "val"):
                out += [os.path.join(D.VERI, kaynak, "images", c + ".png") for c in s.get(b, [])]
    if os.path.isdir(os.path.join(ham(), "dentalopg")):
        for b in ("train", "valid"):
            out += [y for _, y in D.dopg_liste(b)[0]]
    if os.path.isdir(os.path.join(D.VERI, "restorasyon_pk")):  # dolgu modeli Pakistan + Tayland ile de eğitildiyse
        out += [p for _, _, p, _ in yolo_seti(os.path.join(ham(), "restorasyon_pk"), ("train",))]
    if os.path.isdir(os.path.join(D.VERI, "curuk_dis_dentex")):  # çürük sınıflandırıcı DENTEX ile de eğitildiyse
        out += [p for _, p, _ in dentex_egitim()]
    return [y for y in out if os.path.exists(y)]


def kopya_kontrolu(setler):
    """Eğitim görüntülerine (ve set içinde birbirine) çok benzeyen görüntüleri işaretler; bunlar ölçülmez."""
    print("Kopya kontrolü: dış test görüntüleri eğitimde kullanılan görüntülerle karşılaştırılıyor...")
    ey = egitim_yollari()
    ea, _ = izler(ey, "egitim")
    rapor = {}
    for k, s in setler.items():
        if not s["ornekler"]:
            continue
        yollar = [o["yol"] for o in s["ornekler"]]
        a, b = izler(yollar, k)
        ben = np.maximum(a @ ea.T, b @ ea.T) if len(ey) else np.zeros((len(yollar), 1))
        en = ben.max(1)
        ic = a @ a.T
        np.fill_diagonal(ic, -1)
        cikar = set(np.nonzero(en >= KOPYA_ESIGI)[0].tolist())
        n_egitim = len(cikar)
        for i in range(len(yollar)):
            if i not in cikar and (ic[i, :i] >= KOPYA_ESIGI).any():
                cikar.add(i)  # aynı görüntünün sette ikinci kez bulunması
        for i in cikar:
            s["ornekler"][i]["kopya"] = True
        sira = np.argsort(-en)[:3]
        rapor[k] = dict(goruntu=len(yollar), cikarilan=len(cikar), egitim_kopyasi=n_egitim,
                        set_ici_tekrar=len(cikar) - n_egitim, en_yuksek=[round(float(en[i]), 3) for i in sira])
        print(f"    {KAYNAK[k]:22s} {len(yollar):4d} görüntü; çıkarılan: eğitim kopyası {n_egitim}, set içi tekrar "
              f"{len(cikar) - n_egitim}; eğitime en yüksek benzerlik " + ", ".join(f"{x:.3f}" for x in rapor[k]["en_yuksek"]))
        if len(ey) and len(sira):
            i = int(sira[0])
            j = int(np.argmax(np.maximum(a[i] @ ea.T, b[i] @ ea.T)))
            u = [cv2.imread(yollar[i], 0), cv2.imread(ey[j], 0)]
            if all(x is not None for x in u):
                u = [cv2.resize(x, (900, 450)) for x in u]
                v = np.vstack(u)
                cv2.putText(v, asc(f"ust: {KAYNAK[k]}, alt: en benzer egitim goruntusu ({en[i]:.3f})"), (10, 30), 0, 0.8, 255, 2)
                os.makedirs(oniz(), exist_ok=True)
                cv2.imwrite(os.path.join(oniz(), f"kopya_{k}.jpg"), v, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return rapor


# ============================================================================ tahminler (önbellekli)
def _surum(model):
    p = getattr(model, "onnx_path", None)
    return f"_{int(os.path.getmtime(p))}" if p and os.path.exists(p) else ""


def _numaralama_surumu():
    """Numara düzeltmesinin kod sürümü: kural değişince eski diş haritaları önbellekten kullanılmaz."""
    import hashlib
    yol = os.path.join(os.path.dirname(HERE), "pipeline", "numaralama.py")
    return "_n" + hashlib.md5(open(yol, "rb").read()).hexdigest()[:6] if os.path.exists(yol) else ""


def dis_haritasi(o, img, reg, dm):
    m = reg["teeth"][dm]
    return D._onbellekli(onb(o["kaynak"], "dis_" + dm + _surum(m) + _numaralama_surumu(), o["ad"] + ".png"),
                         lambda: m.predict(img, {})[0].astype(np.uint8))


def curuk_olasiligi(o, img, reg, y):
    m = reg["lesions"][y]
    return D._onbellekli(onb(o["kaynak"], "curuk_" + y + _surum(m), o["ad"] + ".png"),
                         lambda: (m.olasilik(img)[1] * 255).round().astype(np.uint8)).astype(np.float32) / 255


def restorasyon_tahmini(yontem, img, reg, teeth):
    if yontem == "dedektor":
        return reg["restorations"]["dedektor"].predict(img)
    from pipeline import bone_loss
    from pipeline.restorations import detect_restorations
    bone, _ = bone_loss.measure_image(img, teeth)
    return detect_restorations(img, teeth, bone)


# ============================================================================ sayaç
class Sayac:
    def __init__(self):
        self.gt = self.bul = self.tah = self.dogru = self.yoksayilan = 0
        self.var = self.var_bul = self.yok = self.yok_temiz = 0

    def ekle(self, tahmin, bolgeler, px, oran, yoksay=()):
        H, W = tahmin.shape
        gtm = np.zeros((H, W), bool)
        for b in bolgeler:
            x0, y0, x1, y1 = b["kutu"]
            m = bolge_maskesi(b)
            gtm[y0:y1, x0:x1] |= m
            self.gt += 1
            if (tahmin[y0:y1, x0:x1] & m).sum() >= max(px, oran * m.sum()):
                self.bul += 1
        cc, gec = D.parcalar(tahmin, px)
        if len(gec):
            r = D.ortalama_parca(cc, int(cc.max()) + 1, gtm)
            dogru = r[gec] >= 0.3
            disarida = np.zeros(len(gec), bool)
            if yoksay:  # doğru olmayan ama çoğunlukla yok sayılan bölgede kalan tahmin: ne doğru ne yanlış
                ym = np.zeros((H, W), bool)
                for b in yoksay:
                    x0, y0, x1, y1 = b["kutu"]
                    ym[y0:y1, x0:x1] = True
                disarida = ~dogru & (D.ortalama_parca(cc, int(cc.max()) + 1, ym)[gec] >= 0.3)
            self.tah += int((~disarida).sum())
            self.dogru += int(dogru.sum())
            self.yoksayilan += int(disarida.sum())
        if bolgeler:
            self.var += 1
            self.var_bul += int(len(gec) > 0)
        else:
            self.yok += 1
            self.yok_temiz += int(len(gec) == 0)

    def ozet(self):
        duy, kes = self.bul / max(1, self.gt), self.dogru / max(1, self.tah)
        return dict(duyarlilik=duy, kesinlik=kes, f1=2 * duy * kes / max(1e-9, duy + kes), uzman_bolge=self.gt,
                    tahmin_bolge=self.tah, yoksayilan=self.yoksayilan, gor_duyarlilik=self.var_bul / max(1, self.var),
                    ozgulluk=self.yok_temiz / max(1, self.yok), bulgulu_goruntu=self.var, bulgusuz_goruntu=self.yok)


class DisSayac:
    """Diş düzeyinde: uzmanın çürüklü dediği dişler ile modelin çürüklü dediği dişler. Uzman bölgesi hiçbir dişe
    atanamıyorsa (diş bulunamadı) kaçırılmış sayılır."""

    def __init__(self):
        self.tp = self.fp = self.fn = self.atanamayan = 0
        self.var = self.var_bul = self.yok = self.yok_temiz = 0

    def ekle(self, gt, atanamayan, tahmin):
        self.tp += len(tahmin & gt)
        self.fp += len(tahmin - gt)
        self.fn += len(gt - tahmin) + atanamayan
        self.atanamayan += atanamayan
        if gt or atanamayan:
            self.var += 1
            self.var_bul += int(bool(tahmin))
        else:
            self.yok += 1
            self.yok_temiz += int(not tahmin)

    def ozet(self):
        duy, kes = self.tp / max(1, self.tp + self.fn), self.tp / max(1, self.tp + self.fp)
        return dict(duyarlilik=duy, kesinlik=kes, f1=2 * duy * kes / max(1e-9, duy + kes), uzman_bolge=self.tp + self.fn,
                    tahmin_bolge=self.tp + self.fp, atanamayan=self.atanamayan,
                    gor_duyarlilik=self.var_bul / max(1, self.var), ozgulluk=self.yok_temiz / max(1, self.yok),
                    bulgulu_goruntu=self.var, bulgusuz_goruntu=self.yok)


def uzman_disleri(bolgeler, harita):
    gt, atanamayan = set(), 0
    for b in bolgeler:
        c = bolge_disi(harita, bolge_maskesi(b), b["kutu"][0], b["kutu"][1])
        if c is None:
            atanamayan += 1
        else:
            gt.add(c)
    return gt, atanamayan


def piksel_disleri(m, harita, px):
    """Piksel modelinin her lezyon parçası, uygulamadaki gibi en çok örtüştüğü dişe yazılır."""
    n, cc, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    out = set()
    for k in range(1, n):
        if st[k, cv2.CC_STAT_AREA] < px:
            continue
        x, y, w, h = st[k, :4]
        c = bolge_disi(harita, cc[y:y + h, x:x + w] == k, x, y, min_oran=0.1)
        if c is not None:
            out.add(c)
    return out


def sinif_olasiliklari(o, img, harita, sinif):
    yol = onb(o["kaynak"], "dis_curuk" + _surum(sinif), o["ad"] + ".json")
    if os.path.exists(yol):
        return {int(k): v for k, v in json.load(open(yol)).items()}
    p = sinif.olasiliklar(img, harita)
    os.makedirs(os.path.dirname(yol), exist_ok=True)
    json.dump({str(k): v for k, v in p.items()}, open(yol, "w"))
    return p


def _esikte(kayitlar, t):
    s = DisSayac()
    for _, gt, at, _, ol in kayitlar:
        s.ekle(gt, at, {c for c, v in ol.items() if v >= t})
    return s.ozet()


def kalibre_et(val, test):
    """Klinik kalibrasyonu: eşik yalnızca DENTEX doğrulama bölümünde (F1'e göre; eşitlikte yüksek eşik) seçilir,
    sonuç ayrı test bölümünde ölçülür."""
    adaylar = [(float(t), _esikte(val, t)) for t in np.round(np.arange(0.05, 0.951, 0.05), 2)]
    en = max(v["f1"] for _, v in adaylar)
    t = max(t for t, v in adaylar if v["f1"] >= en - 0.005)
    x = _esikte(test, t)
    x.update(esik=t, esik_dogrulama_f1=en)
    return x


def _px(shape):
    return max(5, int(30 * shape[0] * shape[1] / (1435 * 2943)))


def satir_yaz(ad, x):
    isaret = "  hedef geçildi" if x["f1"] >= HEDEF else ""
    gor = []
    if x["bulgulu_goruntu"]:
        gor.append(f"duyarlılık %{100 * x['gor_duyarlilik']:.0f}")
    if x["bulgusuz_goruntu"]:
        gor.append(f"özgüllük %{100 * x['ozgulluk']:.0f}")
    print(f"      {ad:30s} duyarlılık %{100 * x['duyarlilik']:5.1f}  kesinlik %{100 * x['kesinlik']:5.1f}  "
          f"F1 {x['f1']:.3f}   (uzman {x['uzman_bolge']}, tahmin {x['tahmin_bolge']}"
          + (f"; görüntü düzeyi: {', '.join(gor)}" if gor else "") + f"){isaret}")


def _ciz(img, tahminler, bolgeler, yazi, yol):
    v = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    ov = v.copy()
    for m, renk in tahminler:
        ov[m] = renk
    v = cv2.addWeighted(ov, 0.5, v, 0.5, 0)
    k = max(2, img.shape[1] // 900)
    for b in bolgeler:
        if "poligon" in b:
            cv2.polylines(v, [np.round(b["poligon"]).astype(np.int32)], True, (60, 220, 60), k)
        else:
            x0, y0, x1, y1 = b["kutu"]
            cv2.rectangle(v, (x0, y0), (x1, y1), (60, 220, 60), k)
    s = 1400 / v.shape[1]
    v = cv2.resize(v, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    cv2.putText(v, asc(yazi), (15, 35), 0, 0.8, (0, 255, 255), 2)
    os.makedirs(oniz(), exist_ok=True)
    cv2.imwrite(yol, v, [cv2.IMWRITE_JPEG_QUALITY, 80])


def _gecerli(s):
    return [o for o in s["ornekler"] if not o.get("kopya")]


# ============================================================================ ölçümler
def olc_numara(setler, reg, dm):
    dx = [o for o in _gecerli(setler["dentex"])]
    if not dx:
        print("Numaralama: DENTEX bulunamadı, atlandı.")
        return None
    print(f"\nNumaralama (DENTEX, {len(dx)} görüntü, diş modeli {YONTEM.get(dm, dm)}; yalnızca uzmanın bulgu "
          f"işaretlediği dişler numaralıdır)")
    say = dict(toplam=0, bulunan=0, dogru=0, g_toplam=0, g_dogru=0)
    t0, ciz = time.time(), 0
    for i, o in enumerate(dx):
        img = goruntu_oku(o)
        _, disler = etiketler(o, *img.shape)
        if disler:
            lbl = dis_haritasi(o, img, reg, dm)
            notlar = []
            for fdi, pts, tanilar in disler:
                b = dict(kutu=None, poligon=pts)
                x0, y0 = np.maximum(np.floor(pts.min(0)).astype(int), 0)
                x1, y1 = np.minimum(np.ceil(pts.max(0)).astype(int) + 1, [img.shape[1], img.shape[0]])
                if x1 - x0 < 2 or y1 - y0 < 2:
                    continue
                b["kutu"] = (x0, y0, x1, y1)
                m = bolge_maskesi(b)
                v = lbl[y0:y1, x0:x1][m]
                v = v[v > 0]
                gomulu = tanilar == {0}
                say["toplam"] += 1
                say["g_toplam"] += int(not gomulu)
                tahmin = None
                if len(v) >= 0.2 * m.sum():
                    say["bulunan"] += 1
                    tahmin = CLASS_TO_FDI[int(np.bincount(v).argmax())]
                    if tahmin == fdi:
                        say["dogru"] += 1
                        say["g_dogru"] += int(not gomulu)
                notlar.append((pts, fdi, tahmin))
            if ciz < 3 and notlar:
                v = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                for pts, fdi, tahmin in notlar:
                    renk = (60, 220, 60) if tahmin == fdi else (40, 40, 255)
                    cv2.polylines(v, [np.round(pts).astype(np.int32)], True, renk, 3)
                    c = pts.mean(0).astype(int)
                    cv2.putText(v, f"{fdi}/{tahmin or '-'}", (int(c[0]) - 40, int(c[1])), 0, 1.2, renk, 3)
                v = cv2.resize(v, None, fx=1400 / v.shape[1], fy=1400 / v.shape[1], interpolation=cv2.INTER_AREA)
                cv2.putText(v, "uzman/model FDI (yesil dogru, kirmizi yanlis)", (15, 35), 0, 0.8, (0, 255, 255), 2)
                os.makedirs(oniz(), exist_ok=True)
                cv2.imwrite(os.path.join(oniz(), f"numara_{o['ad']}.jpg"), v, [cv2.IMWRITE_JPEG_QUALITY, 80])
                ciz += 1
        D.ilerleme(i, len(dx), t0)
    oz = dict(dis=say["toplam"], bulunan=say["bulunan"] / max(1, say["toplam"]),
              dogruluk=say["dogru"] / max(1, say["toplam"]), gomulu_haric=say["g_dogru"] / max(1, say["g_toplam"]),
              gomulu_haric_dis=say["g_toplam"])
    print(f"      {say['toplam']} diş: bulunan %{100 * oz['bulunan']:.1f}, numarası doğru %{100 * oz['dogruluk']:.1f}; "
          f"gömülü dişler hariç ({say['g_toplam']} diş) %{100 * oz['gomulu_haric']:.1f}")
    return oz


def olc_curuk(setler, reg, modeller, dm):
    hedefler = [k for k in ("dentex", "mopg7", "dentalopg") if "caries" in setler[k]["turler"] and _gecerli(setler[k])]
    if not hedefler:
        print("Çürük: dış veri bulunamadı, atlandı.")
        return {}
    sinif = reg.get("tooth_caries", {}).get("dis")
    sinif = sinif if sinif is not None and sinif.available() else None
    dkey = "dis_dentex" if sinif and "dentex" in (getattr(sinif, "meta", {}) or {}).get("kaynaklar", []) else "dis"
    yontemler = modeller + (["topluluk"] if len(modeller) >= 2 else []) + ([dkey] if sinif else [])
    if dkey == "dis_dentex":
        print("\nNot: bu diş sınıflandırıcı DENTEX eğitim bölümüyle de eğitildi; DENTEX sonucu dış test değil, aynı "
              "kaynağın modelin görmediği görüntüleridir. Tamamen dış sonuç, önceki sürümün sonucudur.")
    print("\nÇürük iki düzeyde ölçülür: diş düzeyinde (uzmanın çürüklü dediği dişler; DENTEX'in kendi ölçütü) ve "
          "piksel modelleri için bölge düzeyinde.")
    sonuc = {}
    for y in yontemler:
        print(f"\nÇürük, {YONTEM[y]}:")
        sonuc[y] = {}
        for k in hedefler:
            liste = _gecerli(setler[k])
            say, dsay, t0, ciz = Sayac(), DisSayac(), time.time(), 0
            kayitlar = []
            for i, o in enumerate(liste):
                img = goruntu_oku(o)
                bolgeler, _ = etiketler(o, *img.shape)
                p = None
                if y == "topluluk":
                    p = sum(curuk_olasiligi(o, img, reg, m) for m in modeller[:2]) / 2
                elif not y.startswith("dis"):
                    p = curuk_olasiligi(o, img, reg, y)
                if bolgeler is None:  # etiketi okunamadı: tahmin önbelleğe alındı, ölçüme girmez
                    D.ilerleme(i, len(liste), t0, f"{KAYNAK[k]}: ")
                    continue
                bolgeler = [b for b in bolgeler if b["tur"] == "caries"]
                px = _px(img.shape)
                harita = dis_haritasi(o, img, reg, dm) if dm else None
                if p is not None:
                    m = p > 0.5
                    say.ekle(m, bolgeler, px, 0.01)
                if harita is not None:
                    gt, atanamayan = uzman_disleri(bolgeler, harita)
                    olas = sinif_olasiliklari(o, img, harita, sinif) if y.startswith("dis") else None
                    tah = {c for c, v in olas.items() if v >= sinif.esik} if y.startswith("dis") else \
                        piksel_disleri(m, harita, px)
                    dsay.ekle(gt, atanamayan, tah)
                    if k == "dentex":
                        kayitlar.append((o["ad"].startswith("val"), gt, atanamayan, tah, olas))
                if ciz < 3 and bolgeler:
                    if y.startswith("dis"):
                        m = np.isin(harita, list(tah)) if tah else np.zeros(img.shape, bool)
                    _ciz(img, [(m, (40, 40, 255))], bolgeler, f"{KAYNAK[k]} - {YONTEM[y]}: kirmizi tahmin, yesil uzman",
                         os.path.join(oniz(), f"curuk_{y}_{k}_{o['ad']}.jpg"))
                    ciz += 1
                D.ilerleme(i, len(liste), t0, f"{KAYNAK[k]}: ")
            sonuc[y][k] = {}
            if harita is not None or dm:
                sonuc[y][k]["dis"] = dsay.ozet()
                satir_yaz(KAYNAK[k] + ", diş", sonuc[y][k]["dis"])
            if not y.startswith("dis"):
                sonuc[y][k]["bolge"] = say.ozet()
                satir_yaz(KAYNAK[k] + ", bölge", sonuc[y][k]["bolge"])
            val = [r for r in kayitlar if r[0]]
            test = [r for r in kayitlar if not r[0]]
            if test:  # karşılaştırma için yalnız test bölümü (doğrulama bölümü kalibrasyona ayrılır)
                ts = DisSayac()
                for _, gt, at, tah, _ in test:
                    ts.ekle(gt, at, tah)
                sonuc[y][k]["dis_test"] = ts.ozet()
                satir_yaz(f"yalnız test ({len(test)} gör.)", sonuc[y][k]["dis_test"])
            if y.startswith("dis") and val and test:
                x = kalibre_et(val, test)
                sonuc[y][k]["dis_kalibre"] = x
                print(f"      Klinik kalibrasyonu: eşik {x['esik']:.2f}, DENTEX doğrulama bölümünde ({len(val)} görüntü) "
                      f"seçildi; ölçüm test bölümünde:")
                satir_yaz(f"test, kalibre ({len(test)} gör.)", x)
    return sonuc


IZGARA = [float(x) for x in np.round(np.arange(0.05, 0.951, 0.05), 2)]


def _kucuk(x):
    return x.replace("İ", "i").replace("I", "ı").lower()


def _bolum(ad):
    b = ad.split("_")[0].lower()
    return "val" if b in ("val", "valid") else "test" if b == "test" else "dis"


def _iou(a, b):
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    alan = lambda k: (k[:, 2] - k[:, 0]) * (k[:, 3] - k[:, 1])
    kes = ix * iy
    return kes / np.maximum(alan(a)[:, None] + alan(b)[None, :] - kes, 1e-9)


_KAYITLI_KURAL = object()


def _say(ded, kayitlar, turler, esikler=None, tek=None, kural=_KAYITLI_KURAL):
    """Kayıtlı ham kutularla, verilen eşiklerle (ve kron/dolgu kuralıyla) sayım.
    tek: yalnızca o türün kutuları boyanır (eşik taraması için). kural verilmezse modelde kayıtlı kural kullanılır."""
    say = {t: Sayac() for t in ([tek] if tek else turler)}
    for r in kayitlar:
        b, a, sk = ded.esikle(r["ham"], esikler)
        if r.get("teeth") is not None:
            b, a, sk = ded.kural_uygula(r["img"], (b, a, sk), r["teeth"],
                                        ded.kron_kurali if kural is _KAYITLI_KURAL else kural, r.get("kron_onb"))
        if tek:
            m = np.array([x == tek for x in a], bool).reshape(-1)
            b, a, sk = b[m], [x for x in a if x == tek], sk[m]
        rest = ded.boya(r["img"], b, a, sk)
        for t in say:
            say[t].ekle(rest == KOD[t], [g for g in r["bolgeler"] if g["tur"] == t], r["px"], 0.05,
                        r["yok_post"] if t == "implant" else r["yok"])
    return say


def implant_tanisi(ded, kayitlar):
    """Uzmanın işaretlediği her implant için modelin en yüksek implant skoru ve onu başka türle karıştırıp
    karıştırmadığı (kutu örtüşmesi IoU >= 0,3)."""
    dilim = [(0.80, "≥0,80"), (0.50, "0,50–0,80"), (0.20, "0,20–0,50"), (0.05, "0,05–0,20")]
    say, baska, n = {ad: 0 for _, ad in dilim}, {}, 0
    say["implant kutusu yok"] = 0
    for r in kayitlar:
        b, a, sk = r["ham"]
        for g in [g for g in r["bolgeler"] if g["tur"] == "implant"]:
            n += 1
            iou = _iou(np.array([g["kutu"]], np.float32), b)[0] if len(b) else np.zeros(0)
            imp = [sk[j] for j in range(len(a)) if a[j] == "implant" and iou[j] >= 0.3]
            en = max(imp) if imp else 0.0
            say[next((ad for e, ad in dilim if en >= e), "implant kutusu yok")] += 1
            if en < ded.esik("implant"):
                diger = [(sk[j], a[j]) for j in range(len(a)) if a[j] != "implant" and iou[j] >= 0.3
                         and sk[j] >= ded.esik(a[j])]
                t = _kucuk(TR[max(diger)[1]]) if diger else "hiçbiri"
                baska[t] = baska.get(t, 0) + 1
    if not n:
        return
    print(f"    İmplant tanısı ({n} uzman implantı; modelin o bölgedeki en yüksek implant skoru): "
          + ", ".join(f"{k}: {v}" for k, v in say.items()))
    if baska:
        print("        implant olarak bulunamayanların yerine eşiği geçen kutu: "
              + ", ".join(f"{k} {v}" for k, v in sorted(baska.items(), key=lambda x: -x[1])))
    return dict(n=n, skor=say, yerine=baska)


def sinif_kalibrasyonu(ded, kayitlar, turler, dis_kayitlar=None, dis_turler=()):
    """Türe özel eşik: Pakistan/Tayland doğrulama bölümünde her tür için F1'e göre seçilir (eşitlikte yüksek eşik),
    sonuç aynı setin test bölümünde ve tamamen dış MOPG'de, mevcut eşiklerle yan yana ölçülür."""
    val = [r for r in kayitlar if r["bolum"] == "val"]
    test = [r for r in kayitlar if r["bolum"] == "test"]
    if not val or not test:
        print("    Türe özel eşik: doğrulama/test bölümü ayrımı bulunamadı, atlandı.")
        return None
    n_val = {t: sum(g["tur"] == t for r in val for g in r["bolgeler"]) for t in turler}
    print(f"\n    Türe özel eşik seçimi: Pakistan/Tayland doğrulama bölümü ({len(val)} görüntü; "
          + ", ".join(f"{_kucuk(TR[t])} {n_val[t]}" for t in turler) + f"), ölçüm test bölümünde ({len(test)} görüntü)")
    tarama = {t: [(e, _say(ded, val, turler, {t: e}, tek=t)[t].ozet()["f1"]) for e in IZGARA] for t in turler}
    simdi = {t: ded.esik(t) for t in turler}
    secilen = {}
    for t in turler:  # belirgin iyileşme yoksa (F1 farkı <= 0,005) şu anki eşik korunur; varsa eşitlikte yüksek eşik
        en = max(f for _, f in tarama[t])
        f_simdi = dict(tarama[t]).get(simdi[t])
        if f_simdi is None:
            f_simdi = _say(ded, val, turler, {t: simdi[t]}, tek=t)[t].ozet()["f1"]
        secilen[t] = simdi[t] if f_simdi >= en - 0.005 else max(e for e, f in tarama[t] if f >= en - 0.005)
    print("      eşik  " + "".join(f"{TR[t][:13]:>15s}" for t in turler) + "   (doğrulama F1)")
    for i, e in enumerate(IZGARA):
        if i % 2 and e not in secilen.values() and e not in simdi.values():
            continue
        print(f"      {e:.2f}  " + "".join(
            f"{tarama[t][i][1]:>11.3f}{' <-' if secilen[t] == e else ' * ' if simdi[t] == e else '   ':3s} "
            for t in turler))
    print("      <- seçilen, * şu anki eşik")
    out = {"esikler": secilen, "simdiki": simdi, "dogrulama_goruntu": len(val), "test_goruntu": len(test)}
    once = {t: s.ozet() for t, s in _say(ded, test, turler).items()}
    sonra = {t: s.ozet() for t, s in _say(ded, test, turler, secilen).items()}
    out["test_once"], out["test_sonra"] = once, sonra
    print(f"    Pakistan + Tayland, yalnız test bölümü ({len(test)} görüntü):")
    for t in turler:
        print(f"      {TR[t]:14s} şu anki eşik {simdi[t]:.2f}: F1 {once[t]['f1']:.3f}   ->   "
              f"türe özel {secilen[t]:.2f}: F1 {sonra[t]['f1']:.3f}  (duyarlılık %{100 * sonra[t]['duyarlilik']:.1f}, "
              f"kesinlik %{100 * sonra[t]['kesinlik']:.1f}; uzman {sonra[t]['uzman_bolge']})"
              + ("  hedef geçildi" if sonra[t]["f1"] >= HEDEF else ""))
    if dis_kayitlar:
        o2 = {t: s.ozet() for t, s in _say(ded, dis_kayitlar, dis_turler).items()}
        s2 = {t: s.ozet() for t, s in _say(ded, dis_kayitlar, dis_turler, secilen).items()}
        out["mopg_once"], out["mopg_sonra"] = o2, s2
        print(f"    MOPG-7 (Bangladeş, tamamen dış; {len(dis_kayitlar)} görüntü), aynı eşiklerle:")
        for t in dis_turler:
            print(f"      {TR[t]:14s} şu anki: F1 {o2[t]['f1']:.3f}   ->   türe özel: F1 {s2[t]['f1']:.3f}"
                  + ("  hedef geçildi" if s2[t]["f1"] >= HEDEF else ""))
    return out


KRON_ADAYLAR = [None] + [{"ozellik": "genislik", "esik": round(float(e), 2)} for e in np.arange(0.50, 0.951, 0.05)] \
    + [{"ozellik": "yukseklik", "esik": round(float(e), 2)} for e in np.arange(0.10, 0.451, 0.05)]


def _kural_adi(k):
    if not k:
        return "kural yok"
    return f"{'genişlik' if k['ozellik'] == 'genislik' else 'yükseklik'} < {k['esik']:.2f} ise dolgu"


def _kron_eslesme(kutu, bolgeler):
    """Tahmin kutusunun en çok düştüğü uzman bölgesinin türü (kutunun en az %30'u), yoksa None."""
    x0, y0, x1, y1 = kutu
    alan = max((x1 - x0) * (y1 - y0), 1e-6)
    en, tur = 0.0, None
    for g in bolgeler:
        gx0, gy0, gx1, gy1 = g["kutu"]
        k = max(0, min(x1, gx1) - max(x0, gx0)) * max(0, min(y1, gy1) - max(y0, gy0)) / alan
        if k > en:
            en, tur = k, g["tur"]
    return tur if en >= 0.3 else None


def kron_kalibrasyonu(ded, kayitlar, dis_kayitlar=None):
    """Kron/dolgu ayrımı: model 'kron' dediği kutudaki metalin dişi ne kadar sardığına bakılır. Kural (genişlik ya da
    yükseklik oranı ve eşiği) Pakistan/Tayland doğrulama bölümünde dolgu ve kron F1 ortalamasına göre seçilir; belirgin
    iyileşme (>= 0,01) yoksa kural eklenmez. Sonuç aynı setin test bölümünde ve tamamen dış MOPG-7'de ölçülür."""
    val = [r for r in kayitlar if r["bolum"] == "val" and r.get("teeth") is not None]
    test = [r for r in kayitlar if r["bolum"] == "test" and r.get("teeth") is not None]
    if not val or not test:
        print("    Kron/dolgu kuralı: doğrulama/test bölümü ya da diş haritası yok, atlandı.")
        return None
    from pipeline.models import kron_olcumu
    gruplar = {"crown": [], "filling": [], None: []}
    for r in val:
        b, a, sk = ded.esikle(r["ham"])
        for i, t in enumerate(a):
            if t == "crown":
                o = kron_olcumu(r["img"], b[i], r["teeth"])
                if o is not None:
                    gruplar.get(_kron_eslesme(b[i], r["bolgeler"]), gruplar[None]).append(o)
    print(f"\n    Kron/dolgu ayrımı: modelin 'kron' dediği kutular, Pakistan/Tayland doğrulama bölümü ({len(val)} görüntü)")
    for g, ad in (("crown", "uzman da kron diyor"), ("filling", "uzman dolgu diyor"), (None, "uzmanda karşılığı yok")):
        v = np.array(gruplar[g]).reshape(-1, 2)
        if len(v):
            q = np.percentile(v, [25, 50, 75], axis=0)
            print(f"      {ad:22s} {len(v):4d} kutu   genişlik oranı (çeyrekler) {q[0, 0]:.2f} {q[1, 0]:.2f} {q[2, 0]:.2f}"
                  f"   yükseklik oranı {q[0, 1]:.2f} {q[1, 1]:.2f} {q[2, 1]:.2f}")
        else:
            print(f"      {ad:22s}    0 kutu")
    TT = ["filling", "crown"]
    skor = []
    for k in KRON_ADAYLAR:
        s = {t: v.ozet() for t, v in _say(ded, val, TT, kural=k).items()}
        skor.append((k, s["filling"]["f1"], s["crown"]["f1"], (s["filling"]["f1"] + s["crown"]["f1"]) / 2))
    taban = skor[0][3]
    iyi = max(x[3] for x in skor)
    secilen = None
    if iyi >= taban + 0.01:
        # en iyiye 0,005'ten yakın kurallardan genişlik kuralı ve en düşük eşik (en az kutuyu dolguya çeviren) seçilir
        adaylar = [x for x in skor if x[0] and x[3] >= iyi - 0.005]
        secilen = min(adaylar, key=lambda x: (x[0]["ozellik"] != "genislik", x[0]["esik"]))[0]
    print("      kural                               dolgu F1   kron F1   ortalama   (doğrulama)")
    for k, fd, fk, ort in skor:
        isaret = " <-" if k == secilen else " * " if k == ded.kron_kurali else "   "
        print(f"      {_kural_adi(k):34s}  {fd:8.3f}  {fk:8.3f}  {ort:8.3f}{isaret}")
    print("      <- seçilen, * şu anki" + ("" if secilen else "   (belirgin iyileşme yok: kural eklenmedi)"))
    out = {"secilen": secilen, "simdiki": ded.kron_kurali, "dogrulama_goruntu": len(val), "test_goruntu": len(test),
           "dogrulama": [{"kural": k, "dolgu": fd, "kron": fk, "ortalama": o} for k, fd, fk, o in skor]}
    tum = ["filling", "crown", "root_canal"]
    once = {t: v.ozet() for t, v in _say(ded, test, tum).items()}
    sonra = {t: v.ozet() for t, v in _say(ded, test, tum, kural=secilen).items()}
    out["test_once"], out["test_sonra"] = once, sonra
    print(f"    Pakistan + Tayland, yalnız test bölümü ({len(test)} görüntü): şu anki ({_kural_adi(ded.kron_kurali)})"
          f"  ->  seçilen ({_kural_adi(secilen)})")
    for t in tum:
        print(f"      {TR[t]:14s} F1 {once[t]['f1']:.3f}  ->  {sonra[t]['f1']:.3f}  (duyarlılık %{100 * sonra[t]['duyarlilik']:.1f},"
              f" kesinlik %{100 * sonra[t]['kesinlik']:.1f})" + ("  hedef geçildi" if sonra[t]["f1"] >= HEDEF else ""))
    dis = [r for r in (dis_kayitlar or []) if r.get("teeth") is not None]
    if dis:
        tt = ["crown", "root_canal"]
        o2 = {t: v.ozet() for t, v in _say(ded, dis, tt).items()}
        s2 = {t: v.ozet() for t, v in _say(ded, dis, tt, kural=secilen).items()}
        out["mopg_once"], out["mopg_sonra"] = o2, s2
        print(f"    MOPG-7 (Bangladeş, tamamen dış; {len(dis)} görüntü; dolgu etiketi yok, kron kaybı burada görünür):")
        for t in tt:
            print(f"      {TR[t]:14s} F1 {o2[t]['f1']:.3f}  ->  {s2[t]['f1']:.3f}  (duyarlılık %{100 * s2[t]['duyarlilik']:.1f})")
    return out


def kron_kuralini_kaydet(ded, kal):
    import shutil
    yol = os.path.splitext(ded.onnx_path)[0] + ".json"
    meta = json.load(open(yol, encoding="utf-8"))
    eski = os.path.join(os.path.dirname(yol), "eski")
    os.makedirs(eski, exist_ok=True)
    yedek = os.path.join(eski, os.path.basename(yol).replace(".json", "_kron_kuralsiz.json"))
    if not os.path.exists(yedek):
        shutil.copy2(yol, yedek)
    if kal["secilen"]:
        meta["kron_kurali"] = kal["secilen"]
        meta["kron_kurali_not"] = (f"Pakistan/Tayland doğrulama bölümünde ({kal['dogrulama_goruntu']} görüntü) dolgu ve kron "
                                   f"F1 ortalamasına göre seçildi; test bölümünde ve MOPG-7'de ölçüldü.")
    else:
        meta.pop("kron_kurali", None)
        meta.pop("kron_kurali_not", None)
    json.dump(meta, open(yol, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    ded.kron_kurali = kal["secilen"]
    print(f"\n    Kron/dolgu kuralı {'kaydedildi: ' + _kural_adi(kal['secilen']) if kal['secilen'] else 'eklenmedi'}"
          f"  ({yol}; önceki tanım: {yedek})")


def esikleri_kaydet(ded, kal):
    import shutil
    esikler = dict(kal["esikler"])
    hedefler = [(ded, {t: e for t, e in esikler.items() if not (t == "implant" and ded._implant_ayri())})]
    if ded._implant_ayri() and "implant" in esikler:
        hedefler.append((ded.implant, {"implant": esikler["implant"]}))
    for m, es in hedefler:
        yol = os.path.splitext(m.onnx_path)[0] + ".json"
        meta = json.load(open(yol, encoding="utf-8"))
        eski = os.path.join(os.path.dirname(yol), "eski")
        os.makedirs(eski, exist_ok=True)
        yedek = os.path.join(eski, os.path.basename(yol).replace(".json", "_genel_esik.json"))
        if not os.path.exists(yedek):
            shutil.copy2(yol, yedek)
        meta["class_thresholds"] = dict(meta.get("class_thresholds") or {}, **es)
        meta["class_thresholds_note"] = (f"Pakistan/Tayland doğrulama bölümünde ({kal['dogrulama_goruntu']} görüntü) "
                                         f"F1'e göre seçildi; test bölümünde ve MOPG'de ölçüldü.")
        json.dump(meta, open(yol, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        m.sinif_esik.update(es)
        print(f"\n    Türe özel eşikler kaydedildi: {yol}  ("
              + ", ".join(f"{_kucuk(TR[t])} {e:.2f}" for t, e in es.items()) + f"; önceki tanım: {yedek})")
    print("    Uygulamayı yeniden başlatın. Geri almak için yedekleri models klasörüne eski adlarıyla kopyalayın.")


def olc_restorasyon(setler, reg, dm, kaydet=False):
    hedefler = [k for k in ("restorasyon_pk", "mopg7") if set(setler[k]["turler"]) & set(REST) and _gecerli(setler[k])]
    if not hedefler:
        print("Restorasyon: dış veri bulunamadı, atlandı.")
        return {}
    yontemler = []
    ded = reg.get("restorations", {}).get("dedektor")
    if ded is not None and ded.available():
        yontemler.append("dedektor")
    else:
        print("\nRestorasyon: tespit modeli (models\\restorasyon_dedektor.onnx) yok; yalnızca klasik yöntem ölçülüyor.\n"
              "    Eğitim bitince bu bölümü tekrar çalıştırın:  python dis_test.py restorasyon")
    yontemler.append("klasik")
    sonuc = {y: {} for y in yontemler}
    kayitlar, kal_turler = {}, {}
    if ded is not None and (ded.sinif_esik or (ded._implant_ayri() and ded.implant.sinif_esik)):
        print("\nNot: tespit modelinde türe özel eşikler var (Pakistan/Tayland doğrulama bölümünde seçildi); "
              "o setin dürüst sonucu aşağıdaki 'yalnız test bölümü' satırlarıdır.")
    for k in hedefler:
        turler = [t for t in REST + ("implant",) if t in setler[k]["turler"]]
        liste = _gecerli(setler[k])
        print(f"\nRestorasyon, {KAYNAK[k]} ({len(liste)} görüntü; ölçülen: {', '.join(TR[t] for t in turler)}):")
        tur_y = {y: [t for t in turler if not (y == "klasik" and t == "implant")] for y in yontemler}
        say = {y: {t: Sayac() for t in tur_y[y] + ["restorasyon"]} for y in yontemler}
        t0, ciz = time.time(), 0
        kodlar = [KOD[t] for t in turler if t != "implant"]   # türden bağımsız ölçüm önceki sürümlerle aynı kalır
        for i, o in enumerate(liste):
            img = goruntu_oku(o)
            tum, _ = etiketler(o, *img.shape)
            bolgeler = [b for b in tum if b["tur"] in turler]
            yok_post = [b for b in tum if b["tur"] == "yoksay"]
            yok = yok_post + [b for b in tum if b["tur"] == "implant"]  # implant bölgesi diğer türlerde sayılmaz
            teeth = dis_haritasi(o, img, reg, dm) if "klasik" in yontemler else None
            px = _px(img.shape)
            for y in yontemler:
                if y == "dedektor":
                    ham_k = ded.ham_kutular(img)
                    rest = ded.boya(img, *ded.kural_uygula(img, ded.esikle(ham_k), teeth))
                    kayitlar.setdefault(k, []).append(dict(bolum=_bolum(o["ad"]), img=img, ham=ham_k, px=px,
                                                           bolgeler=bolgeler, yok_post=yok_post, yok=yok,
                                                           teeth=teeth, kron_onb={}))
                else:
                    rest = restorasyon_tahmini(y, img, reg, teeth)
                for t in tur_y[y]:
                    say[y][t].ekle(rest == KOD[t], [b for b in bolgeler if b["tur"] == t], px, 0.05,
                                   yok_post if t == "implant" else yok)
                say[y]["restorasyon"].ekle(np.isin(rest, kodlar), [b for b in bolgeler if b["tur"] != "implant"],
                                           px, 0.05, yok)
                if y == yontemler[0] and ciz < 3 and bolgeler:
                    renk = {2: (40, 40, 255), 4: (0, 165, 255), 3: (255, 128, 0), 5: (160, 160, 160)}
                    _ciz(img, [(rest == c, renk[c]) for c in [KOD[t] for t in turler]], bolgeler,
                         f"{KAYNAK[k]} - {YONTEM[y]}: kirmizi dolgu, turuncu kron, mavi kanal, gri implant; yesil uzman",
                         os.path.join(oniz(), f"restorasyon_{y}_{k}_{o['ad']}.jpg"))
                    ciz += 1
            D.ilerleme(i, len(liste), t0)
        for y in yontemler:
            sonuc[y][k] = {t: s.ozet() for t, s in say[y].items()}
            ys = say[y]["restorasyon"].yoksayilan
            ek = "  [implant: ayrı implant modeli]" if y == "dedektor" and ded._implant_ayri() else ""
            print(f"    {YONTEM[y]}:{ek}" + (f"  ({ys} tahmin implant/kanal postu bölgesine düştü: sayılmadı)" if ys else ""))
            for t in tur_y[y] + ["restorasyon"]:
                satir_yaz(TR[t], sonuc[y][k][t])
        if "dedektor" in yontemler:
            kal_turler[k] = tur_y["dedektor"]
            if "implant" in turler:
                tani = implant_tanisi(ded, kayitlar[k])
                if tani:
                    sonuc.setdefault("implant_tanisi", tani)
    if "dedektor" in yontemler and kayitlar.get("restorasyon_pk"):
        kal = sinif_kalibrasyonu(ded, kayitlar["restorasyon_pk"], kal_turler["restorasyon_pk"],
                                 kayitlar.get("mopg7"), kal_turler.get("mopg7", ()))
        if kal:
            sonuc["dedektor_test"] = {"restorasyon_pk": kal["test_once"]}
            sonuc["dedektor_kal"] = {"restorasyon_pk": kal["test_sonra"]}
            if "mopg_sonra" in kal:
                sonuc["dedektor_kal"]["mopg7"] = kal["mopg_sonra"]
            sonuc["esik_kalibrasyonu"] = {k_: v for k_, v in kal.items() if k_ in ("esikler", "simdiki",
                                                                                    "dogrulama_goruntu", "test_goruntu")}
            if kaydet:
                esikleri_kaydet(ded, kal)
            elif kal["esikler"] != kal["simdiki"]:
                print("\n    Bu eşikleri uygulamaya kaydetmek için:  python dis_test.py restorasyon --kaydet")
        kk = kron_kalibrasyonu(ded, kayitlar["restorasyon_pk"], kayitlar.get("mopg7"))
        if kk:
            sonuc["kron_kurali"] = {k_: v for k_, v in kk.items() if k_ != "dogrulama"}
            sonuc["dedektor_kron"] = {"restorasyon_pk": kk["test_sonra"]}
            if "mopg_sonra" in kk:
                sonuc["dedektor_kron"]["mopg7"] = kk["mopg_sonra"]
            if kaydet:
                kron_kuralini_kaydet(ded, kk)
            elif kk["secilen"] != kk["simdiki"]:
                print("\n    Bu kuralı uygulamaya kaydetmek için:  python dis_test.py restorasyon --kaydet")
    return sonuc


# ============================================================================ özet
def ozet_yaz(kayit):
    md = ["# Dış test sonuçları", "",
          "Modeller bu görüntülerin hiçbirini eğitimde görmedi. Ölçüt her bulgu türü için F1; hedef 0,70.", ""]
    if kayit.get("kopya"):
        md += ["## Kopya kontrolü", "", "| Veri seti | Görüntü | Eğitim kopyası | Set içi tekrar | Eğitime en yüksek benzerlik |",
               "|---|---|---|---|---|"]
        for k, x in kayit["kopya"].items():
            md.append(f"| {KAYNAK[k]} | {x['goruntu']} | {x.get('egitim_kopyasi', x['cikarilan'])} | "
                      f"{x.get('set_ici_tekrar', 0)} | {', '.join(f'{v:.3f}' for v in x['en_yuksek'])} |")
        md.append("")
    satirlar = []
    for y, ks in kayit.get("restorasyon", {}).items():
        if y not in YONTEM:  # tanı ve eşik kayıtları tabloya girmez
            continue
        for k, ts in ks.items():
            for t, x in ts.items():
                satirlar.append((TR[t], KAYNAK[k], YONTEM[y], x))
    for y, ks in kayit.get("curuk", {}).items():
        for k, x in ks.items():
            if "duyarlilik" in x:  # eski kayıt biçimi (yalnızca bölge düzeyi)
                x = {"bolge": x}
            for duzey, ad in (("dis", "Çürük (diş düzeyinde)"), ("dis_test", "Çürük (diş, yalnız test bölümü)"),
                              ("dis_kalibre", "Çürük (diş, test; eşik doğrulamada kalibre)"),
                              ("bolge", "Çürük (bölge düzeyinde)")):
                if duzey in x:
                    ek = f" (eşik {x[duzey]['esik']:.2f})" if "esik" in x[duzey] else ""
                    satirlar.append((ad, KAYNAK[k], YONTEM[y] + ek, x[duzey]))
    if satirlar:
        md += ["DENTEX test etiketleri hekimlerin Türkçe adlarıyla gelir; çürük için 'çürük' ve 'kanal' (kanal tedavisi "
               "gerektiren derin çürük) etiketleri kullanıldı. 'Sağlam', 'küretaj', 'çekim', 'kırık' etiketli dişlerde "
               "bulunan çürük yanlış alarm sayıldı. Klinik kalibrasyonu: diş sınıflandırıcının eşiği DENTEX'in 50 "
               "görüntülük doğrulama bölümünde seçilip 250 görüntülük test bölümünde ölçüldü (test görüntülerine "
               "bakılarak ayar yapılmadı); kalibrasyonsuz sonuç da tabloda.", ""]
        md += ["Restorasyonda, veri setinin ayrıca etiketlediği ama modelin tanımadığı türlerin (implant, kanal postu) "
               "bölgelerine düşen tahminler ne doğru ne yanlış sayıldı.", ""]
        ek = kayit.get("restorasyon", {}).get("esik_kalibrasyonu")
        if ek:
            md += ["Türe özel eşikler (" + ", ".join(f"{_kucuk(TR[t])} {e:.2f}" for t, e in ek["esikler"].items())
                   + f") Pakistan/Tayland setinin {ek['dogrulama_goruntu']} görüntülük doğrulama bölümünde seçildi; "
                   f"bu setteki sonuçları yalnızca {ek['test_goruntu']} görüntülük test bölümünden. MOPG tamamen dış.", ""]
        md += ["## Bulgu tespiti", "", "| Bulgu | Veri seti | Yöntem | Duyarlılık | Kesinlik | F1 | Hedef |",
               "|---|---|---|---|---|---|---|"]
        for t, k, y, x in satirlar:
            md.append(f"| {t} | {k} | {y} | %{100 * x['duyarlilik']:.1f} | %{100 * x['kesinlik']:.1f} | {x['f1']:.3f} | "
                      f"{'geçti' if x['f1'] >= HEDEF else 'geçmedi'} |")
        md.append("")
    n = kayit.get("numara")
    if n:
        md += ["## Diş numaralama (DENTEX)", "",
               f"- {n['dis']} diş (uzmanın bulgu işaretlediği dişler): bulunan %{100 * n['bulunan']:.1f}, "
               f"FDI numarası doğru %{100 * n['dogruluk']:.1f}; gömülü dişler hariç %{100 * n['gomulu_haric']:.1f}.", ""]
    os.makedirs(D.SONUC, exist_ok=True)
    open(os.path.join(D.SONUC, "dis_test_ozet.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")


def main():
    ap = argparse.ArgumentParser(description="Dış test (eğitimde görülmemiş veri setleri)")
    ap.add_argument("bolumler", nargs="*", help="numara, curuk, restorasyon (boş: hepsi)")
    ap.add_argument("--curuk-modelleri", default="swinunet,nnunet")
    ap.add_argument("--dis-modeli", default="maskrcnn")
    ap.add_argument("--cekirdek", type=int, default=0)
    ap.add_argument("--n", type=int, default=-1)
    ap.add_argument("--kaydet", action="store_true",
                    help="restorasyon: Pakistan/Tayland doğrulamasında seçilen türe özel eşikleri modele kaydet")
    ap.add_argument("--pk-en-boy", type=float, default=2.0,
                    help="kareye sıkıştırılmış Pakistan + Tayland görüntülerinin açılacağı en/boy oranı (0: açma)")
    a = ap.parse_args()
    bolumler = a.bolumler or ["numara", "curuk", "restorasyon"]
    for b in bolumler:
        if b not in ("numara", "curuk", "restorasyon"):
            D.hata(f"bilinmeyen bölüm: {b} (numara, curuk, restorasyon)")
    if a.cekirdek > 0:
        os.environ["PANO_ORT_THREADS"] = str(a.cekirdek)
    t_bas = time.time()
    reg = D.load_registry()
    dm = a.dis_modeli if a.dis_modeli in reg["teeth"] and reg["teeth"][a.dis_modeli].available() else \
        next((y for y in ("maskrcnn", "swinunet", "nnunet") if y in reg["teeth"] and reg["teeth"][y].available()), None)
    modeller = [y for y in a.curuk_modelleri.split(",") if y in reg["lesions"] and reg["lesions"][y].available()]

    ded = reg.get("restorations", {}).get("dedektor")
    implant = bool(ded is not None and ("implant" in (getattr(ded, "meta", {}) or {}).get("classes", {}).values()
                                        or (hasattr(ded, "_implant_ayri") and ded._implant_ayri())))
    setler = veri_setleri(a.n, a.pk_en_boy, implant)
    print("Dış test veri setleri:")
    for k, s in setler.items():
        es = s.get("eslesme")
        ek = ""
        if es:
            ek = "  sınıflar: " + (", ".join(f"{es[0][i]} -> {TR[t]}" for i, t in sorted(es[1].items())) or "EŞLEŞEN YOK")
            disari = [es[0][i] for i in sorted(es[0]) if i not in es[1]]
            if disari and k != "dentalopg":
                ek += "  (ölçülmeyen: " + ", ".join(disari) + ")"
            ys = s["ornekler"][0].get("yoksay") if s["ornekler"] else None
            if ys:
                ek += "  (sayılmayan bölge: " + ", ".join(es[0][i] for i in sorted(ys)) + ")"
        boyut = ""
        if s["ornekler"]:
            o0 = s["ornekler"][0]
            im0, im = cv2.imread(o0["yol"], cv2.IMREAD_GRAYSCALE), goruntu_oku(o0)
            if im is not None:
                boyut = f" (ör. {im.shape[1]}x{im.shape[0]}" + (f", dosyada {im0.shape[1]}x{im0.shape[0]}: kareye "
                                                                 f"sıkıştırılmış, en/boy geri açıldı"
                                                                 if im.shape != im0.shape else "") + ")"
        if k == "dentex" and s["ornekler"]:
            for bol in ("val", "test"):
                oo = [o for o in s["ornekler"] if o["ad"].startswith(bol) and o["notlar"] is not None]
                dis = sum(len({f for f, _, _ in o["notlar"]}) for o in oo)
                cur = sum(len({f for f, t, _ in o["notlar"] if t in (1, 3)}) for o in oo)
                ek += f"  [{bol}: {len(oo)} görüntü, etiketli diş {dis}, çürüklü diş {cur}]"
        print(f"    {KAYNAK[k]:22s} {len(s['ornekler']):4d} görüntü{boyut}{ek}")
    if SOZLUK:
        print("    DENTEX test etiketleri (ada göre): " + ", ".join(
            f"{t}-{a}: {n} ({TR_ANLAM.get(TR_TANI.get(asc(a).lower()), 'yalnızca numaralama')})"
            for (t, a), n in sorted(SOZLUK.items())))
        print("    Not: 'kanal' etiketi derin çürük sayılır (görüntü başına sıklığı doğrulama setindeki derin çürükle aynı).")
    if setler["dentex"]["okunamayan"]:
        lp = setler["dentex"]["okunamayan"][0]
        print(f"\n  UYARI: {len(setler['dentex']['okunamayan'])} DENTEX etiket dosyasının biçimi tanınmadı; o görüntüler "
              f"ölçülmeyecek. Bana şu dosyayı gönderin: {lp}")
        try:
            print("    ilk 300 karakter: " + open(lp, encoding="utf-8").read()[:300])
        except Exception:
            pass
    if not any(s["ornekler"] for s in setler.values()):
        D.hata("egitim\\ham altında dış test verisi bulunamadı (dentex, mopg7, restorasyon_pk).")

    kayit_yol = os.path.join(D.SONUC, "dis_test.json")
    kayit = json.load(open(kayit_yol, encoding="utf-8")) if os.path.exists(kayit_yol) else {}
    kayit["kopya"] = kopya_kontrolu(setler)
    if "numara" in bolumler and dm:
        kayit["numara"] = olc_numara(setler, reg, dm)
    if "curuk" in bolumler:
        if not modeller and not reg.get("tooth_caries"):
            print("Çürük modeli bulunamadı; çürük bölümü atlandı.")
        else:
            kayit.setdefault("curuk", {}).update(olc_curuk(setler, reg, modeller, dm))
    if "restorasyon" in bolumler and dm:
        kayit.setdefault("restorasyon", {}).update(olc_restorasyon(setler, reg, dm, a.kaydet))
    kayit["goruntu_sinirli"] = a.n > 0
    os.makedirs(D.SONUC, exist_ok=True)
    json.dump(kayit, open(kayit_yol, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    ozet_yaz(kayit)
    print(f"\nÖzet tablo: egitim\\veri\\sonuclar\\dis_test_ozet.md   örnek görüntüler: egitim\\veri\\onizleme\\dis_test")
    print(f"Toplam süre: {(time.time() - t_bas) / 60:.0f} dk")


if __name__ == "__main__":
    main()
