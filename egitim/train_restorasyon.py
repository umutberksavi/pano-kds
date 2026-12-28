"""
Restorasyon (dolgu, kron, kanal dolgusu) tespiti: Faster R-CNN (torchvision, COCO ön eğitimli ResNet-50 FPN v2),
DentalOPG-1550 uzman kutularıyla. Uygulamada kutunun içindeki parlak malzeme Otsu eşiğiyle ayrılır.

  python train_restorasyon.py --deneme       # önce bunu: 20 adım eğitim + ONNX denemesi (~5 dk)
  python train_restorasyon.py                # asıl eğitim (24 epoch, ~1-1,5 saat), ardından ONNX ve uygulamaya ekleme
  python degerlendir.py dolgu-ayar           # sonra: klasik yöntem ve bu model aynı test görüntülerinde karşılaştırılır
  python train_restorasyon.py --implant      # implantı da öğrenir (Pakistan + Tayland etiketleri; ~1,5 saat)
  python train_restorasyon.py --sadece-onnx  # eğitilmiş modelin skor eşiğini yeniden seçer, ONNX'e çevirir (~5 dk)

Seçenekler: --epoch 24  --batch 2  --lr 0.005  --isci 2  --sifirdan
Yarıda kesilirse aynı komut kaldığı epoch'tan devam eder.

Veri: egitim/ham/dentalopg (Roboflow YOLO etiketleri + tam çözünürlüklü orijinaller). Bölümler veri setinin kendi
train / valid / test ayrımıdır: eğitim train'de, model seçimi valid'de, son ölçüm test'te.
Sınıflar: 1 dolgu (Filling), 2 kron (Cap + Bridge), 3 kanal dolgusu (Rootcanel). Yatay çevirme kullanılır
(restorasyon türü sağ/sol ayırmaz). Başka cihazlardan gelen röntgenlere genelleme için eğitimde düşük çözünürlük,
CLAHE, bulanıklık/keskinleştirme, JPEG sıkıştırma, pozlama, kontrast ve gürültü çeşitlendirmesi uygulanır.
Çıktılar: veri/restorasyon/ (model_best.pth, log.csv, progress.png), ../models/restorasyon_dedektor.onnx + .json
"""
import argparse
import csv
import json
import math
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
VERI = os.path.join(HERE, "veri")
CIKTI = os.path.join(VERI, "restorasyon")  # --pk ile veri/restorasyon_pk
MODELS = os.path.join(ROOT, "models")
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import torch  # noqa: E402

UZUN_KENAR = 1600
EGITIM_KISA = (736, 768, 800, 832, 864)
SKOR_ESIGI = 0.5
YOLO_SINIF = {5: 1, 2: 2, 1: 2, 11: 3}            # data.yaml: Filling, Cap, Bridge, Rootcanel
ADLAR = {1: "filling", 2: "crown", 3: "root_canal"}
N_SINIF = 4                                       # arka plan + 3


def hata(msg):
    print("\nHATA: " + msg + "\n")
    sys.exit(1)


# ---------------------------------------------------------------------------- veri
def oku(lp, yol, es=None, eb=None):
    """Küçültülmüş görüntü ve kutular (küçültülmüş ölçekte). es: YOLO sınıfı -> bizim sınıf (varsayılan DentalOPG);
    eb: kareye sıkıştırılmış görüntülerin geri açılacağı en/boy oranı (Pakistan + Tayland seti)."""
    es = YOLO_SINIF if es is None else es
    img = cv2.imread(yol, cv2.IMREAD_GRAYSCALE)
    if eb and img.shape[0] == img.shape[1]:
        H0 = img.shape[0]
        img = cv2.resize(img, (int(round(H0 * eb)), H0), interpolation=cv2.INTER_LINEAR)
    H, W = img.shape
    s = min(1.0, UZUN_KENAR / max(H, W))
    if s < 1:
        img = cv2.resize(img, (int(round(W * s)), int(round(H * s))), interpolation=cv2.INTER_AREA)
    h, w = img.shape
    boxes, labels = [], []
    for satir in open(lp).read().split("\n"):
        p = satir.split()
        if len(p) < 5 or int(float(p[0])) not in es:
            continue
        v = list(map(float, p[1:]))
        if len(v) == 4:
            x, y, bw, bh = v
            x0, y0, x1, y1 = (x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h
        else:  # YOLO poligon biçimi
            x0, y0, x1, y1 = min(v[0::2]) * w, min(v[1::2]) * h, max(v[0::2]) * w, max(v[1::2]) * h
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
        if x1 - x0 >= 2 and y1 - y0 >= 2:
            boxes.append([x0, y0, x1, y1])
            labels.append(es[int(float(p[0]))])
    return img, np.array(boxes, np.float32).reshape(-1, 4), np.array(labels, np.int64)


KOPYA_ESIGI = 0.95  # parmak izi benzerliği (ayna çevrilmişi de denenir); farklı hastalar arasında ~0,85'i geçmez


def _implant_var(lp, es_id, kod):
    for sat in open(lp).read().split("\n"):
        p = sat.split()
        if p and es_id.get(int(float(p[0]))) == kod:
            yield 1


def pk_listesi(implant=False, sadece_implant=False):
    """Pakistan + Tayland eğitim bölümü. Dosya adları kaynaklar arasında çakışıyor (aynı numara farklı röntgen), bu
    yüzden kopyalar görüntü benzerliğiyle ayıklanır. Test bölümüne sızıntı olmasın diye: test/doğrulama görüntülerine
    benzeyenler ve (temkin için) onlarla aynı adı taşıyanlar eğitimden çıkarılır."""
    import glob
    import dis_test as T
    kok = os.path.join(T.ham(), "restorasyon_pk")
    yamlar = glob.glob(os.path.join(kok, "**", "data.yaml"), recursive=True)
    if not yamlar:
        hata(f"{kok} içinde data.yaml yok. Pakistan + Tayland setini ham\\restorasyon_pk altına açın.")
    adlar, es = T.eslesme(yamlar[0], {"filling", "crown", "root_canal"})
    es_id = {i: {"filling": 1, "crown": 2, "root_canal": 3}[t] for i, t in es.items()}
    imp_kod = 1 if sadece_implant else 4
    if sadece_implant:  # yalnız implant dedektörü: diğer restorasyonlar arka plandır
        es_id = {i: 1 for i, a in adlar.items() if "implant" in a.lower()}
        if not es_id:
            hata("Pakistan + Tayland setinde implant sınıfı bulunamadı.")
    elif implant:
        es_id.update({i: 4 for i, a in adlar.items() if "implant" in a.lower()})
        if 4 not in es_id.values():
            hata("Pakistan + Tayland setinde implant sınıfı bulunamadı.")
    temel = lambda st: st.split(".rf.")[0].lower()  # noqa: E731
    egitim = [x for x in T.yolo_seti(kok, ("train",)) if x[3]]
    test = list(T.yolo_seti(kok, ("val", "valid", "test")))
    test_temel = {temel(st) for _, st, _, _ in test}
    print(f"Pakistan + Tayland: {len(egitim)} eğitim dosyası için parmak izi çıkarılıyor...")
    iz = [T._iz(p) for _, _, p, _ in egitim]
    izt = [T._iz(p) for _, _, p, _ in test]
    A = np.stack([a for a, _ in iz])
    B = np.stack([b for _, b in iz])
    At = np.stack([a for a, _ in izt]) if izt else np.zeros((0, A.shape[1]), np.float32)
    test_ben = np.maximum(A @ At.T, B @ At.T).max(1) if len(At) else np.zeros(len(A))
    # aynı adı taşıyan eğitim dosyalarından kaçı gerçekten aynı görüntü? (yalnızca bilgi için)
    gruplar = {}
    for i, (_, st, _, _) in enumerate(egitim):
        gruplar.setdefault(temel(st), []).append(i)
    cift = ayni = 0
    for idx in gruplar.values():
        for u in range(len(idx)):
            for v in range(u + 1, len(idx)):
                cift += 1
                ayni += int(max(A[idx[u]] @ A[idx[v]], A[idx[u]] @ B[idx[v]]) >= KOPYA_ESIGI)
    tutulan, out, ad_cak, test_kop, ic_kop = [], [], 0, 0, 0
    for i, (_, st, p, lp) in enumerate(egitim):
        if temel(st) in test_temel:
            ad_cak += 1
            continue
        if test_ben[i] >= KOPYA_ESIGI:
            test_kop += 1
            continue
        if tutulan and max(float((A[tutulan] @ A[i]).max()), float((A[tutulan] @ B[i]).max())) >= KOPYA_ESIGI:
            ic_kop += 1
            continue
        tutulan.append(i)
        out.append((lp, p, es_id, 2.0))
    print(f"    aynı adı taşıyan dosya çiftlerinin %{100 * ayni / max(1, cift):.0f}'i gerçekten aynı görüntü "
          f"({ayni}/{cift} çift)")
    print(f"    eğitime alınan: {len(out)} görüntü; çıkarılan: test/doğrulama ile aynı adı taşıyan {ad_cak}, "
          f"test/doğrulamaya benzeyen {test_kop}, eğitim içi kopya {ic_kop}")
    ad = {1: "implant"} if sadece_implant else {**ADLAR, 4: "implant"}
    print("    sınıflar: " + ", ".join(f"{adlar[i]} -> {ad[k]}" for i, k in sorted(es_id.items())))
    if implant or sadece_implant:
        n_imp = sum(sum(_implant_var(lp, es_id, imp_kod)) for lp, *_ in out)
        n_gor = sum(1 for lp, *_ in out if any(_implant_var(lp, es_id, imp_kod)))
        print(f"    implant kutusu: {n_imp}, implantlı görüntü: {n_gor} (yalnızca bu setten; DentalOPG'de implant etiketi yok)")
    return out


def _implant_en_boy(lp, es_id):
    """Görüntüdeki implant kutularının ortanca en/boy oranı (kareye sıkıştırılmış görüntü 2:1'e açılmış hâliyle)."""
    oran = []
    for sat in open(lp).read().split("\n"):
        p = sat.split()
        if len(p) >= 5 and es_id.get(int(float(p[0]))) == 1:
            v = list(map(float, p[1:]))
            w, h = (v[2], v[3]) if len(v) == 4 else (max(v[0::2]) - min(v[0::2]), max(v[1::2]) - min(v[1::2]))
            oran.append(2 * w / max(h, 1e-6))
    return float(np.median(oran)) if oran else 0.0


def pk_dogrulama_implant():
    """Pakistan + Tayland doğrulama bölümü, yalnız implant etiketi (test bölümü dış teste kalır)."""
    import glob
    import dis_test as T
    kok = os.path.join(T.ham(), "restorasyon_pk")
    adlar = T.yaml_adlar(glob.glob(os.path.join(kok, "**", "data.yaml"), recursive=True)[0])
    es_id = {i: 1 for i, a in adlar.items() if "implant" in a.lower()}
    return [(lp, p, es_id, 2.0) for _, _, p, lp in T.yolo_seti(kok, ("val", "valid")) if lp]


def r(a, b):
    return float(torch.empty(1).uniform_(a, b))


def cihaz_artir(img):
    """Farklı röntgen cihazlarını ve çekim ayarlarını taklit eder (uint8 gri görüntü -> 0-1 float).
    Amaç, modelin tek bir veri setinin görüntü karakterine alışmasını önlemek: dış veride düşüşü azaltır."""
    h, w = img.shape
    if r(0, 1) < 0.2:   # düşük çözünürlüklü cihaz
        f = r(0.5, 0.8)
        img = cv2.resize(cv2.resize(img, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_AREA),
                         (w, h), interpolation=cv2.INTER_LINEAR)
    if r(0, 1) < 0.25:  # cihaz yazılımının kontrast iyileştirmesi
        img = cv2.createCLAHE(clipLimit=r(1.5, 3.0), tileGridSize=(8, 8)).apply(img)
    u = r(0, 1)
    if u < 0.25:        # bulanık çekim
        img = cv2.GaussianBlur(img, (0, 0), r(0.6, 1.6))
    elif u < 0.45:      # keskinleştirilmiş çekim
        a = r(0.3, 1.0)
        img = cv2.addWeighted(img, 1 + a, cv2.GaussianBlur(img, (0, 0), 2.0), -a, 0)
    if r(0, 1) < 0.3:   # JPEG olarak kaydedilmiş/gönderilmiş görüntü
        _, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(r(35, 90))])
        img = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
    x = (img.astype(np.float32) / 255.0) ** r(0.6, 1.6)                      # pozlama eğrisi
    m = float(x.mean())
    x = (x - m) * r(0.7, 1.4) + m + r(-0.1, 0.1)                             # kontrast, parlaklık
    if r(0, 1) < 0.3:   # sensör gürültüsü
        g = np.random.default_rng(int(r(0, 1e9)))
        x = x + g.normal(0, r(0.005, 0.03), x.shape).astype(np.float32)
    return np.clip(x, 0, 1)


def uzaklastir(img, boxes, z):
    """Görüntüyü z oranında küçültüp aynı boyutta bir tuvale (kenar grisiyle dolu) rastgele yere koyar: yakın
    çekim/kırpılmış eğitim görüntülerindeki büyük implantlar, panoramikteki küçük boyutlarına iner."""
    h, w = img.shape
    kw, kh = max(8, int(w * z)), max(8, int(h * z))
    kucuk = cv2.resize(img, (kw, kh), interpolation=cv2.INTER_AREA)
    kenar = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]])
    tuval = np.full_like(img, int(np.median(kenar)))
    ox, oy = int(r(0, w - kw)), int(r(0, h - kh))
    tuval[oy:oy + kh, ox:ox + kw] = kucuk
    b = boxes.copy()
    b[:, [0, 2]] = b[:, [0, 2]] * (kw / w) + ox
    b[:, [1, 3]] = b[:, [1, 3]] * (kh / h) + oy
    return tuval, b


class RestVeri(torch.utils.data.Dataset):
    def __init__(self, liste, egitim, uzak=False):
        self.liste, self.egitim, self.uzak = list(liste), egitim, uzak

    def __len__(self):
        return len(self.liste)

    def ornek(self, i):
        img, boxes, labels = oku(*self.liste[i])
        if not self.egitim:
            return img.astype(np.float32) / 255.0, boxes, labels
        if self.uzak and r(0, 1) < 0.7:
            img, boxes = uzaklastir(img, boxes, r(0.3, 1.0))
        x = cihaz_artir(img)
        if r(0, 1) < 0.5:  # yatay çevirme (restorasyon türü sağ/sol ayırmaz)
            x = x[:, ::-1]
            boxes = boxes.copy()
            boxes[:, [0, 2]] = x.shape[1] - boxes[:, [2, 0]]
        return np.ascontiguousarray(x), boxes, labels

    def __getitem__(self, i):
        x, boxes, labels = self.ornek(i)
        t = torch.from_numpy(x)[None].expand(3, -1, -1).contiguous()
        return t, dict(boxes=torch.from_numpy(boxes), labels=torch.from_numpy(labels))


def artirma_onizle(liste, yol, n=4, uzak=False):
    """Deneme kipinde: aynı görüntünün çeşitlendirilmiş hâlleri, uzman kutularıyla (kontrol için)."""
    ds = RestVeri(liste[:1], True, uzak)
    renk = {1: (0, 0, 255), 2: (0, 165, 255), 3: (255, 128, 0), 4: (160, 160, 160)}
    satirlar = []
    for _ in range(n):
        x, b, l = ds.ornek(0)
        v = cv2.cvtColor((x * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        for (x0, y0, x1, y1), k in zip(b, l):
            cv2.rectangle(v, (int(x0), int(y0)), (int(x1), int(y1)), renk[int(k)], 2)
        satirlar.append(cv2.resize(v, (v.shape[1] // 2, v.shape[0] // 2)))
    cv2.imwrite(yol, np.vstack([np.hstack(satirlar[:2]), np.hstack(satirlar[2:4])]))


def topla(b):
    return tuple(zip(*b))


# ---------------------------------------------------------------------------- model
def model_kur(on_egitimli=True, n_sinif=N_SINIF):
    from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    w = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT if on_egitimli else None
    m = fasterrcnn_resnet50_fpn_v2(weights=w, min_size=EGITIM_KISA, max_size=UZUN_KENAR)
    m.roi_heads.box_predictor = FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features, n_sinif)
    return m


def onceki_modelden(model, yol):
    """Önceki modelin ağırlıkları; sınıf sayısı arttıysa (implant eklendi) eski sınıfların çıkış satırları korunur,
    yeni sınıfınki rastgele kalır."""
    sd = torch.load(yol, map_location="cpu", weights_only=False)["model"]
    hedef = model.state_dict()
    for k, v in sd.items():
        if k not in hedef:
            continue
        if hedef[k].shape == v.shape:
            hedef[k] = v
        elif k.startswith("roi_heads.box_predictor") and hedef[k].shape[1:] == v.shape[1:]:
            t = hedef[k].clone()
            t[:v.shape[0]] = v
            hedef[k] = t
    model.load_state_dict(hedef)


def iou_np(a, b):
    """a: Nx4, b: Mx4 kutular -> NxM IoU."""
    ix0 = np.maximum(a[:, None, 0], b[None, :, 0]); iy0 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix1 = np.minimum(a[:, None, 2], b[None, :, 2]); iy1 = np.minimum(a[:, None, 3], b[None, :, 3])
    kes = np.clip(ix1 - ix0, 0, None) * np.clip(iy1 - iy0, 0, None)
    alan = lambda k: (k[:, 2] - k[:, 0]) * (k[:, 3] - k[:, 1])
    return kes / np.maximum(alan(a)[:, None] + alan(b)[None, :] - kes, 1e-9)


@torch.no_grad()
def tahminler(model, liste, cihaz):
    """Her görüntü için (uzman kutuları, uzman sınıfları, tahmin kutuları, sınıfları, skorları); skor >= 0,05."""
    model.eval()
    out = []
    for x in liste:
        img, gb, gl = oku(*x)
        x = torch.from_numpy(img.astype(np.float32) / 255.0)[None].expand(3, -1, -1).contiguous().to(cihaz)
        with torch.autocast(cihaz.type, dtype=torch.float16, enabled=cihaz.type == "cuda"):
            o = model([x])[0]
        out.append((gb, gl, o["boxes"].float().cpu().numpy(), o["labels"].cpu().numpy(), o["scores"].float().cpu().numpy()))
    return out


def olc(tahmin, esik=SKOR_ESIGI):
    """Tespit düzeyinde: uzman kutusu, IoU >= 0,3 bir tahminle örtüşüyorsa bulunmuş sayılır."""
    n_gt = bulunan = tur = n_t = dogru_t = 0
    for gb, gl, pb, pl, ps in tahmin:
        sec = ps >= esik
        pb, pl = pb[sec], pl[sec]
        n_gt += len(gb)
        n_t += len(pb)
        if len(gb) and len(pb):
            iou = iou_np(gb, pb)
            bul = iou.max(1) >= 0.3
            bulunan += int(bul.sum())
            tur += int((pl[iou.argmax(1)[bul]] == gl[bul]).sum())
            dogru_t += int((iou.max(0) >= 0.3).sum())
    duy, kes = bulunan / max(1, n_gt), dogru_t / max(1, n_t)
    return dict(duyarlilik=duy, kesinlik=kes, f1=2 * duy * kes / max(1e-9, duy + kes), tur=tur / max(1, bulunan))


def kutu_olc(model, liste, cihaz, esik=SKOR_ESIGI):
    return olc(tahminler(model, liste, cihaz), esik)


def esik_sec(tahmin):
    """Skor eşiğini doğrulama bölümünde F1'e göre seçer (eşitlikte yüksek eşik: daha az yanlış alarm)."""
    sonuc = [(t, olc(tahmin, t)) for t in np.round(np.arange(0.20, 0.951, 0.05), 2)]
    en = max(v["f1"] for _, v in sonuc)
    t, v = max(((t, v) for t, v in sonuc if v["f1"] >= en - 0.005), key=lambda x: x[0])
    print("    eşik   duyarlılık  kesinlik   F1")
    for tt, vv in sonuc:
        print(f"    {tt:.2f}     %{100 * vv['duyarlilik']:5.1f}    %{100 * vv['kesinlik']:5.1f}   {vv['f1']:.3f}"
              + ("   <- seçildi" if tt == t else ""))
    return float(t), v


def grafik(log, yol):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    ep = [x["epoch"] for x in log]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ep, [x["kayip"] for x in log])
    ax[0].set_title("Eğitim kaybı")
    for k, ad in (("f1", "F1"), ("duyarlilik", "duyarlılık"), ("kesinlik", "kesinlik")):
        ax[1].plot(ep, [x[k] for x in log], label=ad)
    ax[1].set_ylim(0, 1)
    ax[1].set_title("Doğrulama")
    ax[1].legend()
    for a_ in ax:
        a_.set_xlabel("epoch")
    fig.tight_layout()
    fig.savefig(yol, dpi=90)
    plt.close(fig)


def onnx_cevir(model, yol, ornek):
    import onnxruntime as ort
    model = model.cpu().eval()
    img, _, _ = oku(*ornek)
    x = torch.from_numpy(img.astype(np.float32) / 255.0)[None].expand(3, -1, -1).contiguous()
    ortak = dict(input_names=["images"], output_names=["boxes", "labels", "scores"],
                 dynamic_axes={"images": [1, 2], "boxes": [0], "labels": [0], "scores": [0]})
    son = None
    for opset in (17, 16, 11):
        try:
            torch.onnx.export(model, ([x],), yol, opset_version=opset, dynamo=False, **ortak)
            break
        except Exception as e:
            son = e
            print(f"    opset {opset} olmadı: {type(e).__name__}: {str(e)[:160]}")
    else:
        hata(f"Faster R-CNN ONNX'e çevrilemedi: {son}\nBu çıktının tamamını gönderin.")
    print(f"    ONNX yazıldı (opset {opset}), {os.path.getsize(yol) / 1e6:.0f} MB")
    x2 = torch.nn.functional.interpolate(x[None], scale_factor=0.9, mode="bilinear")[0]
    with torch.no_grad():
        o = model([x2])[0]
    ref = o["boxes"][o["scores"] >= SKOR_ESIGI].numpy()
    sess = ort.InferenceSession(yol, providers=["CPUExecutionProvider"])
    t0 = time.time()
    b, _, s = sess.run(None, {sess.get_inputs()[0].name: x2.numpy()})
    sure = time.time() - t0
    onx = b[s >= SKOR_ESIGI]
    fark = float(np.abs(np.sort(ref, 0) - np.sort(onx, 0)).max()) if len(ref) == len(onx) and len(ref) else 0.0
    print(f"    PyTorch/ONNX kutu sayısı {len(ref)} / {len(onx)}, en büyük koordinat farkı {fark:.2f} piksel, "
          f"CPU'da {sure:.1f} sn")
    if len(ref) != len(onx) or fark > 2:
        print("    UYARI: ONNX çıktısı PyTorch'tan farklı. Bu çıktıyı bana gönderin.")


def egit(model, tr, va, a, cihaz, CIKTI, uzak=False):
    """Ortak eğitim döngüsü: her epoch sonunda doğrulama, en iyi F1'li model model_best.pth'ye."""
    log, basla, en_iyi = [], 0, -1.0
    son_yol, en_iyi_yol = os.path.join(CIKTI, "model_last.pth"), os.path.join(CIKTI, "model_best.pth")
    if not a.sadece_onnx:
        dl = torch.utils.data.DataLoader(RestVeri(tr, True, uzak), batch_size=a.batch, shuffle=True, drop_last=True,
                                         num_workers=a.isci, collate_fn=topla, persistent_workers=a.isci > 0,
                                         pin_memory=True)
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.SGD(params, lr=a.lr, momentum=0.9, weight_decay=1e-4)
        epochs = 1 if a.deneme else a.epoch
        adim_ep = 20 if a.deneme else len(dl)
        toplam = epochs * adim_ep
        isinma = max(1, min(300, toplam // 10))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda it: (it + 1) / isinma if it < isinma else
            0.5 * (1 + math.cos(math.pi * (it - isinma) / max(1, toplam - isinma))))
        scaler = torch.amp.GradScaler("cuda")
        if os.path.exists(son_yol) and not (a.sifirdan or a.deneme):
            ck = torch.load(son_yol, map_location="cpu", weights_only=False)
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["opt"])
            sched.load_state_dict(ck["sched"])
            scaler.load_state_dict(ck["scaler"])
            basla, en_iyi, log = ck["epoch"], ck["en_iyi"], ck["log"]
            print(f"Kayıtlı ilerleme bulundu: {basla}. epoch'tan devam ediliyor (baştan için --sifirdan).")
        print(f"Eğitim: batch {a.batch}, {epochs} epoch x {adim_ep} adım" + ("  [DENEME]" if a.deneme else ""))
        val = va[:5] if a.deneme else va
        for ep in range(basla, epochs):
            model.train()
            t0, kayiplar = time.time(), []
            for it, (imgs, tgts) in enumerate(dl):
                if it >= adim_ep:
                    break
                imgs = [i.to(cihaz, non_blocking=True) for i in imgs]
                tgts = [{k: v.to(cihaz, non_blocking=True) for k, v in t.items()} for t in tgts]
                try:
                    with torch.autocast("cuda", dtype=torch.float16):
                        kayip = sum(model(imgs, tgts).values())
                except torch.cuda.OutOfMemoryError:
                    hata("Ekran kartı belleği yetmedi. Aynı komuta şunu ekleyin:  --batch 1 --lr 0.0025")
                opt.zero_grad(set_to_none=True)
                if not torch.isfinite(kayip):
                    print("    uyarı: geçersiz kayıp, bu adım atlandı")
                    continue
                scaler.scale(kayip).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 10.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                kayiplar.append(kayip.item())
                if ep == basla and it == 30:
                    sn = (time.time() - t0) / 31
                    print(f"    adım başına {sn:.2f} sn, tahmini eğitim süresi ~{sn * (toplam - ep * adim_ep - it) / 60:.0f} dk"
                          f" (+ doğrulamalar); ekran kartı belleği {torch.cuda.max_memory_reserved() / 1e9:.1f} GB")
            v = kutu_olc(model, val, cihaz)
            kay = dict(epoch=ep + 1, kayip=float(np.mean(kayiplar)) if kayiplar else float("nan"),
                       sure_sn=round(time.time() - t0, 1), **v)
            log.append(kay)
            print(f"Epoch {ep + 1}/{epochs}  kayıp {kay['kayip']:.3f}  doğrulama: duyarlılık %{100 * v['duyarlilik']:.1f}, "
                  f"kesinlik %{100 * v['kesinlik']:.1f}, F1 {v['f1']:.3f}, tür %{100 * v['tur']:.1f}  ({kay['sure_sn']:.0f} sn)")
            if a.deneme:
                break
            if v["f1"] > en_iyi:
                en_iyi = v["f1"]
                torch.save(dict(model=model.state_dict(), epoch=ep + 1, dogrulama=v), en_iyi_yol)
                print(f"    en iyi model kaydedildi (F1 {en_iyi:.3f})")
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                            scaler=scaler.state_dict(), epoch=ep + 1, en_iyi=en_iyi, log=log), son_yol)
            with open(os.path.join(CIKTI, "log.csv"), "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(log[0].keys()))
                w.writeheader()
                w.writerows(log)
            grafik(log, os.path.join(CIKTI, "progress.png"))



# ---------------------------------------------------------------------------- ana akış
def implant_main(a):
    """Ayrı implant dedektörü. Önceki restorasyon modelleri implantı (etiketsiz olduğu için) arka plan saydı;
    o önyargı taşınmasın diye kutu başlıkları COCO'dan, yalnız omurga (röntgen öznitelikleri) ikinci modelden gelir.
    Eğitim: Pakistan + Tayland eğitim bölümü (implantlı görüntüler iki kez); model seçimi ve eşik: aynı setin
    doğrulama bölümü; test bölümü dış teste (dis_test.py) kalır."""
    from train_nnunet import gpu_kontrol
    a.epoch = a.epoch or 12
    a.lr = a.lr or 0.005
    CIKTI = os.path.join(VERI, "implant_olcekli")  # ilk deneme (veri\\implant) ölçek düzeltmesizdi
    gpu_kontrol()
    cihaz = torch.device("cuda")
    tr = pk_listesi(sadece_implant=True)
    # 90° döndürülmüş kopyalar (veri setindeki hazır çeşitlendirme): implant yatay görünür, panoramikte böyle
    # implant olmaz. Kutuların en/boy oranından tanınır ve çıkarılır.
    yatay = [x for x in tr if _implant_en_boy(x[0], x[2]) > 1.2]
    tr = [x for x in tr if _implant_en_boy(x[0], x[2]) <= 1.2]
    implantli = [x for x in tr if any(_implant_var(x[0], x[2], 1))]
    print(f"    döndürülmüş (yatay implantlı) {len(yatay)} görüntü çıkarıldı")
    tr = tr + implantli
    va = pk_dogrulama_implant()
    n_va = sum(sum(_implant_var(x[0], x[2], 1)) for x in va)
    print(f"Eğitim: {len(tr)} örnek (implantlı {len(implantli)} görüntü iki kez); doğrulama: {len(va)} görüntü, "
          f"{n_va} implant (Pakistan + Tayland doğrulama bölümü; test bölümüne dokunulmaz)")
    os.makedirs(CIKTI, exist_ok=True)
    model = model_kur(on_egitimli=not a.sadece_onnx, n_sinif=2).to(cihaz)
    kaynak = os.path.join(VERI, "restorasyon_pk", "model_best.pth")
    if not a.sadece_onnx and os.path.exists(kaynak) and (
            a.sifirdan or not os.path.exists(os.path.join(CIKTI, "model_last.pth"))):
        sd = torch.load(kaynak, map_location="cpu", weights_only=False)["model"]
        omurga = {k: v for k, v in sd.items() if k.startswith("backbone.")}
        model.load_state_dict(omurga, strict=False)
        model.to(cihaz)
        print(f"Başlangıç: omurga ikinci restorasyon modelinden ({len(omurga)} katman), öneri ve kutu başlıkları COCO'dan.")
    print("Ölçek: eğitim implantları çoğunlukla yakın çekim/kırpılmış görüntülerde (panoramiktekinin ~3 katı); "
          "görüntülerin %70'i rastgele 0,3-1 oranında küçültülüyor.")
    egit(model, tr, va, a, cihaz, CIKTI, uzak=True)
    if a.deneme:
        artirma_onizle(implantli or tr, os.path.join(CIKTI, "artirma_ornek.jpg"), uzak=True)
        print("Veri çeşitlendirme örneği: egitim\\veri\\implant_olcekli\\artirma_ornek.jpg "
              "(kırmızı kutular implantın üstünde olmalı; bazı kopyalar küçültülmüş)")
        print("ONNX denemesi (asıl modele dokunmaz)...")
        onnx_cevir(model, os.path.join(CIKTI, "deneme.onnx"), va[0])
        print("\nDeneme başarılı. Asıl eğitim için:  python train_restorasyon.py --yalniz-implant")
        return
    en_iyi_yol = os.path.join(CIKTI, "model_best.pth")
    if not os.path.exists(en_iyi_yol):
        hata("model_best.pth yok; önce eğitimi tamamlayın.")
    ck = torch.load(en_iyi_yol, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    model.to(cihaz)
    print(f"En iyi model: epoch {ck['epoch']}. Skor eşiği doğrulama bölümünde seçiliyor...")
    esik, d = esik_sec(tahminler(model, va, cihaz))
    os.makedirs(MODELS, exist_ok=True)
    onnx_yol = os.path.join(MODELS, "implant_dedektor.onnx")
    if os.path.exists(onnx_yol):
        import shutil
        os.makedirs(os.path.join(MODELS, "eski"), exist_ok=True)
        for uz in (".onnx", ".json"):
            y = os.path.join(MODELS, "implant_dedektor" + uz)
            if os.path.exists(y):
                shutil.copy2(y, os.path.join(MODELS, "eski", "implant_dedektor_onceki" + uz))
        print("    önceki implant modeli saklandı: models\\eski\\implant_dedektor_onceki.onnx")
    print(f"ONNX'e çevriliyor (eşik {esik:.2f}, doğrulama F1 {d['f1']:.3f})")
    onnx_cevir(model, onnx_yol, va[0])
    meta = dict(id="implant", task="implant", type="fasterrcnn", method="Faster R-CNN (yalnız implant) + Otsu",
                onnx="implant_dedektor.onnx", resize_long=UZUN_KENAR, score_threshold=esik, classes={"1": "implant"},
                note=f"Pakistan/Tayland eğitim bölümü ({len(tr) - len(implantli)} görüntü, implantlı "
                     f"{len(implantli)}), {ck['epoch']}. epoch; doğrulamada (aynı setin doğrulama bölümü, {n_va} implant) "
                     f"duyarlılık %{100 * d['duyarlilik']:.0f}, kesinlik %{100 * d['kesinlik']:.0f}. Skor eşiği {esik:.2f}.")
    json.dump(meta, open(os.path.join(MODELS, "implant_dedektor.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("    tanım dosyası yazıldı: models\\implant_dedektor.json (uygulama implantları artık bu modelden alır)")
    print("\nSon adım: dış test (implant, Pakistan + Tayland test bölümünde):")
    print("  python dis_test.py restorasyon --kaydet")


def main():
    ap = argparse.ArgumentParser(description="Restorasyon tespiti (Faster R-CNN) eğitimi")
    ap.add_argument("--epoch", type=int, default=None, help="varsayılan 24 (--pk ile 12)")
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=None, help="varsayılan 0.005 (--pk ile 0.0025)")
    ap.add_argument("--pk", action="store_true",
                    help="Pakistan + Tayland eğitim görüntülerini de kullan (ilk modelden ince ayar)")
    ap.add_argument("--implant", action="store_true",
                    help="implantı da öğren (Pakistan + Tayland etiketleriyle; --pk'yi içerir, ikinci modelden başlar)")
    ap.add_argument("--yalniz-implant", action="store_true",
                    help="ayrı implant dedektörü: yalnız Pakistan + Tayland, COCO'dan başlar (eski modellerin "
                         "implantı arka plan saymış olması taşınmaz)")
    ap.add_argument("--isci", type=int, default=2)
    ap.add_argument("--deneme", action="store_true")
    ap.add_argument("--sadece-onnx", action="store_true")
    ap.add_argument("--sifirdan", action="store_true")
    a = ap.parse_args()
    if a.yalniz_implant:
        return implant_main(a)
    a.pk = a.pk or a.implant
    a.epoch = a.epoch or (10 if a.implant else 12 if a.pk else 24)
    a.lr = a.lr or (0.0025 if a.pk else 0.005)
    CIKTI = os.path.join(VERI, "restorasyon_implant" if a.implant else "restorasyon_pk" if a.pk else "restorasyon")
    n_sinif = N_SINIF + 1 if a.implant else N_SINIF
    adlar = {**ADLAR, **({4: "implant"} if a.implant else {})}

    from degerlendir import dopg_liste
    from train_nnunet import gpu_kontrol
    gpu_kontrol()
    cihaz = torch.device("cuda")
    tr, e1 = dopg_liste("train")
    va, e2 = dopg_liste("valid")
    te, e3 = dopg_liste("test")
    print(f"DentalOPG: eğitim {len(tr)}, doğrulama {len(va)}, test {len(te)} görüntü"
          + (f" ({e1 + e2 + e3} etiketin orijinali bulunamadı, atlandı)" if e1 + e2 + e3 else ""))
    pk = pk_listesi(a.implant) if a.pk else []
    tr = tr + pk
    if a.pk:
        print("Model seçimi ve eşik yalnızca DentalOPG doğrulama bölümünde; Pakistan + Tayland doğrulama/test "
              "bölümleri dış teste (dis_test.py) kalır.")
    os.makedirs(CIKTI, exist_ok=True)
    son_yol, en_iyi_yol = os.path.join(CIKTI, "model_last.pth"), os.path.join(CIKTI, "model_best.pth")

    model = model_kur(on_egitimli=not a.sadece_onnx, n_sinif=n_sinif).to(cihaz)
    ilk = os.path.join(VERI, "restorasyon_pk" if a.implant else "restorasyon", "model_best.pth")
    if a.pk and not a.sadece_onnx and os.path.exists(ilk) and (
            a.sifirdan or not os.path.exists(os.path.join(CIKTI, "model_last.pth"))):
        onceki_modelden(model, ilk)
        model.to(cihaz)
        print("Başlangıç: " + ("ikinci restorasyon modeli (DentalOPG + Pakistan/Tayland); implant çıkışı eklendi."
                               if a.implant else "ilk restorasyon modeli (yalnızca DentalOPG ile eğitilmiş)")
              + " Üzerine ince ayar yapılıyor.")
    egit(model, tr, va, a, cihaz, CIKTI)

    if a.deneme:
        artirma_onizle(tr, os.path.join(CIKTI, "artirma_ornek.jpg"))
        if pk:
            artirma_onizle(pk, os.path.join(CIKTI, "artirma_ornek_pk.jpg"))
        print(f"Veri çeşitlendirme örneği: {os.path.relpath(os.path.join(CIKTI, 'artirma_ornek.jpg'), ROOT)} "
              "(kutular ayna çevirmede yer değiştirmeli)")
        print("ONNX denemesi (asıl modele dokunmaz)...")
        onnx_cevir(model, os.path.join(CIKTI, "deneme.onnx"), va[0])
        print("\nDeneme başarılı. Asıl eğitim için:  python train_restorasyon.py"
              + (" --implant" if a.implant else " --pk" if a.pk else ""))
        return
    if not os.path.exists(en_iyi_yol):
        hata("model_best.pth yok; önce eğitimi tamamlayın.")
    ck = torch.load(en_iyi_yol, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    model.to(cihaz)
    print(f"En iyi model: epoch {ck['epoch']}. Skor eşiği doğrulama bölümünde seçiliyor ({len(va)} görüntü, ~2 dk)...")
    esik, d = esik_sec(tahminler(model, va, cihaz))
    print(f"ONNX'e çevriliyor (eşik {esik:.2f}, doğrulama F1 {d['f1']:.3f})")
    os.makedirs(MODELS, exist_ok=True)
    onnx_yol = os.path.join(MODELS, "restorasyon_dedektor.onnx")
    if a.pk and os.path.exists(onnx_yol):  # önceki model saklanır (models\eski, uygulama oradan yüklemez)
        import shutil
        surum = "v2" if a.implant else "v1"
        os.makedirs(os.path.join(MODELS, "eski"), exist_ok=True)
        for uz in (".onnx", ".json"):
            y = os.path.join(MODELS, "restorasyon_dedektor" + uz)
            if os.path.exists(y):
                shutil.copy2(y, os.path.join(MODELS, "eski", f"restorasyon_dedektor_{surum}" + uz))
        print(f"    önceki model saklandı: models\\eski\\restorasyon_dedektor_{surum}.onnx")
    onnx_cevir(model, onnx_yol, va[0])
    del model
    torch.cuda.empty_cache()
    meta = dict(id="dedektor", task="restorations", type="fasterrcnn", method="Faster R-CNN + Otsu",
                onnx="restorasyon_dedektor.onnx", resize_long=UZUN_KENAR, score_threshold=esik,
                classes={str(k): v for k, v in adlar.items()},
                note=f"DentalOPG-1550{' + Pakistan/Tayland' if a.pk else ''}, {len(tr)} eğitim görüntüsü"
                     f"{'; implant da öğrenildi (yalnızca Pakistan/Tayland etiketleriyle)' if a.implant else ''}, "
                     f"{ck['epoch']}. epoch; doğrulamada (DentalOPG) kutu duyarlılığı "
                     f"%{100 * d['duyarlilik']:.0f}, kesinlik %{100 * d['kesinlik']:.0f}. Kutunun içindeki malzeme Otsu "
                     f"eşiğiyle ayrılır. Skor eşiği {esik:.2f} (doğrulamada seçildi).")
    json.dump(meta, open(os.path.join(MODELS, "restorasyon_dedektor.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("    tanım dosyası yazıldı: models\\restorasyon_dedektor.json (çürük modelleri restorasyonları artık buradan alır)")
    if a.pk:
        print("\nSon adım: dış test ve DentalOPG testi:")
        print("  python dis_test.py restorasyon")
        print("  python degerlendir.py dolgu")
    else:
        print("\nSon adım: klasik yöntemle karşılaştırma (DentalOPG test bölümü, ~15 dk):")
        print("  python degerlendir.py dolgu-ayar")


if __name__ == "__main__":
    main()
