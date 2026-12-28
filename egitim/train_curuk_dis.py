"""
Diş düzeyinde çürük sınıflandırıcı: her diş kesilir ve "bu dişte çürük var mı?" diye sorulur.
Üç kaynakla eğitilir: DC1000 (Çin), DentalOPG ve MOPG-7 (Bangladeş, 5+ klinik).
DENTEX (Türkiye) eğitimde ve ayar seçiminde HİÇ kullanılmaz: dış test için saklanır (dis_test.py).

  python train_curuk_dis.py --deneme     # ~5 dk: her kaynaktan birkaç görüntü + kısa eğitim + ONNX denemesi
  python train_curuk_dis.py              # 1) diş kırpıntıları (~30-40 dk)  2) eğitim (~30-40 dk)  3) eşik + ONNX
  python train_curuk_dis.py --sadece-onnx
  python train_curuk_dis.py --dentex     # DENTEX eğitim bölümünü de kullanır (DENTEX artık dış test olmaz)

Seçenekler: --epoch 15  --batch 48  --lr 3e-4  --isci 4  --sifirdan  --yeniden-hazirla
Yarıda kesilirse aynı komut kaldığı yerden devam eder (diş haritaları ve kırpıntılar kayıtlıdır).

Etiket: uzmanın çürük bölgesi (DC1000 maskesi, DentalOPG/MOPG-7 kutusu) en çok hangi dişle örtüşüyorsa (bölgenin en az
%20'si) o diş "çürüklü"dür; görüntünün diğer dişleri "çürüksüz". Bölümler veri setlerinin kendi ayrımıdır: eğitim train'de,
model ve eşik seçimi val'de, son ölçüm test'te. Her kaynak örneklemede eşit ağırlıkta tutulur (biri baskın olmasın).
Model: ResNet-50 (ImageNet ön eğitimli), girdi 224x224, kanallar gri-gri-diş maskesi.
Çıktılar: veri/curuk_dis/ (kırpıntılar, indeks.csv, model_best.pth, log.csv), ../models/dis_curuk.onnx + .json
"""
import argparse
import csv
import json
import math
import os
import sys
import time
import zlib

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
VERI = os.path.join(HERE, "veri")
MODELS = os.path.join(ROOT, "models")
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

import degerlendir as D  # noqa: E402
import dis_test as T  # noqa: E402
from pipeline.config import CLASS_TO_FDI  # noqa: E402
from pipeline.dis_kirp import BOYUT, PAY, bolge_disi, kirp  # noqa: E402
from train_restorasyon import cihaz_artir  # noqa: E402

KAYNAK_ADI = {"dc1000": "DC1000 (Çin)", "dentalopg": "DentalOPG", "mopg7": "MOPG-7", "dentex": "DENTEX (Türkiye)"}
NEG_GORUNTU_BASINA = 8   # eğitim bölümünde görüntü başına saklanan çürüksüz diş (çürüklülerin hepsi saklanır)
POZ_ORANI = 0.25         # her epoch'ta örneklerin dörtte biri çürüklü diş


def hata(msg):
    print("\nHATA: " + msg + "\n")
    sys.exit(1)


def cikti(deneme, dentex=False):
    return os.path.join(VERI, ("curuk_dis_dentex" if dentex else "curuk_dis") + ("_deneme" if deneme else ""))


# ============================================================================ 1) kırpıntılar
def kaynak_listeleri(n, dentex=False):
    """{kaynak: [(bölüm, ad, görüntü yolu, etiket bilgisi)]}"""
    out = {}
    if dentex:  # eğitim: resmî eğitim bölümü; model/eşik seçimi: resmî doğrulama (50); test: resmî test (250)
        liste = [("train", ad, yol, ("dentex", notlar)) for ad, yol, notlar in T.dentex_egitim()]
        if not liste:
            hata("DENTEX eğitim verisi bulunamadı. training_data.zip içindeki tam etiketli klasörü (görüntüler + json) "
                 "ham\\dentex altına açın.")
        dx, _ = T.dentex_ornekleri(-1)
        liste += [("val" if o["ad"].startswith("val") else "test", o["ad"], o["yol"], ("dentex", o["notlar"]))
                  for o in dx if o["notlar"] is not None]
        if n > 0:
            say, kisa = {}, []
            for x in liste:
                if say.get(x[0], 0) < n:
                    say[x[0]] = say.get(x[0], 0) + 1
                    kisa.append(x)
            liste = kisa
        out["dentex"] = liste
    sp = os.path.join(VERI, "caries", "splits.json")
    if os.path.exists(sp):
        s = json.load(open(sp))
        out["dc1000"] = [(b, c, os.path.join(VERI, "caries", "images", c + ".png"),
                          ("maske", os.path.join(VERI, "caries", "labels", c + ".png")))
                         for b in ("train", "val", "test") for c in (s.get(b, [])[:n] if n > 0 else s.get(b, []))]
    if os.path.isdir(os.path.join(T.ham(), "dentalopg")):
        import glob
        yaml = glob.glob(os.path.join(T.ham(), "dentalopg", "**", "data.yaml"), recursive=True)[0]
        _, es = T.eslesme(yaml, {"caries"})
        liste = []
        for b, bb in (("train", "train"), ("valid", "val"), ("test", "test")):
            for lp, yol in D.dopg_liste(b, n)[0]:
                liste.append((bb, os.path.splitext(os.path.basename(lp))[0][:80], yol, ("yolo", lp, es)))
        out["dentalopg"] = liste
    kok = os.path.join(T.ham(), "mopg7")
    if os.path.isdir(kok):
        import glob
        yaml = glob.glob(os.path.join(kok, "**", "data.yaml"), recursive=True)[0]
        _, es = T.eslesme(yaml, {"caries"})
        liste, say = [], {}
        for b, st, p, lp in T.yolo_seti(kok, ("train", "val", "test")):
            say[b] = say.get(b, 0) + 1
            if n <= 0 or say[b] <= n:
                liste.append((b, st, p, ("yolo", lp, es)))
        out["mopg7"] = liste
    return out


def uzman_bolgeleri(etiket, img):
    """[(maske penceresi bool, x0, y0)] uzman çürük bölgeleri, görüntü ölçeğinde."""
    H, W = img.shape
    if etiket[0] == "dentex":  # diş poligonları; çürük + derin çürük (test etiketlerinde 'çürük' + 'kanal')
        bolgeler, _ = T.etiketler(dict(tip="dentex", notlar=etiket[1]), H, W)
        return [(T.bolge_maskesi(b), b["kutu"][0], b["kutu"][1]) for b in (bolgeler or [])]
    if etiket[0] == "maske":
        gt = cv2.imread(etiket[1], cv2.IMREAD_UNCHANGED)
        if gt is None:
            return []
        if gt.shape != img.shape:
            gt = cv2.resize(gt, (W, H), interpolation=cv2.INTER_NEAREST)
        n, cc, st, _ = cv2.connectedComponentsWithStats((gt > 0).astype(np.uint8), 8)
        out = []
        for k in range(1, n):
            if st[k, cv2.CC_STAT_AREA] < 20:
                continue
            x, y, w, h = st[k, :4]
            out.append((cc[y:y + h, x:x + w] == k, x, y))
        return out
    return [(np.ones((b["kutu"][3] - b["kutu"][1], b["kutu"][2] - b["kutu"][0]), bool), b["kutu"][0], b["kutu"][1])
            for b in T.yolo_bolgeler(etiket[1], W, H, etiket[2])]


class DisBulucu:
    """Diş haritası: Mask R-CNN ekran kartında (PyTorch, eğitilmiş ağırlık) ya da yoksa uygulamanın ONNX modeli."""

    def __init__(self):
        self.model = None
        yol = os.path.join(VERI, "maskrcnn", "model_best.pth")
        if os.path.exists(yol) and torch.cuda.is_available():
            from train_maskrcnn import model_kur
            m = model_kur(on_egitimli=False)
            m.load_state_dict(torch.load(yol, map_location="cpu", weights_only=False)["model"])
            self.model = m.cuda().eval()
            self.ad = "Mask R-CNN (ekran kartı)"
        else:
            reg = D.load_registry()
            self.onnx = reg["teeth"].get("maskrcnn")
            if self.onnx is None or not self.onnx.available():
                hata("Diş modeli bulunamadı (veri/maskrcnn/model_best.pth ya da models içinde Mask R-CNN).")
            self.ad = "Mask R-CNN (ONNX, işlemci)"

    @torch.no_grad()
    def __call__(self, img):
        if self.model is None:
            return self.onnx.predict(img, {"numara_duzeltme": False})[0]
        from train_maskrcnn import UZUN_KENAR, semantik
        H, W = img.shape
        s = min(1.0, UZUN_KENAR / max(H, W))
        im = cv2.resize(img, (int(round(W * s)), int(round(H * s))), interpolation=cv2.INTER_AREA) if s < 1 else img
        x = torch.from_numpy(im.astype(np.float32) / 255.0)[None].expand(3, -1, -1).contiguous().cuda()
        with torch.autocast("cuda", dtype=torch.float16):
            o = self.model([x])[0]
        lbl = semantik([o[k].float().cpu().numpy() for k in ("boxes", "labels", "scores", "masks")], im.shape)
        return cv2.resize(lbl, (W, H), interpolation=cv2.INTER_NEAREST) if s < 1 else lbl


def hazirla(deneme, yeniden, dentex=False):
    kok = cikti(deneme, dentex)
    indeks = os.path.join(kok, "indeks.csv")
    if os.path.exists(indeks) and not yeniden:
        return indeks
    listeler = kaynak_listeleri(6 if deneme else -1, dentex)
    if not listeler:
        hata("Eğitim verisi bulunamadı (veri/caries, ham/dentalopg, ham/mopg7).")
    bulucu = DisBulucu()
    toplam = sum(len(v) for v in listeler.values())
    print(f"Diş kırpıntıları hazırlanıyor: {toplam} görüntü, diş bulma: {bulucu.ad}")
    satirlar, tani = [], {}
    t0, i = time.time(), 0
    for k, liste in listeler.items():
        tani[k] = dict(goruntu=0, bolge=0, atanan=0, poz=0, dis=0)
        for bolum, ad, yol, etiket in liste:
            img = cv2.imread(yol, cv2.IMREAD_GRAYSCALE)
            if img is None:
                i += 1
                continue
            hp = os.path.join(D.ONBELLEK, "dis_harita", k, ad + ".png")
            harita = D._onbellekli(hp, lambda: bulucu(img).astype(np.uint8))
            bolgeler = uzman_bolgeleri(etiket, img)
            atama = [bolge_disi(harita, m, x0, y0) for m, x0, y0 in bolgeler]
            pozitif = {c for c in atama if c is not None}
            disler = [int(c) for c in np.unique(harita) if c]
            negatif = [c for c in disler if c not in pozitif]
            if bolum == "train":
                rng = np.random.default_rng(zlib.crc32(ad.encode()))
                negatif = list(rng.permutation(negatif)[:NEG_GORUNTU_BASINA]) if negatif else []
            klasor = os.path.join(kok, "kirpinti", k, bolum)
            os.makedirs(klasor, exist_ok=True)
            for c in sorted(pozitif) + sorted(int(x) for x in negatif):
                kr = kirp(img, harita == c)
                if kr is None:
                    continue
                dosya = os.path.join(klasor, f"{ad}_{c:02d}")
                cv2.imwrite(dosya + ".jpg", kr[0], [cv2.IMWRITE_JPEG_QUALITY, 95])
                cv2.imwrite(dosya + ".png", kr[2])
                satirlar.append(dict(kaynak=k, bolum=bolum, goruntu=ad, fdi=CLASS_TO_FDI[c], etiket=int(c in pozitif),
                                     dosya=os.path.relpath(dosya, kok)))
            d = tani[k]
            d["goruntu"] += 1
            d["bolge"] += len(bolgeler)
            d["atanan"] += sum(1 for c in atama if c is not None)
            d["poz"] += len(pozitif)
            d["dis"] += len(disler)
            D.ilerleme(i, toplam, t0)
            i += 1
    with open(indeks, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(satirlar[0].keys()))
        w.writeheader()
        w.writerows(satirlar)
    for k, d in tani.items():
        print(f"    {KAYNAK_ADI[k]:14s} {d['goruntu']:5d} görüntü, görüntü başına {d['dis'] / max(1, d['goruntu']):.1f} diş; "
              f"uzman çürük bölgesi {d['bolge']}, dişe atanan %{100 * d['atanan'] / max(1, d['bolge']):.0f}; "
              f"çürüklü diş {d['poz']}")
    json.dump(tani, open(os.path.join(kok, "hazirlik.json"), "w"), indent=1)
    return indeks


# ============================================================================ 2) eğitim
def r(a, b):
    return float(torch.empty(1).uniform_(a, b))


class KirpintiVeri(torch.utils.data.Dataset):
    def __init__(self, kok, satirlar, egitim):
        self.kok, self.s, self.egitim = kok, satirlar, egitim

    def __len__(self):
        return len(self.s)

    def __getitem__(self, i):
        d = self.s[i]
        yol = os.path.join(self.kok, d["dosya"])
        g = cv2.imread(yol + ".jpg", cv2.IMREAD_GRAYSCALE)
        m = cv2.imread(yol + ".png", cv2.IMREAD_GRAYSCALE)
        if self.egitim:
            gx = cihaz_artir(g)
            if r(0, 1) < 0.5:
                gx, m = gx[:, ::-1], m[:, ::-1]
            a = r(-10, 10)
            sc = r(0.9, 1.1)
            M = cv2.getRotationMatrix2D((BOYUT / 2, BOYUT / 2), a, sc)
            M[:, 2] += [r(-0.05, 0.05) * BOYUT, r(-0.05, 0.05) * BOYUT]
            gx = cv2.warpAffine(np.ascontiguousarray(gx), M, (BOYUT, BOYUT), flags=cv2.INTER_LINEAR)
            m = cv2.warpAffine(np.ascontiguousarray(m), M, (BOYUT, BOYUT), flags=cv2.INTER_NEAREST)
        else:
            gx = g.astype(np.float32) / 255.0
        x = np.stack([gx, gx, m.astype(np.float32) / 255.0]).astype(np.float32)
        return torch.from_numpy(x), torch.tensor(float(d["etiket"]))


class Sarmal(nn.Module):
    """0-1 aralığında 3 kanallı kırpıntı -> çürük logiti. ImageNet normalizasyonu modelin içinde (ONNX'e de girer)."""

    def __init__(self, govde):
        super().__init__()
        self.govde = govde
        self.register_buffer("ort", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        return self.govde((x - self.ort) / self.std)[:, 0]


def model_kur(on_egitimli=True):
    from torchvision.models import ResNet50_Weights, resnet50
    g = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if on_egitimli else None)
    g.fc = nn.Linear(g.fc.in_features, 1)
    return Sarmal(g)


def ap(y, p):
    """Ortalama kesinlik (eşikten bağımsız)."""
    if y.sum() == 0:
        return float("nan")
    sira = np.argsort(-p)
    y = y[sira]
    tp = np.cumsum(y)
    return float((tp / np.arange(1, len(y) + 1))[y == 1].mean())


def f1_esik(y, p, t):
    tp = int(((p >= t) & (y == 1)).sum())
    fp = int(((p >= t) & (y == 0)).sum())
    fn = int(((p < t) & (y == 1)).sum())
    duy, kes = tp / max(1, tp + fn), tp / max(1, tp + fp)
    return dict(duyarlilik=duy, kesinlik=kes, f1=2 * duy * kes / max(1e-9, duy + kes))


@torch.no_grad()
def tahmin(model, kok, satirlar, cihaz, isci):
    dl = torch.utils.data.DataLoader(KirpintiVeri(kok, satirlar, False), batch_size=128, num_workers=isci)
    model.eval()
    out = []
    for x, _ in dl:
        with torch.autocast(cihaz.type, dtype=torch.float16, enabled=cihaz.type == "cuda"):
            out.append(torch.sigmoid(model(x.to(cihaz)).float()).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def olc(satirlar, p, esik=None):
    """Kaynak başına AP ve (verilirse) eşikte F1; 'ortalama' kaynakların AP ortalaması."""
    sonuc = {}
    y = np.array([int(s["etiket"]) for s in satirlar])
    kay = np.array([s["kaynak"] for s in satirlar])
    for k in sorted(set(kay)):
        sec = kay == k
        sonuc[k] = dict(ap=ap(y[sec], p[sec]), dis=int(sec.sum()), curuklu=int(y[sec].sum()))
        if esik is not None:
            sonuc[k].update(f1_esik(y[sec], p[sec], esik))
    aps = [v["ap"] for v in sonuc.values() if not math.isnan(v["ap"])]
    sonuc["ortalama"] = dict(ap=float(np.mean(aps)) if aps else 0.0)
    if esik is not None:
        sonuc["hepsi"] = f1_esik(y, p, esik)
    return sonuc


def esik_sec(satirlar, p):
    y = np.array([int(s["etiket"]) for s in satirlar])
    sonuc = [(t, f1_esik(y, p, t)) for t in np.round(np.arange(0.05, 0.951, 0.05), 2)]
    en = max(v["f1"] for _, v in sonuc)
    t, _ = max(((t, v) for t, v in sonuc if v["f1"] >= en - 0.005), key=lambda x: x[0])
    print("    eşik   duyarlılık  kesinlik   F1   (doğrulama, diş düzeyinde, üç kaynak birlikte)")
    for tt, v in sonuc:
        print(f"    {tt:.2f}     %{100 * v['duyarlilik']:5.1f}    %{100 * v['kesinlik']:5.1f}   {v['f1']:.3f}"
              + ("   <- seçildi" if tt == t else ""))
    return float(t)


def ornekleyici(satirlar, n_ornek):
    """Her kaynak ve sınıf grubu eşit paya sahip olacak şekilde ağırlıklı örnekleme."""
    gruplar = {}
    for i, s in enumerate(satirlar):
        gruplar.setdefault((s["kaynak"], int(s["etiket"])), []).append(i)
    kaynaklar = sorted({k for k, _ in gruplar})
    w = np.zeros(len(satirlar))
    for (k, e), idx in gruplar.items():
        pay = (POZ_ORANI if e else 1 - POZ_ORANI) / len(kaynaklar)
        w[idx] = pay / len(idx)
    return torch.utils.data.WeightedRandomSampler(torch.from_numpy(w), n_ornek, replacement=True)


def onnx_cevir(model, yol, ornek):
    import onnxruntime as ort
    model = model.cpu().eval()
    x = ornek[:8].cpu()
    son = None
    for opset in (17, 16, 13):
        try:
            torch.onnx.export(model, (x,), yol, opset_version=opset, dynamo=False, input_names=["kirpinti"],
                              output_names=["logit"], dynamic_axes={"kirpinti": {0: "n"}, "logit": {0: "n"}})
            break
        except Exception as e:
            son = e
            print(f"    opset {opset} olmadı: {type(e).__name__}: {str(e)[:160]}")
    else:
        hata(f"ONNX'e çevrilemedi: {son}")
    with torch.no_grad():
        ref = model(x).numpy()
    sess = ort.InferenceSession(yol, providers=["CPUExecutionProvider"])
    t0 = time.time()
    o = sess.run(None, {"kirpinti": x.numpy()})[0]
    print(f"    ONNX yazıldı (opset {opset}), {os.path.getsize(yol) / 1e6:.0f} MB; PyTorch/ONNX en büyük fark "
          f"{float(np.abs(ref - o).max()):.4f}; 8 diş CPU'da {time.time() - t0:.2f} sn")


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
    for k in [k for k in log[0] if k.startswith("ap_")]:
        ax[1].plot(ep, [x[k] for x in log], label=k[3:])
    ax[1].set_ylim(0, 1)
    ax[1].set_title("Doğrulama AP (diş düzeyinde)")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(yol, dpi=90)
    plt.close(fig)


def main():
    ap_ = argparse.ArgumentParser(description="Diş düzeyinde çürük sınıflandırıcı eğitimi")
    ap_.add_argument("--epoch", type=int, default=15)
    ap_.add_argument("--batch", type=int, default=48)
    ap_.add_argument("--lr", type=float, default=3e-4)
    ap_.add_argument("--isci", type=int, default=4)
    ap_.add_argument("--deneme", action="store_true")
    ap_.add_argument("--sadece-onnx", action="store_true")
    ap_.add_argument("--sifirdan", action="store_true")
    ap_.add_argument("--yeniden-hazirla", action="store_true")
    ap_.add_argument("--dentex", action="store_true", help="DENTEX eğitim bölümünü de kullan (DENTEX dış test olmaz)")
    a = ap_.parse_args()

    from train_nnunet import gpu_kontrol
    gpu_kontrol()
    cihaz = torch.device("cuda")
    kok = cikti(a.deneme, a.dentex)
    indeks = hazirla(a.deneme, a.yeniden_hazirla, a.dentex)
    satirlar = list(csv.DictReader(open(indeks, encoding="utf-8")))
    bol = {b: [s for s in satirlar if s["bolum"] == b] for b in ("train", "val", "test")}
    print("Kırpıntılar (çürüklü / toplam diş):")
    for b, ss in bol.items():
        print(f"    {b:5s}: " + ", ".join(f"{KAYNAK_ADI[k]} {sum(int(s['etiket']) for s in ss if s['kaynak'] == k)}/"
                                         f"{sum(1 for s in ss if s['kaynak'] == k)}" for k in KAYNAK_ADI
                                         if any(s["kaynak"] == k for s in ss)))
    if not bol["train"] or not bol["val"]:
        hata("Eğitim ya da doğrulama kırpıntısı yok.")
    son_yol, en_iyi_yol = os.path.join(kok, "model_last.pth"), os.path.join(kok, "model_best.pth")
    model = model_kur(on_egitimli=not a.sadece_onnx).to(cihaz)
    if not a.sadece_onnx:
        n_poz = sum(int(s["etiket"]) for s in bol["train"])
        adim = 20 if a.deneme else max(50, int(n_poz / POZ_ORANI) // a.batch)
        epochs = 1 if a.deneme else a.epoch
        dl = torch.utils.data.DataLoader(KirpintiVeri(kok, bol["train"], True), batch_size=a.batch,
                                         sampler=ornekleyici(bol["train"], adim * a.batch), num_workers=a.isci,
                                         drop_last=True, persistent_workers=a.isci > 0, pin_memory=True)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=1e-4)
        toplam = epochs * adim
        isinma = max(1, min(200, toplam // 10))
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda it: (it + 1) / isinma if it < isinma else
                                                  0.5 * (1 + math.cos(math.pi * (it - isinma) / max(1, toplam - isinma))))
        scaler = torch.amp.GradScaler("cuda")
        kayip_f = nn.BCEWithLogitsLoss()
        basla, en_iyi, log = 0, -1.0, []
        if os.path.exists(son_yol) and not (a.sifirdan or a.deneme):
            ck = torch.load(son_yol, map_location="cpu", weights_only=False)
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["opt"])
            sched.load_state_dict(ck["sched"])
            scaler.load_state_dict(ck["scaler"])
            basla, en_iyi, log = ck["epoch"], ck["en_iyi"], ck["log"]
            print(f"Kayıtlı ilerleme bulundu: {basla}. epoch'tan devam ediliyor (baştan için --sifirdan).")
        print(f"Eğitim: {epochs} epoch x {adim} adım, batch {a.batch}" + ("  [DENEME]" if a.deneme else ""))
        for ep in range(basla, epochs):
            model.train()
            t0, kayiplar = time.time(), []
            for it, (x, y) in enumerate(dl):
                x, y = x.to(cihaz, non_blocking=True), y.to(cihaz, non_blocking=True)
                try:
                    with torch.autocast("cuda", dtype=torch.float16):
                        kayip = kayip_f(model(x).float(), y)
                except torch.cuda.OutOfMemoryError:
                    hata("Ekran kartı belleği yetmedi. Şununla deneyin:  python train_curuk_dis.py --batch 24")
                opt.zero_grad(set_to_none=True)
                scaler.scale(kayip).backward()
                scaler.step(opt)
                scaler.update()
                sched.step()
                kayiplar.append(kayip.item())
                if ep == basla and it == 30:
                    sn = (time.time() - t0) / 31
                    print(f"    adım başına {sn:.2f} sn, tahmini eğitim süresi ~{sn * (toplam - ep * adim) / 60:.0f} dk "
                          f"(+ doğrulamalar); ekran kartı belleği {torch.cuda.max_memory_reserved() / 1e9:.1f} GB")
            p = tahmin(model, kok, bol["val"], cihaz, a.isci)
            v = olc(bol["val"], p)
            kay = dict(epoch=ep + 1, kayip=float(np.mean(kayiplar)), ap_ortalama=v["ortalama"]["ap"],
                       **{f"ap_{k}": v[k]["ap"] for k in KAYNAK_ADI if k in v}, sure_sn=round(time.time() - t0))
            log.append(kay)
            print(f"Epoch {ep + 1}/{epochs}  kayıp {kay['kayip']:.3f}  doğrulama AP: "
                  + ", ".join(f"{KAYNAK_ADI[k]} {v[k]['ap']:.3f}" for k in KAYNAK_ADI if k in v)
                  + f"  (ortalama {v['ortalama']['ap']:.3f}, {kay['sure_sn']} sn)")
            if a.deneme:
                break
            if v["ortalama"]["ap"] > en_iyi:
                en_iyi = v["ortalama"]["ap"]
                torch.save(dict(model=model.state_dict(), epoch=ep + 1), en_iyi_yol)
                print(f"    en iyi model kaydedildi (ortalama AP {en_iyi:.3f})")
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                            scaler=scaler.state_dict(), epoch=ep + 1, en_iyi=en_iyi, log=log), son_yol)
            with open(os.path.join(kok, "log.csv"), "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(log[0].keys()))
                w.writeheader()
                w.writerows(log)
            grafik(log, os.path.join(kok, "progress.png"))
    if a.deneme:
        x, _ = next(iter(torch.utils.data.DataLoader(KirpintiVeri(kok, bol["val"], False), batch_size=8)))
        onnx_cevir(model, os.path.join(kok, "deneme.onnx"), x)
        print("\nDeneme başarılı. Asıl eğitim için:  python train_curuk_dis.py")
        return
    if not os.path.exists(en_iyi_yol):
        hata("model_best.pth yok; önce eğitimi tamamlayın.")
    ck = torch.load(en_iyi_yol, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    model.to(cihaz)
    print(f"En iyi model: epoch {ck['epoch']}. Eşik doğrulama bölümünde seçiliyor...")
    esik = esik_sec(bol["val"], tahmin(model, kok, bol["val"], cihaz, a.isci))
    sonuc = {}
    if bol["test"]:
        v = olc(bol["test"], tahmin(model, kok, bol["test"], cihaz, a.isci), esik)
        sonuc = v
        print(f"Test bölümleri (diş düzeyinde, eşik {esik:.2f}; bu kaynaklar eğitimde de vardı"
              + ("" if a.dentex else ", dış test DENTEX'tir") + "):")
        for k in KAYNAK_ADI:
            if k in v:
                x = v[k]
                print(f"    {KAYNAK_ADI[k]:14s} duyarlılık %{100 * x['duyarlilik']:5.1f}  kesinlik %{100 * x['kesinlik']:5.1f}  "
                      f"F1 {x['f1']:.3f}  AP {x['ap']:.3f}  ({x['curuklu']} çürüklü / {x['dis']} diş)")
    x, _ = next(iter(torch.utils.data.DataLoader(KirpintiVeri(kok, bol["val"], False), batch_size=8)))
    os.makedirs(MODELS, exist_ok=True)
    if a.dentex and os.path.exists(os.path.join(MODELS, "dis_curuk.onnx")):  # önceki sürüm saklanır
        import shutil
        os.makedirs(os.path.join(MODELS, "eski"), exist_ok=True)
        for uz in (".onnx", ".json"):
            y = os.path.join(MODELS, "dis_curuk" + uz)
            if os.path.exists(y):
                shutil.copy2(y, os.path.join(MODELS, "eski", "dis_curuk_v1" + uz))
        print("    önceki sınıflandırıcı saklandı: models\\eski\\dis_curuk_v1.onnx")
    onnx_cevir(model, os.path.join(MODELS, "dis_curuk.onnx"), x)
    kaynaklar = sorted({s_["kaynak"] for s_ in bol["train"]})
    meta = dict(id="dis", task="tooth_caries", type="classifier", method="Diş düzeyinde sınıflandırıcı (ResNet-50)",
                onnx="dis_curuk.onnx", boyut=BOYUT, pay=PAY, threshold=esik, kaynaklar=kaynaklar,
                note=f"Her diş kesilip 'çürük var mı' diye sınıflandırılır. "
                     f"{', '.join(KAYNAK_ADI[k] for k in kaynaklar)} ile eğitildi (epoch {ck['epoch']}); eşik {esik:.2f} "
                     f"doğrulama bölümünde seçildi." + ("" if a.dentex else " Dış test: DENTEX (Türkiye)."))
    json.dump(meta, open(os.path.join(MODELS, "dis_curuk.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump(dict(esik=esik, test=sonuc), open(os.path.join(kok, "sonuc.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("    tanım dosyası yazıldı: models\\dis_curuk.json (uygulamada 'Diş düzeyinde sınıflandırıcı' seçeneği)")
    print("\nSon adım, test (DENTEX ve diğerleri, diş düzeyinde):  python dis_test.py curuk --curuk-modelleri swinunet")


if __name__ == "__main__":
    main()
