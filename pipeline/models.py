"""
Model katmanı. Uygulama modellerin nasıl eğitildiğini bilmez; yalnızca şu arayüzü kullanır:

  diş modeli   : predict(img, ctx) -> (teeth_map uint8 [0..32], {fdi: güven})
  lezyon modeli: predict(img, ctx) -> lesion_map uint8 [0..4]   (1 çürük, 2 dolgu, 3 kanal, 4 kron)

Eğitilmiş modeller ONNX olarak `models/` klasörüne konur. Her model için yanına bir JSON
tanım dosyası koyulur (örnekler için models/README.md'ye bakın). Uygulama açılışta bu dosyaları tarar.
"""
import glob
import json
import os

import cv2
import numpy as np

from .config import CLASS_TO_FDI, FDI_TO_CLASS, MODELS_DIR, NUMARA_BOSLUK, NUMARA_DUZELTME

# Uygulamanın tanıdığı yöntemler (ağırlık yoksa arayüzde pasif görünür)
PLANNED = {
    "teeth": [("maskrcnn", "Mask R-CNN"), ("nnunet", "nnU-Net"), ("swinunet", "Swin-Unet")],
    "lesions": [("nnunet", "nnU-Net"), ("swinunet", "Swin-Unet")],
}


class ModelUnavailable(RuntimeError):
    pass


def _oturum(yol):
    """ONNX Runtime oturumu (CPU). PANO_ORT_THREADS ortam değişkeni verilirse çekirdek sayısını sınırlar:
    ekran kartında eğitim sürerken değerlendirme çalıştırmak için."""
    import onnxruntime as ort
    so = ort.SessionOptions()
    n = int(os.environ.get("PANO_ORT_THREADS", "0") or 0)
    if n > 0:
        so.intra_op_num_threads = n
        so.inter_op_num_threads = 1
    return ort.InferenceSession(yol, sess_options=so, providers=["CPUExecutionProvider"])


# ---------------------------------------------------------------------------
# Ortak yardımcılar
# ---------------------------------------------------------------------------
def _normalize(img, cfg, channels):
    x = img.astype(np.float32)
    t = (cfg or {}).get("type", "zscore")
    if t == "zscore":  # nnU-Net varsayılanı (CT dışı modaliteler)
        x = (x - x.mean()) / (x.std() + 1e-8)
    elif t == "fixed":
        x = (x - cfg["mean"]) / cfg["std"]
    elif t == "unit":
        x = x / 255.0
    elif t == "imagenet":
        x = x / 255.0
        x = np.stack([(x - m) / s for m, s in zip((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))], 0)
        return x
    else:
        raise ValueError(f"bilinmeyen normalizasyon: {t}")
    return np.repeat(x[None], channels, 0)


def _gaussian_weight(h, w, sigma_scale=0.125):
    yy = np.exp(-0.5 * ((np.arange(h) - (h - 1) / 2) / (h * sigma_scale)) ** 2)
    xx = np.exp(-0.5 * ((np.arange(w) - (w - 1) / 2) / (w * sigma_scale)) ** 2)
    g = np.outer(yy, xx).astype(np.float32)
    return np.maximum(g / g.max(), 1e-3)


def _starts(size, tile, step):
    if size <= tile:
        return [0]
    n = int(np.ceil((size - tile) / step)) + 1
    return [int(round(v)) for v in np.linspace(0, size - tile, n)]


def keep_largest_per_class(lbl, n_classes, min_oran=None):
    """Her sınıfın en büyük parçası kalır. min_oran verilirse en büyüğün bu oranından büyük parçalar da kalır
    (kırık dişin iki kök parçası gibi; küçük kırıntılar yine atılır)."""
    out = np.zeros_like(lbl)
    for c in range(1, n_classes + 1):
        m = (lbl == c).astype(np.uint8)
        if not m.any():
            continue
        n, cc, stats, _ = cv2.connectedComponentsWithStats(m, 8)
        if n > 2:
            alan = stats[1:, cv2.CC_STAT_AREA]
            if min_oran:
                m = np.isin(cc, 1 + np.nonzero(alan >= min_oran * alan.max())[0]).astype(np.uint8)
            else:
                m = (cc == 1 + int(np.argmax(alan))).astype(np.uint8)
        out[m > 0] = c
    return out


class OnnxSemanticRunner:
    """Kayan pencere (sliding window) ile 2D semantik segmentasyon - nnU-Net / Swin-Unet ONNX."""

    def __init__(self, onnx_path, meta):
        import onnxruntime as ort
        self.sess = _oturum(onnx_path)
        self.inp = self.sess.get_inputs()[0].name
        self.tile = tuple(meta.get("tile", [512, 512]))
        self.overlap = float(meta.get("overlap", 0.5))
        self.resize_long = meta.get("resize_long")
        self.channels = int(meta.get("in_channels", 1))
        self.norm = meta.get("normalize", {"type": "zscore"})
        self.num_classes = int(meta["num_classes"])  # arka plan dahil

    def __call__(self, img):
        H0, W0 = img.shape
        s = 1.0
        if self.resize_long:
            s = self.resize_long / max(H0, W0)
            img = cv2.resize(img, (int(round(W0 * s)), int(round(H0 * s))), interpolation=cv2.INTER_AREA)
        x = _normalize(img, self.norm, self.channels)
        C, H, W = x.shape
        th, tw = self.tile
        ph, pw = max(0, th - H), max(0, tw - W)
        if ph or pw:
            x = np.pad(x, ((0, 0), (0, ph), (0, pw)), mode="constant")
        Hp, Wp = x.shape[1:]
        acc = np.zeros((self.num_classes, Hp, Wp), np.float32)
        wsum = np.zeros((Hp, Wp), np.float32)
        g = _gaussian_weight(th, tw)
        step_h, step_w = th * (1 - self.overlap), tw * (1 - self.overlap)
        for y in _starts(Hp, th, step_h):
            for xx in _starts(Wp, tw, step_w):
                patch = x[None, :, y:y + th, xx:xx + tw].astype(np.float32)
                logits = self.sess.run(None, {self.inp: patch})[0][0]
                e = np.exp(logits - logits.max(0, keepdims=True))
                prob = e / e.sum(0, keepdims=True)
                acc[:, y:y + th, xx:xx + tw] += prob * g
                wsum[y:y + th, xx:xx + tw] += g
        prob = acc / wsum[None]
        prob = prob[:, :H, :W]
        if s != 1.0:
            prob = np.stack([cv2.resize(p, (W0, H0), interpolation=cv2.INTER_LINEAR) for p in prob])
        return prob


# ---------------------------------------------------------------------------
# Diş modelleri
# ---------------------------------------------------------------------------
class DemoTeethModel:
    id, method, task = "demo", "Demo (hazır etiket)", "teeth"
    note = "Yalnızca örnek vakalarda çalışır; sentetik verinin gerçek etiketini kullanır."

    def available(self):
        return True

    def predict(self, img, ctx):
        p = ctx.get("sample_teeth")
        if not p or not os.path.exists(p):
            raise ModelUnavailable("Demo modeli yalnızca örnek vakalarda çalışır. Kendi görüntünüz için "
                                   "eğitilmiş bir modeli (ONNX) models/ klasörüne ekleyin.")
        lbl = cv2.imread(p, 0)
        return lbl, {CLASS_TO_FDI[int(c)]: 1.0 for c in np.unique(lbl) if c > 0}


class OnnxSemanticTeethModel:
    task = "teeth"

    def __init__(self, meta, onnx_path):
        self.id, self.method = meta["id"], meta.get("method", meta["id"])
        self.note = meta.get("note", "")
        self.meta, self.onnx_path = meta, onnx_path
        self._runner = None
        # model sınıfı -> FDI ('classes': {"1": 11, ...}); verilmezse 1..32 FDI sırası varsayılır
        cls = meta.get("classes")
        self.cls_to_fdi = {int(k): int(v) for k, v in cls.items()} if cls else dict(CLASS_TO_FDI)

    def available(self):
        return os.path.exists(self.onnx_path)

    def olasilik(self, img):
        """Olasılıklar (33 x H x W), kanal sırası uygulamanınki: 0 arka plan, 1..32 FDI sırası."""
        if self._runner is None:
            self._runner = OnnxSemanticRunner(self.onnx_path, self.meta)
        prob = self._runner(img)
        if all(FDI_TO_CLASS.get(f) == k for k, f in self.cls_to_fdi.items()):
            return prob
        std = np.zeros((33,) + prob.shape[1:], np.float32)
        std[0] = prob[0]
        for k, fdi in self.cls_to_fdi.items():
            if fdi in FDI_TO_CLASS:
                std[FDI_TO_CLASS[fdi]] = prob[k]
        return std

    def predict(self, img, ctx):
        prob = self.olasilik(img)
        if ctx.get("numara_duzeltme", NUMARA_DUZELTME.get(getattr(self, "id", None), False)):
            from . import numaralama as N
            lbl = N.etiket_haritasi(N.duzelt(N.bolgeler_semantik(prob), NUMARA_BOSLUK), prob.shape[1:])
        else:
            lbl = keep_largest_per_class(prob.argmax(0).astype(np.uint8), 32)
        scores = {}
        for c in np.unique(lbl):
            if c == 0:
                continue
            scores[CLASS_TO_FDI[int(c)]] = float(prob[int(c)][lbl == c].mean())
        return lbl, scores


class OnnxMaskRCNNTeethModel:
    """torchvision Mask R-CNN ONNX çıktısı: boxes, labels, scores, masks."""
    task = "teeth"

    def __init__(self, meta, onnx_path):
        self.id, self.method = meta["id"], meta.get("method", "Mask R-CNN")
        self.note = meta.get("note", "")
        self.meta, self.onnx_path = meta, onnx_path
        self._sess = None
        cls = meta.get("classes")
        self.cls_to_fdi = {int(k): int(v) for k, v in cls.items()} if cls else dict(CLASS_TO_FDI)
        self.score_thr = float(meta.get("score_threshold", 0.5))
        self.resize_long = meta.get("resize_long", 1333)

    def available(self):
        return os.path.exists(self.onnx_path)

    def ham(self, img):
        """Ham tespitler: kutular (orijinal görüntü ölçeğinde), sınıflar (1..32 FDI sırası), skorlar, maskeler."""
        import onnxruntime as ort
        if self._sess is None:
            self._sess = _oturum(self.onnx_path)
        H0, W0 = img.shape
        s = self.resize_long / max(H0, W0) if self.resize_long else 1.0
        im = cv2.resize(img, (int(round(W0 * s)), int(round(H0 * s))), interpolation=cv2.INTER_AREA) if s != 1 else img
        x = np.repeat((im.astype(np.float32) / 255.0)[None], 3, 0)
        outs = self._sess.run(None, {self._sess.get_inputs()[0].name: x})
        byname = dict(zip([o.name for o in self._sess.get_outputs()], outs))
        order = self.meta.get("outputs", ["boxes", "labels", "scores", "masks"])
        if all(n in byname for n in order):
            boxes, labels, scores, masks = [byname[n] for n in order]
        else:
            boxes, labels, scores, masks = outs[:4]
        std = np.array([FDI_TO_CLASS.get(self.cls_to_fdi.get(int(l), -1), 0) for l in labels], np.int64)
        return np.asarray(boxes, np.float32) / s, std, np.asarray(scores, np.float32), masks

    def predict(self, img, ctx):
        H0, W0 = img.shape
        boxes, std, scores, masks = self.ham(img)
        if ctx.get("numara_duzeltme", NUMARA_DUZELTME.get(getattr(self, "id", None), False)):
            from . import numaralama as N
            b, lbl = N.duzelt_ve_boya(N.bolgeler_maskrcnn(boxes, std, scores, masks, (H0, W0), self.score_thr),
                                      (H0, W0), NUMARA_BOSLUK)
            return keep_largest_per_class(lbl, 32, N.PARCA_MIN_ORAN), {CLASS_TO_FDI[x.yeni]: x.skor for x in b if x.yeni}
        labels = np.array([CLASS_TO_FDI.get(int(c), 0) for c in std])
        best = {}
        for i in range(len(scores)):
            fdi = int(labels[i]) or None
            if fdi is None or scores[i] < self.score_thr:
                continue
            if fdi not in best or scores[i] > scores[best[fdi]]:
                best[fdi] = i
        lbl = np.zeros((H0, W0), np.uint8)
        conf = np.zeros((H0, W0), np.float32)
        res = {}
        for fdi, i in best.items():
            m = masks[i, 0]
            if m.shape != (H0, W0):
                m = cv2.resize(m, (W0, H0), interpolation=cv2.INTER_LINEAR)
            sel = (m > 0.5) & (scores[i] > conf)
            lbl[sel] = FDI_TO_CLASS[fdi]
            conf[sel] = scores[i]
            res[fdi] = float(scores[i])
        return keep_largest_per_class(lbl, 32), res


# ---------------------------------------------------------------------------
# Lezyon modelleri
# ---------------------------------------------------------------------------
class DemoLesionModel:
    id, method, task = "demo", "Demo (hazır etiket)", "lesions"
    note = "Örnek vakaların sentetik restorasyon etiketleri (sentetik veride çürük yoktur)."

    def available(self):
        return True

    def predict(self, img, ctx):
        p = ctx.get("sample_rest")
        if not p or not os.path.exists(p):
            raise ModelUnavailable("Demo lezyon modeli yalnızca örnek vakalarda çalışır.")
        rest = cv2.imread(p, 0)
        out = np.zeros_like(rest)
        out[rest == 1] = 2  # dolgu
        out[rest == 2] = 3  # kanal dolgusu
        out[rest == 3] = 4  # kron
        return out


class ClassicRestorationModel:
    id, method, task = "classic", "Klasik görüntü işleme", "lesions"
    note = ("Eğitim gerektirmez: diş içindeki radyoopak (çok parlak) bölgeleri eşikleme ve morfoloji "
            "ile bulur; konuma göre dolgu / kron / kanal dolgusu diye ayırır. Çürük bulmaz.")

    def available(self):
        return True

    def predict(self, img, ctx):
        from .restorations import detect_restorations
        teeth = ctx.get("teeth_map")
        if teeth is None:
            raise ModelUnavailable("Klasik yöntem önce diş maskesine ihtiyaç duyar.")
        return detect_restorations(img, teeth, ctx.get("bone_results", []))


class OnnxSemanticLesionModel:
    task = "lesions"

    def __init__(self, meta, onnx_path):
        self.id, self.method = meta["id"], meta.get("method", meta["id"])
        self.note = meta.get("note", "")
        self.meta, self.onnx_path = meta, onnx_path
        self._runner = None
        # model sınıfı -> lezyon adı ('classes': {"1": "caries", "2": "filling"})
        self.cls_map = {int(k): v for k, v in meta.get("classes", {"1": "caries"}).items()}

    def available(self):
        return os.path.exists(self.onnx_path)

    def olasilik(self, img):
        if self._runner is None:
            self._runner = OnnxSemanticRunner(self.onnx_path, self.meta)
        return self._runner(img)

    def predict(self, img, ctx):
        return self.etiketle(self.olasilik(img).argmax(0), img, ctx)

    def etiketle(self, raw, img, ctx):
        """Model sınıf haritasını uygulamanın lezyon kodlarına çevirir; gerekirse klasik restorasyonları ekler."""
        name_to_id = {"caries": 1, "filling": 2, "root_canal": 3, "crown": 4}
        out = np.zeros(raw.shape, np.uint8)
        # Model restorasyon öğrenmediyse (ör. yalnızca çürük), dolgu/kron/kanal dolgusu klasik yöntemden eklenir.
        restorasyon_yok = not ({"filling", "root_canal", "crown"} & set(self.cls_map.values()))
        if restorasyon_yok and self.meta.get("add_classic_restorations", True) and ctx.get("teeth_map") is not None:
            out = restorasyonlari_bul(img, ctx["teeth_map"], ctx.get("bone_results", [])).astype(np.uint8)
        for k, name in self.cls_map.items():
            sel = raw == k
            if name == "caries":
                sel &= out == 0  # restorasyonun üstüne yazma
            out[sel] = name_to_id[name]
        return out


# ---------------------------------------------------------------------------
RESTORASYON_KOD = {"filling": 2, "root_canal": 3, "crown": 4, "implant": 5}
_DEDEKTOR = None  # load_registry, restorasyon tespit modeli varsa buraya koyar


def restorasyonlari_bul(img, teeth_map, bone_results=()):
    """Dolgu / kanal dolgusu / kron haritası: eğitilmiş tespit modeli varsa o, yoksa klasik yöntem."""
    if _DEDEKTOR is not None and _DEDEKTOR.available():
        return _DEDEKTOR.predict(img, teeth_map)
    from .restorations import detect_restorations
    return detect_restorations(img, teeth_map, bone_results)


def metal_maskesi(bolge):
    """Kutu içindeki radyoopak malzeme: Otsu eşiği ve en büyük bağlı bileşen. Belirgin parlak bölge yoksa None."""
    T, _ = cv2.threshold(bolge, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = (bolge > T).astype(np.uint8)
    n, cc, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n > 1:
        m = (cc == 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    if m.sum() < 0.1 * m.size:
        return None
    return m


def _kutu_int(kutu, H, W):
    x0, y0, x1, y1 = kutu
    return max(0, int(x0)), max(0, int(y0)), min(W, int(np.ceil(x1))), min(H, int(np.ceil(y1)))


def kron_olcumu(img, kutu, teeth_map):
    """Kron kutusundaki metalin bağlı olduğu dişi ne kadar sardığı: (genislik, yukseklik) ya da ölçülemezse None.
    genislik: metalin bulunduğu her satırda metal genişliği / aynı satırdaki diş genişliği (ortanca). Kron dişin tacını
    bir kenardan öbür kenara sarar (oran 1'e yakın); dolgu tacın yalnızca bir bölümünü doldurur.
    yukseklik: metalin dikey uzunluğu / dişin dikey uzunluğu (kron tacın tamamını, dolgu bir kısmını kaplar)."""
    H, W = img.shape
    x0, y0, x1, y1 = _kutu_int(kutu, H, W)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None
    m = metal_maskesi(img[y0:y1, x0:x1])
    if m is None:
        return None
    tm = teeth_map[y0:y1, x0:x1]
    ust = tm[(m > 0) & (tm > 0)]
    if ust.size < 0.2 * m.sum():  # metal bir dişin üstüne düşmüyor (diş bulunamamış olabilir): karar verme
        return None
    dis = teeth_map == int(np.bincount(ust).argmax())
    satirlar = np.nonzero(m.any(1))[0]
    oranlar = []
    for r in satirlar:
        mx = np.nonzero(m[r])[0]
        dx = np.nonzero(dis[y0 + r])[0]
        if len(dx) >= 3:
            oranlar.append((mx[-1] - mx[0] + 1) / (dx[-1] - dx[0] + 1))
    if len(oranlar) < 3:
        return None
    dy = np.nonzero(dis.any(1))[0]
    return float(np.median(oranlar)), float((satirlar[-1] - satirlar[0] + 1) / (dy[-1] - dy[0] + 1))


def kron_kurali_uygula(img, kutular, teeth_map, kural, onbellek=None):
    """kural = {"ozellik": "genislik" | "yukseklik", "esik": e}: dişi bu ölçüde e'den az saran 'kron' kutuları dolgu sayılır.
    Diş haritası yoksa ya da ölçüm yapılamazsa kutu olduğu gibi kalır."""
    b, a, sk = kutular
    if not kural or teeth_map is None:
        return b, a, sk
    oz, e = kural.get("ozellik", "genislik"), float(kural.get("esik", 0))
    a = list(a)
    for i, t in enumerate(a):
        if t != "crown":
            continue
        anahtar = tuple(np.round(np.asarray(b[i], float), 1))
        if onbellek is not None and anahtar in onbellek:
            o = onbellek[anahtar]
        else:
            o = kron_olcumu(img, b[i], teeth_map)
            if onbellek is not None:
                onbellek[anahtar] = o
        if o is not None and (o[0] if oz == "genislik" else o[1]) < e:
            a[i] = "filling"
    return b, a, sk


class OnnxRestorationDetector:
    """Faster R-CNN (ONNX) ile restorasyon kutuları; her kutunun içindeki radyoopak malzeme Otsu eşiğiyle ayrılır
    (derin öğrenme yerini bulur, klasik eşikleme sınırını çizer)."""
    task = "restorations"

    def __init__(self, meta, onnx_path):
        self.meta, self.onnx_path = meta, onnx_path
        self.id = meta.get("id", "dedektor")
        self.method = meta.get("method", "Faster R-CNN")
        self.note = meta.get("note", "")
        self.resize_long = meta.get("resize_long", 1600)
        self.score_thr = float(meta.get("score_threshold", 0.5))
        self.cls_map = {int(k): v for k, v in meta.get("classes", {"1": "filling", "2": "crown", "3": "root_canal"}).items()}
        # türe özel eşikler (ör. implant): ikinci kaynağın doğrulama bölümünde seçilir; olmayan tür genel eşiği kullanır
        self.sinif_esik = {str(k): float(v) for k, v in (meta.get("class_thresholds") or {}).items()}
        self.implant = None  # ayrı implant dedektörü varsa load_registry buraya bağlar; implantlar ondan gelir
        # kron/dolgu ayrımı (dis_test.py restorasyon --kaydet ile Pakistan/Tayland doğrulamasında seçilir)
        self.kron_kurali = meta.get("kron_kurali")
        self._sess = None

    def available(self):
        return os.path.exists(self.onnx_path)

    def _implant_ayri(self):
        return self.implant is not None and self.implant.available()

    def esik(self, tur):
        """Bir tür için geçerli skor eşiği."""
        if tur == "implant" and self._implant_ayri():
            return self.implant.esik("implant")
        return self.sinif_esik.get(tur, self.score_thr)

    def ham_kutular(self, img):
        """Eşik uygulanmamış kutular (modelin kendi alt sınırı 0,05): (kutular [x0,y0,x1,y1] orijinal ölçekte,
        tür adları, skorlar). Ayrı implant dedektörü varsa implant kutuları ondan alınır."""
        b, a, sk = self._ham(img)
        if self._implant_ayri():
            m = np.array([t != "implant" for t in a], bool).reshape(-1)
            bi, ai, si = self.implant._ham(img)
            b, a, sk = np.concatenate([b[m], bi]), [t for t in a if t != "implant"] + ["implant"] * len(ai), \
                np.concatenate([sk[m], si])
        return b, a, sk

    def _ham(self, img):
        if self._sess is None:
            self._sess = _oturum(self.onnx_path)
        H0, W0 = img.shape
        s = self.resize_long / max(H0, W0) if self.resize_long else 1.0
        im = cv2.resize(img, (int(round(W0 * s)), int(round(H0 * s))), interpolation=cv2.INTER_AREA) if s < 1 else img
        s = im.shape[1] / W0
        x = np.repeat((im.astype(np.float32) / 255.0)[None], 3, 0)
        outs = dict(zip([o.name for o in self._sess.get_outputs()],
                        self._sess.run(None, {self._sess.get_inputs()[0].name: x})))
        boxes, labels, scores = (outs.get(n) for n in ("boxes", "labels", "scores"))
        return (np.asarray(boxes, np.float32).reshape(-1, 4) / s,
                [self.cls_map.get(int(l), "filling") for l in np.asarray(labels).reshape(-1)],
                np.asarray(scores, np.float32).reshape(-1))

    def esikle(self, ham, esikler=None):
        """Ham kutulardan türe özel (yoksa genel) eşiğin üstündekiler; esikler verilirse onlar öncelikli."""
        b, a, sk = ham
        e = esikler or {}
        sec = sk >= np.array([e.get(t, self.esik(t)) for t in a], np.float32).reshape(-1)
        return b[sec], [t for t, k in zip(a, sec) if k], sk[sec]

    def kutular(self, img):
        """(kutular, tür adları, skorlar), eşiğin üstündekiler."""
        return self.esikle(self.ham_kutular(img))

    _KAYITLI = object()

    def kural_uygula(self, img, kutular, teeth_map, kural=_KAYITLI, onbellek=None):
        """Kayıtlı (ya da verilen) kron/dolgu kuralını eşiklenmiş kutulara uygular."""
        return kron_kurali_uygula(img, kutular, teeth_map, self.kron_kurali if kural is self._KAYITLI else kural, onbellek)

    @staticmethod
    def boya(img, boxes, adlar, scores):
        """Kutuların içindeki radyoopak malzemeyi (Otsu) tür koduyla boyar; yüksek skorlu kutu en son boyanır."""
        out = np.zeros(img.shape, np.uint8)
        H, W = img.shape
        for i in np.argsort(scores, kind="stable"):
            x0, y0, x1, y1 = boxes[i]
            x0, y0 = max(0, int(x0)), max(0, int(y0))
            x1, y1 = min(W, int(np.ceil(x1))), min(H, int(np.ceil(y1)))
            if x1 - x0 < 3 or y1 - y0 < 3:
                continue
            m = metal_maskesi(img[y0:y1, x0:x1])
            if m is None:  # kutuda belirgin parlak bölge yoksa kutunun içine elips
                m = np.zeros((y1 - y0, x1 - x0), np.uint8)
                cv2.ellipse(m, ((m.shape[1] / 2, m.shape[0] / 2), (m.shape[1] * 0.8, m.shape[0] * 0.8), 0), 1, -1)
            out[y0:y1, x0:x1][m > 0] = RESTORASYON_KOD.get(adlar[i], 2)
        return out

    def predict(self, img, teeth_map=None, *_):
        return self.boya(img, *self.kural_uygula(img, self.kutular(img), teeth_map))


class OnnxToothCariesClassifier:
    """Diş düzeyinde çürük sınıflandırıcı (ONNX): her diş kesilir, 'bu dişte çürük var mı' olasılığı verilir."""
    task = "tooth_caries"

    def __init__(self, meta, onnx_path):
        self.meta, self.onnx_path = meta, onnx_path
        self.id = meta.get("id", "dis")
        self.method = meta.get("method", "Diş düzeyinde sınıflandırıcı")
        self.note = meta.get("note", "")
        self.esik = float(meta.get("threshold", 0.5))
        self.boyut, self.pay = int(meta.get("boyut", 224)), float(meta.get("pay", 0.15))
        self._sess = None

    def available(self):
        return os.path.exists(self.onnx_path)

    def olasiliklar(self, img, teeth_map):
        """{diş sınıf numarası: çürük olasılığı}"""
        from .dis_kirp import kirpintilar
        siniflar, k = kirpintilar(img, teeth_map, self.boyut, self.pay)
        if not siniflar:
            return {}
        if self._sess is None:
            self._sess = _oturum(self.onnx_path)
        ad = self._sess.get_inputs()[0].name
        x = k.astype(np.float32) / 255.0
        logit = np.concatenate([self._sess.run(None, {ad: x[i:i + 16]})[0].reshape(-1) for i in range(0, len(x), 16)])
        return {c: float(v) for c, v in zip(siniflar, 1 / (1 + np.exp(-logit)))}

    def predict(self, img, ctx):
        raise ModelUnavailable("Bu model doğrudan değil, 'dis' lezyon seçeneği üzerinden kullanılır.")


class ToothCariesLesionModel:
    """Lezyon seçeneği 'dis': çürüklü dişleri sınıflandırıcı seçer. Lezyonun yeri, varsa piksel modelinin o dişteki
    tahminiyle, yoksa dişin kenarı çizilerek gösterilir. Dolgu/kron/kanal dolgusu restorasyon modelinden gelir."""
    task = "lesions"

    def __init__(self, sinif, seg=None):
        self.sinif, self.seg = sinif, seg
        self.id = "dis"
        self.method = sinif.method
        yer = f"{seg.method} ile gösterilir" if seg is not None else "dişin kenarı çizilerek gösterilir"
        self.note = (sinif.note + f" Çürüklü bulunan dişte lezyonun yeri {yer}; dolgu, kron ve kanal dolgusu "
                     "restorasyon modelinden eklenir.").strip()

    def available(self):
        return self.sinif.available()

    def predict(self, img, ctx):
        teeth = ctx.get("teeth_map")
        if teeth is None:
            raise ModelUnavailable("Diş düzeyinde çürük için önce diş haritası gerekir.")
        out = restorasyonlari_bul(img, teeth, ctx.get("bone_results", [])).astype(np.uint8)
        p = self.sinif.olasiliklar(img, teeth)
        curuklu = [c for c, v in p.items() if v >= self.sinif.esik]
        piksel = None
        if curuklu and self.seg is not None and self.seg.available():
            piksel = self.seg.olasilik(img)[1] > 0.5
        k5 = np.ones((5, 5), np.uint8)
        for c in curuklu:
            m = (teeth == c).astype(np.uint8)
            sel = None
            if piksel is not None:
                sel = piksel & (cv2.dilate(m, k5) > 0)
                if sel.sum() < 12:
                    sel = None
            if sel is None:  # dişin kenarı (bant): çürüğün kesin yeri değil, dişin kendisi işaretlenir
                sel = (m > 0) & (cv2.erode(m, np.ones((9, 9), np.uint8)) == 0)
            sel &= out == 0
            out[sel] = 1
        return out


class EnsembleLesionModel:
    """İki çürük modelinin (nnU-Net + Swin-Unet) olasılık ortalaması; restorasyonlar klasik yöntemden."""
    id, method, task = "topluluk", "nnU-Net + Swin-Unet", "lesions"

    def __init__(self, uyeler):
        self.uyeler = uyeler
        self.note = ("İki modelin çürük olasılıklarının ortalaması. DC1000 testinde en yüksek Dice (0,781) ve lezyon "
                     "kesinliği; iki model birden çalıştığı için en yavaş seçenek. Dolgu, kron ve kanal dolgusu "
                     "klasik yöntemle eklenir.")

    def available(self):
        return len(self.uyeler) >= 2 and all(m.available() for m in self.uyeler)

    def predict(self, img, ctx):
        p = sum(m.olasilik(img)[1] for m in self.uyeler) / len(self.uyeler)
        return self.uyeler[0].etiketle((p > 0.5).astype(np.uint8), img, ctx)


class Placeholder:
    """Henüz ağırlığı eklenmemiş yöntem (arayüzde pasif gösterilir)."""

    def __init__(self, task, mid, method):
        self.task, self.id, self.method = task, mid, method
        self.note = (f"{method} ağırlığı bulunamadı. Eğitimden sonra ONNX dosyasını ve JSON tanımını "
                     f"models/ klasörüne koyun (bkz. models/README.md).")

    def available(self):
        return False

    def predict(self, img, ctx):
        raise ModelUnavailable(self.note)


def load_registry(models_dir=MODELS_DIR):
    reg = {"teeth": {}, "lesions": {}}
    reg["teeth"]["demo"] = DemoTeethModel()
    reg["lesions"]["demo"] = DemoLesionModel()
    reg["lesions"]["classic"] = ClassicRestorationModel()
    for jp in sorted(glob.glob(os.path.join(models_dir, "*.json"))):
        try:
            meta = json.load(open(jp, encoding="utf-8"))
            if "onnx" not in meta:  # model tanımı değil (ör. restorasyon_ayar.json)
                continue
            onnx_path = os.path.join(models_dir, meta["onnx"])
            task, typ = meta["task"], meta.get("type", "semantic")
            if task == "restorations":
                reg.setdefault("restorations", {})[meta.get("id", "dedektor")] = OnnxRestorationDetector(meta, onnx_path)
                continue
            if task == "implant":
                reg.setdefault("implant", {})[meta.get("id", "implant")] = OnnxRestorationDetector(meta, onnx_path)
                continue
            if task == "tooth_caries":
                reg.setdefault("tooth_caries", {})[meta.get("id", "dis")] = OnnxToothCariesClassifier(meta, onnx_path)
                continue
            if task == "teeth":
                m = OnnxMaskRCNNTeethModel(meta, onnx_path) if typ == "maskrcnn" else OnnxSemanticTeethModel(meta, onnx_path)
            elif task == "lesions":
                m = OnnxSemanticLesionModel(meta, onnx_path)
            else:
                continue
            reg[task][m.id] = m
        except Exception as e:  # bozuk tanım dosyası uygulamayı durdurmasın
            print(f"[models] {jp} okunamadı: {e}")
    for task, items in PLANNED.items():
        for mid, method in items:
            if mid not in reg[task]:
                reg[task][mid] = Placeholder(task, mid, method)
    global _DEDEKTOR
    _DEDEKTOR = next(iter(reg.get("restorations", {}).values()), None)
    if _DEDEKTOR is not None:
        _DEDEKTOR.implant = next(iter(reg.get("implant", {}).values()), None)
    uyeler = [reg["lesions"][k] for k in ("nnunet", "swinunet") if isinstance(reg["lesions"].get(k), OnnxSemanticLesionModel)]
    if len(uyeler) == 2:
        reg["lesions"]["topluluk"] = EnsembleLesionModel(uyeler)
    sinif = next(iter(reg.get("tooth_caries", {}).values()), None)
    if sinif is not None:
        seg = next((reg["lesions"][k] for k in ("swinunet", "nnunet")
                    if isinstance(reg["lesions"].get(k), OnnxSemanticLesionModel)), None)
        reg["lesions"]["dis"] = ToothCariesLesionModel(sinif, seg)
    return reg
