"""Uçtan uca testler:  python -m pytest -q tests/"""
import io
import json
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.environ.setdefault("PANO_KDS_CASES", os.path.join(ROOT, "cases_test"))

from app import app  # noqa: E402
from pipeline import models as M  # noqa: E402
from pipeline.config import FDI_TO_CLASS  # noqa: E402

client = app.test_client()


def _analyze(**data):
    return client.post("/api/analyze", data=data, content_type="multipart/form-data")


def test_models_and_samples():
    m = client.get("/api/models").json
    assert {x["id"] for x in m["teeth"]} >= {"demo", "maskrcnn", "nnunet", "swinunet"}
    assert any(x["id"] == "classic" and x["available"] for x in m["lesions"])
    s = client.get("/api/samples").json
    assert len(s) >= 5 and all(x["synthetic"] for x in s)


def test_analyze_sample_and_case_flow():
    r = _analyze(sample="ornek_03", tooth_model="demo", lesion_model="classic")
    assert r.status_code == 200, r.json
    res = r.json
    assert res["summary"]["n_teeth"] >= 20
    # 20'lik dişler ve kron/implantlı dişler kemik evrelemesine katılmaz; geri kalanı ölçülür
    for t in res["teeth"]:
        if t["fdi"] % 10 == 8 or "crown" in t["findings"] or "implant" in t["findings"]:
            assert t["bone"] is None and t["bone_note"]
        else:
            assert t["bone"] is not None, (t["fdi"], t["bone_note"])
    assert any(t["findings"] for t in res["teeth"])
    cid = res["case_id"]
    assert client.get(f"/cases/{cid}/image.png").status_code == 200
    rv = client.post(f"/api/cases/{cid}/review", json=dict(reviewer="Dt. Test", note="ok", decision="confirmed"))
    assert rv.status_code == 200 and rv.json["decision_tr"] == "Onaylandı"
    case = client.get(f"/api/cases/{cid}").json
    assert case["review"]["reviewer"] == "Dt. Test"
    pdf = client.get(f"/api/cases/{cid}/report.pdf")
    assert pdf.status_code == 200 and pdf.data[:4] == b"%PDF"
    assert client.delete(f"/api/cases/{cid}").status_code == 200
    assert client.get(f"/api/cases/{cid}").status_code == 404


def test_errors():
    assert _analyze(tooth_model="demo").status_code == 400  # görüntü yok
    img = cv2.imread(os.path.join(ROOT, "samples", "ornek_01.png"))
    ok, buf = cv2.imencode(".jpg", img)
    r = _analyze(tooth_model="demo", lesion_model="classic", file=(io.BytesIO(buf.tobytes()), "x.jpg"))
    assert r.status_code == 422  # demo modeli yüklenen görüntüde çalışmaz
    r = _analyze(tooth_model="nnunet", sample="ornek_01")
    assert r.status_code == 422  # ağırlık yok
    r = _analyze(tooth_model="demo", file=(io.BytesIO(b"not an image"), "x.png"))
    assert r.status_code == 400
    assert client.get("/api/cases/../../etc").status_code == 404
    assert client.get("/samples/../app.py").status_code == 404


class _FakeSess:
    """ONNX oturumu taklidi: girdideki parlak bölgeyi sınıf 1 olarak döndürür."""

    def __init__(self, n_classes):
        self.n = n_classes

    def run(self, _, feed):
        x = next(iter(feed.values()))[0, 0]
        logits = np.zeros((1, self.n) + x.shape, np.float32)
        logits[0, 0] = 1.0
        logits[0, 1] = np.where(x > 1.0, 5.0, -5.0)
        return [logits]


def test_semantic_runner_tiling():
    r = M.OnnxSemanticRunner.__new__(M.OnnxSemanticRunner)
    r.sess, r.inp = _FakeSess(3), "x"
    r.tile, r.overlap, r.resize_long, r.channels = (128, 128), 0.5, None, 1
    r.norm, r.num_classes = {"type": "zscore"}, 3
    img = np.full((300, 520), 40, np.uint8)
    img[100:180, 200:330] = 230
    prob = r(img)
    assert prob.shape == (3, 300, 520)
    pred = prob.argmax(0)
    assert (pred[100:180, 200:330] == 1).mean() > 0.95 and (pred[:80] == 0).all()


def test_maskrcnn_adapter_mapping():
    m = M.OnnxMaskRCNNTeethModel({"id": "maskrcnn", "onnx": "x.onnx", "resize_long": None}, "/nonexistent.onnx")

    class S:
        def get_inputs(self):
            return [type("I", (), {"name": "images"})()]

        def get_outputs(self):
            return [type("O", (), {"name": n})() for n in ("boxes", "labels", "scores", "masks")]

        def run(self, _, feed):
            masks = np.zeros((3, 1, 100, 200), np.float32)
            masks[0, 0, 10:40, 10:40] = 1
            masks[1, 0, 10:40, 60:90] = 1
            masks[2, 0, 50:90, 10:40] = 1
            return [np.zeros((3, 4), np.float32), np.array([1, 1, 25]), np.array([0.9, 0.6, 0.8], np.float32), masks]

    m._sess = S()
    lbl, scores = m.predict(np.zeros((100, 200), np.uint8), {"numara_duzeltme": False})
    assert scores == {11: 0.8999999761581421, 41: 0.800000011920929}  # aynı FDI'dan yalnızca en yüksek skor kalır
    assert (lbl[20, 20] == FDI_TO_CLASS[11]) and (lbl[20, 70] == 0) and (lbl[60, 20] == FDI_TO_CLASS[41])
    # numara düzeltmesi (Mask R-CNN'de varsayılan): ikinci "11" kaybolmaz, sıradaki numaralardan birini alır
    # (aradaki boşluk bir diş genişliğinden fazla olduğu için boşluk terimi 22'yi seçebilir)
    lbl, scores = m.predict(np.zeros((100, 200), np.uint8), {})
    assert (lbl[20, 20] == FDI_TO_CLASS[11]) and (lbl[60, 20] == FDI_TO_CLASS[41])
    assert lbl[20, 70] in (FDI_TO_CLASS[21], FDI_TO_CLASS[22])


def test_lesion_model_merges_classic_restorations():
    import pipeline.restorations as R
    m = M.OnnxSemanticLesionModel({"id": "nnunet", "onnx": "x.onnx", "num_classes": 2,
                                   "classes": {"1": "caries"}}, "/nonexistent.onnx")
    caries = np.zeros((2, 50, 80), np.float32)
    caries[0] = 1
    caries[:, 10:20, 10:30] = [[[0.0]], [[1.0]]]  # çürük, restorasyonla çakışan kısım dahil
    m._runner = lambda img: caries
    orig = R.detect_restorations
    try:
        def fake(img, teeth, bone=()):
            out = np.zeros(img.shape, np.uint8)
            out[10:20, 25:40] = 2  # dolgu
            return out
        R.detect_restorations = fake
        out = m.predict(np.zeros((50, 80), np.uint8), {"teeth_map": np.ones((50, 80), np.uint8)})
        assert (out[15, 12] == 1) and (out[15, 27] == 2) and (out[15, 35] == 2) and (out[40, 70] == 0)
        out = m.predict(np.zeros((50, 80), np.uint8), {})  # diş haritası yoksa yalnızca çürük
        assert (out[15, 27] == 1) and (out == 2).sum() == 0
    finally:
        R.detect_restorations = orig


def test_numbering_correction_in_semantic_model():
    """İki diş aynı numarayı (36) en olası bulursa, sıra kısıtı soldakini 36, sağdakini 37 yapmalı."""
    m = M.OnnxSemanticTeethModel({"id": "nnunet", "onnx": "x.onnx", "num_classes": 33}, "/nonexistent.onnx")
    H, W = 60, 200
    prob = np.full((33, H, W), 0.001, np.float32)
    prob[0] = 1.0
    for x0, dag in ((40, {36: 0.9}), (90, {36: 0.55, 37: 0.40})):  # alt çene, görüntünün sağı: 36 sonra 37
        sl = (slice(30, 50), slice(x0, x0 + 30))
        prob[(slice(None),) + sl] = 0.001
        for f, v in dag.items():
            prob[(FDI_TO_CLASS[f],) + sl] = v
    m.olasilik = lambda img: prob
    lbl, _ = m.predict(np.zeros((H, W), np.uint8), {"numara_duzeltme": False})
    assert set(np.unique(lbl)) == {0, FDI_TO_CLASS[36]}  # düzeltmesiz: biri kaybolur
    lbl, scores = m.predict(np.zeros((H, W), np.uint8), {"numara_duzeltme": True})
    assert lbl[40, 50] == FDI_TO_CLASS[36] and lbl[40, 100] == FDI_TO_CLASS[37] and set(scores) == {36, 37}


def test_ensemble_lesion_model():
    a = M.OnnxSemanticLesionModel({"id": "nnunet", "onnx": "x.onnx", "num_classes": 2}, "/nonexistent.onnx")
    b = M.OnnxSemanticLesionModel({"id": "swinunet", "onnx": "y.onnx", "num_classes": 2}, "/nonexistent.onnx")
    pa = np.zeros((2, 20, 40), np.float32); pa[1, :, :20] = 0.8; pa[1, :, 20:] = 0.3
    pb = np.zeros((2, 20, 40), np.float32); pb[1, :, :20] = 0.4; pb[1, :, 20:] = 0.6
    a.olasilik, b.olasilik = (lambda img: pa), (lambda img: pb)
    e = M.EnsembleLesionModel([a, b])
    out = e.predict(np.zeros((20, 40), np.uint8), {})
    assert (out[:, :20] == 1).all() and (out[:, 20:] == 0).all()  # ortalamalar 0,6 ve 0,45


def test_restoration_detector_masks_and_fallback():
    d = M.OnnxRestorationDetector({"id": "dedektor", "onnx": "r.onnx", "resize_long": None,
                                   "classes": {"1": "filling", "2": "crown", "3": "root_canal"}}, "/nonexistent.onnx")
    img = np.full((100, 200), 90, np.uint8)
    img[20:30, 20:35] = 250  # parlak dolgu, kutunun bir kısmı

    class S:
        def get_inputs(self):
            return [type("I", (), {"name": "images"})()]

        def get_outputs(self):
            return [type("O", (), {"name": n})() for n in ("boxes", "labels", "scores")]

        def run(self, _, feed):
            return [np.array([[10, 10, 50, 40], [100, 50, 140, 90], [150, 10, 190, 40]], np.float32),
                    np.array([1, 3, 2]), np.array([0.9, 0.8, 0.3], np.float32)]

    d._sess = S()
    d.available = lambda: True
    out = d.predict(img)
    assert out[25, 25] == 2 and out[15, 45] == 0          # dolgu: yalnızca parlak kısım
    assert out[70, 120] == 3                              # parlak bölge yok: kutu içine elips (kanal dolgusu)
    assert (out[10:40, 150:190] == 0).all()               # skor eşiğinin altı
    old = M._DEDEKTOR
    try:
        M._DEDEKTOR = d
        assert (M.restorasyonlari_bul(img, np.zeros_like(img)) == out).all()
    finally:
        M._DEDEKTOR = old


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)


def test_tooth_caries_classifier_marks_only_flagged_teeth():
    sinif = M.OnnxToothCariesClassifier({"id": "dis", "threshold": 0.5, "method": "Diş düzeyinde"}, "/nonexistent.onnx")

    class S:
        def get_inputs(self):
            return [type("I", (), {"name": "kirpinti"})()]

        def run(self, _, feed):
            x = feed["kirpinti"]
            assert x.shape[1:] == (3, 224, 224) and x.dtype == np.float32 and x.max() <= 1
            return [np.array([3.0, -3.0], np.float32)[:len(x)]]   # sınıf 1 çürüklü, sınıf 2 değil

    sinif._sess = S()
    sinif.available = lambda: True
    img = np.full((100, 200), 90, np.uint8)
    teeth = np.zeros_like(img)
    teeth[20:80, 20:60] = 1
    teeth[20:80, 100:140] = 2
    p = sinif.olasiliklar(img, teeth)
    assert p[1] > 0.9 and p[2] < 0.1

    class Sifir:
        def available(self):
            return True

        def predict(self, img, *_):
            return np.zeros(img.shape, np.uint8)

    class Seg:
        method = "Swin-Unet"

        def available(self):
            return True

        def olasilik(self, img):
            q = np.zeros((2,) + img.shape, np.float32)
            q[1, 40:50, 30:40] = 1      # 1. dişte lezyon
            q[1, 40:50, 110:120] = 1    # 2. dişte lezyon (sınıflandırıcı çürüksüz dedi: gösterilmemeli)
            return q

    old = M._DEDEKTOR
    try:
        M._DEDEKTOR = Sifir()
        out = M.ToothCariesLesionModel(sinif).predict(img, {"teeth_map": teeth})
        assert out[20, 40] == 1 and out[50, 40] == 0          # yalnızca 1. dişin kenarı
        assert (out[:, 90:150] == 0).all()
        out = M.ToothCariesLesionModel(sinif, Seg()).predict(img, {"teeth_map": teeth})
        assert out[45, 35] == 1 and out[20, 40] == 0           # piksel modeli: lezyonun yeri
        assert (out[:, 90:150] == 0).all()
    finally:
        M._DEDEKTOR = old


def test_implant_position_from_neighbouring_teeth():
    from pipeline.analyze import _implant_fdi
    from pipeline.config import FDI_TO_CLASS
    teeth = np.zeros((360, 1100), np.uint8)
    ust = [18, 17, 16, 15, 14, 13, 12, 11, 21, 22, 23, 24, 25, 26, 27, 28]
    alt = [48, 47, 46, 45, 44, 43, 42, 41, 31, 32, 33, 34, 35, 36, 37, 38]
    x = lambda i: 50 + i * 60  # noqa: E731
    for fdi in (17, 16, 14, 13):                 # üst çenede 15 eksik
        i = ust.index(fdi)
        teeth[50:150, x(i) - 20:x(i) + 20] = FDI_TO_CLASS[fdi]
    for fdi in (46, 45, 43):                     # alt çenede 44 eksik
        i = alt.index(fdi)
        teeth[200:300, x(i) - 20:x(i) + 20] = FDI_TO_CLASS[fdi]
    imp = np.zeros_like(teeth)
    imp[60:150, x(3) - 10:x(3) + 10] = 1         # 16 ile 14 arasında
    assert _implant_fdi(imp, teeth) == 15
    imp = np.zeros_like(teeth)
    imp[200:290, x(4) - 10:x(4) + 10] = 1        # 45 ile 43 arasında
    assert _implant_fdi(imp, teeth) == 44
    imp = np.zeros_like(teeth)
    imp[60:140, x(2) - 8:x(2) + 8] = 1           # diş modeli implant kronunu 16 saymış
    assert _implant_fdi(imp, teeth) == 16


def test_restoration_detector_class_thresholds():
    import numpy as np
    from pipeline.models import OnnxRestorationDetector
    d = OnnxRestorationDetector({"score_threshold": 0.8, "class_thresholds": {"implant": 0.3},
                                 "classes": {"1": "filling", "2": "crown", "3": "root_canal", "4": "implant"}}, "yok.onnx")
    ham = (np.array([[0, 0, 10, 10], [20, 20, 40, 40], [50, 50, 60, 60]], np.float32),
           ["filling", "implant", "crown"], np.array([0.5, 0.4, 0.9], np.float32))
    b, a, s = d.esikle(ham)
    assert a == ["implant", "crown"]
    img = np.zeros((80, 80), np.uint8)
    img[22:38, 25:35] = 220
    m = d.boya(img, b, a, s)
    assert (m == 5).sum() > 0 and set(np.unique(m)) <= {0, 4, 5}


def test_separate_implant_detector_replaces_main_implant_boxes():
    import numpy as np
    from pipeline.models import OnnxRestorationDetector

    class Sahte(OnnxRestorationDetector):
        def __init__(self, meta, kutular):
            super().__init__(meta, "yok.onnx")
            self._k = kutular

        def available(self):
            return True

        def _ham(self, img):
            k = self._k
            return (np.array([x[1:5] for x in k], np.float32).reshape(-1, 4), [x[0] for x in k],
                    np.array([x[5] for x in k], np.float32))

    ana = Sahte({"score_threshold": 0.8, "class_thresholds": {"implant": 0.3},
                 "classes": {"1": "filling", "4": "implant"}},
                [("filling", 0, 0, 10, 10, 0.9), ("implant", 20, 20, 30, 30, 0.4)])
    ana.implant = Sahte({"score_threshold": 0.6, "classes": {"1": "implant"}}, [("implant", 40, 40, 60, 70, 0.7)])
    b, a, s = ana.kutular(np.zeros((80, 80), np.uint8))
    assert a == ["filling", "implant"] and b[1].tolist() == [40, 40, 60, 70]
    assert ana.esik("implant") == 0.6 and ana.esik("filling") == 0.8


def test_bone_loss_reliability_rules():
    import numpy as np
    from pipeline import bone_loss as B
    # hasta evresi: tek tük dişteki ileri evre hastanın evresini belirlemez
    assert B.hasta_evresi([0, 0, 1, 3]) == 1 and B.hasta_evresi([3, 3, 0]) == 3 and B.hasta_evresi([2]) == 2
    assert B.hasta_evresi([3, 3] + [0] * 18) == 0 and B.hasta_evresi([3] * 5 + [1] * 15) == 3  # en az %25
    # dişin yanında kemik sınırı yok (düzensiz şeritler): kret bulunamaz. İlk sürüm bunu kök ucu sayıp
    # %100 kayıp (Evre III) veriyordu; artık o diş ölçülmez
    img = np.full((400, 300), 40, np.uint8)
    for y in range(0, 400, 6):
        img[y:y + 3] = 230
    img[60:340, 130:170] = 120
    lbl = np.zeros_like(img)
    lbl[60:340, 130:170] = 6  # 16 numaralı diş, dik
    neden = {}
    res, _ = B.measure_image(img, lbl, px_per_mm=10, neden=neden)
    assert res == [] and neden.get(16) == "kret bulunamadı"
    eski, _ = B.measure_image(img, lbl, px_per_mm=10, kurallar=False)
    assert eski and eski[0]["stage"] == 3


def test_square_panoramic_is_unsqueezed():
    import numpy as np
    from pipeline.io_utils import panoramik_oran_duzelt
    kare = np.full((640, 640), 120, np.uint8)
    img, notu = panoramik_oran_duzelt(kare)
    assert img.shape == (640, 1216) and notu
    bantli = np.zeros((640, 640), np.uint8)
    bantli[160:480] = 120  # kareye siyah bantla sığdırılmış 2:1 görüntü
    img, notu = panoramik_oran_duzelt(bantli)
    assert img.shape == (320, 640) and "bant" in notu
    genis = np.full((500, 1000), 120, np.uint8)
    img, notu = panoramik_oran_duzelt(genis)
    assert img is genis and notu is None


def _bolgeler(dizi, H=120, W=400):
    """dizi: (x0, x1, fdi, skor) alt çene dişleri; dikdörtgen maskeler."""
    import numpy as np
    from pipeline.config import FDI_TO_CLASS
    masks = np.zeros((len(dizi), 1, H, W), np.float32)
    boxes = []
    for i, (x0, x1, f, s) in enumerate(dizi):
        masks[i, 0, 20:100, x0:x1] = 1
        boxes.append([x0, 20, x1, 100])
    return (np.array(boxes, np.float32), np.array([FDI_TO_CLASS[d[2]] for d in dizi]),
            np.array([d[3] for d in dizi], np.float32), masks, (H, W))


def test_numbering_keeps_real_tooth_but_drops_duplicate():
    from pipeline import numaralama as N
    from pipeline.config import CLASS_TO_FDI
    # iki ayrı diş ikisi de "34" dendi: ikisi de kalmalı, sağdaki 35 olmalı
    b, lbl = N.duzelt_ve_boya(N.bolgeler_maskrcnn(*_bolgeler(
        [(100, 140, 32, 0.99), (140, 180, 33, 0.99), (180, 220, 34, 0.98), (220, 260, 34, 0.99)])), (120, 400), 0.5)
    assert sorted(CLASS_TO_FDI[x.yeni] for x in b if x.yeni) == [32, 33, 34, 35]
    # aynı dişin iki tespiti (biri 34, biri 35; maske %80 örtüşüyor): tek diş kalmalı
    b, lbl = N.duzelt_ve_boya(N.bolgeler_maskrcnn(*_bolgeler(
        [(100, 140, 32, 0.99), (140, 180, 33, 0.99), (180, 220, 35, 0.99), (188, 224, 34, 0.95)])), (120, 400), 0.5)
    assert len([x for x in b if x.yeni]) == 3


def test_broken_tooth_fragments_are_merged():
    import numpy as np
    from pipeline import numaralama as N
    from pipeline.config import CLASS_TO_FDI, FDI_TO_CLASS
    from pipeline.models import keep_largest_per_class
    # 25 tam diş, 26 iki kök parçası (aralarında küçük boşluk), sonra boşluk ve 27
    args = _bolgeler([(100, 140, 34, 0.99), (140, 180, 35, 0.99), (182, 200, 36, 0.96), (204, 222, 36, 0.85),
                      (300, 345, 37, 0.99)])
    b, lbl = N.duzelt_ve_boya(N.bolgeler_maskrcnn(*args), (120, 400), 0.5)
    assert sorted(CLASS_TO_FDI[x.yeni] for x in b if x.yeni) == [34, 35, 36, 37]
    lbl = keep_largest_per_class(lbl, 32, N.PARCA_MIN_ORAN)
    assert (lbl[60, 190] == FDI_TO_CLASS[36]) and (lbl[60, 215] == FDI_TO_CLASS[36])  # iki parça da 36


def test_crown_rule_turns_partial_metal_into_filling():
    """Kron/dolgu kuralı: dişi uçtan uca saran metal kron kalır, tacın ortasındaki metal dolguya çevrilir."""
    H, W = 300, 400
    teeth = np.zeros((H, W), np.uint8)
    teeth[50:250, 100:160] = 5          # sol diş
    teeth[50:250, 220:280] = 6          # sağ diş
    img = np.full((H, W), 40, np.uint8)
    img[teeth > 0] = 120
    img[50:110, 100:160] = 250          # sol dişte tacı tamamen saran metal (kron)
    img[60:90, 235:265] = 250           # sağ dişte tacın ortasında metal (dolgu)
    kutular = np.array([[95, 45, 165, 115], [230, 55, 270, 95]], np.float32)
    o_kron = M.kron_olcumu(img, kutular[0], teeth)
    o_dolgu = M.kron_olcumu(img, kutular[1], teeth)
    assert o_kron[0] > 0.9 and o_dolgu[0] < 0.6
    b, a, sk = M.kron_kurali_uygula(img, (kutular, ["crown", "crown"], np.array([0.95, 0.95], np.float32)), teeth,
                                    {"ozellik": "genislik", "esik": 0.7})
    assert a == ["crown", "filling"]
    # kural yoksa ya da diş haritası yoksa hiçbir şey değişmez
    assert M.kron_kurali_uygula(img, (kutular, ["crown", "crown"], np.ones(2)), teeth, None)[1] == ["crown", "crown"]
    assert M.kron_kurali_uygula(img, (kutular, ["crown", "crown"], np.ones(2)), None,
                                {"ozellik": "genislik", "esik": 0.7})[1] == ["crown", "crown"]


def test_classic_restorations_accept_one_sided_bone_measurement():
    """Kemik ölçümünde bir taraf ölçülemediğinde (yalnız mezial) klasik restorasyon yöntemi çökmemeli."""
    from pipeline.restorations import _tooth_frame
    pts = np.array([[100, 50], [160, 50], [160, 250], [100, 250], [130, 150]], float)
    bone = {"kp": {"cej_mesial": [100.0, 110.0], "apex_mesial": [105.0, 250.0]}}
    c, a, v = _tooth_frame(pts, 46, bone)
    assert np.allclose(c, [100.0, 110.0]) and a[1] > 0.9 and v == 0.0
    c2, a2, v2 = _tooth_frame(pts, 46, {"kp": {}})   # hiç taraf yoksa PCA yedeği
    assert v2 != 0.0 or np.isfinite(a2).all()
