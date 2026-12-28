"""
Eğitilen nnU-Net modelini uygulamanın kullandığı ONNX biçimine çevirir, doğrular ve test görüntülerinde dener.

  python export_onnx.py dis        -> ..\\models\\nnunet_teeth.onnx   + nnunet_teeth.json
  python export_onnx.py curuk      -> ..\\models\\nnunet_lesions.onnx + nnunet_lesions.json

Seçenekler:
  --checkpoint checkpoint_final.pth   (eğitim yarıda kaldıysa: checkpoint_best.pth)
  --test 5                            test bölümünden kaç görüntüyle deneneceği (0 = deneme yok, -1 = hepsi)

Ne yapar:
  1. Modeli eğitimdeki ağ yapısıyla CPU'da yükler.
  2. Tek bir karo (patch) boyutunda ONNX'e çevirir. Uygulama görüntüyü bu boyutta karolara bölerek işler.
  3. Aynı karoda PyTorch ve ONNX çıktılarını karşılaştırır.
  4. Uygulamanın kendi çıkarım kodunu (pipeline/models.py) test görüntülerinde çalıştırır, Dice ve süreyi yazar,
     veri/onizleme klasörüne karşılaştırma görüntüleri, veri/sonuclar klasörüne sonuç dosyası kaydeder.
Ekran kartı gerekmez; eğitim sürerken de çalıştırılabilir.
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
VERI = os.path.join(HERE, "veri")
MODELS = os.path.join(ROOT, "models")
sys.path.insert(0, ROOT)  # uygulamanın pipeline paketi
sys.path.insert(0, HERE)

TRAINER = "nnUNetTrainerPanoKDS"
GOREVLER = {
    # görev: (nnU-Net veri seti, veri klasörü, dosya adı, uygulamadaki görev)
    "dis": ("Dataset501_Teeth", "teeth", "nnunet_teeth", "teeth"),
    "curuk": ("Dataset502_Caries", "caries", "nnunet_lesions", "lesions"),
}
KAYNAK_ADI = {"teeth": "HITL Teeth Segmentation", "caries": "DC1000"}


def hata(msg):
    print("\nHATA: " + msg + "\n")
    sys.exit(1)


def ortam():
    os.environ["nnUNet_raw"] = os.path.join(VERI, "nnUNet_raw")
    os.environ["nnUNet_preprocessed"] = os.path.join(VERI, "nnUNet_preprocessed")
    os.environ["nnUNet_results"] = os.path.join(VERI, "nnUNet_results")
    os.environ["nnUNet_compile"] = "f"


def egitici_var_mi():
    """Modeli yüklerken nnU-Net eğitici sınıfını arar; dosya silinmişse yeniden yazar (epoch sayısı önemsiz)."""
    import nnunetv2
    hedef = os.path.join(os.path.dirname(nnunetv2.__file__), "training", "nnUNetTrainer", "variants",
                         "pano_kds_trainer.py")
    if not os.path.exists(hedef):
        from train_nnunet import egitici_ekle
        egitici_ekle(250)


def model_yukle(model_dir, checkpoint):
    """Ağ yapısını nnU-Net'in kendi yükleyicisiyle kurar, ağırlıkları doğrudan kontrol noktasından alır."""
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

    pred = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=False,
                           perform_everything_on_device=False, device=torch.device("cpu"))
    pred.initialize_from_trained_model_folder(model_dir, use_folds=(0,), checkpoint_name=checkpoint)
    net = pred.network
    net = getattr(net, "_orig_mod", net)  # torch.compile sarmalayıcısı varsa çıkar
    ckpt = torch.load(os.path.join(model_dir, "fold_0", checkpoint), map_location="cpu", weights_only=False)
    agirlik = {k.replace("_orig_mod.", "", 1): v for k, v in ckpt["network_weights"].items()}
    net.load_state_dict(agirlik)
    epoch = int(ckpt.get("current_epoch", 0))
    del ckpt
    if hasattr(net, "decoder") and hasattr(net.decoder, "deep_supervision"):
        net.decoder.deep_supervision = False
    net.eval()

    class Sarmal(torch.nn.Module):  # derin denetim açık kalmışsa yalnızca tam çözünürlüklü çıktıyı ver
        def __init__(self, n):
            super().__init__()
            self.n = n

        def forward(self, x):
            y = self.n(x)
            return y[0] if isinstance(y, (list, tuple)) else y

    patch = [int(v) for v in pred.configuration_manager.patch_size]
    n_cls = int(pred.label_manager.num_segmentation_heads)
    return Sarmal(net).eval(), patch, n_cls, epoch


def onnx_yaz(net, ornek, yol):
    import torch
    ortak = dict(input_names=["x"], output_names=["logits"])
    with torch.no_grad():
        try:
            torch.onnx.export(net, (ornek,), yol, opset_version=17, dynamo=False, **ortak)
            return "TorchScript"
        except Exception as e:
            print(f"  Klasik dışa aktarım olmadı ({type(e).__name__}: {str(e)[:200]}), yeni yöntem deneniyor...")
        try:
            import onnxscript  # noqa: F401
        except ImportError:
            hata("Yeni dışa aktarım yöntemi için iki paket gerekiyor. Şunu çalıştırıp tekrar deneyin:\n"
                 "  pip install onnx onnxscript")
        try:
            torch.onnx.export(net, (ornek,), yol, dynamo=True, external_data=False, **ortak)
        except TypeError:
            torch.onnx.export(net, (ornek,), yol, dynamo=True, **ortak)
        return "dynamo"


def ornek_karo(img, patch):
    """Gerçek bir görüntünün ortasından, uygulamadaki gibi normalleştirilmiş bir karo."""
    import numpy as np
    x = img.astype(np.float32)
    x = (x - x.mean()) / (x.std() + 1e-8)
    th, tw = patch
    H, W = x.shape
    x = np.pad(x, ((0, max(0, th - H)), (0, max(0, tw - W))))
    y0, x0 = (x.shape[0] - th) // 2, (x.shape[1] - tw) // 2
    return x[None, None, y0:y0 + th, x0:x0 + tw].copy()


def dice(a, b):
    s = int(a.sum()) + int(b.sum())
    return 1.0 if s == 0 else 2.0 * int((a & b).sum()) / s


def dis_metrik(pred, gt):
    import numpy as np
    sinif = [c for c in set(np.unique(gt).tolist()) | set(np.unique(pred).tolist()) if c != 0]
    ds = [dice(pred == c, gt == c) for c in sinif]
    dogru = toplam = 0
    for c in np.unique(gt):
        if c == 0:
            continue
        p = pred[gt == c]
        p = p[p > 0]
        toplam += 1
        dogru += int(p.size > 0 and int(np.bincount(p).argmax()) == int(c))
    return dict(dis_dice=dice(pred > 0, gt > 0), sinif_dice=float(np.mean(ds)) if ds else 1.0,
                numara_dogru=dogru, numara_toplam=toplam)


def onizleme(img, pred, gt, yol, gorev, yazi):
    import cv2
    import numpy as np
    if gorev == "dis":
        from prepare_data import preview
        preview(img, pred, yol, text=yazi)
        return
    vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    over = vis.copy()
    over[pred > 0] = (40, 40, 255)  # tahmin: kırmızı
    vis = cv2.addWeighted(over, 0.5, vis, 0.5, 0)
    cs, _ = cv2.findContours((gt > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, cs, -1, (60, 220, 60), max(2, img.shape[0] // 500))  # uzman etiketi: yeşil çizgi
    cv2.putText(vis, yazi + "  (kirmizi: model, yesil: uzman)", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
                (0, 255, 255), 2, cv2.LINE_AA)
    s = 1400 / vis.shape[1]
    cv2.imwrite(yol, cv2.resize(vis, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 82])


def main():
    ap = argparse.ArgumentParser(description="nnU-Net modelini ONNX'e çevir ve uygulamaya ekle")
    ap.add_argument("gorev", choices=list(GOREVLER))
    ap.add_argument("--checkpoint", default="checkpoint_final.pth")
    ap.add_argument("--test", type=int, default=5, help="denenecek test görüntüsü sayısı (0 = yok, -1 = hepsi)")
    a = ap.parse_args()
    ortam()

    ds_name, kaynak, dosya, app_gorev = GOREVLER[a.gorev]
    model_dir = os.path.join(VERI, "nnUNet_results", ds_name, f"{TRAINER}__nnUNetPlans__2d")
    ckpt = os.path.join(model_dir, "fold_0", a.checkpoint)
    if not os.path.exists(ckpt):
        hata(f"{ckpt} bulunamadı.\nEğitim bitmemiş olabilir. Yarıda kaldıysa şunu deneyin:\n"
             f"  python export_onnx.py {a.gorev} --checkpoint checkpoint_best.pth")
    try:
        import numpy as np
        import torch
        import onnxruntime as ort
        import cv2
    except ImportError as e:
        hata(f"Eksik paket: {e.name}. Eğitimde kullandığınız ortamda (.venv) çalıştırdığınızdan emin olun.")
    egitici_var_mi()

    # 1) Model
    print(f"1/4 Model yükleniyor: {ds_name}, {a.checkpoint}")
    net, patch, n_cls, epoch = model_yukle(model_dir, a.checkpoint)
    print(f"    karo boyutu {patch}, sınıf sayısı {n_cls} (arka plan dahil), {epoch} epoch")

    # Örnek karo: test bölümündeki ilk görüntüden
    splits = json.load(open(os.path.join(VERI, kaynak, "splits.json")))
    test_ids = splits["test"]
    img0 = cv2.imread(os.path.join(VERI, kaynak, "images", test_ids[0] + ".png"), cv2.IMREAD_GRAYSCALE)
    karo = ornek_karo(img0, patch)

    # 2) ONNX
    os.makedirs(MODELS, exist_ok=True)
    onnx_yol = os.path.join(MODELS, dosya + ".onnx")
    print(f"2/4 ONNX'e çevriliyor: {onnx_yol}")
    yontem = onnx_yaz(net, torch.from_numpy(karo), onnx_yol)
    veri_dosyasi = onnx_yol + ".data"
    boyut = os.path.getsize(onnx_yol) + (os.path.getsize(veri_dosyasi) if os.path.exists(veri_dosyasi) else 0)
    print(f"    tamam ({yontem}), {boyut / 1e6:.0f} MB")

    # 3) Karşılaştırma
    print("3/4 PyTorch ve ONNX çıktıları karşılaştırılıyor...")
    with torch.no_grad():
        ref = net(torch.from_numpy(karo)).numpy()
    sess = ort.InferenceSession(onnx_yol, providers=["CPUExecutionProvider"])
    t0 = time.time()
    out = sess.run(None, {sess.get_inputs()[0].name: karo})[0]
    karo_sn = time.time() - t0
    fark = float(np.abs(out - ref).max())
    ayni = float((out.argmax(1) == ref.argmax(1)).mean())
    print(f"    en büyük fark {fark:.1e}, aynı sınıf verilen piksel oranı %{ayni * 100:.3f}, "
          f"bir karo CPU'da {karo_sn:.1f} sn")
    if ayni < 0.999:
        print("    UYARI: ONNX çıktısı PyTorch'tan belirgin farklı. Bu çıktıyı bana gönderin.")
    del sess

    # Tanım dosyası (uygulama bunu okuyup modeli listeye ekler)
    ozet_yol = os.path.join(model_dir, "fold_0", "validation", "summary.json")
    val_dice = None
    if os.path.exists(ozet_yol):
        val_dice = json.load(open(ozet_yol)).get("foreground_mean", {}).get("Dice")
    not_ = f"{KAYNAK_ADI[kaynak]}, {len(splits['train'])} eğitim görüntüsü, 2d, {epoch} epoch"
    if val_dice is not None:
        not_ += f", doğrulama Dice {val_dice:.3f}"
    meta = dict(id="nnunet", task=app_gorev, type="semantic", method="nnU-Net", onnx=dosya + ".onnx",
                num_classes=n_cls, in_channels=1, tile=patch, overlap=0.5, normalize={"type": "zscore"}, note=not_)
    if app_gorev == "lesions":
        meta["classes"] = {"1": "caries"}
        meta["note"] += ". Dolgu, kron ve kanal dolgusu klasik yöntemle eklenir"
    json.dump(meta, open(os.path.join(MODELS, dosya + ".json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"    tanım dosyası yazıldı: models\\{dosya}.json")
    if val_dice is not None:
        print(f"    nnU-Net doğrulama sonucu (eğitim sonunda hesaplanan): ortalama Dice {val_dice:.3f}")

    # 4) Uygulamanın kendi çıkarım koduyla test
    deneme(a, kaynak, app_gorev, meta, onnx_yol, test_ids, val_dice, epoch)


def deneme(a, kaynak, app_gorev, meta, onnx_yol, test_ids, val_dice, epoch, model=None, onek="nnunet",
           yontem="nnU-Net", baslik="4/4"):
    """Uygulamanın kendi çıkarım koduyla (CPU, ONNX) test görüntülerinde Dice ve süre ölçer."""
    import cv2
    import numpy as np
    n = len(test_ids) if a.test < 0 else min(a.test, len(test_ids))
    if n == 0:
        print(f"{baslik} Test atlandı.")
        return None
    if model is None:
        from pipeline.models import OnnxSemanticLesionModel, OnnxSemanticTeethModel
        model = (OnnxSemanticTeethModel if app_gorev == "teeth" else OnnxSemanticLesionModel)(meta, onnx_yol)
    print(f"{baslik} Uygulamanın çıkarım koduyla {n} test görüntüsü deneniyor (CPU)...")
    os.makedirs(os.path.join(VERI, "onizleme"), exist_ok=True)
    sonuc = []
    for i, cid in enumerate(test_ids[:n]):
        img = cv2.imread(os.path.join(VERI, kaynak, "images", cid + ".png"), cv2.IMREAD_GRAYSCALE)
        gt = cv2.imread(os.path.join(VERI, kaynak, "labels", cid + ".png"), cv2.IMREAD_UNCHANGED)
        t0 = time.time()
        if app_gorev == "teeth":
            pred, _ = model.predict(img, {})
            m = dis_metrik(pred, gt)
            yazi = f"{yontem} ONNX  Dice {m['sinif_dice']:.3f}  numara {m['numara_dogru']}/{m['numara_toplam']}"
        else:
            pred = (model.predict(img, {}) == 1).astype(np.uint8)  # diş haritası verilmez: yalnızca çürük
            m = dict(curuk_dice=dice(pred > 0, gt > 0), gt_var=bool((gt > 0).any()), tahmin_var=bool(pred.any()))
            yazi = f"{yontem} ONNX  curuk Dice {m['curuk_dice']:.3f}"
        m.update(id=cid, sure_sn=round(time.time() - t0, 1), boyut=list(img.shape))
        sonuc.append(m)
        print("    " + cid + ": " + ", ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}"
                                         for k, v in m.items() if k not in ("id", "boyut")))
        if i < 3:
            onizleme(img, pred, gt, os.path.join(VERI, "onizleme", f"{onek}_{a.gorev}_{cid}.jpg"), a.gorev, yazi)

    ort_ = lambda k: float(np.mean([s[k] for s in sonuc]))  # noqa: E731
    ozet = dict(yontem=yontem, gorev=a.gorev, checkpoint=getattr(a, "checkpoint", None), epoch=epoch, goruntu=n,
                ortalama_sure_sn=ort_("sure_sn"), dogrulama_dice=val_dice)
    if app_gorev == "teeth":
        ozet.update(dis_dice=ort_("dis_dice"), sinif_dice=ort_("sinif_dice"),
                    numara_dogrulugu=sum(s["numara_dogru"] for s in sonuc) / max(1, sum(s["numara_toplam"] for s in sonuc)))
    else:
        ozet.update(curuk_dice=ort_("curuk_dice"))
    os.makedirs(os.path.join(VERI, "sonuclar"), exist_ok=True)
    json.dump(dict(ozet=ozet, goruntuler=sonuc), open(os.path.join(VERI, "sonuclar", f"{onek}_{a.gorev}_test.json"), "w",
                                                     encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\nÖZET")
    print(json.dumps(ozet, ensure_ascii=False, indent=1))
    print(f"\nÖnizlemeler: egitim\\veri\\onizleme\\{onek}_{a.gorev}_*.jpg")
    print(f"Uygulamayı yeniden başlattığınızda {yontem} seçeneği etkin olur.")
    return ozet


if __name__ == "__main__":
    main()
