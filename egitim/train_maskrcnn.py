"""
Mask R-CNN ile diş segmentasyonu + FDI numaralama (torchvision, COCO ön eğitimli ResNet-50 FPN v2).

  python train_maskrcnn.py --deneme      # önce bunu çalıştırın: 20 adım eğitim + ONNX denemesi (~5 dk)
  python train_maskrcnn.py               # asıl eğitim (36 epoch, ~1-2 saat), ardından ONNX ve test
  python train_maskrcnn.py --sadece-onnx # eğitilmiş modeli yeniden ONNX'e çevirip test eder

Seçenekler: --epoch 36  --batch 2  --lr 0.005  --isci 2  --sifirdan (kayıtlı ilerlemeyi yok say)
Yarıda kesilirse aynı komut kaldığı epoch'tan devam eder.

Veri: veri/teeth (prepare_data.py hitl çıktısı). Her FDI sınıfı bir örnek (instance) olarak kullanılır;
sınıf numarası 1..32 = FDI sırası (11..18, 21..28, 31..38, 41..48). Yatay çevirme kullanılmaz (FDI bozulur).
Çıktılar: veri/maskrcnn/ (model_best.pth, model_last.pth, log.csv, progress.png),
          ../models/maskrcnn_teeth.onnx + maskrcnn_teeth.json, veri/sonuclar/maskrcnn_dis_test.json
İlk çalıştırmada COCO ağırlıkları (~180 MB) internetten bir kez indirilir.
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
KAYNAK = os.path.join(VERI, "teeth")
CIKTI = os.path.join(VERI, "maskrcnn")
MODELS = os.path.join(ROOT, "models")
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

UZUN_KENAR = 1600          # görüntü bu uzun kenara küçültülür (uygulamada da aynısı: resize_long)
EGITIM_KISA = (640, 672, 704, 736, 768, 800)  # çok ölçekli eğitim; değerlendirmede 800
SKOR_ESIGI = 0.5
N_SINIF = 33               # arka plan + 32 diş

import torch  # noqa: E402


def hata(msg):
    print("\nHATA: " + msg + "\n")
    sys.exit(1)


# ---------------------------------------------------------------------------- veri
def oku(cid, egitim=False):
    img = cv2.imread(os.path.join(KAYNAK, "images", cid + ".png"), cv2.IMREAD_GRAYSCALE)
    lbl = cv2.imread(os.path.join(KAYNAK, "labels", cid + ".png"), cv2.IMREAD_UNCHANGED)
    s = UZUN_KENAR / max(img.shape)
    if s < 1:
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        lbl = cv2.resize(lbl, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    return img, lbl


def artir(img, lbl):
    """Parlaklık/kontrast/gama, hafif döndürme ve gürültü. Yatay çevirme YOK."""
    r = lambda a, b: float(torch.empty(1).uniform_(a, b))  # noqa: E731  (işçi süreçlerinde doğru tohumlanır)
    if r(0, 1) < 0.7:
        ang, sc = r(-7, 7), r(0.9, 1.1)
        h, w = img.shape
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, sc)
        img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        lbl = cv2.warpAffine(lbl, M, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
    x = img.astype(np.float32) / 255.0
    x = np.clip(x, 0, 1) ** r(0.7, 1.4)
    x = (x - x.mean()) * r(0.8, 1.25) + x.mean() + r(-0.08, 0.08)
    if r(0, 1) < 0.3:
        x = x + np.random.default_rng(int(torch.randint(0, 2**31, (1,)))).normal(0, 0.02, x.shape).astype(np.float32)
    return np.clip(x, 0, 1).astype(np.float32), lbl


def hedef(lbl):
    boxes, labels, masks = [], [], []
    for c in np.unique(lbl):
        if c == 0 or c > 32:
            continue
        m = (lbl == c).astype(np.uint8)
        if m.sum() < 50:
            continue
        ys, xs = np.nonzero(m)
        boxes.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
        labels.append(int(c))
        masks.append(m)
    h, w = lbl.shape
    return dict(boxes=torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
                labels=torch.tensor(labels, dtype=torch.int64),
                masks=torch.from_numpy(np.stack(masks)) if masks else torch.zeros((0, h, w), torch.uint8))


class DisVeri(torch.utils.data.Dataset):
    def __init__(self, ids, egitim):
        self.ids, self.egitim = list(ids), egitim

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        img, lbl = oku(self.ids[i])
        if self.egitim:
            x, lbl = artir(img, lbl)
        else:
            x = img.astype(np.float32) / 255.0
        x = torch.from_numpy(x)[None].expand(3, -1, -1).contiguous()
        return x, hedef(lbl)


def topla(b):
    return tuple(zip(*b))


# ---------------------------------------------------------------------------- model
def model_kur(on_egitimli=True):
    from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights, maskrcnn_resnet50_fpn_v2
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
    w = MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT if on_egitimli else None
    m = maskrcnn_resnet50_fpn_v2(weights=w, min_size=EGITIM_KISA, max_size=UZUN_KENAR)
    m.roi_heads.box_predictor = FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features, N_SINIF)
    m.roi_heads.mask_predictor = MaskRCNNPredictor(m.roi_heads.mask_predictor.conv5_mask.in_channels, 256, N_SINIF)
    return m


def semantik(boxes_labels_scores_masks, shape, esik=SKOR_ESIGI):
    """Uygulamadakiyle aynı son işlem: her FDI için en yüksek skorlu tespit, maske > 0.5, en büyük parça."""
    from pipeline.models import keep_largest_per_class
    _, labels, scores, masks = boxes_labels_scores_masks
    best = {}
    for i in range(len(scores)):
        c = int(labels[i])
        if scores[i] < esik or not 1 <= c <= 32:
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


@torch.no_grad()
def degerlendir(model, ids, cihaz):
    """Doğrulama: tahmini orijinal çözünürlüğe büyütüp tam boy etiketle karşılaştırır."""
    from export_onnx import dis_metrik
    model.eval()
    sonuc = []
    for cid in ids:
        img, _ = oku(cid)
        gt = cv2.imread(os.path.join(KAYNAK, "labels", cid + ".png"), cv2.IMREAD_UNCHANGED)
        x = torch.from_numpy(img.astype(np.float32) / 255.0)[None].expand(3, -1, -1).contiguous().to(cihaz)
        with torch.autocast(cihaz.type, dtype=torch.float16, enabled=cihaz.type == "cuda"):
            o = model([x])[0]
        o = [o[k].float().cpu().numpy() for k in ("boxes", "labels", "scores", "masks")]
        pred = semantik(o, img.shape)
        if pred.shape != gt.shape:
            pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_NEAREST)
        sonuc.append(dis_metrik(pred, gt))
    return dict(sinif_dice=float(np.mean([s["sinif_dice"] for s in sonuc])),
                dis_dice=float(np.mean([s["dis_dice"] for s in sonuc])),
                numara=sum(s["numara_dogru"] for s in sonuc) / max(1, sum(s["numara_toplam"] for s in sonuc)))


def grafik(log, yol):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    ep = [r["epoch"] for r in log]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ep, [r["kayip"] for r in log])
    ax[0].set_title("Eğitim kaybı")
    ax[0].set_xlabel("epoch")
    ax[1].plot(ep, [r["sinif_dice"] for r in log], label="FDI sınıf Dice")
    ax[1].plot(ep, [r["numara"] for r in log], label="numara doğruluğu")
    ax[1].set_ylim(0, 1)
    ax[1].set_xlabel("epoch")
    ax[1].set_title("Doğrulama")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(yol, dpi=90)
    plt.close(fig)


# ---------------------------------------------------------------------------- ONNX
def onnx_cevir(model, yol, ornek_id):
    import onnxruntime as ort
    model = model.cpu().eval()
    img, _ = oku(ornek_id)
    x = torch.from_numpy(img.astype(np.float32) / 255.0)[None].expand(3, -1, -1).contiguous()
    ortak = dict(input_names=["images"], output_names=["boxes", "labels", "scores", "masks"],
                 dynamic_axes={"images": [1, 2], "boxes": [0], "labels": [0], "scores": [0], "masks": [0, 2, 3]})
    son_hata = None
    for opset in (17, 16, 11):
        try:
            torch.onnx.export(model, ([x],), yol, opset_version=opset, dynamo=False, **ortak)
            break
        except Exception as e:  # bazı torch/torchvision sürümlerinde yalnızca belirli opset'ler çalışır
            son_hata = e
            print(f"    opset {opset} olmadı: {type(e).__name__}: {str(e)[:160]}")
    else:
        hata(f"Mask R-CNN ONNX'e çevrilemedi: {son_hata}\nBu çıktının tamamını gönderin.")
    print(f"    ONNX yazıldı (opset {opset}), {os.path.getsize(yol) / 1e6:.0f} MB")
    # Doğrulama: PyTorch ve ONNX aynı görüntüde aynı dişleri bulmalı (başka boyutta bir görüntüyle)
    img2 = cv2.resize(img, None, fx=0.9, fy=0.9, interpolation=cv2.INTER_AREA)
    x2 = torch.from_numpy(img2.astype(np.float32) / 255.0)[None].expand(3, -1, -1).contiguous()
    with torch.no_grad():
        o = model([x2])[0]
    ref = semantik([o[k].numpy() for k in ("boxes", "labels", "scores", "masks")], img2.shape)
    sess = ort.InferenceSession(yol, providers=["CPUExecutionProvider"])
    t0 = time.time()
    out = sess.run(None, {sess.get_inputs()[0].name: x2.numpy()})
    sure = time.time() - t0
    onx = semantik(out, img2.shape)
    ayni = float((ref == onx).mean())
    print(f"    PyTorch/ONNX aynı sınıf oranı %{ayni * 100:.2f} (diş sayısı {len(np.unique(ref)) - 1} / "
          f"{len(np.unique(onx)) - 1}), CPU'da {sure:.1f} sn")
    if ayni < 0.99:
        print("    UYARI: ONNX çıktısı PyTorch'tan belirgin farklı. Bu çıktıyı bana gönderin.")


# ---------------------------------------------------------------------------- ana akış
def main():
    ap = argparse.ArgumentParser(description="Mask R-CNN diş + FDI eğitimi")
    ap.add_argument("--epoch", type=int, default=36)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--lr", type=float, default=0.005)
    ap.add_argument("--isci", type=int, default=2, help="veri yükleme işçi sayısı")
    ap.add_argument("--deneme", action="store_true", help="20 adımlık hızlı deneme (asıl modeli etkilemez)")
    ap.add_argument("--sadece-onnx", action="store_true")
    ap.add_argument("--sifirdan", action="store_true", help="kayıtlı ilerlemeyi yok say, baştan eğit")
    ap.add_argument("--test", type=int, default=-1, help="ONNX ile denenecek test görüntüsü (-1 = hepsi)")
    a = ap.parse_args()

    if not os.path.exists(os.path.join(KAYNAK, "splits.json")):
        hata("veri/teeth bulunamadı. Önce: python prepare_data.py hitl --src ...")
    from train_nnunet import gpu_kontrol
    gpu_kontrol()
    try:
        import torchvision  # noqa: F401
        import onnxruntime  # noqa: F401
    except ImportError as e:
        hata(f"Eksik paket: {e.name}. Şunu çalıştırın:\n"
             "  pip install torchvision --index-url https://download.pytorch.org/whl/cu128")
    cihaz = torch.device("cuda")
    splits = json.load(open(os.path.join(KAYNAK, "splits.json")))
    os.makedirs(CIKTI, exist_ok=True)
    son_yol, en_iyi_yol = os.path.join(CIKTI, "model_last.pth"), os.path.join(CIKTI, "model_best.pth")

    model = model_kur(on_egitimli=not a.sadece_onnx).to(cihaz)
    log, basla, en_iyi = [], 0, -1.0

    if not a.sadece_onnx:
        ds = DisVeri(splits["train"], egitim=True)
        dl = torch.utils.data.DataLoader(ds, batch_size=a.batch, shuffle=True, drop_last=True, num_workers=a.isci,
                                         collate_fn=topla, persistent_workers=a.isci > 0, pin_memory=True)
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
        print(f"Eğitim: {len(ds)} görüntü, batch {a.batch}, {epochs} epoch x {adim_ep} adım"
              + ("  [DENEME]" if a.deneme else ""))
        val_ids = splits["val"][:3] if a.deneme else splits["val"]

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
                        kayip_d = model(imgs, tgts)
                        kayip = sum(kayip_d.values())
                except torch.cuda.OutOfMemoryError:
                    hata("Ekran kartı belleği yetmedi. Şununla deneyin:  python train_maskrcnn.py --batch 1 --lr 0.0025")
                if not torch.isfinite(kayip):
                    print("    uyarı: geçersiz kayıp, bu adım atlandı")
                    opt.zero_grad(set_to_none=True)
                    continue
                opt.zero_grad(set_to_none=True)
                scaler.scale(kayip).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 10.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                kayiplar.append(kayip.item())
                if ep == basla and it == 30:
                    sn = (time.time() - t0) / 31
                    kalan = sn * (toplam - ep * adim_ep - it) / 60
                    print(f"    adım başına {sn:.2f} sn, tahmini eğitim süresi ~{kalan:.0f} dk (+ doğrulamalar)")
            v = degerlendir(model, val_ids, cihaz)
            kay = dict(epoch=ep + 1, kayip=float(np.mean(kayiplar)) if kayiplar else float("nan"),
                       lr=opt.param_groups[0]["lr"], sure_sn=round(time.time() - t0, 1), **v)
            log.append(kay)
            print(f"Epoch {ep + 1}/{epochs}  kayıp {kay['kayip']:.3f}  doğrulama: FDI Dice {v['sinif_dice']:.3f}, "
                  f"diş Dice {v['dis_dice']:.3f}, numara %{v['numara'] * 100:.1f}  ({kay['sure_sn']:.0f} sn)")
            if a.deneme:
                break
            if v["sinif_dice"] > en_iyi:
                en_iyi = v["sinif_dice"]
                torch.save(dict(model=model.state_dict(), epoch=ep + 1, dogrulama=v), en_iyi_yol)
                print(f"    en iyi model kaydedildi (FDI Dice {en_iyi:.3f})")
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                            scaler=scaler.state_dict(), epoch=ep + 1, en_iyi=en_iyi, log=log), son_yol)
            with open(os.path.join(CIKTI, "log.csv"), "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(log[0].keys()))
                w.writeheader()
                w.writerows(log)
            grafik(log, os.path.join(CIKTI, "progress.png"))

    # ONNX + uygulamaya ekleme
    if a.deneme:
        print("ONNX denemesi (asıl modele dokunmaz)...")
        onnx_cevir(model, os.path.join(CIKTI, "deneme.onnx"), splits["val"][0])
        print("\nDeneme başarılı. Asıl eğitim için:  python train_maskrcnn.py")
        return
    if not os.path.exists(en_iyi_yol):
        hata("model_best.pth yok; önce eğitimi tamamlayın.")
    ck = torch.load(en_iyi_yol, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    print(f"ONNX'e çevriliyor: en iyi model (epoch {ck['epoch']}, doğrulama FDI Dice {ck['dogrulama']['sinif_dice']:.3f})")
    os.makedirs(MODELS, exist_ok=True)
    onnx_yol = os.path.join(MODELS, "maskrcnn_teeth.onnx")
    onnx_cevir(model, onnx_yol, splits["val"][0])
    del model
    torch.cuda.empty_cache()
    meta = dict(id="maskrcnn", task="teeth", type="maskrcnn", method="Mask R-CNN", onnx="maskrcnn_teeth.onnx",
                resize_long=UZUN_KENAR, score_threshold=SKOR_ESIGI, outputs=["boxes", "labels", "scores", "masks"],
                note=f"HITL Teeth Segmentation, {len(splits['train'])} eğitim görüntüsü, ResNet-50 FPN v2, "
                     f"{ck['epoch']}. epoch, doğrulama FDI Dice {ck['dogrulama']['sinif_dice']:.3f}")
    json.dump(meta, open(os.path.join(MODELS, "maskrcnn_teeth.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("    tanım dosyası yazıldı: models\\maskrcnn_teeth.json")

    import types
    from export_onnx import deneme
    from pipeline.models import OnnxMaskRCNNTeethModel
    deneme(types.SimpleNamespace(test=a.test, gorev="dis"), "teeth", "teeth", meta, onnx_yol, splits["test"],
           ck["dogrulama"]["sinif_dice"], ck["epoch"], model=OnnxMaskRCNNTeethModel(meta, onnx_yol),
           onek="maskrcnn", yontem="Mask R-CNN", baslik="Test:")


if __name__ == "__main__":
    main()
