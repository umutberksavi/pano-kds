"""
Gerçek röntgenlerden küçük bir inceleme paketi hazırlar (Claude'a göndermek için). Model eğitmez.

Pakette her görüntü için:
  - röntgen (uygulamanın gördüğü çözünürlükte, JPG)
  - uygulamanın diş modelinin (Mask R-CNN, numaralama düzeltmeli) çıktısı: diş haritası (PNG, 0 = arka plan,
    1..32 = FDI sırası)
  - modelin ham tespitleri (eşik altındakiler dahil): kutu, numara, skor (JSON)

Bununla kemik kaybı ölçümü ve diş tespiti, modeller olmadan da gerçek röntgenlerde denenebilir.

Kullanım:
    python kemik_paket.py                 # DENTEX'ten 15, MOPG-7'den 20 görüntü
    python kemik_paket.py --dentex 10 --mopg 30
Çıktı: egitim\\veri\\kemik_paket.zip (yaklaşık 15-25 MB)
"""
import argparse
import io
import json
import os
import sys
import time
import zipfile

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from pipeline.config import CLASS_TO_FDI  # noqa: E402
from pipeline.io_utils import load_image_bytes  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="Kemik/diş inceleme paketi")
    ap.add_argument("--dentex", type=int, default=15)
    ap.add_argument("--mopg", type=int, default=20)
    a = ap.parse_args()
    import dis_test as T
    from pipeline.models import load_registry
    tm = load_registry()["teeth"].get("maskrcnn")
    if tm is None or not tm.available():
        sys.exit("Mask R-CNN diş modeli bulunamadı (models klasörü).")
    setler = T.veri_setleri(-1)
    rng = np.random.default_rng(0)
    secim = []
    for k, n in (("dentex", a.dentex), ("mopg7", a.mopg)):
        o = setler.get(k, {}).get("ornekler", [])
        if not o:
            print(f"    {k} bulunamadı, atlandı")
            continue
        secim += [(k, o[i]) for i in sorted(rng.choice(len(o), min(n, len(o)), replace=False))]
    yol = os.path.join(HERE, "veri", "kemik_paket.zip")
    os.makedirs(os.path.dirname(yol), exist_ok=True)
    t0 = time.time()
    ozet = []
    with zipfile.ZipFile(yol, "w", zipfile.ZIP_STORED) as z:
        for j, (k, o) in enumerate(secim):
            img = load_image_bytes(open(o["yol"], "rb").read(), o["yol"])  # uygulamayla aynı okuma
            boxes, std, scores, masks = tm.ham(img)
            lbl, skor = tm.predict(img, {})
            ad = f"{k}_{j + 1:02d}"
            ok, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
            z.writestr(f"{ad}.jpg", jpg.tobytes())
            ok, png = cv2.imencode(".png", lbl)
            z.writestr(f"{ad}_dis.png", png.tobytes())
            tespit = [dict(kutu=[round(float(x), 1) for x in boxes[i]], fdi=int(CLASS_TO_FDI.get(int(std[i]), 0)),
                           skor=round(float(scores[i]), 3)) for i in range(len(scores)) if scores[i] >= 0.05]
            bilgi = dict(ad=ad, kaynak=k, dosya=os.path.basename(o["yol"]), boyut=list(img.shape),
                         esik=tm.score_thr, bulunan={str(f): round(float(s), 3) for f, s in skor.items()},
                         tespitler=tespit)
            z.writestr(f"{ad}.json", json.dumps(bilgi, ensure_ascii=False))
            ozet.append(dict(ad=ad, kaynak=k, dosya=bilgi["dosya"], dis=len(skor)))
            print(f"\r    {j + 1}/{len(secim)}  ({time.time() - t0:.0f} sn)", end="", flush=True)
        z.writestr("ozet.json", json.dumps(ozet, ensure_ascii=False, indent=1))
    print(f"\nPaket hazır: {yol}  ({os.path.getsize(yol) / 1e6:.1f} MB)")
    for k in ("dentex", "mopg7"):
        d = [x["dis"] for x in ozet if x["kaynak"] == k]
        if d:
            print(f"    {k}: görüntü başına bulunan diş ortalama {np.mean(d):.1f} (en az {min(d)}, en çok {max(d)})")


if __name__ == "__main__":
    main()
