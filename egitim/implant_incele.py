"""
İmplant etiketlerini inceler (Pakistan + Tayland seti). Model hiçbir şey öğrenmez, yalnızca veriye bakılır.

Neden: implant dedektörü eğitim görüntülerini ezberliyor (kayıp çok düşük) ama doğrulama/test görüntülerinde
implantların çoğunu bulamıyor. Bu ya etiketlerin bölümler arasında farklı olmasından (başka kaynak, başka
etiketleme biçimi, yanlış yerleşmiş kutular) ya da implantların görünüşünün farklı olmasından kaynaklanır.

Çıktılar:
  - her bölüm için sayılar ve kutu ölçüleri (ekrana)
  - egitim\\veri\\onizleme\\implant_incele_egitim.jpg       : eğitim bölümünden implant kutuları (kırmızı)
  - egitim\\veri\\onizleme\\implant_incele_dogrulama_test.jpg: doğrulama + test bölümlerinden implant kutuları
  - egitim\\veri\\onizleme\\implant_incele_tam.jpg          : her bölümden birkaç tam görüntü

Kullanım:  python implant_incele.py
"""
import glob
import os
import re
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dis_test as T  # noqa: E402

KISA = {"eğitim": "egitim", "doğrulama": "dogrulama", "test": "test"}  # OpenCV yazısı Türkçe harf basamaz
KUTU = 150          # kontrol sayfasındaki her kesitin boyutu (piksel)
SUTUN, SATIR = 8, 5


def goruntu(p):
    img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
    if img is not None and img.shape[0] == img.shape[1]:  # kareye sıkıştırılmış: en/boy 2'ye geri açılır
        img = cv2.resize(img, (img.shape[0] * 2, img.shape[0]), interpolation=cv2.INTER_LINEAR)
    return img


def kutular(lp, ids, W, H):
    """(x0, y0, x1, y1, poligon_mu) listesi."""
    out = []
    if not lp or not os.path.exists(lp):
        return out
    for sat in open(lp).read().split("\n"):
        p = sat.split()
        if len(p) < 5 or int(float(p[0])) not in ids:
            continue
        v = list(map(float, p[1:]))
        if len(v) == 4:
            x, y, w, h = v
            out.append(((x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H, False))
        else:
            out.append((min(v[0::2]) * W, min(v[1::2]) * H, max(v[0::2]) * W, max(v[1::2]) * H, True))
    return out


def kesit(img, k, etiket):
    x0, y0, x1, y1 = k[:4]
    w, h = x1 - x0, y1 - y0
    pay = 0.6 * max(w, h)
    a0, b0 = int(max(0, x0 - pay)), int(max(0, y0 - pay))
    a1, b1 = int(min(img.shape[1], x1 + pay)), int(min(img.shape[0], y1 + pay))
    c = cv2.cvtColor(img[b0:b1, a0:a1], cv2.COLOR_GRAY2BGR)
    if c.size == 0:
        return np.zeros((KUTU, KUTU, 3), np.uint8)
    cv2.rectangle(c, (int(x0 - a0), int(y0 - b0)), (int(x1 - a0), int(y1 - b0)), (0, 0, 255), max(1, c.shape[1] // 80))
    s = KUTU / max(c.shape[:2])
    c = cv2.resize(c, (max(1, int(c.shape[1] * s)), max(1, int(c.shape[0] * s))))
    tuval = np.zeros((KUTU, KUTU, 3), np.uint8)
    tuval[:c.shape[0], :c.shape[1]] = c
    cv2.putText(tuval, etiket, (3, KUTU - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 255), 1, cv2.LINE_AA)
    return tuval


def sayfa(kesitler, yol, baslik):
    kesitler = kesitler[:SUTUN * SATIR]
    while len(kesitler) < SUTUN * SATIR:
        kesitler.append(np.zeros((KUTU, KUTU, 3), np.uint8))
    satirlar = [np.hstack(kesitler[i:i + SUTUN]) for i in range(0, len(kesitler), SUTUN)]
    s = np.vstack(satirlar)
    ust = np.zeros((28, s.shape[1], 3), np.uint8)
    cv2.putText(ust, baslik, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(yol, np.vstack([ust, s]), [cv2.IMWRITE_JPEG_QUALITY, 85])


def main():
    kok = os.path.join(T.ham(), "restorasyon_pk")
    yamlar = glob.glob(os.path.join(kok, "**", "data.yaml"), recursive=True)
    if not yamlar:
        sys.exit(f"{kok} içinde data.yaml yok.")
    adlar = T.yaml_adlar(yamlar[0])
    ids = {i for i, a in adlar.items() if "implant" in a.lower()}
    print("Sınıflar: " + ", ".join(f"{i}={a}" for i, a in sorted(adlar.items())) + f"   (implant: {sorted(ids)})")
    oniz = os.path.join(HERE, "veri", "onizleme")
    os.makedirs(oniz, exist_ok=True)
    rng = np.random.default_rng(0)
    kes = {"train": [], "test": []}
    tam = []
    for bolumler, ad in ((("train",), "eğitim"), (("val", "valid"), "doğrulama"), (("test",), "test")):
        liste = [x for x in T.yolo_seti(kok, bolumler) if x[3]]
        imp = []
        for b, st, p, lp in liste:
            if any(int(float(s.split()[0])) in ids for s in open(lp).read().split("\n") if s.split()):
                imp.append((b, st, p, lp))
        olcu, parlak, poligon, kaynak = [], [], 0, {}
        secilen = [imp[i] for i in rng.permutation(len(imp))] if imp else []
        n_kutu = 0
        for j, (b, st, p, lp) in enumerate(secilen):
            img = goruntu(p)
            if img is None:
                continue
            H, W = img.shape
            ks = kutular(lp, ids, W, H)
            n_kutu += len(ks)
            desen = re.sub(r"\d+", "#", st.split(".rf.")[0])
            kaynak[desen] = kaynak.get(desen, 0) + 1
            ust = float(np.percentile(img, 99)) + 1e-6
            for k in ks:
                x0, y0, x1, y1, pol = k
                poligon += int(pol)
                olcu.append(((x1 - x0) / W, (y1 - y0) / H))
                ic = img[int(max(0, y0)):int(y1), int(max(0, x0)):int(x1)]
                if ic.size:
                    parlak.append(float(np.percentile(ic, 90)) / ust)
                hedef = "train" if b == "train" else "test"
                if len(kes[hedef]) < SUTUN * SATIR:
                    kes[hedef].append(kesit(img, k, f"{KISA[ad]} {st.split('.rf.')[0][:14]}"))
            if j < 3:
                v = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                for x0, y0, x1, y1, _ in ks:
                    cv2.rectangle(v, (int(x0), int(y0)), (int(x1), int(y1)), (0, 0, 255), 3)
                cv2.putText(v, f"{KISA[ad]}: {st[:30]}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 2)
                tam.append(cv2.resize(v, (640, 320)))
        o = np.array(olcu) if olcu else np.zeros((0, 2))
        print(f"\n{ad.capitalize()}: {len(liste)} görüntü, implantlı {len(imp)}, implant kutusu {n_kutu}"
              + (f", görüntü başına {n_kutu / max(1, len(imp)):.1f}" if imp else ""))
        if len(o):
            print(f"    kutu genişliği (görüntü eninin oranı) ortanca {np.median(o[:, 0]):.3f}, "
                  f"yüksekliği (boyun oranı) ortanca {np.median(o[:, 1]):.3f}; "
                  f"en küçük %10: {np.percentile(o[:, 0], 10):.3f} x {np.percentile(o[:, 1], 10):.3f}")
            print(f"    kutu içi parlaklık (görüntünün en parlak %1'ine oranı) ortanca {np.median(parlak):.2f}  "
                  f"(implant metal olduğu için 0,9'un üstünde beklenir)")
            print(f"    poligon biçimli etiket: {poligon}/{len(o)}")
            print("    dosya adı desenleri (implantlı görüntüler): "
                  + ", ".join(f"{k} {v}" for k, v in sorted(kaynak.items(), key=lambda x: -x[1])[:6]))
    sayfa(kes["train"], os.path.join(oniz, "implant_incele_egitim.jpg"), "EGITIM bolumu: kirmizi kutu = implant etiketi")
    sayfa(kes["test"], os.path.join(oniz, "implant_incele_dogrulama_test.jpg"),
          "DOGRULAMA + TEST bolumleri: kirmizi kutu = implant etiketi")
    if tam:
        while len(tam) % 3:
            tam.append(np.zeros_like(tam[0]))
        cv2.imwrite(os.path.join(oniz, "implant_incele_tam.jpg"),
                    np.vstack([np.hstack(tam[i:i + 3]) for i in range(0, len(tam), 3)]), [cv2.IMWRITE_JPEG_QUALITY, 80])
    print("\nKontrol sayfaları:")
    for f in ("implant_incele_egitim.jpg", "implant_incele_dogrulama_test.jpg", "implant_incele_tam.jpg"):
        print("    egitim\\veri\\onizleme\\" + f)


if __name__ == "__main__":
    main()
