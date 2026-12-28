"""
Diş düzeyinde sınıflandırma için diş kırpıntıları. Eğitim verisi hazırlanırken de, uygulamada ve dış testte de
aynı işlev kullanılır; böylece model eğitimde gördüğü kırpıntının aynısını görür.

Kırpıntı: dişin sınırlayıcı kutusunun uzun kenarı + her yönde %15 pay, kare pencere, BOYUT x BOYUT'a küçültülür.
Kanallar: 0 ve 1 gri görüntü, 2 diş maskesi (255). Maske kanalı modele "hangi dişe bakıyorsun" bilgisini verir;
komşu dişteki çürük, ortadaki dişe yazılmasın diye.
"""
import cv2
import numpy as np

BOYUT = 224
PAY = 0.15


def kirp(img, maske, boyut=BOYUT, pay=PAY):
    """img: uint8 gri (H, W); maske: bool/uint8 (H, W), tek diş. Dönüş: uint8 (3, boyut, boyut) ya da None."""
    m8 = maske.astype(np.uint8)
    x, y, w, h = cv2.boundingRect(m8)
    if w < 4 or h < 4:
        return None
    kenar = int(round(max(w, h) * (1 + 2 * pay)))
    cx, cy = x + w / 2, y + h / 2
    x0, y0 = int(round(cx - kenar / 2)), int(round(cy - kenar / 2))
    H, W = img.shape
    g = np.zeros((kenar, kenar), np.uint8)
    k = np.zeros((kenar, kenar), np.uint8)
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(W, x0 + kenar), min(H, y0 + kenar)
    if sx1 <= sx0 or sy1 <= sy0:
        return None
    g[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    k[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = m8[sy0:sy1, sx0:sx1]
    g = cv2.resize(g, (boyut, boyut), interpolation=cv2.INTER_AREA)
    k = cv2.resize(k * 255, (boyut, boyut), interpolation=cv2.INTER_NEAREST)
    return np.stack([g, g, k])


def kirpintilar(img, dis_haritasi, boyut=BOYUT, pay=PAY):
    """Haritadaki her diş için kırpıntı. Dönüş: (sınıf numaraları listesi, uint8 dizisi (N, 3, boyut, boyut))."""
    siniflar, out = [], []
    for c in np.unique(dis_haritasi):
        if c == 0:
            continue
        k = kirp(img, dis_haritasi == c, boyut, pay)
        if k is not None:
            siniflar.append(int(c))
            out.append(k)
    return siniflar, (np.stack(out) if out else np.zeros((0, 3, boyut, boyut), np.uint8))


def bolge_disi(dis_haritasi, bolge_maskesi, x0=0, y0=0, min_oran=0.2):
    """Bir uzman bölgesinin (lezyon kutusu/maskesi ya da diş poligonu) ait olduğu diş: bölgeyle en çok örtüşen diş,
    örtüşme bölgenin en az %20'siyse. bolge_maskesi, haritanın (y0, x0) köşesinden başlayan pencere olabilir."""
    h, w = bolge_maskesi.shape
    pencere = dis_haritasi[y0:y0 + h, x0:x0 + w][bolge_maskesi[:dis_haritasi.shape[0] - y0, :dis_haritasi.shape[1] - x0]]
    pencere = pencere[pencere > 0]
    alan = int(bolge_maskesi.sum())
    if pencere.size == 0 or alan == 0:
        return None
    say = np.bincount(pencere)
    c = int(say.argmax())
    return c if say[c] >= min_oran * alan else None
