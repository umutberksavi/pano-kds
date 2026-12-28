"""
Anatomik sıra ile FDI numara düzeltmesi (son işlem, eğitim gerektirmez).

Fikir: Bir çenede dişler soldan sağa sabit bir sırayla dizilir (görüntünün solu hastanın sağıdır):
    üst çene: 18 17 16 15 14 13 12 11 | 21 22 23 24 25 26 27 28
    alt çene: 48 47 46 45 44 43 42 41 | 31 32 33 34 35 36 37 38
Eksik dişler bu sırayı bozmaz, yalnızca bazı numaralar atlanır. Segmentasyon modeli her diş bölgesi için
32 numaranın olasılığını verir. Her çenede bölgeler soldan sağa sıralanır ve dinamik programlama ile
  * her bölgeye farklı bir numara,
  * numaralar soldan sağa artan sırada,
  * olasılıkların logaritmalarının toplamı en büyük
olacak atama seçilir. Böylece aynı numaranın iki dişe verilmesi ve sıra dışı numaralar düzelir.

İsteğe bağlı boşluk terimi (bosluk_agirlik > 0): ardışık iki diş arasındaki mesafe, diş genişliğine göre
kaç dişin eksik olduğunu kabaca söyler; atlanan numara sayısı bundan saparsa ceza verilir.

Mask R-CNN için iki ek kural (gerçek röntgenlerde, özellikle MOPG-7'de, model aynı numarayı iki komşu dişe
verince DP bir dişi silip numaraları korumayı seçiyordu; yüksek skorlu gerçek dişler kayboluyordu):
  * komşu numara payı: model bir dişe 15 dediyse 14 ya da 16 olması da makul sayılır (KOMSU_PAY); böylece bir
    dişi silmek yerine komşuların numaralarını birer kaydırmak tercih edilir,
  * silme bedeli: başka bir dişin üstüne büyük ölçüde binen bölge (aynı dişin ikinci tespiti) ucuza silinir;
    yüksek skorlu, ayrı duran bölge (gerçek diş) silinmez.
"""
import cv2
import numpy as np

# Sınıf numaraları (1..32 = FDI 11..18, 21..28, 31..38, 41..48), görüntüde soldan sağa
UST_SIRA = list(range(8, 0, -1)) + list(range(9, 17))     # 18..11, 21..28
ALT_SIRA = list(range(32, 24, -1)) + list(range(17, 25))  # 48..41, 31..38
ATLA_CEZA = np.log(1e-4)        # diş boyutundaki bir bölgeyi silmenin bedeli (neredeyse hiç silinmez)
ATLA_CEZA_KUCUK = np.log(0.05)  # ortanca dişin yarısından küçük bölgeler (kırık parça, yanlış alarm) ucuza silinir
TABAN = 1e-4              # log(0) olmasın
KOMSU_PAY = 0.1           # Mask R-CNN: komşu numaraya kaydırmanın bedeli log(0,1) (silmeninki log(1e-4))
ORTUSME_KOPYA = 0.5       # bölgenin bu kadarı daha yüksek skorlu TEK bir bölgenin içindeyse aynı dişin ikinci tespiti
ATLA_CEZA_KOPYA = np.log(0.5)   # ikinci tespiti silmek neredeyse bedava (komşuları kaydırmaktan ucuz olmalı)
PARCA_ARALIK = 0.35       # silinen bölge, komşu dişe (ortanca diş genişliğinin) bu kadar yakınsa onun parçası sayılır
PARCA_GENISLIK = 1.8      # birleşince genişlik ortanca dişin bu katını geçmemeli (iki ayrı diş birleşmesin)
PARCA_SERBEST = 0.6       # parçanın en az bu kadarı numaralı dişlerin dışında (kendi yerinde) olmalı
PARCA_MIN_ORAN = 0.25     # bir dişin ikinci parçası en büyük parçasının en az bu oranı kadar olmalı
GORUNUR_MIN = 0.35        # boyamadan sonra kendi pikselinin bu kadarından azı görünen bölge ayrı diş sayılmaz
KORU_BONUS = 0.05         # eşitlik bozucu: modelin en olası numarası, skoru oranında küçük bir artı alır
YUKSEK_SKOR = 0.9         # bu skorun üstündeki, ayrı duran bölge küçük olsa da ucuza silinmez


class Bolge:
    """Bir diş adayı: pikselleri, merkezi, genişliği ve 32 numaranın olasılığı."""

    def __init__(self, ys, xs, p, skor=1.0, sira=0):
        self.ys, self.xs = ys, xs
        self.p = np.clip(np.asarray(p, np.float64), TABAN, None)
        self.p /= self.p.sum()
        self.cx, self.cy = float(xs.mean()), float(ys.mean())
        self.genislik = float(xs.max() - xs.min() + 1)
        self.alan = len(xs)
        self.skor = skor     # Mask R-CNN tespit skoru (boyama sırası için)
        self.sira = sira
        self.yeni = None
        self.atla = ATLA_CEZA
        self.ortusme = 0.0   # daha yüksek skorlu bölgelerle örtüşen oran (yalnız Mask R-CNN)
        self.tespit = False  # Mask R-CNN bölgesi mi

    @property
    def ust(self):
        return self.p[:16].sum() >= self.p[16:].sum()


def _dp(bolgeler, sira, bosluk_agirlik):
    """Soldan sağa sıralı bölgelere, artan sırada farklı numaralar atar. Atanamayan bölge None alır."""
    n, m = len(bolgeler), len(sira)
    if n == 0:
        return
    L = np.array([[np.log(b.p[c - 1]) for c in sira] for b in bolgeler])  # n x m
    # eşitlikte yüksek skorlu bölge kendi numarasını korusun (komşu payı iki seçeneği eşit bedelli yapabilir)
    for i, b in enumerate(bolgeler):
        en = int(np.argmax(b.p)) + 1
        if en in sira:
            L[i, sira.index(en)] += KORU_BONUS * b.skor
    NEG = -1e18
    # best[i][j]: i. bölge j. konuma atandığında, 0..i bölgelerinin en iyi skoru
    best = np.full((n, m), NEG)
    geri = np.full((n, m, 2), -1, int)  # (önceki atanan bölge, onun konumu)
    # sil[i]: 0..i arası bölgelerin hepsi silinmişse skor
    A = np.array([b.atla for b in bolgeler])
    sil_onek = np.concatenate([[0.0], np.cumsum(A)])  # sil_onek[i] = 0..i-1 bölgelerinin silinme bedeli
    for i in range(n):
        onceki_sil = sil_onek[i]
        for j in range(m):
            # i'den önceki bölgelerin hepsi silinmiş, i ilk atanan
            aday, kaynak = onceki_sil + L[i, j], (-1, -1)
            # i'den önce son atanan k (k < i), aradakiler silinmiş
            for k in range(i):
                ara = sil_onek[i] - sil_onek[k + 1]
                for jj in range(j):
                    if best[k, jj] == NEG:
                        continue
                    s = best[k, jj] + ara + L[i, j]
                    if bosluk_agirlik:
                        s -= bosluk_agirlik * abs((j - jj - 1) - _beklenen_eksik(bolgeler[k], bolgeler[i]))
                    if s > aday:
                        aday, kaynak = s, (k, jj)
            best[i, j] = aday
            geri[i, j] = kaynak
    # sonu: son atanan i, sonrakiler silinmiş
    son, son_skor = None, sil_onek[n]
    for i in range(n):
        for j in range(m):
            s = best[i, j] + sil_onek[n] - sil_onek[i + 1]
            if s > son_skor:
                son_skor, son = s, (i, j)
    for b in bolgeler:
        b.yeni = None
    while son is not None and son[0] >= 0:
        i, j = son
        bolgeler[i].yeni = sira[j]
        k, jj = geri[i, j]
        son = (k, jj) if k >= 0 else None


def _beklenen_eksik(a, b):
    """İki diş merkezi arasındaki mesafeden, aralarında kaç diş eksik olabileceği."""
    d = abs(b.cx - a.cx)
    w = 0.5 * (a.genislik + b.genislik)
    return max(0, int(round(d / max(w, 1.0))) - 1)


def duzelt(bolgeler, bosluk_agirlik=0.0):
    """Bölgeleri çenelere ayırır, her çenede DP uygular. bolge.yeni alanını doldurur."""
    if bolgeler:
        med = float(np.median([b.alan for b in bolgeler]))
        for b in bolgeler:
            if b.tespit and b.ortusme >= ORTUSME_KOPYA:
                b.atla = ATLA_CEZA_KOPYA          # aynı dişin ikinci tespiti
            elif b.alan < 0.5 * med and not (b.tespit and b.skor >= YUKSEK_SKOR):
                b.atla = ATLA_CEZA_KUCUK          # küçük parça / yanlış alarm
            else:
                b.atla = ATLA_CEZA
    for ust in (True, False):
        cene = sorted([b for b in bolgeler if b.ust == ust], key=lambda b: b.cx)
        _dp(cene, UST_SIRA if ust else ALT_SIRA, bosluk_agirlik)
    return bolgeler


def bolgeler_semantik(prob, min_alan_orani=0.2):
    """Semantik model olasılıklarından (33 x H x W) diş bölgeleri: her sınıfın bağlı bileşenleri."""
    raw = prob.argmax(0)
    bolgeler = []
    for c in range(1, 33):
        m = (raw == c).astype(np.uint8)
        if not m.any():
            continue
        n, cc = cv2.connectedComponents(m, connectivity=8)
        for k in range(1, n):
            ys, xs = np.nonzero(cc == k)
            bolgeler.append((ys, xs))
    if not bolgeler:
        return []
    med = np.median([len(xs) for _, xs in bolgeler])
    sonuc = []
    for ys, xs in bolgeler:
        if len(xs) < min_alan_orani * med:
            continue  # küçük parçalar atılır (uygulamadaki "en büyük parça" kuralının karşılığı)
        sonuc.append(Bolge(ys, xs, prob[1:33, ys, xs].mean(1)))
    return sonuc


def bolgeler_maskrcnn(boxes, labels, scores, masks, shape, esik=0.5, kutu_iou=0.6):
    """Mask R-CNN tespitlerinden diş bölgeleri. Aynı dişe ait farklı numaralı tespitler kutu örtüşmesiyle
    tek bölgede toplanır; bölgenin numara olasılıkları bu tespitlerin skorlarından oluşturulur."""
    H0, W0 = shape
    sira = np.argsort(-scores)
    kumeler = []  # (temsilci indeks, [indeksler])
    for i in sira:
        if scores[i] < 0.05 or not 1 <= int(labels[i]) <= 32:
            continue
        for k in kumeler:
            if _iou(boxes[k[0]], boxes[i]) > kutu_iou:
                k[1].append(i)
                break
        else:
            kumeler.append((i, [i]))
    sonuc = []
    sahip = np.full((H0, W0), -1, np.int32)  # her pikseli ilk (en yüksek skorlu) kaplayan bölge
    for t, uyeler in kumeler:  # kümeler skor sırasıyla oluştu
        if scores[t] < esik:
            continue
        p = np.full(32, TABAN)
        for i in uyeler:
            c = int(labels[i]) - 1
            p[c] = max(p[c], float(scores[i]))
        m = masks[t, 0]
        if m.shape != (H0, W0):
            m = cv2.resize(m, (W0, H0), interpolation=cv2.INTER_LINEAR)
        ys, xs = np.nonzero(m > 0.5)
        if len(xs) == 0:
            continue
        b = Bolge(ys, xs, komsu_payi(p), skor=float(scores[t]))
        b.tespit = True
        onceki = sahip[ys, xs]
        onceki = onceki[onceki >= 0]
        # tek bir daha yüksek skorlu bölgeyle örtüşme oranı (iki komşuyla azar azar örtüşen gerçek diş sayılmaz)
        b.ortusme = float(np.bincount(onceki).max() / len(xs)) if len(onceki) else 0.0
        bos = sahip[ys, xs] < 0
        sahip[ys[bos], xs[bos]] = len(sonuc)
        sonuc.append(b)
    return sonuc


def komsu_payi(p, pay=KOMSU_PAY):
    """Her numaraya, çenedeki komşu numaraların olasılığının 'pay' katı kadar taban verir."""
    q = np.array(p, np.float64)
    for sira in (UST_SIRA, ALT_SIRA):
        for k, c in enumerate(sira):
            for j in (k - 1, k + 1):
                if 0 <= j < len(sira):
                    q[c - 1] = max(q[c - 1], pay * p[sira[j] - 1])
    return q


def _iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    kes = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    birl = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - kes
    return kes / max(birl, 1e-9)


def etiket_haritasi(bolgeler, shape, alan="yeni"):
    """Bölgelerden etiket haritası. alan='yeni' düzeltilmiş, alan='eski' modelin en olası numarası."""
    lbl = np.zeros(shape, np.uint8)
    for b in sorted(bolgeler, key=lambda b: b.skor):  # yüksek skorlu en son boyanır
        c = b.yeni if alan == "yeni" else int(np.argmax(b.p)) + 1
        if c:
            lbl[b.ys, b.xs] = c
    return lbl


def duzelt_ve_boya(bolgeler, shape, bosluk_agirlik=0.0):
    """Numara düzeltmesi + etiket haritası. Boyamadan sonra pikselinin çoğu başka dişlerin altında kalan bölge
    (aynı dişin ikinci tespiti) ayrı diş sayılmaz: çıkarılıp numaralar yeniden dağıtılır. Dönüş: (bölgeler, harita)."""
    duzelt(bolgeler, bosluk_agirlik)
    lbl = etiket_haritasi(bolgeler, shape)
    gizli = [b for b in bolgeler if b.yeni and b.tespit and (lbl[b.ys, b.xs] == b.yeni).mean() < GORUNUR_MIN]
    if gizli:
        kalan = [b for b in bolgeler if b not in gizli]
        for b in gizli:
            b.yeni = None
        duzelt(kalan, bosluk_agirlik)
        lbl = etiket_haritasi(kalan, shape)
    if parcalari_birlestir(bolgeler, shape):
        lbl = etiket_haritasi([b for b in bolgeler if b.yeni], shape)
    return bolgeler, lbl


def parcalari_birlestir(bolgeler, shape):
    """Numara alamayan, başka bir tespitin kopyası olmayan bölge (ör. kırık dişin ikinci kök parçası, iki parça
    halinde bulunmuş azı dişi) hemen yanındaki numaralı dişe eklenir; böylece diş yarım görünmez.
    Yalnızca dikeyde aynı hizada, aralık küçük ve birleşik genişlik tek bir dişe uygunsa. Dönüş: birleşme oldu mu."""
    atanan = [b for b in bolgeler if b.yeni]
    if not atanan:
        return False
    med_g = float(np.median([b.genislik for b in atanan]))
    dolu = np.zeros(shape, bool)
    for a in atanan:
        dolu[a.ys, a.xs] = True
    oldu = False
    for b in bolgeler:
        if b.yeni or not b.tespit or b.ortusme >= ORTUSME_KOPYA:
            continue
        if dolu[b.ys, b.xs].mean() > 1 - PARCA_SERBEST:  # kendi yeri yok: başka dişlerin üstünde, parça değil
            continue
        bx0, bx1, by0, by1 = b.xs.min(), b.xs.max(), b.ys.min(), b.ys.max()
        en_iyi, en_aralik = None, None
        for a in atanan:
            if a.ust != b.ust:
                continue
            ax0, ax1, ay0, ay1 = a.xs.min(), a.xs.max(), a.ys.min(), a.ys.max()
            aralik = max(0, max(ax0, bx0) - min(ax1, bx1))
            dikey = min(ay1, by1) - max(ay0, by0)
            if dikey < 0.3 * min(ay1 - ay0, by1 - by0):
                continue
            if aralik > PARCA_ARALIK * med_g or max(ax1, bx1) - min(ax0, bx0) > PARCA_GENISLIK * med_g:
                continue
            if en_aralik is None or aralik < en_aralik:
                en_iyi, en_aralik = a, aralik
        if en_iyi is not None:
            a = en_iyi
            a.ys, a.xs = np.concatenate([a.ys, b.ys]), np.concatenate([a.xs, b.xs])
            a.cx, a.cy = float(a.xs.mean()), float(a.ys.mean())
            a.genislik, a.alan = float(a.xs.max() - a.xs.min() + 1), len(a.xs)
            b.birlesti = a
            oldu = True
    return oldu
