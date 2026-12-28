#!/usr/bin/env python3
"""
Geometrik kemik kaybı ölçümü (klasik görüntü işleme).

Girdi : röntgen görüntüsü + diş maskesi (0 = arka plan, 1..32 = FDI sınıfı).
        Maske gerçek etiket (GT) ya da sizin segmentasyon modelinizin çıktısı olabilir.
Çıktı : her diş için CEJ, kret ve apeks noktaları, kemik kaybı yüzdesi ve evre.

Adımlar (her diş için):
  1. Diş ekseni  : maske piksellerine PCA; kök yönü FDI'dan (üst çene yukarı, alt çene aşağı).
  2. Apeks       : her tarafta, eksen boyunca kök yönündeki en uç piksel.
  3. CEJ         : dişin kenarının hemen içindeki şeritte yoğunluk profili; minenin bittiği
                   yerdeki en sert düşüş.
  4. Kret        : dişin kenarının hemen dışındaki şeritte yoğunluk profili; yumuşak dokudan
                   (koyu) kemiğe (parlak) geçişin ilk noktası (eşik: profilin alt ve üst
                   seviyelerinin ortası).
  5. Yüzde       : rbl = (CEJ->kret)/(CEJ->apeks); 2 mm düzeltmeli rbl_stage ile evre.

Kullanım:
  # sentetik veri setinde değerlendirme (GT diş maskeleriyle)
  python measure_bone_loss.py eval --data SynPano-BL --split test
  # tek görüntü
  python measure_bone_loss.py run --image x.png --teeth x_teeth.png --out x_overlay.png
"""
import argparse
import json
import os

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates

FDI_ORDER = [q * 10 + i for q in (1, 2, 3, 4) for i in range(1, 9)]
CLASS_TO_FDI = {k + 1: f for k, f in enumerate(FDI_ORDER)}
# Ortalama kök uzunlukları (mm) - ölçek bilinmediğinde px/mm tahmini için
ROOT_MM = {1: 13.0, 2: 13.0, 3: 17.0, 4: 14.0, 5: 14.0, 6: 13.0, 7: 12.5, 8: 11.0}
ROOT_MM_LOW = {1: 12.5, 2: 14.0, 3: 16.0, 4: 14.0, 5: 14.5, 6: 14.0, 7: 13.0, 8: 11.0}
PHYSIO_MM = 2.0
CEJ_OFFSET_FRAC = 0.06  # CEJ düzeltmesi (diş boyunun oranı); SynPano-BL train setinde --calibrate ile bulundu
# Gerçek röntgen için güvenilirlik kuralları: ölçümü güvenilmez olan diş/taraf evrelemeye katılmaz
EGIM_MAKS_DERECE = 35.0   # dikeyden bu kadar fazla eğik diş (gömülü/yatık) ölçülmez
KONTRAST_MIN = 12.0       # kret çevresinde yumuşak doku-kemik farkı (gri düzey) bundan azsa kret güvenilmez
KOK_ORAN_MIN = 0.55       # kök boyu beklenenin bu oranından kısaysa maske kökü kapsamıyor demektir
KOK_ARALIK = (0.7, 1.35)  # mine-sement sınırı, kök ucundan beklenen kök boyunun bu katları arasında aranır
HASTA_EVRE_MIN_DIS = 2    # hasta evresi: en az bu kadar dişte görülen en ileri evre (tek dişteki hata belirlemesin)
HASTA_EVRE_ORAN = 0.25    # ... ve ölçülen dişlerin en az bu oranında (yaygın bulgu; tek tük ölçüm hatası sayılmaz)
# Komşu dişler arasındaki kemik (dişler arası septum) iki dişin de yanındadır: bir taraftan ölçülen derinliği
# komşu dişin aynı septuma bakan tarafı doğrulamalı. İkisinden küçüğü alınır (tek taraftaki hata kaybı şişirmesin).
UST_SIRA_FDI = [18, 17, 16, 15, 14, 13, 12, 11, 21, 22, 23, 24, 25, 26, 27, 28]   # görüntüde soldan sağa
ALT_SIRA_FDI = [48, 47, 46, 45, 44, 43, 42, 41, 31, 32, 33, 34, 35, 36, 37, 38]


def stage_from_rbl(r):
    if r <= 0.0:
        return 0
    if r < 15:
        return 1
    if r <= 33:
        return 2
    return 3


def _sample(img, pts):
    """pts: (..., 2) [x, y] -> bilinear yoğunluk"""
    return map_coordinates(img, [pts[..., 1], pts[..., 0]], order=1, mode="nearest")


def measure_tooth(img, lbl, cls, cej_offset=CEJ_OFFSET_FRAC, neden=None, kurallar=True, px_per_mm=None):
    """neden: verilirse ölçülemeyen diş/taraf için kısa açıklama yazılır (sözlük).
    kurallar=False: güvenilirlik kuralları kapalı (ilk sürümün davranışı; karşılaştırma için)."""
    neden = {} if neden is None else neden
    fdi = CLASS_TO_FDI[cls]
    if kurallar and fdi % 10 == 8:  # 20'lik dişler: çoğu gömülü/yarı sürmüş; kemik seviyesi evrelemede kullanılmaz
        neden[fdi] = "20'lik diş"
        return None
    ys, xs = np.nonzero(lbl == cls)
    if len(xs) < 80:
        neden[fdi] = "maske çok küçük"
        return None
    pts = np.stack([xs, ys], 1).astype(np.float64)
    c = pts.mean(0)
    w, V = np.linalg.eigh(np.cov((pts - c).T))
    a = V[:, 1]
    if kurallar and np.degrees(np.arccos(min(1.0, abs(a[1])))) > EGIM_MAKS_DERECE:
        neden[fdi] = "diş çok eğik (gömülü/yatık olabilir)"
        return None
    upper = fdi < 30
    if (a[1] > 0) == upper:  # a apikal yönü göstersin
        a = -a
    l = np.array([-a[1], a[0]])
    if l[0] < 0:
        l = -l
    rel = pts - c
    v = rel @ a
    u = rel @ l
    vi = np.round(v).astype(int)
    v0, v1 = vi.min(), vi.max()
    n = v1 - v0 + 1
    umin = np.full(n, np.inf)
    umax = np.full(n, -np.inf)
    np.minimum.at(umin, vi - v0, u)
    np.maximum.at(umax, vi - v0, u)
    valid = np.isfinite(umin)
    vv = np.arange(v0, v1 + 1, dtype=np.float64)
    # boş satırları doldur, kenarları yumuşat
    umin = np.interp(vv, vv[valid], umin[valid])
    umax = np.interp(vv, vv[valid], umax[valid])
    umin = gaussian_filter1d(umin, 1.5)
    umax = gaussian_filter1d(umax, 1.5)
    mid = 0.5 * (umin + umax)
    length = v1 - v0
    res = dict(fdi=fdi, kp={}, rbl={}, d_px={}, L_px={}, length_px=float(length), olculemeyen={})
    for s, uedge in ((1, umax), (-1, umin)):
        name = "mesial" if (s == 1) == (fdi // 10 in (1, 4)) else "distal"
        # apeks: bu taraftaki piksellerden en apikal olanı
        side_pix = s * (u - mid[vi - v0]) >= -0.5
        j = np.argmax(np.where(side_pix, v, -np.inf))
        v_apex = v[j]
        apex = c + a * v[j] + l * u[j]
        # kenar noktaları
        E = c[None, :] + a[None, :] * vv[:, None] + l[None, :] * uedge[:, None]
        d_in = np.array([1.5, 2.5, 3.5, 4.5])
        P_in = E[:, None, :] - s * l[None, None, :] * d_in[None, :, None]
        I_in = _sample(img, P_in).mean(1)
        d_out = np.arange(4.0, 10.0)
        P_out = E[:, None, :] + s * l[None, None, :] * d_out[None, :, None]
        I_out_all = _sample(img, P_out)
        px = np.clip(np.round(P_out[..., 0]).astype(int), 0, lbl.shape[1] - 1)
        py = np.clip(np.round(P_out[..., 1]).astype(int), 0, lbl.shape[0] - 1)
        free = lbl[py, px] == 0
        cnt = free.sum(1)
        I_out = np.where(cnt > 0, (I_out_all * free).sum(1) / np.maximum(cnt, 1), np.nan)
        ok = np.isfinite(I_out)
        if ok.sum() < 5:
            res["olculemeyen"][name] = "dişin yanında ölçülecek alan yok"
            continue
        I_out = np.interp(vv, vv[ok], I_out[ok])

        # CEJ: kuron bölgesinde iç şeritteki en sert düşüş
        I_in_s = gaussian_filter1d(I_in, 2.0)
        g = np.gradient(I_in_s)
        lo_i = int(0.12 * length)
        hi_i = int(0.62 * length)
        if kurallar and px_per_mm:
            # Ölçek biliniyorsa mine-sement sınırı kök ucundan anatomik kök boyu kadar yukarıda aranır. Maske
            # kuronun ötesine taşınca (karşı çenedeki dişler, ark arası boşluk) diş boyuna göre aralık kayıyordu.
            R = (ROOT_MM if fdi < 30 else ROOT_MM_LOW)[fdi % 10] * px_per_mm
            a_lo = int(round(v_apex - KOK_ARALIK[1] * R - v0))
            a_hi = int(round(v_apex - KOK_ARALIK[0] * R - v0))
            a_lo, a_hi = max(a_lo, int(0.05 * length)), min(a_hi, int(0.8 * length))
            if a_hi - a_lo >= 4:
                lo_i, hi_i = a_lo, a_hi
        k_cej = lo_i + int(np.argmin(g[lo_i:hi_i]))
        v_cej = vv[k_cej] + cej_offset * length

        # kret: dış şeritte koyu -> parlak geçiş
        I_out_s = gaussian_filter1d(I_out, 2.0)
        k_ap = int(np.clip(np.round(v_apex - v0), 0, n - 1))
        k_c = int(np.clip(np.round(v_cej - v0), 0, n - 1))
        seg = I_out_s[max(0, k_c - 5): k_ap + 1]
        if len(seg) < 8:
            res["olculemeyen"][name] = "kök çok kısa"
            continue
        rng_ = I_out_s[max(0, k_c - int(0.2 * length)): k_ap + 1]
        low, high = np.percentile(rng_, 10), np.percentile(rng_, 90)
        if kurallar and high - low < KONTRAST_MIN:  # yumuşak doku ile kemik ayırt edilemiyor: kret konumu tahmin olur
            res["olculemeyen"][name] = "kret ayırt edilemedi (düşük kontrast)"
            continue
        thr = 0.5 * (low + high)
        above = I_out_s >= thr
        k_cr = None
        for k in range(max(0, k_c - 3), k_ap - 3):
            if above[k:k + 5].all():
                k_cr = k
                break
        if k_cr is None:  # kret bulunamadı: ilk sürümde kök ucu sayılıyordu (%100 kayıp); artık ölçülmüyor
            if kurallar:
                res["olculemeyen"][name] = "kret bulunamadı"
                continue
            k_cr = k_ap
        v_crest = max(vv[k_cr], v_cej)

        u_c = np.interp(v_cej, vv, uedge)
        u_r = np.interp(v_crest, vv, uedge)
        res.setdefault("_geo", {})[name] = (c, a, l, vv, uedge, v_cej)
        res["kp"]["cej_" + name] = (c + a * v_cej + l * u_c).tolist()
        res["kp"]["crest_" + name] = (c + a * v_crest + l * u_r).tolist()
        res["kp"]["apex_" + name] = apex.tolist()
        res["d_px"][name] = float(v_crest - v_cej)
        res["L_px"][name] = float(max(v_apex - v_cej, 1.0))
        res["rbl"][name] = 100.0 * res["d_px"][name] / res["L_px"][name]
    if not res["rbl"]:
        neden[fdi] = "; ".join(sorted(set(res["olculemeyen"].values()))) or "ölçülemedi"
        return None
    return res


def estimate_px_per_mm(results):
    vals = []
    for r in results:
        fdi = r["fdi"]
        table = ROOT_MM if fdi < 30 else ROOT_MM_LOW
        vals.append(np.mean(list(r["L_px"].values())) / table[fdi % 10])
    return float(np.median(vals))


def _sag_sol(fdi):
    """Dişin görüntüdeki sağ ve sol tarafının adı (hastanın sağ yarısında sağ taraf mezialdir)."""
    return ("mesial", "distal") if fdi // 10 in (1, 4) else ("distal", "mesial")


def komsu_eslestir(results, px_per_mm):
    """Dişler arası septumun iki yanındaki ölçümlerden küçüğünü ikisine de yazar; kret noktası da kaydırılır."""
    by = {r["fdi"]: r for r in results}
    for sira in (UST_SIRA_FDI, ALT_SIRA_FDI):
        for fa, fb in zip(sira, sira[1:]):
            ra, rb = by.get(fa), by.get(fb)
            if ra is None or rb is None:
                continue
            sa, sb = _sag_sol(fa)[0], _sag_sol(fb)[1]
            if sa not in ra["d_px"] or sb not in rb["d_px"]:
                continue
            d = min(ra["d_px"][sa], rb["d_px"][sb])
            for r, sd in ((ra, sa), (rb, sb)):
                if r["d_px"][sd] > d:
                    r["d_px"][sd] = d
                    r["rbl"][sd] = 100.0 * d / r["L_px"][sd]
                    geo = r.get("_geo", {}).get(sd)
                    if geo:
                        c, a, l, vv, uedge, v_cej = geo
                        v = v_cej + d
                        r["kp"]["crest_" + sd] = (c + a * v + l * np.interp(v, vv, uedge)).tolist()
                r.setdefault("eslesen", []).append(sd)


def finalize(results, px_per_mm, neden=None, kok_kontrol=True):
    neden = {} if neden is None else neden
    out = []
    if kok_kontrol:
        komsu_eslestir(results, px_per_mm)
    for r in results:
        r.pop("_geo", None)
        fdi = r["fdi"]
        beklenen = (ROOT_MM if fdi < 30 else ROOT_MM_LOW)[fdi % 10]
        L_mm = np.mean(list(r["L_px"].values())) / px_per_mm
        if kok_kontrol and L_mm < KOK_ORAN_MIN * beklenen:  # maske kökün tamamını kapsamıyor: oran şişer
            neden[fdi] = "kök maskesi eksik"
            continue
        r["rbl_stage"] = {}
        for side in r["rbl"]:
            d_mm = r["d_px"][side] / px_per_mm
            L_mm = r["L_px"][side] / px_per_mm
            r["rbl_stage"][side] = 100.0 * max(0.0, d_mm - PHYSIO_MM) / max(L_mm - PHYSIO_MM, 1.0)
        r["rbl_max"] = max(r["rbl"].values())
        r["rbl_stage_max"] = max(r["rbl_stage"].values())
        r["stage"] = stage_from_rbl(r["rbl_stage_max"])
        out.append(r)
    return out


def hasta_evresi(evreler, min_dis=HASTA_EVRE_MIN_DIS, oran=HASTA_EVRE_ORAN):
    """Ölçülen dişlerin en az %25'inde (ve en az iki dişte) görülen en ileri evre. Gerçek röntgenlerde tek tek
    dişlerde ölçüm hatası kaçınılmaz; en kötü dişe göre evrelemek neredeyse her hastayı Evre III yapıyordu."""
    if not evreler:
        return None
    k = min(len(evreler), max(min_dis, int(np.ceil(oran * len(evreler)))))
    return sorted(evreler, reverse=True)[k - 1]


def measure_image(img_u8, teeth_lbl, px_per_mm=None, cej_offset=CEJ_OFFSET_FRAC, neden=None, kurallar=True):
    """neden: verilirse ölçülemeyen dişler {fdi: açıklama} olarak doldurulur.
    kurallar=False: ilk sürümün davranışı (güvenilirlik kuralları kapalı)."""
    neden = {} if neden is None else neden
    img = img_u8.astype(np.float32)
    results = []
    for cls in np.unique(teeth_lbl):
        if cls == 0:
            continue
        r = measure_tooth(img, teeth_lbl, int(cls), cej_offset, neden, kurallar)
        if r is not None:
            results.append(r)
    if not results:
        return [], px_per_mm
    scale = px_per_mm if px_per_mm else estimate_px_per_mm(results)
    if kurallar:  # ikinci geçiş: ölçek bilindiği için mine-sement sınırı anatomik aralıkta aranır
        neden.clear()
        results = []
        for cls in np.unique(teeth_lbl):
            if cls == 0:
                continue
            r = measure_tooth(img, teeth_lbl, int(cls), cej_offset, neden, kurallar, scale)
            if r is not None:
                results.append(r)
        if not px_per_mm and results:
            scale = estimate_px_per_mm(results)
    return finalize(results, scale, neden, kurallar), scale


STAGE_COLORS = {0: (80, 200, 80), 1: (60, 220, 230), 2: (40, 150, 250), 3: (60, 60, 240)}


def draw(img_u8, teeth_lbl, results):
    vis = cv2.cvtColor(img_u8, cv2.COLOR_GRAY2BGR)
    for r in results:
        cls = FDI_ORDER.index(r["fdi"]) + 1
        m = (teeth_lbl == cls).astype(np.uint8)
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        col = STAGE_COLORS[r["stage"]]
        cv2.drawContours(vis, cnts, -1, col, 1, cv2.LINE_AA)
        for side in r["rbl"]:
            p = {k: tuple(int(round(x)) for x in r["kp"][k + "_" + side]) for k in ("cej", "crest", "apex")}
            cv2.line(vis, p["cej"], p["crest"], (0, 0, 255), 2, cv2.LINE_AA)
            cv2.circle(vis, p["cej"], 3, (0, 255, 0), -1, cv2.LINE_AA)
            cv2.circle(vis, p["crest"], 3, (0, 0, 255), -1, cv2.LINE_AA)
            cv2.circle(vis, p["apex"], 3, (255, 120, 0), -1, cv2.LINE_AA)
        x, y, w, h = cv2.boundingRect(m)
        ty = y - 4 if r["fdi"] < 30 else y + h + 12
        cv2.putText(vis, f"{r['fdi']}:{r['rbl_stage_max']:.0f}%", (x, ty), cv2.FONT_HERSHEY_SIMPLEX,
                    0.33, col, 1, cv2.LINE_AA)
    return vis


# ----------------------------------------------------------------------------
def evaluate(data, split, use_gt_scale=True, cej_offset=CEJ_OFFSET_FRAC, limit=None, quiet=False):
    from sklearn.metrics import cohen_kappa_score, confusion_matrix
    d = json.load(open(os.path.join(data, "annotations", f"{split}.json")))
    kps = d["categories"][0]["keypoints"]
    by_img = {}
    for an in d["annotations"]:
        by_img.setdefault(an["image_id"], []).append(an)
    err = {k: [] for k in ("rbl", "rbl_stage", "cej_mm", "crest_mm", "apex_mm", "cej_signed_frac")}
    y_true, y_pred = [], []
    images = d["images"][:limit] if limit else d["images"]
    n_missing = 0
    for im in images:
        img = cv2.imread(os.path.join(data, "images", split, im["file_name"]), 0)
        tl = cv2.imread(os.path.join(data, "labels", "teeth", split, im["file_name"]), 0)
        res, scale = measure_image(img, tl, im["px_per_mm"] if use_gt_scale else None, cej_offset)
        pred = {r["fdi"]: r for r in res}
        for an in by_img.get(im["id"], []):
            r = pred.get(an["fdi"])
            if r is None:
                n_missing += 1
                continue
            gt = dict(zip(kps, np.array(an["keypoints"]).reshape(-1, 3)[:, :2]))
            at = an["attributes"]
            for side in r["rbl"]:
                err["rbl"].append(abs(r["rbl"][side] - at["rbl_" + side]))
                err["rbl_stage"].append(abs(r["rbl_stage"][side] - at["rbl_stage_" + side]))
                for k in ("cej", "crest", "apex"):
                    e = np.linalg.norm(np.array(r["kp"][k + "_" + side]) - gt[k + "_" + side])
                    err[k + "_mm"].append(e / im["px_per_mm"])
                ax = gt["apex_" + side] - gt["cej_" + side]
                ax /= np.linalg.norm(ax)
                err["cej_signed_frac"].append(
                    float(np.dot(np.array(r["kp"]["cej_" + side]) - gt["cej_" + side], ax)) / r["length_px"])
            y_true.append(at["stage"])
            y_pred.append(r["stage"])
    out = {k: dict(mean=float(np.mean(v)), median=float(np.median(v))) for k, v in err.items()}
    out["stage_accuracy"] = float(np.mean(np.array(y_true) == np.array(y_pred)))
    out["stage_kappa_quadratic"] = float(cohen_kappa_score(y_true, y_pred, weights="quadratic"))
    out["confusion_matrix(rows=GT 0..3, cols=pred)"] = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3]).tolist()
    out["n_teeth"] = len(y_true)
    out["n_teeth_not_measured"] = n_missing
    out["scale"] = "GT px/mm" if use_gt_scale else "kok uzunlugundan tahmin"
    if not quiet:
        print(json.dumps(out, indent=2, ensure_ascii=False))
    return out


def main():
    ap = argparse.ArgumentParser(description="Geometrik kemik kaybı ölçümü")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval")
    e.add_argument("--data", required=True)
    e.add_argument("--split", default="test")
    e.add_argument("--estimate-scale", action="store_true", help="px/mm'yi kök uzunluklarından tahmin et")
    e.add_argument("--cej-offset", type=float, default=CEJ_OFFSET_FRAC)
    e.add_argument("--calibrate", action="store_true",
                   help="train setinde CEJ sapmasını ölçüp düzeltme değeri önerir")
    e.add_argument("--save", default=None, help="metrikleri JSON olarak kaydet")
    r = sub.add_parser("run")
    r.add_argument("--image", required=True)
    r.add_argument("--teeth", required=True, help="diş maskesi (0..32)")
    r.add_argument("--px-per-mm", type=float, default=None)
    r.add_argument("--cej-offset", type=float, default=CEJ_OFFSET_FRAC)
    r.add_argument("--out", default="overlay.png")
    r.add_argument("--json", default=None)
    a = ap.parse_args()

    if a.cmd == "eval":
        if a.calibrate:
            m = evaluate(a.data, "train", True, 0.0, limit=40, quiet=True)
            print(f"train CEJ sapması (median, diş boyu oranı): {m['cej_signed_frac']['median']:.4f} "
                  f"-> önerilen --cej-offset {-m['cej_signed_frac']['median']:.4f}")
            return
        out = evaluate(a.data, a.split, not a.estimate_scale, a.cej_offset)
        if a.save:
            json.dump(out, open(a.save, "w"), indent=2, ensure_ascii=False)
    else:
        img = cv2.imread(a.image, 0)
        tl = cv2.imread(a.teeth, 0)
        res, scale = measure_image(img, tl, a.px_per_mm, a.cej_offset)
        cv2.imwrite(a.out, draw(img, tl, res))
        print(f"{len(res)} diş ölçüldü, px/mm = {scale:.2f}")
        for x in sorted(res, key=lambda t: t["fdi"]):
            print(f"  {x['fdi']}: kayıp %{x['rbl_stage_max']:.1f} (ham %{x['rbl_max']:.1f}) evre {x['stage']}")
        if a.json:
            json.dump(res, open(a.json, "w"), indent=2)


if __name__ == "__main__":
    main()
