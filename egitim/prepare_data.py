#!/usr/bin/env python3
"""
Veri setlerini eğitim için tek biçime çevirir.

Çıktı (varsayılan: ./veri):
  veri/teeth/   images/*.png, labels/*.png (0 = arka plan, 1..32 = FDI sırası), splits.json, coco_{train,val,test}.json
  veri/caries/  images/*.png, labels/*.png (0/1), splits.json
  veri/dentex_test/ images/*.png, gt.json      (yalnızca dış test; eğitimde kullanılmaz)
  veri/nnUNet_raw/Dataset501_Teeth, Dataset502_Caries   (nnU-Net v2 biçimi)
  veri/nnUNet_preprocessed/Dataset50x_*/splits_final.json (nnU-Net'in bizim ayrımımızı kullanması için)
  veri/onizleme/*.jpg                                       (dönüşümü gözle kontrol etmek için)

Kullanım:
  python prepare_data.py hitl   --src "Teeth Segmentation JSON"
  python prepare_data.py dc1000 --src DC1000
  python prepare_data.py dentex --src validation_data --json validation_triple.json
  python prepare_data.py nnunet            # teeth/ ve caries/ klasörlerinden nnU-Net veri setlerini üretir
  python prepare_data.py nnunet --sadece curuk   # yalnızca çürük veri setini yeniden üretir

Notlar:
  * Teeth Segmentation (Humans in the Loop) diş numaraları ABD (Universal) sistemindedir: 1 = sağ üst 20'lik diş,
    16 = sol üst 20'lik, 17 = sol alt 20'lik, 32 = sağ alt 20'lik. Bu betik FDI'ya çevirir.
    PNG maskeleri değil JSON etiketleri kullanılır; PNG maskelerdeki piksel değerleri diş numarası değildir.
  * Aynı diş numarası bir görüntüde iki ayrı parça olarak geçiyorsa (süt dişi + alttaki daimi diş) görüntü
    "karışık dişlenme" sayılır ve varsayılan olarak dışarıda bırakılır (--karisik-dahil ile eklenir).
"""
import argparse
import glob
import json
import os
import random
import shutil

import cv2
import numpy as np

FDI_ORDER = [q * 10 + i for q in (1, 2, 3, 4) for i in range(1, 9)]
FDI_TO_CLASS = {f: k + 1 for k, f in enumerate(FDI_ORDER)}
CLASS_TO_FDI = {k + 1: f for k, f in enumerate(FDI_ORDER)}
SEED = 42


def universal_to_fdi(u):
    """ABD (Universal) diş numarası 1..32 -> FDI."""
    u = int(u)
    if 1 <= u <= 8:
        return 10 + (9 - u)
    if 9 <= u <= 16:
        return 20 + (u - 8)
    if 17 <= u <= 24:
        return 30 + (25 - u)
    if 25 <= u <= 32:
        return 40 + (u - 24)
    raise ValueError(f"geçersiz diş numarası: {u}")


def read_gray(path):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 3:
        img = cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2GRAY)
    if img.dtype != np.uint8:
        lo, hi = np.percentile(img, [0.5, 99.5])
        img = np.clip((img - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8)
    return img


def make_splits(ids, fr=(0.8, 0.1, 0.1)):
    ids = sorted(ids)
    rnd = random.Random(SEED)
    rnd.shuffle(ids)
    n = len(ids)
    n_tr, n_va = int(round(n * fr[0])), int(round(n * fr[1]))
    return dict(train=sorted(ids[:n_tr]), val=sorted(ids[n_tr:n_tr + n_va]), test=sorted(ids[n_tr + n_va:]))


def mask_to_polys(m):
    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cnts:
        if cv2.contourArea(c) < 10:
            continue
        c = cv2.approxPolyDP(c, 1.0, True).reshape(-1)
        if len(c) >= 6:
            out.append([float(v) for v in c])
    return out


def preview(img, lbl, path, palette_fdi=True, text=None):
    vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    rng = np.random.default_rng(3)
    cols = rng.integers(60, 255, size=(64, 3))
    over = vis.copy()
    for c in np.unique(lbl):
        if c == 0:
            continue
        over[lbl == c] = cols[c % 64] if palette_fdi else (40, 40, 255)
    vis = cv2.addWeighted(over, 0.45, vis, 0.55, 0)
    if palette_fdi:
        for c in np.unique(lbl):
            if c == 0:
                continue
            ys, xs = np.nonzero(lbl == c)
            fs = max(0.5, img.shape[0] / 1400)
            cv2.putText(vis, str(CLASS_TO_FDI[int(c)]), (int(xs.mean()) - 12, int(ys.mean()) + 8),
                        cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), max(1, int(fs * 2)), cv2.LINE_AA)
    if text:
        cv2.putText(vis, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2, cv2.LINE_AA)
    s = 1400 / vis.shape[1]
    cv2.imwrite(path, cv2.resize(vis, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 82])


# ---------------------------------------------------------------------------- Teeth Segmentation (HITL)
def find_hitl_pairs(src):
    pairs = []
    for jp in sorted(glob.glob(os.path.join(src, "**", "ann", "*.json"), recursive=True)):
        name = os.path.basename(jp)[:-5]  # "9.jpg.json" -> "9.jpg"
        ip = os.path.join(os.path.dirname(os.path.dirname(jp)), "img", name)
        if os.path.exists(ip):
            pairs.append((ip, jp))
    return pairs


def render_hitl(ann, H, W):
    lbl = np.zeros((H, W), np.uint8)
    per_class = {}
    objs = []
    for o in ann.get("objects", []):
        if o.get("geometryType") != "polygon":
            continue
        try:
            fdi = universal_to_fdi(o["classTitle"])
        except (ValueError, KeyError):
            continue
        p = np.array(o["points"]["exterior"], np.int32)
        if len(p) < 3:
            continue
        objs.append((cv2.contourArea(p), fdi, p))
        per_class.setdefault(fdi, []).append(p)
    # büyükler önce, küçükler üstte kalsın (örtüşmelerde)
    for _, fdi, p in sorted(objs, key=lambda x: -x[0]):
        cv2.fillPoly(lbl, [p], FDI_TO_CLASS[fdi])
    # karışık dişlenme: aynı numara birbirinden ayrık iki büyük parça halinde
    split_classes = 0
    for fdi, polys in per_class.items():
        if len(polys) < 2:
            continue
        m = (lbl == FDI_TO_CLASS[fdi]).astype(np.uint8)
        n, _, st, _ = cv2.connectedComponentsWithStats(m, 8)
        areas = sorted(st[1:, cv2.CC_STAT_AREA], reverse=True)
        if len(areas) >= 2 and areas[1] > 0.25 * areas[0]:
            split_classes += 1
    return lbl, split_classes


def cmd_hitl(a):
    out = os.path.join(a.out, "teeth")
    os.makedirs(os.path.join(out, "images"), exist_ok=True)
    os.makedirs(os.path.join(out, "labels"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "onizleme"), exist_ok=True)
    pairs = find_hitl_pairs(a.src)
    if not pairs:
        raise SystemExit("ann/*.json ve img/ klasörleri bulunamadı. --src olarak 'Teeth Segmentation JSON' klasörünü verin.")
    kept, mixed, bad = [], [], []
    class_count = np.zeros(33, int)
    for k, (ip, jp) in enumerate(pairs):
        ann = json.load(open(jp, encoding="utf-8"))
        img = read_gray(ip)
        if img is None:
            bad.append(ip)
            continue
        H, W = img.shape
        h2, w2 = ann["size"]["height"], ann["size"]["width"]
        if (h2, w2) != (H, W):
            bad.append(ip)
            continue
        lbl, split_classes = render_hitl(ann, H, W)
        cid = "hitl_" + os.path.splitext(os.path.basename(ip))[0]
        if lbl.max() == 0:
            bad.append(ip)
            continue
        if split_classes >= 3 and not a.karisik_dahil:
            mixed.append(cid)
            if len(mixed) <= 2:
                preview(img, lbl, os.path.join(a.out, "onizleme", f"{cid}_karisik_DISARIDA.jpg"), text="karisik dislenme: disarida")
            continue
        cv2.imwrite(os.path.join(out, "images", cid + ".png"), img)
        cv2.imwrite(os.path.join(out, "labels", cid + ".png"), lbl)
        for c in np.unique(lbl):
            class_count[c] += 1
        kept.append(cid)
        if len(kept) <= 4:
            preview(img, lbl, os.path.join(a.out, "onizleme", f"{cid}.jpg"))
        if (k + 1) % 50 == 0:
            print(f"{k + 1}/{len(pairs)}")
    splits = make_splits(kept)
    json.dump(splits, open(os.path.join(out, "splits.json"), "w"), indent=1)
    write_coco(out, splits)
    stats = dict(kaynak="Teeth Segmentation (Humans in the Loop)", toplam=len(pairs), kullanilan=len(kept),
                 karisik_dislenme_disarida=len(mixed), okunamayan=len(bad),
                 bolum={k: len(v) for k, v in splits.items()},
                 dis_basina_goruntu={str(CLASS_TO_FDI[c]): int(class_count[c]) for c in range(1, 33)})
    json.dump(stats, open(os.path.join(out, "ozet.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in stats.items() if k != "dis_basina_goruntu"}, ensure_ascii=False, indent=1))


def write_coco(out, splits):
    cats = [dict(id=c, name=str(CLASS_TO_FDI[c]), supercategory="tooth") for c in range(1, 33)]
    for sp, ids in splits.items():
        images, anns = [], []
        aid = 1
        for i, cid in enumerate(ids, 1):
            lbl = cv2.imread(os.path.join(out, "labels", cid + ".png"), 0)
            H, W = lbl.shape
            images.append(dict(id=i, file_name=f"images/{cid}.png", height=H, width=W))
            for c in np.unique(lbl):
                if c == 0:
                    continue
                m = lbl == c
                polys = mask_to_polys(m)
                if not polys:
                    continue
                ys, xs = np.nonzero(m)
                anns.append(dict(id=aid, image_id=i, category_id=int(c), segmentation=polys, iscrowd=0,
                                 area=float(m.sum()),
                                 bbox=[float(xs.min()), float(ys.min()), float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)]))
                aid += 1
        json.dump(dict(images=images, annotations=anns, categories=cats), open(os.path.join(out, f"coco_{sp}.json"), "w"))


# ---------------------------------------------------------------------------- DC1000 (çürük)
def cmd_dc1000(a):
    out = os.path.join(a.out, "caries")
    if os.path.isdir(out):
        shutil.rmtree(out)  # önceki dönüşümden kalanları temizle
    os.makedirs(os.path.join(out, "images"), exist_ok=True)
    os.makedirs(os.path.join(out, "labels"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "onizleme"), exist_ok=True)
    pairs = []

    def add_pairs(img_dir, lbl_dir, given):
        for ip in sorted(glob.glob(os.path.join(img_dir, "*"))):
            lp = os.path.join(lbl_dir, os.path.basename(ip))
            if not os.path.exists(lp):
                lp = os.path.splitext(lp)[0] + ".png"
            if os.path.exists(lp):
                pairs.append((ip, lp, given))

    org_tr = glob.glob(os.path.join(a.src, "**", "org_train_dataset"), recursive=True)
    org_te = glob.glob(os.path.join(a.src, "**", "org_test_dataset"), recursive=True)
    if org_tr or org_te:
        # Resmî DC1000 dağıtımı: org_train_dataset (images + labels_clean), org_test_dataset (images + labels).
        # Yanındaki 'train' klasörü (2389 görüntü) bu görüntülerden türetilmiş (artırılmış/kırpılmış) veridir;
        # aynı hastaların kopyalarını içerebileceği için val/test sızıntısını önlemek amacıyla kullanılmaz.
        for d, given in [(x, "train") for x in org_tr] + [(x, "test") for x in org_te]:
            lbl = next((os.path.join(d, n) for n in ("labels_clean", "labels") if os.path.isdir(os.path.join(d, n))), None)
            if lbl and os.path.isdir(os.path.join(d, "images")):
                add_pairs(os.path.join(d, "images"), lbl, given)
        print("Resmî DC1000 klasörleri kullanıldı (org_train_dataset / org_test_dataset); türetilmiş 'train' klasörü atlandı.")
    else:
        img_dir_name, lbl_dir_name = ("images_cut", "labels_cut") if a.kirpilmis else ("images", "labels")
        for d in sorted(glob.glob(os.path.join(a.src, "**", img_dir_name), recursive=True)):
            ld = os.path.join(os.path.dirname(d), lbl_dir_name)
            if not os.path.isdir(ld):
                continue
            name = os.path.basename(os.path.dirname(d)).lower()
            given = "test" if "test" in name else ("train" if "train" in name else None)
            add_pairs(d, ld, given)
    if not pairs:
        raise SystemExit("Görüntü ve etiket klasörleri bulunamadı (images + labels).")
    ids, given_split = [], {}
    pos = 0
    for k, (ip, lp, given) in enumerate(pairs):
        img = read_gray(ip)
        lab = cv2.imread(lp, 0)
        if img is None or lab is None or img.shape != lab.shape:
            continue
        lab = (lab > 127).astype(np.uint8)
        cid = "dc_" + (given or "x") + "_" + os.path.splitext(os.path.basename(ip))[0]
        cv2.imwrite(os.path.join(out, "images", cid + ".png"), img)
        cv2.imwrite(os.path.join(out, "labels", cid + ".png"), lab)
        ids.append(cid)
        given_split[cid] = given
        pos += int(lab.any())
        if len(ids) <= 3:
            preview(img, lab, os.path.join(a.out, "onizleme", f"{cid}.jpg"), palette_fdi=False)
    has_train = any(g == "train" for g in given_split.values())
    if has_train:
        test = [i for i in ids if given_split[i] == "test"]
        rest = make_splits([i for i in ids if given_split[i] != "test"], (0.9, 0.1, 0.0))
        splits = dict(train=rest["train"], val=rest["val"], test=sorted(test))
    else:
        splits = make_splits(ids)
    json.dump(splits, open(os.path.join(out, "splits.json"), "w"), indent=1)
    stats = dict(kaynak="DC1000 (MLUA)", goruntu=len(ids), curuklu_goruntu=pos, bolum={k: len(v) for k, v in splits.items()},
                 not_="Bölümler veri setinin kendi train/test ayrımından alındı." if has_train else
                      "Veri setinde train klasörü yok; rastgele %80/%10/%10 ayrıldı.")
    json.dump(stats, open(os.path.join(out, "ozet.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(stats, ensure_ascii=False, indent=1))


# ---------------------------------------------------------------------------- DENTEX (dış test)
DENTEX_DX = {0: "gomulu", 1: "curuk", 2: "periapikal_lezyon", 3: "derin_curuk"}


def cmd_dentex(a):
    out = os.path.join(a.out, "dentex_test")
    os.makedirs(os.path.join(out, "images"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "onizleme"), exist_ok=True)
    d = json.load(open(a.json, encoding="utf-8"))
    files = {os.path.basename(p): p for p in glob.glob(os.path.join(a.src, "**", "*.png"), recursive=True)
             if ".ipynb_checkpoints" not in p}
    by_img = {}
    for an in d["annotations"]:
        by_img.setdefault(an["image_id"], []).append(an)
    gt = []
    for im in d["images"]:
        p = files.get(im["file_name"])
        if p is None:
            print("bulunamadı:", im["file_name"])
            continue
        img = read_gray(p)
        cid = "dentex_" + os.path.splitext(im["file_name"])[0]
        cv2.imwrite(os.path.join(out, "images", cid + ".png"), img)
        teeth = {}
        for an in by_img.get(im["id"], []):
            fdi = (an["category_id_1"] + 1) * 10 + an["category_id_2"] + 1
            t = teeth.setdefault(fdi, dict(fdi=fdi, tanilar=[], polygon=an["segmentation"][0]))
            dx = DENTEX_DX[an["category_id_3"]]
            if dx not in t["tanilar"]:
                t["tanilar"].append(dx)
        gt.append(dict(id=cid, file=f"images/{cid}.png", width=img.shape[1], height=img.shape[0],
                       teeth=sorted(teeth.values(), key=lambda t: t["fdi"])))
        if len(gt) <= 2:
            lbl = np.zeros(img.shape, np.uint8)
            for t in teeth.values():
                cv2.fillPoly(lbl, [np.array(t["polygon"]).reshape(-1, 2).astype(np.int32)], FDI_TO_CLASS[t["fdi"]])
            preview(img, lbl, os.path.join(a.out, "onizleme", f"{cid}.jpg"), text="DENTEX: yalnizca bulgulu disler etiketli")
    json.dump(dict(not_="Yalnızca bulgusu olan dişler etiketlidir (gömülü, çürük, derin çürük, periapikal lezyon). "
                        "Etiketsiz dişler için 'sağlıklı' varsayımı yapılamaz.", goruntuler=gt),
              open(os.path.join(out, "gt.json"), "w"), ensure_ascii=False, indent=1)
    n_t = sum(len(g["teeth"]) for g in gt)
    cnt = {}
    for g in gt:
        for t in g["teeth"]:
            for dx in t["tanilar"]:
                cnt[dx] = cnt.get(dx, 0) + 1
    print(json.dumps(dict(goruntu=len(gt), etiketli_dis=n_t, tani_sayilari=cnt), ensure_ascii=False, indent=1))


# ---------------------------------------------------------------------------- nnU-Net
def export_nnunet(src_dir, raw_root, pre_root, ds_name, labels):
    ds = os.path.join(raw_root, ds_name)
    if os.path.isdir(ds):
        shutil.rmtree(ds)  # eski dosyalar karışmasın
    for sub in ("imagesTr", "labelsTr", "imagesTs", "labelsTs"):
        os.makedirs(os.path.join(ds, sub), exist_ok=True)
    splits = json.load(open(os.path.join(src_dir, "splits.json")))
    for sp in ("train", "val", "test"):
        im_sub, lb_sub = ("imagesTs", "labelsTs") if sp == "test" else ("imagesTr", "labelsTr")
        for cid in splits[sp]:
            shutil.copy(os.path.join(src_dir, "images", cid + ".png"), os.path.join(ds, im_sub, cid + "_0000.png"))
            shutil.copy(os.path.join(src_dir, "labels", cid + ".png"), os.path.join(ds, lb_sub, cid + ".png"))
    json.dump(dict(channel_names={"0": "Xray"}, labels=labels, numTraining=len(splits["train"]) + len(splits["val"]),
                   file_ending=".png"), open(os.path.join(ds, "dataset.json"), "w"), indent=1)
    # nnU-Net'in 5 katlı rastgele ayrımı yerine bizim ayrımımız (tek kat: fold 0)
    os.makedirs(os.path.join(pre_root, ds_name), exist_ok=True)
    json.dump([dict(train=splits["train"], val=splits["val"])],
              open(os.path.join(pre_root, ds_name, "splits_final.json"), "w"), indent=1)
    print(f"{ds_name}: {len(splits['train'])} train, {len(splits['val'])} val, {len(splits['test'])} test")


def cmd_nnunet(a):
    raw, pre = os.path.join(a.out, "nnUNet_raw"), os.path.join(a.out, "nnUNet_preprocessed")
    if os.path.isdir(os.path.join(a.out, "teeth")) and a.sadece in (None, "dis"):
        labels = {"background": 0}
        labels.update({f"dis_{f}": k + 1 for k, f in enumerate(FDI_ORDER)})
        export_nnunet(os.path.join(a.out, "teeth"), raw, pre, "Dataset501_Teeth", labels)
    if os.path.isdir(os.path.join(a.out, "caries")) and a.sadece in (None, "curuk"):
        export_nnunet(os.path.join(a.out, "caries"), raw, pre, "Dataset502_Caries", {"background": 0, "curuk": 1})


def main():
    ap = argparse.ArgumentParser(description="Pano-KDS veri hazırlama")
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("hitl", help="Teeth Segmentation (Humans in the Loop) JSON")
    h.add_argument("--src", required=True)
    h.add_argument("--karisik-dahil", action="store_true", help="karışık dişlenme görüntülerini de al")
    c = sub.add_parser("dc1000", help="DC1000 çürük maskeleri")
    c.add_argument("--src", required=True)
    c.add_argument("--kirpilmis", action="store_true", help="images_cut / labels_cut kullan (1536x768)")
    d = sub.add_parser("dentex", help="DENTEX doğrulama verisi (dış test)")
    d.add_argument("--src", required=True)
    d.add_argument("--json", required=True)
    n = sub.add_parser("nnunet", help="nnU-Net veri setlerini üret")
    n.add_argument("--sadece", choices=["dis", "curuk"], default=None, help="yalnızca bu veri setini yeniden üret")
    for p in (h, c, d, sub.choices["nnunet"]):
        p.add_argument("--out", default="veri")
    a = ap.parse_args()
    dict(hitl=cmd_hitl, dc1000=cmd_dc1000, dentex=cmd_dentex, nnunet=cmd_nnunet)[a.cmd](a)


if __name__ == "__main__":
    main()
