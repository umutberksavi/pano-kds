"""
Swin-Unet ile segmentasyon (Cao ve ark., 2021): Swin Transformer kodlayıcı + simetrik Swin çözücü,
atlama bağlantıları. Kodlayıcı ve çözücü, ImageNet'te eğitilmiş Swin-T ağırlıklarıyla başlatılır.

  python train_swinunet.py dis --deneme     # önce bunu çalıştırın: 2-3 dakikalık kurulum denemesi
  python train_swinunet.py dis              # diş + FDI (33 sınıf), ~2-3 saat
  python train_swinunet.py curuk --deneme
  python train_swinunet.py curuk            # çürük (2 sınıf), ~2-3 saat
  python train_swinunet.py dis --sadece-onnx

Seçenekler: --epoch N  --batch N  --lr 1e-4  --isci 2  --sifirdan  --test -1
(Varsayılanlar: dis 60 epoch, batch 1; curuk 120 epoch, batch 2. 8 GB ekran kartına göre seçildi.)
Yarıda kesilirse aynı komut kaldığı epoch'tan devam eder.

Girdi boyutu sabittir (Swin pencereleri için 224'ün katı):
  dis  : görüntü uzun kenarı 1344'e ölçeklenir, 672 x 1344 karo  (tüm çene tek karede: FDI için bağlam gerekir)
  curuk: görüntü uzun kenarı 1792'ye ölçeklenir, 448 x 896 karolar (küçük lezyonlar için daha yüksek çözünürlük)
Çıktılar: veri/swinunet/<görev>/, ../models/swinunet_teeth|swinunet_lesions.onnx + .json, veri/sonuclar/swinunet_*_test.json
İlk çalıştırmada Swin-T ağırlıkları (~110 MB) internetten bir kez indirilir.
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
MODELS = os.path.join(ROOT, "models")
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

SWIN_T_URL = "https://github.com/SwinTransformer/storage/releases/download/v1.0.0/swin_tiny_patch4_window7_224.pth"
GOREVLER = {
    "dis": dict(kaynak="teeth", n_sinif=33, tile=(672, 1344), uzun=1344, app_gorev="teeth", dosya="swinunet_teeth",
                batch=1, epoch=60, lr=1e-4, olcut="sinif_dice"),
    "curuk": dict(kaynak="caries", n_sinif=2, tile=(448, 896), uzun=1792, app_gorev="lesions", dosya="swinunet_lesions",
                  batch=2, epoch=120, lr=1e-4, olcut="dice"),
}
IMAGENET = ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
YOKSAY = 255  # dolgu (padding) pikselleri kayba girmez


def hata(msg):
    print("\nHATA: " + msg + "\n")
    sys.exit(1)


# ============================================================================ Swin-Unet
def yol_dus(x, p, egitim):
    """Stochastic depth (DropPath)."""
    if p == 0.0 or not egitim:
        return x
    keep = 1.0 - p
    m = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(keep)
    return x * m / keep


def pencere_bol(x, ws):
    """(B, H, W, C) -> (B * pencere sayısı, ws*ws, C)"""
    B, H, W, C = x.shape
    x = x.view(B, H // ws, ws, W // ws, ws, C).permute(0, 1, 3, 2, 4, 5)
    return x.reshape(-1, ws * ws, C)


def pencere_birlestir(w, ws, B, H, W):
    C = w.shape[-1]
    x = w.view(B, H // ws, W // ws, ws, ws, C).permute(0, 1, 3, 2, 4, 5)
    return x.reshape(B, H, W, C)


class Mlp(nn.Module):
    def __init__(self, dim, gizli):
        super().__init__()
        self.fc1 = nn.Linear(dim, gizli)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(gizli, dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class WindowAttention(nn.Module):
    def __init__(self, dim, ws, heads):
        super().__init__()
        self.heads = heads
        self.scale = (dim // heads) ** -0.5
        self.relative_position_bias_table = nn.Parameter(torch.zeros((2 * ws - 1) ** 2, heads))
        coords = torch.stack(torch.meshgrid(torch.arange(ws), torch.arange(ws), indexing="ij")).flatten(1)
        rel = (coords[:, :, None] - coords[:, None, :]).permute(1, 2, 0).contiguous()
        rel[:, :, 0] += ws - 1
        rel[:, :, 1] += ws - 1
        rel[:, :, 0] *= 2 * ws - 1
        self.register_buffer("relative_position_index", rel.sum(-1), persistent=False)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

    def forward(self, x, mask=None):
        Bn, N, C = x.shape
        qkv = self.qkv(x).reshape(Bn, N, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        attn = q @ k.transpose(-2, -1)
        bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(N, N, -1)
        attn = attn + bias.permute(2, 0, 1).unsqueeze(0)
        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(Bn // nW, nW, self.heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.heads, N, N)
        attn = attn.softmax(-1)
        x = (attn @ v).transpose(1, 2).reshape(Bn, N, C)
        return self.proj(x)


class SwinBlok(nn.Module):
    def __init__(self, dim, res, heads, ws, kayma, dp):
        super().__init__()
        self.res, self.ws, self.kayma, self.dp = res, ws, kayma, dp
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention(dim, ws, heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, 4 * dim)
        maske = None
        if kayma > 0:
            H, W = res
            img = torch.zeros((1, H, W, 1))
            n = 0
            for hs in (slice(0, -ws), slice(-ws, -kayma), slice(-kayma, None)):
                for wsl in (slice(0, -ws), slice(-ws, -kayma), slice(-kayma, None)):
                    img[:, hs, wsl, :] = n
                    n += 1
            mw = pencere_bol(img, ws).squeeze(-1)
            maske = mw.unsqueeze(1) - mw.unsqueeze(2)
            maske = maske.masked_fill(maske != 0, -100.0).masked_fill(maske == 0, 0.0)
        self.register_buffer("attn_mask", maske, persistent=False)

    def forward(self, x):
        H, W = self.res
        B, L, C = x.shape
        kisa = x
        x = self.norm1(x).view(B, H, W, C)
        if self.kayma:
            x = torch.roll(x, shifts=(-self.kayma, -self.kayma), dims=(1, 2))
        x = pencere_birlestir(self.attn(pencere_bol(x, self.ws), self.attn_mask), self.ws, B, H, W)
        if self.kayma:
            x = torch.roll(x, shifts=(self.kayma, self.kayma), dims=(1, 2))
        x = kisa + yol_dus(x.reshape(B, H * W, C), self.dp, self.training)
        return x + yol_dus(self.mlp(self.norm2(x)), self.dp, self.training)


class PatchMerging(nn.Module):
    def __init__(self, res, dim):
        super().__init__()
        self.res = res
        self.norm = nn.LayerNorm(4 * dim)
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)

    def forward(self, x):
        H, W = self.res
        B, L, C = x.shape
        x = x.view(B, H, W, C)
        x = torch.cat([x[:, 0::2, 0::2], x[:, 1::2, 0::2], x[:, 0::2, 1::2], x[:, 1::2, 1::2]], -1)
        return self.reduction(self.norm(x.view(B, -1, 4 * C)))


class PatchExpand(nn.Module):
    """olcek=2: çözücüdeki yukarı örnekleme (kanal yarıya iner). olcek=4: son x4 genişletme (kanal aynı)."""

    def __init__(self, res, dim, olcek=2):
        super().__init__()
        self.res, self.olcek = res, olcek
        self.cikis = dim // 2 if olcek == 2 else dim
        self.expand = nn.Linear(dim, olcek * olcek * self.cikis, bias=False)
        self.norm = nn.LayerNorm(self.cikis)

    def forward(self, x):
        H, W = self.res
        B = x.shape[0]
        p, c = self.olcek, self.cikis
        x = self.expand(x).view(B, H, W, p, p, c).permute(0, 1, 3, 2, 4, 5).reshape(B, H * p * W * p, c)
        return self.norm(x)


class Katman(nn.Module):
    def __init__(self, dim, res, derinlik, heads, ws, dpr, asagi=False, yukari=False):
        super().__init__()
        self.blocks = nn.ModuleList([SwinBlok(dim, res, heads, ws, 0 if i % 2 == 0 else ws // 2, dpr[i])
                                     for i in range(derinlik)])
        self.downsample = PatchMerging(res, dim) if asagi else None
        self.upsample = PatchExpand(res, dim, 2) if yukari else None

    def forward(self, x):
        for b in self.blocks:
            x = b(x)
        if self.downsample is not None:
            x = self.downsample(x)
        if self.upsample is not None:
            x = self.upsample(x)
        return x


class PatchEmbed(nn.Module):
    def __init__(self, embed):
        super().__init__()
        self.proj = nn.Conv2d(3, embed, 4, 4)
        self.norm = nn.LayerNorm(embed)

    def forward(self, x):
        return self.norm(self.proj(x).flatten(2).transpose(1, 2))


class SwinUnet(nn.Module):
    def __init__(self, boyut, n_sinif, embed=96, derinlik=(2, 2, 2, 2), heads=(3, 6, 12, 24), ws=7, drop_path=0.1):
        super().__init__()
        H, W = boyut
        assert H % 224 == 0 and W % 224 == 0, "Girdi boyutu 224'ün katı olmalı (4 x 7 x 8)."
        self.boyut = boyut
        r = (H // 4, W // 4)
        dpr = torch.linspace(0, drop_path, sum(derinlik)).tolist()
        dd = lambda i: dpr[sum(derinlik[:i]):sum(derinlik[:i + 1])]  # noqa: E731
        self.patch_embed = PatchEmbed(embed)
        self.layers = nn.ModuleList([
            Katman(embed * 2 ** i, (r[0] // 2 ** i, r[1] // 2 ** i), derinlik[i], heads[i], ws, dd(i), asagi=i < 3)
            for i in range(4)])
        self.norm = nn.LayerNorm(embed * 8)
        self.layers_up, self.concat_back_dim = nn.ModuleList(), nn.ModuleList()
        for i in range(4):
            j = 3 - i
            d, rr = embed * 2 ** j, (r[0] // 2 ** j, r[1] // 2 ** j)
            self.concat_back_dim.append(nn.Linear(2 * d, d) if i > 0 else nn.Identity())
            self.layers_up.append(PatchExpand(rr, d, 2) if i == 0 else
                                  Katman(d, rr, derinlik[j], heads[j], ws, dd(j), yukari=i < 3))
        self.norm_up = nn.LayerNorm(embed)
        self.up = PatchExpand(r, embed, 4)
        self.output = nn.Conv2d(embed, n_sinif, 1, bias=False)
        self.apply(self._ilk)

    @staticmethod
    def _ilk(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x):
        B = x.shape[0]
        x = self.patch_embed(x)
        atla = []
        for lay in self.layers:
            atla.append(x)
            x = lay(x)
        x = self.norm(x)
        for i, lay in enumerate(self.layers_up):
            if i > 0:
                x = self.concat_back_dim[i](torch.cat([x, atla[3 - i]], -1))
            x = lay(x)
        x = self.up(self.norm_up(x))
        H, W = self.boyut
        return self.output(x.view(B, H, W, -1).permute(0, 3, 1, 2))

    def on_egitimli_yukle(self):
        """Resmî Swin-Unet gibi: kodlayıcı = Swin-T, çözücü katmanları = aynalanmış kodlayıcı katmanları."""
        ck = torch.hub.load_state_dict_from_url(SWIN_T_URL, map_location="cpu", file_name="swin_tiny_patch4_window7_224.pth")
        ck = ck.get("model", ck)
        tam = dict(ck)
        for k, v in ck.items():
            if k.startswith("layers."):
                tam["layers_up." + str(3 - int(k[7])) + k[8:]] = v
        benim = self.state_dict()
        uygun = {k: v for k, v in tam.items() if k in benim and v.shape == benim[k].shape}
        self.load_state_dict(uygun, strict=False)
        kod = [k for k in benim if k.startswith(("patch_embed.", "layers.", "norm."))]
        print(f"    Swin-T ağırlıkları: kodlayıcı {sum(k in uygun for k in kod)}/{len(kod)}, "
              f"çözücü {sum(k.startswith('layers_up.') for k in uygun)} tensör yüklendi")
        if sum(k in uygun for k in kod) < 0.9 * len(kod):
            hata("Ön eğitimli ağırlıklar beklenen şekilde yüklenmedi. Bu çıktıyı gönderin.")


# ============================================================================ veri
def imagenet(x):
    return np.stack([(x - m) / s for m, s in zip(*IMAGENET)]).astype(np.float32)


def oku(kaynak, cid, uzun):
    """Uygulamadaki gibi: uzun kenar 'uzun' piksele (INTER_AREA)."""
    img = cv2.imread(os.path.join(VERI, kaynak, "images", cid + ".png"), cv2.IMREAD_GRAYSCALE)
    lbl = cv2.imread(os.path.join(VERI, kaynak, "labels", cid + ".png"), cv2.IMREAD_UNCHANGED)
    s = uzun / max(img.shape)
    size = (int(round(img.shape[1] * s)), int(round(img.shape[0] * s)))
    return (cv2.resize(img, size, interpolation=cv2.INTER_AREA),
            cv2.resize(lbl, size, interpolation=cv2.INTER_NEAREST))


def rnd(a, b):
    return float(torch.empty(1).uniform_(a, b))


class SegVeri(torch.utils.data.Dataset):
    def __init__(self, cfg, ids):
        self.cfg, self.ids = cfg, list(ids)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        from train_maskrcnn import artir  # parlaklık/kontrast/gama, ±7° döndürme, gürültü; yatay çevirme yok
        cfg = self.cfg
        img, lbl = oku(cfg["kaynak"], self.ids[i], cfg["uzun"])
        x, lbl = artir(img, lbl)
        x = imagenet(x)
        th, tw = cfg["tile"]
        h, w = lbl.shape
        y0 = x0 = 0
        if h > th or w > tw:  # karo boyutundan büyükse kırp; çürükte çoğunlukla lezyon içeren bir karo seç
            if cfg["n_sinif"] == 2 and rnd(0, 1) < 0.66 and (lbl == 1).any():
                ys, xs = np.nonzero(lbl == 1)
                k = int(torch.randint(0, len(ys), (1,)))
                y0 = int(ys[k] - th // 2 + rnd(-th / 4, th / 4))
                x0 = int(xs[k] - tw // 2 + rnd(-tw / 4, tw / 4))
            else:
                y0, x0 = int(rnd(0, max(0, h - th) + 1)), int(rnd(0, max(0, w - tw) + 1))
            y0, x0 = min(max(0, y0), max(0, h - th)), min(max(0, x0), max(0, w - tw))
        x, lbl = x[:, y0:y0 + th, x0:x0 + tw], lbl[y0:y0 + th, x0:x0 + tw]
        ph, pw = th - lbl.shape[0], tw - lbl.shape[1]
        x = np.pad(x, ((0, 0), (0, ph), (0, pw)))
        lbl = np.pad(lbl.astype(np.int64), ((0, ph), (0, pw)), constant_values=YOKSAY)
        return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(lbl)


def kayip_hesapla(logits, y, n):
    """Çapraz entropi + yumuşak Dice (arka plan hariç, batch Dice; nnU-Net'teki gibi)."""
    ce = F.cross_entropy(logits.float(), y, ignore_index=YOKSAY)
    gecerli = (y != YOKSAY)[:, None].float()
    p = logits.float().softmax(1) * gecerli
    oh = F.one_hot(torch.where(y == YOKSAY, 0, y), n).permute(0, 3, 1, 2).float() * gecerli
    kes = (p * oh).sum((0, 2, 3))
    pay = p.sum((0, 2, 3)) + oh.sum((0, 2, 3))
    dice = (2 * kes + 1e-5) / (pay + 1e-5)
    return ce + (1 - dice[1:].mean())


# ============================================================================ değerlendirme
@torch.no_grad()
def tahmin(model, img, cfg, cihaz):
    """Uygulamadaki kayan pencere ile aynı: ölçekle, ImageNet normalizasyonu, Gauss ağırlıklı karolar."""
    from pipeline.models import _gaussian_weight, _starts
    H0, W0 = img.shape
    s = cfg["uzun"] / max(H0, W0)
    im = cv2.resize(img, (int(round(W0 * s)), int(round(H0 * s))), interpolation=cv2.INTER_AREA)
    x = imagenet(im.astype(np.float32) / 255.0)
    th, tw = cfg["tile"]
    _, H, W = x.shape
    x = np.pad(x, ((0, 0), (0, max(0, th - H)), (0, max(0, tw - W))))
    Hp, Wp = x.shape[1:]
    xt = torch.from_numpy(x).to(cihaz)
    acc = torch.zeros((cfg["n_sinif"], Hp, Wp), device=cihaz)
    wsum = torch.zeros((Hp, Wp), device=cihaz)
    g = torch.from_numpy(_gaussian_weight(th, tw)).to(cihaz)
    for y in _starts(Hp, th, th * 0.5):
        for xx in _starts(Wp, tw, tw * 0.5):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=cihaz.type == "cuda"):
                lo = model(xt[None, :, y:y + th, xx:xx + tw])
            acc[:, y:y + th, xx:xx + tw] += lo.float().softmax(1)[0] * g
            wsum[y:y + th, xx:xx + tw] += g
    pred = (acc / wsum).argmax(0)[:H, :W].to(torch.uint8).cpu().numpy()
    return cv2.resize(pred, (W0, H0), interpolation=cv2.INTER_NEAREST)


def degerlendir(model, cfg, ids, cihaz):
    from export_onnx import dice, dis_metrik
    from pipeline.models import keep_largest_per_class
    model.eval()
    sonuc = []
    for cid in ids:
        img = cv2.imread(os.path.join(VERI, cfg["kaynak"], "images", cid + ".png"), cv2.IMREAD_GRAYSCALE)
        gt = cv2.imread(os.path.join(VERI, cfg["kaynak"], "labels", cid + ".png"), cv2.IMREAD_UNCHANGED)
        pred = tahmin(model, img, cfg, cihaz)
        if cfg["n_sinif"] == 33:
            sonuc.append(dis_metrik(keep_largest_per_class(pred, 32), gt))
        else:
            sonuc.append(dict(dice=dice(pred == 1, gt > 0)))
    if cfg["n_sinif"] == 33:
        return dict(sinif_dice=float(np.mean([s["sinif_dice"] for s in sonuc])),
                    dis_dice=float(np.mean([s["dis_dice"] for s in sonuc])),
                    numara=sum(s["numara_dogru"] for s in sonuc) / max(1, sum(s["numara_toplam"] for s in sonuc)))
    return dict(dice=float(np.mean([s["dice"] for s in sonuc])))


def grafik(log, olcut, yol):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot([r["epoch"] for r in log], [r["kayip"] for r in log])
    ax[0].set_title("Eğitim kaybı (CE + Dice)")
    v = [r for r in log if r.get(olcut) is not None]
    ax[1].plot([r["epoch"] for r in v], [r[olcut] for r in v], "o-", label=olcut)
    if v and "numara" in v[0]:
        ax[1].plot([r["epoch"] for r in v], [r["numara"] for r in v], "o-", label="numara doğruluğu")
    ax[1].set_ylim(0, 1)
    ax[1].set_title("Doğrulama")
    ax[1].legend()
    for a_ in ax:
        a_.set_xlabel("epoch")
    fig.tight_layout()
    fig.savefig(yol, dpi=90)
    plt.close(fig)


def onnx_kontrol(model, cfg, yol, ornek_id):
    import onnxruntime as ort
    from export_onnx import onnx_yaz
    model = model.cpu().float().eval()
    img, _ = oku(cfg["kaynak"], ornek_id, cfg["uzun"])
    x = imagenet(img.astype(np.float32) / 255.0)
    th, tw = cfg["tile"]
    x = np.pad(x, ((0, 0), (0, max(0, th - x.shape[1])), (0, max(0, tw - x.shape[2]))))[:, :th, :tw]
    xt = torch.from_numpy(np.ascontiguousarray(x))[None]
    yontem = onnx_yaz(model, xt, yol)
    print(f"    ONNX yazıldı ({yontem}), {os.path.getsize(yol) / 1e6:.0f} MB")
    with torch.no_grad():
        ref = model(xt).numpy()
    sess = ort.InferenceSession(yol, providers=["CPUExecutionProvider"])
    t0 = time.time()
    out = sess.run(None, {sess.get_inputs()[0].name: xt.numpy()})[0]
    sure = time.time() - t0
    ayni = float((out.argmax(1) == ref.argmax(1)).mean())
    print(f"    PyTorch/ONNX en büyük fark {np.abs(out - ref).max():.1e}, aynı sınıf %{ayni * 100:.3f}, "
          f"bir karo CPU'da {sure:.1f} sn")
    if ayni < 0.999:
        print("    UYARI: ONNX çıktısı PyTorch'tan belirgin farklı. Bu çıktıyı bana gönderin.")


# ============================================================================ ana akış
def main():
    ap = argparse.ArgumentParser(description="Swin-Unet eğitimi")
    ap.add_argument("gorev", choices=list(GOREVLER))
    ap.add_argument("--epoch", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--isci", type=int, default=2)
    ap.add_argument("--deneme", action="store_true")
    ap.add_argument("--sadece-onnx", action="store_true")
    ap.add_argument("--sifirdan", action="store_true")
    ap.add_argument("--test", type=int, default=-1, help="ONNX ile denenecek test görüntüsü (-1 = hepsi)")
    a = ap.parse_args()
    cfg = GOREVLER[a.gorev]
    epochs = 1 if a.deneme else (a.epoch or cfg["epoch"])
    batch = a.batch or cfg["batch"]
    lr = a.lr or cfg["lr"]

    if not os.path.exists(os.path.join(VERI, cfg["kaynak"], "splits.json")):
        hata(f"veri/{cfg['kaynak']} bulunamadı. Önce prepare_data.py ile veriyi hazırlayın.")
    from train_nnunet import gpu_kontrol
    gpu_kontrol()
    cihaz = torch.device("cuda")
    splits = json.load(open(os.path.join(VERI, cfg["kaynak"], "splits.json")))
    cikti = os.path.join(VERI, "swinunet", a.gorev)
    os.makedirs(cikti, exist_ok=True)
    son_yol, en_iyi_yol = os.path.join(cikti, "model_last.pth"), os.path.join(cikti, "model_best.pth")

    model = SwinUnet(cfg["tile"], cfg["n_sinif"])
    print(f"Swin-Unet: girdi {cfg['tile']}, {cfg['n_sinif']} sınıf, "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f} M parametre")
    log, basla, en_iyi = [], 0, -1.0
    olcut = cfg["olcut"]

    if not a.sadece_onnx:
        model.on_egitimli_yukle()
        model.to(cihaz)
        ds = SegVeri(cfg, splits["train"])
        dl = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=True, drop_last=True, num_workers=a.isci,
                                         persistent_workers=a.isci > 0, pin_memory=True)
        adim_ep = 10 if a.deneme else len(dl)
        toplam = epochs * adim_ep
        isinma = max(1, min(500, toplam // 20))
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda it: (it + 1) / isinma if it < isinma else
            0.5 * (1 + math.cos(math.pi * (it - isinma) / max(1, toplam - isinma))))
        if os.path.exists(son_yol) and not (a.sifirdan or a.deneme):
            ck = torch.load(son_yol, map_location="cpu", weights_only=False)
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["opt"])
            sched.load_state_dict(ck["sched"])
            basla, en_iyi, log = ck["epoch"], ck["en_iyi"], ck["log"]
            print(f"Kayıtlı ilerleme bulundu: {basla}. epoch'tan devam ediliyor (baştan için --sifirdan).")
        print(f"Eğitim: {len(ds)} görüntü, batch {batch}, {epochs} epoch x {adim_ep} adım"
              + ("  [DENEME]" if a.deneme else ""))
        val_ids = splits["val"][:2] if a.deneme else splits["val"]
        val_her = 1 if a.deneme else 5

        for ep in range(basla, epochs):
            model.train()
            t0, kayiplar = time.time(), []
            for it, (x, y) in enumerate(dl):
                if it >= adim_ep:
                    break
                x, y = x.to(cihaz, non_blocking=True), y.to(cihaz, non_blocking=True)
                try:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        logits = model(x)
                    kayip = kayip_hesapla(logits, y, cfg["n_sinif"])
                    opt.zero_grad(set_to_none=True)
                    kayip.backward()
                except torch.cuda.OutOfMemoryError:
                    hata(f"Ekran kartı belleği yetmedi. Şununla deneyin:  python train_swinunet.py {a.gorev} "
                         f"--batch {max(1, batch // 2)}")
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                sched.step()
                kayiplar.append(kayip.item())
                if ep == basla and it == 30:
                    sn = (time.time() - t0) / 31
                    print(f"    adım başına {sn:.2f} sn, tahmini eğitim süresi "
                          f"~{sn * (toplam - ep * adim_ep - it) / 60:.0f} dk (+ doğrulamalar)")
                    kul = torch.cuda.max_memory_reserved() / 1e9
                    top = torch.cuda.get_device_properties(0).total_memory / 1e9
                    print(f"    ekran kartı belleği: {kul:.1f} / {top:.1f} GB")
                    if kul > 0.9 * top:
                        print("    UYARI: bellek dolmak üzere; Windows fazlasını sistem belleğine taşırsa eğitim çok "
                              f"yavaşlar. Yavaşsa Ctrl+C ile durdurup --batch {max(1, batch // 2)} ile başlatın.")
            kay = dict(epoch=ep + 1, kayip=float(np.mean(kayiplar)), lr=opt.param_groups[0]["lr"],
                       sure_sn=round(time.time() - t0, 1))
            yaz = f"Epoch {ep + 1}/{epochs}  kayıp {kay['kayip']:.3f}  ({kay['sure_sn']:.0f} sn)"
            if (ep + 1) % val_her == 0 or ep + 1 == epochs:
                v = degerlendir(model, cfg, val_ids, cihaz)
                kay.update(v)
                yaz += "  doğrulama: " + ", ".join(
                    f"{k} {v[k]:.3f}" if k != "numara" else f"numara %{v[k] * 100:.1f}" for k in v)
                if not a.deneme and v[olcut] > en_iyi:
                    en_iyi = v[olcut]
                    torch.save(dict(model=model.state_dict(), epoch=ep + 1, dogrulama=v), en_iyi_yol)
                    yaz += "  [en iyi]"
            log.append(kay)
            print(yaz)
            if a.deneme:
                break
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                            epoch=ep + 1, en_iyi=en_iyi, log=log), son_yol)
            alanlar = []
            for r in log:
                alanlar += [k for k in r if k not in alanlar]
            with open(os.path.join(cikti, "log.csv"), "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=alanlar)
                w.writeheader()
                w.writerows(log)
            grafik(log, olcut, os.path.join(cikti, "progress.png"))

    if a.deneme:
        print("ONNX denemesi (asıl modele dokunmaz)...")
        onnx_kontrol(model, cfg, os.path.join(cikti, "deneme.onnx"), splits["val"][0])
        print(f"\nDeneme başarılı. Asıl eğitim için:  python train_swinunet.py {a.gorev}")
        return
    if not os.path.exists(en_iyi_yol):
        hata("model_best.pth yok; önce eğitimi tamamlayın.")
    ck = torch.load(en_iyi_yol, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    print(f"ONNX'e çevriliyor: en iyi model (epoch {ck['epoch']}, doğrulama {olcut} {ck['dogrulama'][olcut]:.3f})")
    os.makedirs(MODELS, exist_ok=True)
    onnx_yol = os.path.join(MODELS, cfg["dosya"] + ".onnx")
    onnx_kontrol(model, cfg, onnx_yol, splits["val"][0])
    del model
    torch.cuda.empty_cache()
    kaynak_adi = {"teeth": "HITL Teeth Segmentation", "caries": "DC1000"}[cfg["kaynak"]]
    meta = dict(id="swinunet", task=cfg["app_gorev"], type="semantic", method="Swin-Unet", onnx=cfg["dosya"] + ".onnx",
                num_classes=cfg["n_sinif"], in_channels=3, tile=list(cfg["tile"]), overlap=0.5,
                resize_long=cfg["uzun"], normalize={"type": "imagenet"},
                note=f"{kaynak_adi}, {len(splits['train'])} eğitim görüntüsü, Swin-T ön eğitimli, "
                     f"{ck['epoch']}. epoch, doğrulama {'FDI ' if olcut == 'sinif_dice' else ''}Dice "
                     f"{ck['dogrulama'][olcut]:.3f}")
    if cfg["app_gorev"] == "lesions":
        meta["classes"] = {"1": "caries"}
        meta["note"] += ". Dolgu, kron ve kanal dolgusu klasik yöntemle eklenir"
    json.dump(meta, open(os.path.join(MODELS, cfg["dosya"] + ".json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"    tanım dosyası yazıldı: models\\{cfg['dosya']}.json")

    import types
    from export_onnx import deneme
    deneme(types.SimpleNamespace(test=a.test, gorev=a.gorev), cfg["kaynak"], cfg["app_gorev"], meta, onnx_yol,
           splits["test"], ck["dogrulama"][olcut], ck["epoch"], onek="swinunet", yontem="Swin-Unet", baslik="Test:")


if __name__ == "__main__":
    main()
