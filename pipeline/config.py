"""Ortak sabitler: FDI sınıfları, lezyon sınıfları, klasör yolları."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(ROOT, "models")
SAMPLES_DIR = os.path.join(ROOT, "samples")
CASES_DIR = os.environ.get("PANO_KDS_CASES", os.path.join(ROOT, "cases"))
FONTS_DIR = os.path.join(ROOT, "fonts")

# Diş sınıfları: 0 = arka plan, 1..32 = FDI (11..18, 21..28, 31..38, 41..48)
FDI_ORDER = [q * 10 + i for q in (1, 2, 3, 4) for i in range(1, 9)]
CLASS_TO_FDI = {k + 1: f for k, f in enumerate(FDI_ORDER)}
FDI_TO_CLASS = {f: k + 1 for k, f in enumerate(FDI_ORDER)}

TOOTH_NAMES_TR = {1: "santral kesici", 2: "lateral kesici", 3: "kanin", 4: "1. küçük azı",
                  5: "2. küçük azı", 6: "1. büyük azı", 7: "2. büyük azı", 8: "3. büyük azı (20'lik)"}
QUADRANT_TR = {1: "sağ üst", 2: "sol üst", 3: "sol alt", 4: "sağ alt"}

# Lezyon / restorasyon sınıfları (tüm lezyon modelleri bu eşlemeye çevrilir)
LESION_CLASSES = {1: "caries", 2: "filling", 3: "root_canal", 4: "crown", 5: "implant"}
LESION_NAMES_TR = {"caries": "Çürük", "filling": "Dolgu", "root_canal": "Kanal dolgusu", "crown": "Kron",
                   "implant": "İmplant"}

STAGE_NAMES_TR = {0: "Sağlıklı", 1: "Evre I", 2: "Evre II", 3: "Evre III/IV"}

MAX_IMAGE_SIDE = 4096

# Anatomik sıra ile FDI numara düzeltmesi (pipeline/numaralama.py), model bazında.
# HITL test setinde (58 görüntü) yalnızca Mask R-CNN'de hem FDI Dice'ı hem numara doğruluğunu artırdı
# (0,758 -> 0,765; %92,5 -> %93,3). nnU-Net ve Swin-Unet'te numara doğruluğu hafifçe düştüğü için kapalı.
NUMARA_DUZELTME = {"maskrcnn": True}
NUMARA_BOSLUK = 0.5  # boşluk teriminin ağırlığı (0 = yalnızca sıra kısıtı)


def tooth_label(fdi):
    return f"{fdi} – {QUADRANT_TR[fdi // 10]} {TOOTH_NAMES_TR[fdi % 10]}"
