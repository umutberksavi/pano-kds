#!/usr/bin/env python3
"""
nnU-Net v2 eğitimini tek komutla çalıştırır (Windows / Linux, kendi ekran kartınızda).

  python train_nnunet.py dis            # diş segmentasyonu + FDI (Dataset501_Teeth)
  python train_nnunet.py curuk          # çürük segmentasyonu (Dataset502_Caries)

Yarıda kesilirse aynı komutu tekrar çalıştırın; son kayıttan devam eder.
Seçenekler:
  --epoch 250        toplam epoch (nnU-Net varsayılanı 1000; 250 ders projesi için yeterli)
  --batch 6          ekran kartı belleği yetmezse ("CUDA out of memory") batch boyutunu küçültün
  --isci 4           veri artırma için kullanılacak işlemci çekirdeği sayısı

Bu betik:
  * nnU-Net klasör değişkenlerini (nnUNet_raw, nnUNet_preprocessed, nnUNet_results) kendisi ayarlar,
  * diş numaralarını bozmamak için ayna çevirmeyi kapatan ve döndürmeyi ±15° ile sınırlayan bir eğitici
    (nnUNetTrainerPanoKDS) ekler,
  * ön işleme yapılmamışsa yapar, prepare_data.py'nin ürettiği train/val ayrımını kullanır,
  * eğitimi başlatır ya da kaldığı yerden sürdürür.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
VERI = os.path.join(HERE, "veri")
DATASETS = {"dis": (501, "Dataset501_Teeth", "teeth"), "curuk": (502, "Dataset502_Caries", "caries")}
TRAINER = "nnUNetTrainerPanoKDS"

TRAINER_CODE = '''# Pano-KDS tarafından eklendi (egitim/train_nnunet.py)
import inspect

import numpy as np
import torch
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

_ESKI_IMZA = "unpack_dataset" in inspect.signature(nnUNetTrainer.__init__).parameters


class nnUNetTrainerPanoKDS(nnUNetTrainer):
    """Ayna çevirme kapalı (FDI sağ/sol bilgisi korunur), döndürme ±15°, epoch sayısı ayarlanabilir."""

    # nnU-Net parametre adlarını okuduğu için imza, kurulu sürümün imzasıyla birebir aynı olmalı
    if _ESKI_IMZA:
        def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                     unpack_dataset: bool = True, device: torch.device = torch.device("cuda")):
            super().__init__(plans, configuration, fold, dataset_json, unpack_dataset, device)
            self.num_epochs = __EPOCHS__
    else:
        def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict,
                     device: torch.device = torch.device("cuda")):
            super().__init__(plans, configuration, fold, dataset_json, device)
            self.num_epochs = __EPOCHS__

    def configure_rotation_dummyDA_mirroring_and_inital_patch_size(self):
        rotation_for_DA, do_dummy_2d_data_aug, initial_patch_size, mirror_axes = \\
            super().configure_rotation_dummyDA_mirroring_and_inital_patch_size()
        if len(self.configuration_manager.patch_size) == 2:
            rotation_for_DA = (-15. / 360 * 2. * np.pi, 15. / 360 * 2. * np.pi)
        mirror_axes = None
        self.inference_allowed_mirroring_axes = None
        return rotation_for_DA, do_dummy_2d_data_aug, initial_patch_size, mirror_axes
'''


def hata(msg):
    print("\nHATA: " + msg + "\n")
    sys.exit(1)


def ortam(a):
    os.environ["nnUNet_raw"] = os.path.join(VERI, "nnUNet_raw")
    os.environ["nnUNet_preprocessed"] = os.path.join(VERI, "nnUNet_preprocessed")
    os.environ["nnUNet_results"] = os.path.join(VERI, "nnUNet_results")
    os.environ["nnUNet_compile"] = "f"  # Windows'ta torch.compile (triton) yok
    os.environ["nnUNet_n_proc_DA"] = str(a.isci)
    os.makedirs(os.environ["nnUNet_results"], exist_ok=True)


def gpu_kontrol():
    try:
        import torch
    except ImportError:
        hata("PyTorch kurulu değil. Şunu çalıştırın:\n"
             "  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128")
    if not torch.cuda.is_available():
        hata("Ekran kartı görünmüyor (torch.cuda.is_available() = False). PyTorch'un CUDA 12.8 sürümünü kurun:\n"
             "  pip uninstall -y torch torchvision\n"
             "  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128\n"
             "Sorun sürerse NVIDIA sürücüsünü güncelleyin.")
    cap = torch.cuda.get_device_capability(0)
    arch = f"sm_{cap[0]}{cap[1]}"
    if arch not in torch.cuda.get_arch_list():
        hata(f"Bu PyTorch sürümü kartınızı ({arch}) desteklemiyor. CUDA 12.8 sürümünü kurun (yukarıdaki komut).")
    mem = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"Ekran kartı: {torch.cuda.get_device_name(0)}, {mem:.1f} GB, PyTorch {torch.__version__}")
    return mem


def egitici_ekle(epochs):
    try:
        import nnunetv2
    except ImportError:
        hata("nnU-Net kurulu değil. Şunu çalıştırın:  pip install nnunetv2")
    hedef = os.path.join(os.path.dirname(nnunetv2.__file__), "training", "nnUNetTrainer", "variants",
                         "pano_kds_trainer.py")
    kod = TRAINER_CODE.replace("__EPOCHS__", str(int(epochs)))
    if not os.path.exists(hedef) or open(hedef, encoding="utf-8").read() != kod:
        with open(hedef, "w", encoding="utf-8") as f:
            f.write(kod)
        print(f"Eğitici eklendi: {TRAINER} ({epochs} epoch)")


def komut(ad):
    scripts = os.path.dirname(sys.executable)
    for c in (os.path.join(scripts, ad + ".exe"), os.path.join(scripts, ad)):
        if os.path.exists(c):
            return c
    p = shutil.which(ad)
    if p is None:
        hata(f"'{ad}' komutu bulunamadı. nnU-Net kurulu mu?  pip install nnunetv2")
    return p


def calistir(cmd):
    print("\n> " + " ".join(cmd) + "\n", flush=True)
    r = subprocess.run(cmd)
    if r.returncode != 0:
        hata("Yukarıdaki komut başarısız oldu. Ekrandaki son 30 satırı kopyalayıp gönderin.")


def main():
    ap = argparse.ArgumentParser(description="nnU-Net eğitimi (Pano-KDS)")
    ap.add_argument("gorev", choices=sorted(DATASETS), help="dis = diş + FDI, curuk = çürük")
    ap.add_argument("--epoch", type=int, default=250)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--isci", type=int, default=4)
    a = ap.parse_args()

    ds_id, ds_name, kaynak = DATASETS[a.gorev]
    if not os.path.isdir(os.path.join(VERI, "nnUNet_raw", ds_name)):
        hata(f"{ds_name} bulunamadı. Önce prepare_data.py ile veriyi hazırlayın (en son 'python prepare_data.py nnunet').")
    ortam(a)
    gpu_kontrol()
    egitici_ekle(a.epoch)

    pre = os.path.join(os.environ["nnUNet_preprocessed"], ds_name)
    plans = os.path.join(pre, "nnUNetPlans.json")
    if not os.path.exists(plans):
        print("Ön işleme yapılıyor (bir kez; 5-15 dakika)...")
        calistir([komut("nnUNetv2_plan_and_preprocess"), "-d", str(ds_id), "-c", "2d",
                  "--verify_dataset_integrity", "-np", str(a.isci)])

    # bizim train/val ayrımımız (prepare_data.py splits.json)
    sp = os.path.join(pre, "splits_final.json")
    if not os.path.exists(sp):
        s = json.load(open(os.path.join(VERI, kaynak, "splits.json")))
        json.dump([dict(train=s["train"], val=s["val"])], open(sp, "w"), indent=1)

    if a.batch:
        p = json.load(open(plans))
        p["configurations"]["2d"]["batch_size"] = int(a.batch)
        json.dump(p, open(plans, "w"), indent=1)
        print(f"Batch boyutu {a.batch} yapıldı.")
    p = json.load(open(plans))["configurations"]["2d"]
    print(f"Yama (patch) boyutu: {p['patch_size']}, batch: {p['batch_size']}")

    fold_dir = os.path.join(os.environ["nnUNet_results"], ds_name, f"{TRAINER}__nnUNetPlans__2d", "fold_0")
    if os.path.exists(os.path.join(fold_dir, "checkpoint_final.pth")):
        print(f"\nEğitim zaten tamamlanmış: {fold_dir}\nSonuçlar: {os.path.join(fold_dir, 'validation', 'summary.json')}")
        return
    cmd = [komut("nnUNetv2_train"), str(ds_id), "2d", "0", "-tr", TRAINER]
    if os.path.exists(os.path.join(fold_dir, "checkpoint_latest.pth")):
        print("Önceki eğitim bulundu, kaldığı yerden devam ediliyor.")
        cmd.append("--c")
    calistir(cmd)
    print(f"\nEğitim bitti. Doğrulama sonuçları: {os.path.join(fold_dir, 'validation', 'summary.json')}")


if __name__ == "__main__":
    main()
