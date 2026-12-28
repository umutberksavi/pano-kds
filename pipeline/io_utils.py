"""Görüntü okuma: PNG/JPG/BMP/TIF ve (pydicom kuruluysa) DICOM."""
import io

import cv2
import numpy as np

from .config import MAX_IMAGE_SIDE


class ImageLoadError(ValueError):
    pass


def _to_uint8(arr):
    arr = arr.astype(np.float32)
    lo, hi = np.percentile(arr, 0.5), np.percentile(arr, 99.5)
    if hi <= lo:
        hi = lo + 1
    return np.clip((arr - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)


def _load_dicom(data):
    try:
        import pydicom
    except ImportError as e:
        raise ImageLoadError("DICOM dosyası için 'pip install pydicom' gerekli.") from e
    ds = pydicom.dcmread(io.BytesIO(data))
    arr = ds.pixel_array
    if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
        arr = arr.max() - arr
    if arr.ndim == 3:
        arr = arr[..., 0] if arr.shape[-1] in (3, 4) else arr[0]
    return _to_uint8(arr)


def load_image_bytes(data, filename=""):
    """Dosya içeriğini 8-bit gri seviye görüntüye çevirir."""
    if not data:
        raise ImageLoadError("Boş dosya.")
    name = (filename or "").lower()
    if name.endswith((".dcm", ".dicom")) or data[128:132] == b"DICM":
        img = _load_dicom(data)
    else:
        buf = np.frombuffer(data, np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ImageLoadError("Görüntü okunamadı. PNG, JPG, BMP, TIF veya DICOM yükleyin.")
        if img.ndim == 3:
            img = cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2GRAY)
        if img.dtype != np.uint8:
            img = _to_uint8(img)
    h, w = img.shape
    if min(h, w) < 128:
        raise ImageLoadError("Görüntü çok küçük.")
    s = MAX_IMAGE_SIDE / max(h, w)
    if s < 1:
        img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    return img


PANORAMIK_EN_BOY = 1.9   # tam panoramiklerin tipik en/boy oranı (DENTEX 1,91; DentalOPG 1,87; MOPG 1,86)


def panoramik_oran_duzelt(img):
    """Kareye yakın panoramik: veri seti kopyalarında (ör. Roboflow 640x640) görüntü ya kareye sıkıştırılmış ya da
    üst/alt siyah bantla kareye sığdırılmıştır. Modeller gerçek oranlı panoramiklerle eğitildiği için dişler
    sıkışık görünür, bazıları bulunamaz. Bant varsa kırpılır, yoksa en/boy yaklaşık 1,9'a açılır.
    Dönüş: (görüntü, açıklama ya da None)."""
    h, w = img.shape
    if w / h >= 1.3:
        return img, None
    satir = img.mean(1)
    dolu = np.nonzero(satir > 8)[0]
    if len(dolu) and (dolu[0] > h * 0.05 or dolu[-1] < h * 0.95):
        k = img[dolu[0]:dolu[-1] + 1]
        if k.shape[1] / k.shape[0] >= 1.3:
            return k, "Görüntünün üstündeki/altındaki siyah bantlar kırpıldı (kareye sığdırılmış kopya)."
    yeni = cv2.resize(img, (int(round(h * PANORAMIK_EN_BOY)), h), interpolation=cv2.INTER_CUBIC)
    return yeni, (f"Görüntü kareye yakın ({w}x{h}); panoramik röntgenler yaklaşık 2:1 olduğu için kareye "
                  "sıkıştırılmış bir kopya (ör. veri setinin 640x640 sürümü) olduğu varsayıldı ve en/boy oranı "
                  "1,9'a açıldı. Mümkünse orijinal röntgeni yükleyin.")
