# Modelleri uygulamaya eklemek

Uygulama PyTorch kullanmaz. Eğittiğiniz modelleri **ONNX** olarak dışa aktarır, bu klasöre koyarsınız.
Her model için yanına aynı ada sahip bir **JSON tanım dosyası** eklenir. Uygulama açılışta bu klasörü
tarar ve modeli seçim listesinde etkinleştirir. Uygulamayı yeniden başlatmanız yeterli.

Ortak alanlar:

| Alan | Anlamı |
|---|---|
| `id` | `maskrcnn`, `nnunet` veya `swinunet` (arayüzdeki yere oturur) |
| `task` | `teeth` (diş + FDI) ya da `lesions` (çürük / restorasyon) |
| `type` | `semantic` (nnU-Net, Swin-Unet) ya da `maskrcnn` |
| `method` | Arayüzde görünen ad |
| `onnx` | Bu klasördeki ONNX dosyasının adı |
| `note` | Arayüzde modelin altında görünen kısa açıklama (ör. eğitim verisi, Dice) |

## nnU-Net (diş + FDI, 33 sınıf)

`models/nnunet_teeth.json`
```json
{
  "id": "nnunet", "task": "teeth", "type": "semantic", "method": "nnU-Net",
  "onnx": "nnunet_teeth.onnx",
  "num_classes": 33, "in_channels": 1,
  "tile": [512, 1024], "overlap": 0.5,
  "normalize": {"type": "zscore"},
  "note": "HITL Teeth Segmentation ile eğitildi, 2d yapılandırma."
}
```
`classes` verilmezse model çıktısındaki 1..32 sınıfının FDI sırasıyla (11..18, 21..28, 31..38, 41..48)
olduğu varsayılır. Farklıysa `"classes": {"1": 11, "2": 12, ...}` ekleyin.

`tile` değeri nnU-Net planındaki `patch_size` olmalı. Dışa aktarma örneği (nnU-Net v2):
```python
import torch
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

pred = nnUNetPredictor(use_mirroring=False, device=torch.device("cpu"))
pred.initialize_from_trained_model_folder(
    "nnUNet_results/Dataset501_Teeth/nnUNetTrainerNoMirroring__nnUNetPlans__2d",
    use_folds=(0,), checkpoint_name="checkpoint_final.pth")
net = pred.network
net.load_state_dict(pred.list_of_parameters[0])
net.eval()
patch = list(pred.configuration_manager.patch_size)
torch.onnx.export(net, torch.zeros(1, 1, *patch), "nnunet_teeth.onnx",
                  input_names=["x"], output_names=["logits"], opset_version=17)
```
nnU-Net sürümleri arasında bu öznitelik adları değişebilir; eğitim not defterinde birlikte doğrulayacağız.

## Swin-Unet (diş + FDI veya lezyon)

`egitim/train_swinunet.py` bu dosyayı kendisi yazar. Örnek (`models/swinunet_teeth.json`):
```json
{
  "id": "swinunet", "task": "teeth", "type": "semantic", "method": "Swin-Unet",
  "onnx": "swinunet_teeth.onnx",
  "num_classes": 33, "in_channels": 3,
  "tile": [672, 1344], "overlap": 0.5, "resize_long": 1344,
  "normalize": {"type": "imagenet"}
}
```
Swin pencereleri nedeniyle karo boyutu 224'ün katıdır. Diş modelinde görüntü uzun kenarı 1344'e ölçeklenir ve
tüm çene tek karoya sığar (FDI numarası için iki yarım çeneyi birlikte görmek gerekir). Çürük modelinde
uzun kenar 1792, karo 448 x 896'dır. ImageNet ön eğitimi nedeniyle girdi 3 kanallı ve ImageNet normalizasyonludur.

## Mask R-CNN (diş + FDI)

`models/maskrcnn_teeth.json`
```json
{
  "id": "maskrcnn", "task": "teeth", "type": "maskrcnn", "method": "Mask R-CNN",
  "onnx": "maskrcnn_teeth.onnx",
  "resize_long": 1333, "score_threshold": 0.5,
  "outputs": ["boxes", "labels", "scores", "masks"]
}
```
torchvision ile dışa aktarma:
```python
model.eval()
x = [torch.rand(3, 768, 1536)]
torch.onnx.export(model, (x,), "maskrcnn_teeth.onnx", opset_version=17,
                  input_names=["images"], output_names=["boxes", "labels", "scores", "masks"],
                  dynamic_axes={"images": [1, 2], "boxes": [0], "labels": [0], "scores": [0], "masks": [0, 2, 3]})
```
Etiket numarası 1..32 FDI sırasında değilse `"classes": {"1": 11, ...}` ekleyin. Aynı FDI için birden çok
tespit olursa en yüksek skorlu olan kalır.

## Lezyon modeli (çürük / dolgu)

`models/nnunet_lesions.json`
```json
{
  "id": "nnunet", "task": "lesions", "type": "semantic", "method": "nnU-Net",
  "onnx": "nnunet_lesions.onnx",
  "num_classes": 3, "in_channels": 1, "tile": [512, 1024],
  "normalize": {"type": "zscore"},
  "classes": {"1": "caries", "2": "filling"}
}
```
Kullanılabilen lezyon adları: `caries`, `filling`, `root_canal`, `crown`.
