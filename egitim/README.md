# Eğitim verisini hazırlama

Bu klasördeki `prepare_data.py`, indirdiğiniz veri setlerini üç yöntemin (Mask R-CNN, nnU-Net, Swin-Unet)
ortak kullanacağı tek biçime çevirir. Her şey kendi bilgisayarınızda çalışır.

## 1. İndirilecekler

| Veri seti | Nereden | Klasörü nereye koyun |
|---|---|---|
| Teeth Segmentation (Humans in the Loop) | https://www.kaggle.com/datasets/humansintheloop/teeth-segmentation-on-dental-x-ray-images | `ham/hitl/` |
| DC1000 (tam set) | https://drive.google.com/file/d/1Xn1oGHvhGF9GbkcLEtCOV5QvWWqt1y62/view | `ham/dc1000/` |
| DENTEX doğrulama verisi | `validation_data.zip` + `validation_triple.json` (Hugging Face) | `ham/dentex/` |

GitHub'daki MLUA deposunda yalnızca 100 örnek test görüntüsü var. Tam DC1000 setini yukarıdaki Google Drive
bağlantısından indirin.

## 2. Dönüştürme

`egitim` klasöründe bir terminal açın:

```bash
python prepare_data.py hitl   --src "ham/hitl/Teeth Segmentation JSON"
python prepare_data.py dc1000 --src ham/dc1000
python prepare_data.py dentex --src ham/dentex/validation_data --json ham/dentex/validation_triple.json
python prepare_data.py nnunet
```

Her komut ekrana bir özet yazar. `veri/onizleme/` klasöründeki görüntülere bakarak dönüşümün doğru
olduğunu kontrol edin: her dişin üstünde FDI numarası görünür.

## Dikkat edilecekler

- **Diş numaraları:** Teeth Segmentation'daki 1–32 numaraları FDI değil, ABD (Universal) sistemidir.
  Örneğin 1 = sağ üst 20'lik diş (FDI 18), 8 = sağ üst santral (FDI 11), 17 = sol alt 20'lik (FDI 38).
  Betik bunu FDI'ya çevirir. Kaggle'daki PNG maskeleri kullanmayın; PNG'deki piksel değerleri diş numarası
  değil, etiket aracının iç sırasıdır. Betik yalnızca JSON etiketlerini (`ann/*.json`) okur.
- **Karışık dişlenme:** Çocuk röntgenlerinde süt dişi ve altındaki daimi diş aynı numarayla iki ayrı parça
  olarak etiketlenmiş. Bu görüntüler varsayılan olarak dışarıda bırakılır (`--karisik-dahil` ile alınır).
- **Ayrım:** train / val / test ayrımı sabit tohumla (seed 42) bir kez yapılır ve `splits.json`'a yazılır.
  Üç yöntem aynı ayrımı kullanır. nnU-Net için `nnUNet_preprocessed/.../splits_final.json` da üretilir.
- **DENTEX:** Yalnızca bulgulu dişler (gömülü, çürük, derin çürük, periapikal lezyon) etiketlidir. Eğitimde
  kullanılmaz; numaralandırma ve çürük tespiti için dış test setidir.

## 3. nnU-Net eğitimi (kendi ekran kartınızda)

Bir kez kurulum (`egitim` klasöründe, ortam etkinken):

```
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install nnunetv2
```

Eğitim:

```
python train_nnunet.py dis        # diş + FDI
python train_nnunet.py curuk      # çürük
```

Yarıda kalırsa aynı komutu tekrar çalıştırın, kaldığı yerden devam eder. Ekran kartı belleği yetmezse
(`CUDA out of memory`) `--batch 6` ya da `--batch 4` ekleyin. Eğitim sırasında bilgisayarın uykuya geçmesini
kapatın. Sonuçlar `veri/nnUNet_results/` altına yazılır.

## 4. Modeli uygulamaya ekleme (ONNX)

Eğitim bitince:
```
python export_onnx.py dis       # -> models\nnunet_teeth.onnx + nnunet_teeth.json
python export_onnx.py curuk     # -> models\nnunet_lesions.onnx + nnunet_lesions.json
```
Betik modeli ONNX'e çevirir, PyTorch çıktısıyla karşılaştırır ve uygulamanın kendi çıkarım koduyla
test görüntülerinde Dice ölçer (`--test -1` tüm test bölümü). Sonuçlar `veri\sonuclar`, örnek görüntüler
`veri\onizleme\onnx_*.jpg` altına yazılır. Ekran kartı kullanmaz, eğitim sürerken de çalıştırılabilir.
Ardından uygulamayı yeniden başlatın; model seçim listesinde nnU-Net etkin olur.

## 5. Mask R-CNN (diş + FDI)

```
python train_maskrcnn.py --deneme    # 5 dakikalık kurulum denemesi
python train_maskrcnn.py             # asıl eğitim, ardından ONNX ve test (veri\sonuclar\maskrcnn_dis_test.json)
```
torchvision'un COCO ön eğitimli ResNet-50 FPN v2 modeli ince ayarlanır. Görüntüler uzun kenar 1600 piksele
küçültülür, yatay çevirme kullanılmaz. Yarıda kesilirse aynı komut kaldığı yerden devam eder.

## 6. Swin-Unet (diş + FDI ve çürük)

```
python train_swinunet.py dis --deneme      # kurulum denemesi
python train_swinunet.py dis               # 60 epoch, batch 1
python train_swinunet.py curuk --deneme
python train_swinunet.py curuk             # 120 epoch, batch 2
```
Swin-T (ImageNet) ağırlıklarıyla başlatılan resmî Swin-Unet mimarisi. Kayıp: çapraz entropi + Dice,
AdamW, ısınma + kosinüs öğrenme hızı, bf16 karışık duyarlık. Yarıda kesilirse kaldığı yerden devam eder.

## 7. Son değerlendirme

```
python degerlendir.py hepsi      # ~1 saat; ya da tek tek: benzerlik, numara, curuk, dolgu
```
Uygulamadaki ONNX modelleriyle (CPU) ölçer ve rapor tablolarını `veri\sonuclar\degerlendirme_ozet.md` dosyasına yazar:
- **benzerlik**: test görüntüleri eğitimdekilerin kopyası mı (küçültülmüş görüntülerin çapraz korelasyonu)
- **numara**: anatomik sıra ile FDI numara düzeltmesi (`pipeline/numaralama.py`), önce/sonra ve diş sayısına göre
- **curuk**: diş bölgesi dışındaki ve çok küçük parçaları silen son işlem, nnU-Net + Swin-Unet topluluğu, lezyon düzeyinde duyarlılık/kesinlik
- **dolgu**: klasik restorasyon yöntemi, DentalOPG-1550 uzman kutularıyla (test bölümü)

## 8. Restorasyon tespiti (Faster R-CNN, DentalOPG-1550)

```
python train_restorasyon.py --deneme     # 5 dakikalık kurulum denemesi
python train_restorasyon.py              # 24 epoch, ~1-1,5 saat; ONNX ve uygulamaya ekleme
python degerlendir.py dolgu-ayar         # klasik eşik kalibrasyonu + tespit modeliyle karşılaştırma (test bölümü)
```
Pakistan + Tayland setiyle de eğitmek için (ilk modelden ince ayar, ~1,5 saat; ilk model models\eski'ye saklanır):
```
python train_restorasyon.py --pk --deneme
python train_restorasyon.py --pk
```
İmplantı da öğretmek için (ikinci modelden ince ayar, ~1,5 saat; ikinci model models\eski'ye saklanır):
```
python train_restorasyon.py --implant --deneme
python train_restorasyon.py --implant
```
İmplant etiketi yalnızca Pakistan + Tayland setinde var; bu yüzden implant başarısı yalnızca bu setin
doğrulama/test görüntülerinde ölçülebilir (`dis_test.py restorasyon`, model implantı tanıyorsa ayrı satır basar).

`--implant` modeli implantları zayıf buldu (önceki modeller implantı arka plan saymıştı). Bu yüzden ayrı bir
implant dedektörü eğitilir (yalnız Pakistan + Tayland, kutu başlıkları COCO'dan; ~1-1,5 saat):
```
python train_restorasyon.py --yalniz-implant --deneme
python train_restorasyon.py --yalniz-implant
python dis_test.py restorasyon --kaydet    # türe özel eşikler: doğrulamada seçilir, test bölümünde ölçülür
```
`models\implant_dedektor.onnx` varsa uygulama implantları ondan, diğer restorasyonları ana modelden alır.

Kron/dolgu ayrımı: model büyük bir dolguyu kron sanabilir. Kron dişin tacını bir kenardan öbür kenara sarar, dolgu
tacın bir bölümünü doldurur. `dis_test.py restorasyon` her 'kron' kutusundaki metalin, diş haritasındaki dişin
genişliğine (ya da boyuna) oranını ölçer; bu orana bir eşik koyan kuralı Pakistan/Tayland doğrulama bölümünde
seçer (dolgu ve kron F1 ortalaması; belirgin iyileşme yoksa kural eklenmez), test bölümünde ve MOPG-7'de ölçer.
`--kaydet` seçilen kuralı `restorasyon_dedektor.json` içine `kron_kurali` olarak yazar (önceki tanım `models\eski`).

İmplant etiket incelemesi (`python implant_incele.py`): eğitim bölümündeki implantlar çoğunlukla yakın çekim /
kırpılmış ya da 90° döndürülmüş kopyalarda (kutular panoramiktekinin ~3 katı geniş); doğrulama/test bölümleri tam
panoramik. Bu yüzden implant dedektörü döndürülmüş kopyaları çıkarır ve görüntüleri rastgele küçülterek eğitilir.

Dolgu, kron (köprü dahil), kanal dolgusu (ve `--implant` ile implant) kutuları öğrenilir. Uygulamada her kutunun içindeki radyoopak malzeme
Otsu eşiğiyle ayrılır; model varsa çürük modelleri restorasyonları klasik yöntem yerine buradan alır.

## 9. Dış test (eğitimde görülmemiş veri setleri)

Veriler `egitim\ham` altında: `dentex` (Türkiye), `mopg7` (Bangladeş), `restorasyon_pk` (Pakistan + Tayland).
```
python dis_test.py numara curuk --curuk-modelleri swinunet --cekirdek 6   # eğitim sürerken (~1 saat)
python dis_test.py restorasyon                                            # tespit modeli eğitildikten sonra (~20 dk)
python dis_test.py curuk                                                  # nnU-Net ve birleşim (~3 saat, gece)
```
Her bulgu türü için duyarlılık, kesinlik ve F1 (hedef 0,70); eğitim görüntülerinin kopyası olabilecek görüntüler
otomatik çıkarılır. Sonuçlar `veri\sonuclar\dis_test_ozet.md`, örnekler `veri\onizleme\dis_test`.

## 10. Diş düzeyinde çürük sınıflandırıcı (çok kaynaklı)

Her diş kesilir ve "bu dişte çürük var mı?" diye sorulur. DC1000 + DentalOPG + MOPG-7 ile eğitilir; DENTEX dış test.
```
python train_curuk_dis.py --deneme     # ~5 dk
python train_curuk_dis.py              # kırpıntılar (~30-40 dk) + eğitim (~30-40 dk) + eşik + ONNX
python dis_test.py curuk --curuk-modelleri swinunet   # diş düzeyinde dış test, eski piksel modeliyle yan yana
```
Uygulamada lezyon listesinde "Diş düzeyinde sınıflandırıcı" seçeneği olarak görünür.

DENTEX eğitim bölümünü de katmak için (training_data.zip içindeki tam etiketli klasör ham\dentex altına açılır):
```
python train_curuk_dis.py --dentex --deneme && python train_curuk_dis.py --dentex
```
Bu sürümde DENTEX artık dış test değildir; tamamen dış sonuç önceki sürümünkidir (models\eski\dis_curuk_v1).
