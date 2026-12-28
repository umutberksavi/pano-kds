# Pano-KDS: panoramik röntgen için klinik karar destek prototipi

Panoramik dental röntgende dişleri bulur ve FDI'ya göre numaralandırır. Çürük ve restorasyonları
(dolgu, kanal dolgusu, kron) işaretler, her diş için radyografik kemik kaybını ölçüp evrelendirir.
Sonuçları bir hekimin uzaktan inceleyip onaylayabileceği paylaşılabilir bir vaka sayfasına ve PDF
rapora dönüştürür.

> Araştırma prototipidir, tanı koymaz. Gerçek hasta görüntüsü kullanacaksanız anonimleştirin (KVKK).

![ekran](docs/ekran.png)

## Bilgisayarınızda çalıştırma

Uygulama yalnızca sizin bilgisayarınızda çalışır. İnternete bağlanmaz, yüklenen röntgenler bilgisayarın
dışına çıkmaz. Gerekenler: **Python 3.12** (64-bit). Windows kurulum dosyası:
https://www.python.org/downloads/release/python-31210/ ("Windows installer (64-bit)"). Daha yeni Python
sürümleri (3.14 ve sonrası) için bazı paketlerin kurulum dosyası yok; başlatıcı bilgisayarınızda kurulu
3.12'yi kendisi seçer.

- **Windows:** `baslat.bat` dosyasına çift tıklayın.
- **Mac / Linux:** terminalde `./baslat.sh`
- **Elle:** `pip install -r requirements.txt` ve ardından `python app.py`

İlk açılışta gerekli paketler kurulur (bir kez, birkaç dakika). Ardından tarayıcı kendiliğinden
`http://127.0.0.1:7860` adresini açar.

### Eğitilmiş modeller

Modeller (ONNX) GitHub'ın 100 MiB dosya sınırını aştığı için depoda değil, **Releases** sayfasındadır.
`pano-kds-modeller.zip` dosyasını indirip proje klasörüne açın; içindeki dosyalar `models` klasörüne yerleşir.
Modeller olmadan da uygulama örnek vakalarla çalışır.

Soldan bir **örnek vaka** seçip **Analiz et**'e basın. Örnekler SynPano-BL sentetik setinden gelir ve
**Demo (hazır etiket)** diş modeliyle çalışır. Böylece modeller eğitilmeden de uygulamanın bütün akışı
gösterilebilir. Kendi röntgeninizi yüklemek için eğitilmiş bir diş modeli gerekir (bkz. `models/README.md`).

### Derste teletıp gösterimi (aynı Wi-Fi)

`python app.py --lan` (Windows'ta `baslat.bat --lan`) ile başlatın. Ekranda yazan ağ adresini aynı Wi-Fi'ye
bağlı bir telefonda açın. Bilgisayarda analiz edilen vakanın paylaşım bağlantısı telefonda açılır ve hekim
değerlendirmesi telefondan girilebilir. Windows güvenlik duvarı izin isterse "Özel ağlar" için izin verin.

## Özellikler

| Bölüm | Ne yapar |
|---|---|
| Film görüntüleyici | Yakınlaştırma (tekerlek), kaydırma (sürükleme), açılıp kapanan katmanlar: diş sınırları, numaralar, kemik seviyesi (CEJ–kret çizgileri), çürük ve restorasyonlar |
| Odontogram | 32 dişlik şema. Her dişte ölçülen kemik seviyesi, açıkta kalan kök (evre rengiyle), dolgu, kron, kanal ve çürük işaretleri görünür. Eksik dişler kesik çizgiyle gösterilir |
| Bulgu tablosu | Diş başına bulgular, kemik kaybı yüzdesi ve evre. Tablo, görüntü ve odontogram birbirine bağlıdır: birinde seçilen diş ötekilerde de vurgulanır |
| Hekim değerlendirmesi (teletıp) | Her analiz bir vaka olur. Paylaşım bağlantısını açan hekim karar ve not girer; geçmiş saklanır |
| Rapor | Türkçe PDF: işaretli görüntü, özet, odontogram, diş tablosu, hekim notu. JSON dışa aktarma |
| Girdi | PNG, JPG, BMP, TIF, DICOM (`pydicom` kuruluysa) |

## Mimari

```
görüntü ─► diş modeli (Mask R-CNN / nnU-Net / Swin-Unet, ONNX) ─► diş maskesi (FDI)
                                   │
                                   ├─► kemik kaybı ölçümü (klasik görüntü işleme, pipeline/bone_loss.py)
                                   ├─► lezyon modeli (nnU-Net / Swin-Unet ONNX ya da klasik restorasyon tespiti)
                                   └─► füzyon: her bulgu tek bir dişe atanır ─► JSON, arayüz, PDF
```

```
app.py                  Flask sunucusu ve API
pipeline/
  models.py             model kayıt defteri, ONNX adaptörleri (kayan pencere, Mask R-CNN), demo modelleri
  bone_loss.py          PCA ekseni + yoğunluk profilleri ile CEJ, kret, apeks ve % kayıp
  restorations.py       eşikleme + morfoloji ile dolgu, kron ve kanal dolgusu tespiti
  analyze.py            akışın tamamı ve diş başına bulgu üretimi
  report.py, viz.py     PDF rapor ve işaretli görüntü
  io_utils.py           görüntü ve DICOM okuma
static/                 arayüz (HTML, CSS, JS; derleme adımı yok)
models/                 eğitilmiş ONNX modelleri ve JSON tanımları buraya
samples/                sentetik örnek vakalar
tests/                  python -m pytest -q tests/
egitim/                 veri hazırlama (prepare_data.py) ve ileride eğitim betikleri
```

### API

| Uç nokta | Açıklama |
|---|---|
| `GET /api/models` | Kullanılabilir modeller |
| `GET /api/samples` | Örnek vakalar |
| `POST /api/analyze` | `file` ya da `sample`, `tooth_model`, `lesion_model`, isteğe bağlı `px_per_mm` |
| `GET /api/cases/<id>` | Vaka sonucu ve hekim değerlendirmesi |
| `POST /api/cases/<id>/review` | `{reviewer, decision, note}` |
| `GET /api/cases/<id>/report.pdf` | PDF rapor |
| `DELETE /api/cases/<id>` | Vakayı sil |

## Klasik yöntemlerin sentetik veride doğrulaması

- **Kemik kaybı ölçümü** (SynPano-BL, 45 test görüntüsü, 1284 diş, gerçek diş maskeleriyle):
  ortalama mutlak hata 3,9 yüzde puan, evre doğruluğu %79, kuadratik ağırlıklı kappa 0,91.
- **Klasik restorasyon tespiti** (aynı 45 görüntü): piksel Dice 0,88. Diş düzeyinde dolguların 139'unun
  139'u, kronların 41'inin 36'sı, kanal dolgularının 47'sinin 37'si doğru türde bulundu; 1058 restorasyonsuz
  dişin 8'inde yanlış alarm verdi.

Bunlar sentetik verideki üst sınırdır; gerçek röntgende ayrıca doğrulanmalıdır.

## Sınırlamalar

- Demo modu yalnızca sentetik örneklerde çalışır. Gerçek görüntü için eğitilmiş modeller gerekir.
- Klasik restorasyon tespiti çürük bulmaz; çürük için eğitilmiş lezyon modeli gerekir.
- Vaka paylaşımı bir prototiptir: kimlik doğrulama yoktur. `--lan` açıkken aynı ağda bağlantıyı bilen herkes
  vakayı görebilir; okul veya kafe gibi ortak ağlarda `--lan` kullanmayın.

## Ekip

Görüntü İşleme dersi projesi. Ders sorumlusu: Ahmet Saygılı.

| Üye | Öğrenci no | Depodaki bölümü |
|---|---|---|
| Umut Berk Savi | 2230656010 | Uygulama ve arayüz: `app.py`, `static/`, analiz akışı ve PDF rapor (`pipeline/analyze.py`, `io_utils.py`, `report.py`, `viz.py`) |
| Gökçe Gör | 2230656814 | Görüntü işleme ve model katmanı: FDI numaralama, restorasyon maskeleri, kemik kaybı ölçümü (`pipeline/models.py`, `numaralama.py`, `restorations.py`, `bone_loss.py`, `dis_kirp.py`) |
| Hayrettin Enes Ata | 2230656044 | Eğitim ve değerlendirme: `egitim/` (veri hazırlama, eğitim, dış test), `tests/`, rapor ve sunum (`docs/`) |
