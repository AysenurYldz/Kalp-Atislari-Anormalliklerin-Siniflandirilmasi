# Kalp Atışları Anormalliklerin Sınıflandırılması

## Proje Özeti
Kalp hastalıkları dünya genelinde en yüksek ölüm nedenleri arasında yer almaktadır ve erken teşhis tedavi başarısını artırır. Bu çalışmada stetoskop ile kaydedilmiş kalp sesleri, MFCC (Mel-Frequency Cepstral Coefficients) öznitelikleri ve LSTM tabanlı derin öğrenme modelleri kullanılarak normal, üfürüm (murmur) ve artefakt (artifact) sınıflarına ayrılmıştır. Proje Google Colab ortamında, Jupyter Notebook'lar ile geliştirilmiştir.

## Veri Seti
Kaggle üzerinde açık erişimli **Heartbeat Sounds** veri seti kullanılmıştır: [Heartbeat Sounds Dataset](https://www.kaggle.com/datasets/kinguistics/heartbeat-sounds)

Veri seti iki alt kümeden (set_a ve set_b) oluşur; `set_a.csv`, `set_b.csv` ve `set_a_timing.csv` dosyaları etiketleri ve S1/S2 kalp sesi zamanlamalarını içerir. Notebook çıktılarına göre etiketli kayıtların dağılımı şöyledir:

| Etiket | Kayıt sayısı |
|---|---|
| normal | 351 |
| murmur | 129 |
| extrastole | 46 |
| artifact | 40 |
| extrahls | 19 |
| **Toplam etiketli** | **585** |
| Etiketsiz (unlabel) | 247 |

Sınıflandırmada etiketler üç sınıfa indirgenmiştir:
- **artifact** (0)
- **murmur** (1)
- **normal** (2): normal, extrahls ve extrastole kayıtları birlikte

Sınıf dağılımı dengesiz olduğundan eğitimde sınıf ağırlıkları kullanılmıştır (artifact 4,82; murmur 1,49; normal 0,47).

## Yöntem

### Veri Keşfi (`veri_keşfi.ipynb`)
- set_a ve set_b etiket dosyalarının birleştirilmesi ve sınıf dağılımının incelenmesi
- Örnek kayıtların dalga formu, örnekleme hızı ve süre bilgilerinin incelenmesi
- MFCC, log-mel spektrogram ve farklı DCT tiplerinin (dct_type=2, dct_type=3) görselleştirilmesi
- Onset (başlangıç) tespiti, geri izleme (backtrack), RMS ve CQT tabanlı onset gücü analizleri

### Ön İşleme ve Öznitelik Çıkarımı
- Kayıtlar Librosa ile 22.050 Hz örnekleme hızında ve en fazla 10 saniye olacak şekilde yüklenir; daha kısa kayıtlar sıfırlarla doldurulur.
- Her kayıttan 25 MFCC katsayısı çıkarılır ve zaman ekseni boyunca ortalaması alınarak (25, 1) boyutlu bir öznitelik vektörü elde edilir.
- Her sınıf için dalga formu, FFT spektrumu, STFT spektrogramı (n_fft=2048, hop_length=512) ve MFCC görselleri üretilmiştir.
- Etiketler one-hot kodlanır; veri %80 eğitim / %20 test olarak, eğitim kısmı ayrıca eğitim / doğrulama olarak bölünür (random_state=42).

### Model 1: Çift Yönlü LSTM (`LSTM.ipynb`)
- Bidirectional LSTM (128 birim, dropout 0,05, recurrent dropout 0,20)
- Dense (128, ReLU) + Dropout (0,3) + Dense (128) + Dense (64) + Dense (64) katmanları
- Flatten ve 3 sınıflı Softmax çıkış katmanı
- Toplam 199.747 parametre
- Kayıp: categorical cross-entropy, optimizasyon: Adam; öğrenme oranı her epokta 1e-3 x 0,8^epok olacak şekilde azaltılır (LearningRateScheduler), en iyi ağırlıklar ModelCheckpoint ile saklanır
- 40 epok, batch size 3, sınıf ağırlıklı eğitim

### Model 2: CNN + LSTM (`LSTM_Model 2.ipynb`)
- Üç adet Conv1D bloğu (2048, 1024, 512 filtre, kernel 5) ve her birinin ardından MaxPooling1D ve BatchNormalization
- İki LSTM katmanı (256 ve 128 birim)
- Dense (64) + Dropout (0,5) + Dense (32) + Dropout (0,5) + 3 sınıflı Softmax
- Toplam 14.130.371 parametre
- Adam (öğrenme oranı 1e-4), EarlyStopping (val_accuracy, patience 20, en iyi ağırlıklara dönüş), batch size 8, en fazla 250 epok (eğitim 55. epokta durmuştur)
- Notebook'ta gürültü ekleme, kaydırma, zaman esnetme ve perde kaydırma için veri artırma fonksiyonları tanımlanmıştır; eğitimde kullanılmamıştır.

## Sonuçlar
Aşağıdaki değerler notebook'lardaki kayıtlı çıktı hücrelerinden alınmıştır.

**Model 1 – Çift Yönlü LSTM** (`LSTM.ipynb`, test kümesi, 117 örnek):

| Sınıf | Precision | Recall | F1-score | Örnek |
|---|---|---|---|---|
| artifact | 1,00 | 0,88 | 0,93 | 8 |
| murmur | 0,37 | 0,59 | 0,46 | 22 |
| normal | 0,88 | 0,76 | 0,81 | 87 |
| **Doğruluk** | | | **0,74** | 117 |

**Model 2 – CNN + LSTM** (`LSTM_Model 2.ipynb`):
- Ayrılmış 47 örneklik küme üzerindeki sınıflandırma raporu: doğruluk 0,79; murmur sınıfında recall 0,36, normal sınıfında recall 0,97.
- 117 örneklik küme üzerinde `evaluate` çıktısı: doğruluk 0,8376. Bu küme eğitim sırasında doğrulama ve erken durdurma için de kullanıldığından bağımsız test sonucu olarak değerlendirilmemelidir.

Her iki modelde de en zayıf sınıf murmur'dur.

## Literatürde Öne Çıkan Çalışmalar
> Heart sound classification using wavelet transform and incremental self-organizing map
> Yazarlar: Zümray Dokur, Tamer Ölmez
> Veri seti: Heartbeat sound dataset
> Öznitelik: discrete wavelet transform (DWT), wavelet transform feature selection
> Sınıflandırma: Artificial neural networks (ANN), incremental self-organizing map (ISOM)
> Sonuç: ISOM 0.79 AUC, MFCC 0.68 AUC

> Deep attention-based neural networks for explainable heart sound classification
> Yazarlar: Fengquan Dong, Zhenyu Dai, Wolfgang Nejdl, Yoshiharu Yamamoto, Björn W. Schuller
> Veri seti: Heart Sounds Shenzhen (HSS) database
> Öznitelik: log-mel spektrogram; sınıflandırma: Recurrent Neural Networks (RNNs)
> Sonuç: CNN 0.73 AUC, LSTM-RNN 0.60 AUC, GRU-RNN 0.70

> Heartbeat sound classification using Mel-frequency cepstral coefficients and deep convolutional neural network
> Yazarlar: Shamik Tiwari, Varun Sapra, Anurag Jain
> Veri seti: Heartbeat sound dataset
> Öznitelik: MFCC, Fourier transform (FT), discrete cosine transform (DCT)
> Sınıflandırma: Convolutional Neural Network (CNN)
> Sonuç: CNN 0.91 AUC

## Kurulum ve Çalıştırma
1. Veri setini Kaggle'dan indirin ve Google Drive'a yükleyin. `LSTM.ipynb` ve `LSTM_Model 2.ipynb` sınıf klasörleri (`normal`, `murmur`, `extrastole`, `artifact`, `extrahls`, `unlabel`) içeren bir dizin bekler; `veri_keşfi.ipynb` ise orijinal `set_a`, `set_b` klasörleri ve CSV dosyalarıyla çalışır.
2. Notebook'ları Google Colab'da açın ve Drive bağlantısını yapın.
3. Notebook'lardaki `data_path` / `INPUT_DIR` değişkenlerini kendi Drive yolunuza göre düzenleyin.
4. Hücreleri sırayla çalıştırın.

Notebook'lar TensorFlow / Keras 2.12 ile çalıştırılmıştır.

## Klasör Yapısı

```
├── veri_keşfi.ipynb        # Veri keşfi, sinyal ve öznitelik görselleştirmeleri
├── LSTM.ipynb              # Çift yönlü LSTM modeli
├── LSTM_Model 2.ipynb      # CNN + LSTM modeli
└── README.md
```

## Kullanılan Teknolojiler
- Python
- TensorFlow / Keras
- Librosa
- NumPy, Pandas, SciPy
- scikit-learn
- Matplotlib, Seaborn
- Google Colab
