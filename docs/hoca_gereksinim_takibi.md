# Hocanın İsterleri — Güncel V2 Takip ve Kapanış Belgesi (`EN -> ES`)

Bu belge, dönem başındaki **30 maddelik ders/proje isterlerini** ve **ara sınav sonrası geri bildirimleri** güncel **LexiPath v2 (`main` / `kademe-2`)** kod tabanı, modelleri ve raporlarıyla tek yerde eşlemek için hazırlanmıştır.

> **Not (Kişisel Veri & Teslim Kapağı):** Depo geçmişi temizliği gereği grup üyelerinin ad, soyad ve öğrenci numaraları kod deposuna yazılmamıştır; **nihai teslim PDF raporunun kapak sayfasına** eksiksiz eklenecektir.

---

## 1. Hocanın Orijinal 30 Maddesi → Güncel V2 Karşılığı

Durum göstergeleri: **✅ Karşılanıyor** · **⚠️ Final tesliminde tamamlanacak** · **— Ekip / idari adım**

| # | Hocanın İsteği | Güncel V2 Karşılığı & Kanıt | Durum |
|---|---|---|---|
| **1** | Gereksinimler ve işlevler | `docs/requirements_v2.md` içinde resmi `FR-01..12`, `NFR-01..06`, `MLR-01..12` ve RTM izlenebilirlik matrisi tanımlı. | ✅ |
| **2** | Blok diyagram | `outputs/v2_diagrams/01_system_architecture_and_requirements.{svg,png}` ve diğer `02..06` teknik diyagramlar (`web` arayüzünde `"How It Works"` sekmesinde canlı). | ✅ |
| **3** | İşlevleri supervised / unsupervised olarak ifade etme | **Denetimli:** `HistGradientBoostingClassifier`, `Extended HLR`, `MLP`, `RandomForest`, `HistGradientBoostingRegressor` (Exercise RT Proxy), `ElasticNet` (Soğuk Başlangıç) + 7 model benchmark (`train_v2_benchmarks.py`). **Denetimsiz / Madencilik:** `K-Means`, `GMM`, `PCA`, `Isolation Forest` + 7 yöntem benchmark ve `Apriori` (`566` eş-hata kuralı). | ✅ |
| **4** | Her blok bir ML görevi olsun | Mimari diyagramdaki (`01`) her öğrenme/puanlama bloğu gerçek bir ML veya sinyal/örüntü görevine karşılık gelir; V1'deki salt ekran akışı şeması (`ogrenci_akisi.svg`) kaldırılmıştır. | ✅ |
| **5** | Blok girdisinin yapısı | `temporal_features.py` (DAS3H pencereleri `1h/1d/7d/all`, `Δt`, `OOF` kelime zorluğu), `profiles_v2.py` (6D davranışsal vektör), `kademe2_models.py` (RT / dilsel öznitelikler / hata sepetleri), `speech_scoring.py` (16 kHz ses + 13 MFCC), `vision_embeddings.py` (359-D CV vektörü) açıkça tanımlı. | ✅ |
| **6** | Blok çıktısının yapısı | `p_correct` + `HLR Tail Decay`, `half_life_days`, `4` modelli komite belirsizliği `σ`, `Exercise RT Proxy`, `Provisional Group` + `GMM` olasılıkları + `PCA` koordinatı, `Pronunciation Score` (`asr_matched` + `acoustic_passed`), `Visual Distractor` k-NN seçimi. | ✅ |
| **7** | Python uygulaması | Modüler Python/Flask uygulaması (`src/*.py`), tek tık kurulum/başlatma (`Kurulum.cmd` → `Baslat.cmd`), **`65/65` birim testi** ve `node --check web/static/app.js` geçiyor. | ✅ |
| **8** | Kodun ve çıktının her bölümünü açıklayan rapor | Teknik içerik `docs/kademe_1_final_report.md` ve `docs/kademe_2_report.md` içinde hazır; **tüm V2 kod/çıktı kesitlerini birleştiren nihai teslim PDF raporu** en son adımda derlenecek. | ⚠️ |
| **9–10** | Ayrıntılı etkileşim senaryosu | V2'de 12 soruluk tanı oturumu, İlk Karşılaşma Kartı, ipucu / bilmiyorum desteği, 4 modaliteli tur ve Demo Zaman Simülasyonu (`+1h .. +90d`) çalışıyor; **adım adım yazılı final senaryosu** nihai PDF raporuna yazılacak. | ⚠️ |
| **11** | Ses, görsel, metin modaliteleri | `Write` (yazma), `Listen` (İspanyolca ses → yazma), `Speak` (mikrofonla telaffuz), `Visual` (İspanyolca ipucuyla 4 seçenekli görsel eşleme) ve ilk karşılaşma kartları aktif. | ✅ |
| **12** | Modalitelerden diyagram görevlerine geçiş | V1'deki boşluk kapatıldı: `Listen`/`Write` doğrudan SLAM modellerine, `Speak` yerel `faster-whisper + MFCC-DTW` hattına, `Visual` yerel `359-D CV Cosine k-NN` ve `+0.35` görsel tekrar önceliğine bağlı (`01` diyagramında açık). | ✅ |
| **13** | Konuların doğru öğrenme yüzdesi | `learning_evidence.py::attempt_summary` ve `TutorEngine.progress()` içinde konu × modalite × aşama (tanı/pratik) yardımsız doğru oranları hesaplanıp özet ekranında gösteriliyor; `p_correct` tahmininden ayrı tutuluyor. | ✅ |
| **14** | Yüzdenin zaman içinde takibi | Cevap serisi, oturum/tur bazlı doğruluk çizelgesi, son 8 deneme geçmişi ve canlı zaman aralığı (`Δt`, `HLR Decay`) takibi mevcut. | ✅ |
| **15** | Öğrenme örüntüleri | `profiles_v2.py` ile 6 boyutlu Empirical-Bayes profili üzerinde `K-Means` + `GMM` yumuşak grup olasılıkları + `Isolation Forest` aykırı örüntü tespiti çalışıyor. | ✅ |
| **16** | Örüntüler daha iyi öğretime yardım etsin | V1'deki "küme seçimi değiştirmez" kısıtı kaldırıldı: 6D profil + küme merkezleri `adaptive_policy.py::compute_round_plan` içinde `Write/Listen` ve `Review/New` slot dağılımını aktif belirliyor; Kademe 2 sinyalleri (görsel kuyruk, RT proxy, belirsizlik `σ`, `Apriori` eş-hata, ipucu sonrası takip) `6` konunun `5`'inde Top-1 kelime seçimini değiştiriyor. | ✅ |
| **17–18** | Tek ZIP/RAR (kod + rapor) | `src/build_v2_submission.py --dry-run` temiz V2 arşiv ağacını doğruladı; **nihai PDF raporu eklendikten sonra** gerçek `output/submission/LexiPath_v2_Final.zip` üretilecek. | ⚠️ |
| **19–21** | Hocanın bağlantısından zamanında gönderim | Final teslim tarihi açıklandığında ekip tarafından gönderim yapılacak. | — |
| **22–25** | Grup bilgileri & tek gönderen | Grup üye ad-soyad-numaraları **final rapor kapağına** eklenecek; tek elden yüklenecek. | ⚠️ |
| **Ek** | Review / survey makale seçmeme | Settles ve ark. (2018) yalnızca zorunlu SLAM veri seti kaynağı olarak referans veriliyor; sunum/raporda örnek makale gerekiyorsa shared-task katılımcı sistem makalelerinden biri ayrıca belirtilmeli. | ⚠️ |
| **26–30** | Sunum, soru-cevap, canlı kod değişikliği | Tüm ekip üyelerinin mimari, V2 dosyaları ve parametre noktaları (tur boyutu, eşikler, politika ağırlıkları) üzerinde canlı kod provası yapması gerekiyor. | ⚠️ |

---

## 2. Ara Sınav Sonrası Geri Bildirimler & V1 → V2 Çözülen Yapısal Sorunlar

1. **Hocanın "Daha Fazla Algoritma / Yöntem" Beklentisi:**
   - **Denetimli:** `LR12` yanına `DAS3H-LR`, `Extended HLR`, `Decision Tree`, `Random Forest`, `MLP Neural Net` ve ceteris-paribus monoton `HistGBDT` eklendi (7 benchmark + blind `TEST` doğrulaması).
   - **Çok Görevli ML & Veri Madenciliği (Kademe 2):** `HistGBDTRegressor` (`Exercise RT Proxy`, `DEV ρ = 0.4114`), `ElasticNet` (785 kelimelik soğuk başlangıç zorluk regresörü), `Apriori` (`566` eş-hata kuralı, blind `TEST` `1.189×` risk oranı) ve 4 modelli canlı komite belirsizliği (`σ`, Q1 `%6.85 → Q5 %38.31` hata ayrımı) eklendi.
   - **Denetimsiz:** `K-Means` yanına `GMM`, `Ward Hiyerarşik Kümeleme`, `DBSCAN/HDBSCAN`, `Spectral Clustering`, `PCA` ve `Isolation Forest` karşılaştırması eklendi.
2. **V1 Çelişkilerinin Tamamen Kapatılması:**
   - `TR -> EN` görev / `en_es` veri uyumsuzluğu → gerçek **`EN -> ES`** (`slam_es_en_500`, `100/100` kelime canonical eşleşmesi) ile sıfırdan kuruldu.
   - Görsel URL cevap sızıntısı ve seçenekte İngilizce kelime sızıntısı kaldırıldı (`option_key` + İspanyolca ipucu + `50/50` eleme).
   - İpuçlu cevaplar ve yazılı fallback kayıtları saf SLAM hatırlama geçmişinden izole edildi; Demo Zaman Simülasyonu gerçek öğrenci SQLite dosyasına dokunmayan in-memory katmana alındı ve `> 7` gün ağaç platosu `HLR Tail Decay` ile 1 yıla kadar sönümlenecek şekilde düzeltildi.
   - Mikrofon puanlaması gerçek insan sesi için kalibre edildi (`MIN_ACOUSTIC_PASS = 0.30`, Gauss DTW `scale = 0.72`, ASR eşiği `0.67` / birleşik `0.56`).
   - Model kökeni **3 net kategoriye** ayrıldı (`SLAM-trained`, `Local Signal & Vision (Non-SLAM)`, `External faster-whisper tiny`).

---

## 3. Final Öncesi Kalan İşler & Açıkça Bilinecek Bilimsel Sınırlar

### Kalan Pratik İşler
- [ ] Diğer ITS sistemleri araştırmasına göre final öncesi ek özellik/iyileştirme yapılıp yapılmayacağına karar verilmesi.
- [ ] Final PDF raporunun üretilmesi (kapakta tüm grup üyeleri, adım adım V2 senaryosu, kod/çıktı bölümleri).
- [ ] `src/build_v2_submission.py` ile son `LexiPath_v2_Final.zip` paketinin alınıp temiz klasörde test edilmesi.
- [ ] Ekip üyelerinin soru-cevap ve canlı kod değişikliği provası yapması.

### Savunmada Şeffafça İfade Edilecek Bilimsel Sınırlar
- **Gerçek insan RCT / 24 saatlik deney yok (`F17`):** Öğrenme artışı bulguları `slam_es_en_500` çevrimdışı deneylerine, blind `TEST` doğrulamasına ve politika ablasyonuna (`5/6` konu Top-1 farkı) dayanır; canlı öğrenci kontrollü deneyi yapılmamıştır.
- **Öğretmen etiketli insan konuşma korpusu yok (`F04`):** Telaffuz eşikleri TTS referansı + kaydırılmış/gürültülü sentetik testlerle kalibre edilmiştir; insan FAR/FRR matrisi gelecek çalışmadır.
- **100 SVG görselinin dilbilimci incelemesi yok (`F18`):** Soyut kavramlarda görsel belirsizlik bulunabilir.
- **Uzun ufuk & dış geçerlik ayrıntıları (`F05`, `F14`):** `HistGBDT` ceteris-paribus monotonluğu (`dt` sabitlenmiş diğer alanlarla) yanında canlı zamanda `1h/1d` pencereleri değiştiği için `HLR Decay` birlikte gösterilir; `strict30` 5-kat `GroupKFold` hiperparametre seçimi sonrası OOF kestirimidir.
