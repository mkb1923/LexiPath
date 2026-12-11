# LexiPath v2 — Multimodal Adaptive Language Tutoring System (`EN -> ES`)

**English-to-Spanish (`EN -> ES`)** uyarlamalı dil öğrenme ve veri madenciliği sistemi: **`100` İspanyolca kelime (`6` konu)**, **`4` modalite** (`Write`, `Listen`, `Speak`, `Visual`), **`500` gerçek Duolingo SLAM `es_en` öğrencisi** üzerinde sıfırdan eğitilmiş/çıkarılmış çok görevli ML & Veri Madenciliği çekirdeği ve yerel **`faster-whisper tiny` + `MFCC-DTW` + `359-D CV k-NN`** algı katmanı.

> Not: Eski v1 (`TR -> EN`, `LR12` + 48 kelime + `/pilot`) ara sınav sürümü yalnız git geçmişinde korunur (bu yeniden yapılandırmadan önceki son kayıt: `3ae135e`); bu çalışma ağacı LexiPath v2 (`EN -> ES`) sürümüdür.

---

## 1. Hızlı Kurulum ve Çalıştırma (Windows)

1. **`Kurulum.cmd`** (ilk seferde internet erişimiyle çalıştırın):
   - `.venv` (Python 3.13) ortamını oluşturur, `requirements-v2.txt` paketlerini kurar ve `src/setup_v2_offline.py --download-if-missing` ile `faster-whisper tiny` ve MiniLM (metin gömme) ağırlıklarını yerel önbelleğe indirip tüm V2 model dosyalarını doğrular.
2. **`Baslat.cmd`** (sonraki tüm çalıştırmalarda tamamen çevrimdışı):
   - Arka planda `http://127.0.0.1:8765` sunucusunu açar, V2 `/api/health` denetimini yapar ve tarayıcıyı başlatır.

Linux/macOS için eşdeğer komutlar:
```bash
python3.13 -m venv .venv && .venv/bin/pip install -r requirements-v2.txt
.venv/bin/python src/setup_v2_offline.py --download-if-missing
.venv/bin/python src/launch_tutor.py   # ya da: .venv/bin/python src/app_server.py (http://127.0.0.1:8765)
```
Whisper ve MiniLM önbellekleri (`outputs/v2_models/whisper_cache`, `outputs/v2_models/text_embed_minilm`) boyutları nedeniyle depoda yoktur; kurulum adımı bunları indirir. Yerel öğrenci veritabanı (`data/v2/lexipath_students.sqlite3`) ilk çalıştırmada oluşur ve `.gitignore` ile dışarıda tutulur. Gizli anahtar/`.env` gerektirmez.

### Model Kurulumu (Whisper ve MiniLM)

Konuşma (Speak) ve ilgi modelinin anlam benzerliği için iki küçük model gerekir. Bunlar boyutları nedeniyle depoda **yoktur** ve `.gitignore` ile dışarıda tutulur:

| Model | Konum | Kullanım |
|---|---|---|
| `faster-whisper tiny` | `outputs/v2_models/whisper_cache/` | Telaffuz/ASR (Speak) |
| MiniLM (metin gömme, ~23 MB) | `outputs/v2_models/text_embed_minilm/` | İlgi modeli, sözlük dışı kelimeler |

**Windows:** `Kurulum.cmd` dosyasını çift tıklayarak çalıştırın (internet gerekir; `huggingface.co` erişilebilir olmalı). Yalnızca modelleri indirmek için proje klasöründe:
```powershell
.\.venv\Scripts\python.exe src\setup_v2_offline.py --download-if-missing
```
Çıktıda `ready: True` görmelisiniz. Sonrasında `Baslat.cmd` tamamen çevrimdışı çalışır. Modeller eksikse Speak puanlaması ve anlam benzerliği testleri başarısız olur; bu beklenen davranıştır.

### Doğrulama ve Testler
```powershell
node --check web/static/app.js
.\.venv\Scripts\python.exe -m unittest discover -s src -p "test_*.py" -v
.\.venv\Scripts\python.exe src\setup_v2_offline.py
.\.venv\Scripts\python.exe src\build_v2_submission.py --dry-run
```

---

## 2. Mimari ve Model Kökeni Özeti

- **Sıfırdan `slam_es_en_500` Üzerinde Eğitilenler:**
  - `HistGradientBoostingClassifier` (ceteris-paribus `monotonic_cst=-1` on `dt`, `DEV Log-Loss=0.4026`, blind `TEST Log-Loss=0.4060` vs `v1_lr12 0.4192`)
  - `Extended HLR` + `MLP` + `RandomForest` (canlı 4 modelli komite; aralarındaki fark $\sigma$ yalnız ekranda gösterilir, seçimde kullanılmaz: DEV'de HGB olasılığına bilgi eklemiyor, log-loss 0.4026 → 0.4026)
  - `HistGradientBoostingRegressor` (kaynak alıştırma süresi proxy'si / `Exercise RT Proxy`, `DEV ρ=0.411`)
  - `ElasticNet` (soğuk başlangıç İspanyolca kelime zorluğu, 785 kelime 5-fold CV `ρ=0.365`)
  - `K-Means (k=3)` + `GMM` + `PCA` + `Isolation Forest` (6D davranışsal profilleme). Üretimde `unsupervised_v2_2`: gruplar v2.1 K-Means merkezleri, öğrencinin gruba üyeliği ise ham profil ve cevap sayılarından hesaplanan olasılık (sıcaklık T=2,5, TRAIN'de ayarlandı); tur planı grup merkezlerini bu olasılıklarla karıştırır. DEV'de 12/36 cevapta son gruba uyum 0,62/0,67 → 0,67/0,75. Gruplar doğal küme değil, sürekli bir dağılımın üç kademeye bölünmesidir (6 boyutta silüet 0,26; aynı kovaryanslı tek Gauss bulutu 0,19).
  - Profil güveni = 6 boyutun ortalaması (1/6)·Σ e_j/(e_j+m_j), m=6 (istikrar için 3); Write/Listen için tüm cevaplar sayılır, böylece çok kanıtla grup payı 0'a yaklaşır.
  - `Apriori` eş-hata kuralları (`566` kural) tanımlayıcı veri madenciliği sonucu olarak tutulur ve ekranda "popülasyon örüntüsü" diye gösterilir; **seçime ağırlığı 0**. Aynı öğrenci içinde bakıldığında (DEV, Mantel-Haenszel) işaretli kelimeler daha fazla hata almıyor (0,87; gün düzeyi kurallarda 0,96, %95 GA 0,81–1,14). Raporlanan TEST 1,189× öğrenci yeteneği etkisidir. Ayrıntı: `outputs/v2_models/apriori_validation_v3.json`.
- **Yerel Sinyal & Görsel İşleme (SLAM Dışı):** `359-D HSV+HOG+RGB+Hu` + Cosine k-NN görsel çeldirici seçici, `13-coeff MFCC-DTW` akustik benzerlik (`>= 0.30` akustik eşik).
- **İlgi Sohbeti (Onboarding, ekip yazımı veri):** `TF-IDF (kelime + karakter n-gram) + konu sözlüğü sayımları + MiniLM anlam benzerlikleri → One-vs-Rest kalibre (sigmoid) LogisticRegression` çok etiketli ilgi sınıflandırıcı. Anlam bloğu: küçük, önceden eğitilmiş bir metin anlam modeli (`sentence-transformers/all-MiniLM-L6-v2`, sıkıştırılmış ONNX, 23 MB, Apache-2.0, tamamen çevrimdışı; `onnxruntime` + `tokenizers` ile çalışır, yeni paket yok) cümleyi ve her konunun sözlük kelimelerini aynı anlam uzayına taşır; her konu için "en yakın kelime eşleşmesi" ve "cümle–konu merkezi" benzerliği (12 özellik) modele girer. Böylece sözlükte olmayan kelimeler ("hamster", "sushi", "grandkids") en yakın konuya bağlanır; hiçbir konuya yakın olmayan ilgi zorla bir konuya bağlanmaz (karar yine kalibre olasılık ve %45 eşikle verilir). Anlam ağırlığı ve C yalnız eğitim verisinde 5-fold CV ile seçildi. Model dosyası yoksa paketteki anlam bloğu olmayan yedek model kullanılır. Öğrencinin her cevabı 6 konu için olasılık üretir; olasılıklar noisy-OR ile (öncel ağırlık 1,0) ilgi profiline toplanır ve ≥ %40 olan konular önerilir. Eğitim verisi: `interest_utterances_en.json` (296) + `..._extra.json` (282) = 578 cümle; hepsi ekip/AI tarafından yazıldı, gerçek öğrenci verisi değil. Metrikler (`outputs/v2_models/interest_model_v2.json`): 5-fold CV micro-F1 0,90 (anlam bloğu olmadan 0,82), eski holdout 0,93 (%95 GA 0,88–0,97; önceki model 0,89). **Sözlükteki hiçbir kelimeyi içermeyen kör set** (`..._unseen.json`, 72 cümle): 0,91 (GA 0,86–0,96; anlam bloğu olmadan 0,18). Sınırlılık: katalogda olmayan ilgiler (spor, anime gibi) yalnız en yakın katalog konusuna bağlanabilir ya da hiçbir konuya bağlanmaz; veri gerçek öğrencilerden gelmediği için gerçek kullanımda başarı ölçülmeli. Yeniden eğitim: `python src/train_interest_model.py`.
- **Görsel İlgi Panosu (Onboarding):** 12 resim (her konudan 2). Seçim gözetimsiz: 359-D görüntü vektörlerinde konunun **medoidi** (en tipik resmi) + ona en uzak resim. Öğrencinin beğenileri ve resme bakma süreleri toplanır; süreler her öğrenci için ayrı kurulan **2 bileşenli Gaussian Mixture** (log süre) ile "göz attı / ilgilendi" diye kümelenir. Görsel profil, sohbet profiliyle noisy-OR ile birleştirilir (`src/visual_interest.py`). Beğenilen resimler "favori kelimeler" olarak kaydedilir.
- **Kelime × mod bilgisi:** Her kelime için Write, Listen, Speak ve Visual başarısı ayrı tutulur (son 4 cevap, Beta(1,1) düzeltmeli). Kelime seçiminde yalnız Write ile Listen karşılaştırılarak (Speak mikrofonsuz atlanabildiği, Visual 4 şıklı olduğu için ölçek dışı) `mode_need = 0.35 × (diğer çekirdek mod − bu mod) − 0.35 × (bu mod − diğer çekirdek mod)` faydaya eklenir: kelimenin zayıf olduğu modda öne çıkar, zaten iyi olduğu modda geri plana düşer. Simülasyon (her kelimenin bir zayıf modu, 4 tohum): tekrar sorularının kelimenin zayıf moduna denk gelme oranı %78 → %94. "Mastered" için artık Write ve Listen'da ayrı ayrı geçmek (her birinde son cevap doğru) gerekir; kelime haritasında eksik mod W/L harfiyle gösterilir.
- **Tek akışlı tanışma:** Sohbet 2 soru sorar (sadece yazı), son turda resimler sohbetin içinde açılır. Ardından "Şu konularla başlıyoruz" onay kartı çıkar: isim + önerilen konular → "Start with these topics". "Change topics" konu ekranını açar, "I'd rather choose topics myself" sohbeti atlayıp doğrudan konu seçtirir.
- **İlgiye Göre Kelime Seçimi:** Kelime fayda skoruna küçük bir ilgi bonusu eklenir: `0.20 × (konu ilgisi − seçili konuların ortalaması)`, panoda beğenilen resmin kelimesine `+0.15`, beğenilen resme görsel olarak en yakın 3 kelimeye (CV k-NN, aynı konu) `+0.05`. Tanılama testi en çok ilgilenilen konuyla başlar. Pratikte her turun 4. cevabından sonra (turda bir kez) "Bu konunun kelimelerini seviyor musun?" sorulur; cevap ilgi profilini çevrimiçi günceller (`0.3` adımla). Simülasyonda favori konu payı ~%33'ten ~%45–59'a çıkar; geri kalan konular da çalışılmaya devam eder.
- **İlerleme ve Geri Bildirim:** (1) Kelime haritası: her kelime için *yeni / öğreniliyor / tekrar zamanı / öğrenildi* durumu, HGB hatırlama tahmininden hesaplanır (öğrenildi = en az 2 doğru, son cevap doğru, Write ve Listen ayrı ayrı geçildi, **7 gün sonrası için tahmini hatırlama ≥ %80**; tekrar zamanı = şu anki tahmini hatırlama < %70 **veya** son cevaptan beri tahmin en az 6 puan düştü). HLR yarı ömrü artık kural olarak kullanılmıyor: SLAM'de tekrar aralıkları çok kısa olduğu için (medyan 0,44 gün) yarı ömür veriden öğrenilemiyor (DEV medyanı 119 gün). HLR yalnız 28 günü aşan, eğitim verisinde olmayan aralıklarda HGB tahminini uzatmak için kullanılır. (2) 12 saatten uzun aradan sonra "tekrar hoş geldin" özeti ve tekrar zamanı gelen kelimeler. (3) Yanlış cevap başka bir katalog kelimesiyse ya da İngilizcesi yazıldıysa hedefli açıklama yapılır; karıştırılan kelime tekrar kuyruğuna girer. (4) Seçili bir konunun yarısı öğrenilince, ilgi profiline göre sıradaki konu önerilir (`POST /api/learners/<id>/topics`).
- **Kelime fayda formülü (seçim):** yalnız bilgi taşıdığı gösterilen sinyaller: HGB hatırlama olasılığı (öğrenme bölgesi p*=0,70 + onarım ihtiyacı), son görülmeden geçen süre, görsel tekrar kuyruğu, ipucu sonrası kontrol (+0,15), karıştırılan kelime (+0,10), ilgi ve mod bonusu. Yeni kelimelerde hedef p=0,82 (tanıtım kartından hemen sonra sorulduğu için önce kolay kelimeler). Komite farkı, tepki süresi (TEST R² 0,14) ve Apriori ekranda gösterilir ama toplam faydaya girmez. Görsel şıkların sırası her soruda karışır.
- **Uygulamanın kendi görevinde ölçüm:** `python src/evaluate_app_logs.py` gerçek uygulama cevaplarından (yerel SQLite) mod bazında kalibrasyon çıkarır (`outputs/app_eval/app_calibration.json`). İlk ölçüm (11 deneme öğrencisi, az veri): tanılamada Write için tahmin %73 / gerçek %27 (tanıtım kartı olmadan soğuk soru); pratikte Write %65 / %56, Listen %66 / %84, Speak %68 / %24. SLAM'deki kalibrasyon bu göreve doğrudan taşınmıyor; gerçek öğrenci verisi biriktikçe mod bazında yeniden kalibrasyon yapılmalı.
- **Dış Hazır Algı Omurgası:** `faster-whisper tiny` (telaffuz için `language="es"`, `local_files_only=True`).

---

## 3. Ana Belgeler ve Çıktılar

- [docs/requirements_v2.md](docs/requirements_v2.md) — Gereksinimler ve RTM izlenebilirlik matrisi (`FR-01..12`, `NFR-01..06`, `MLR-01..12`)
- [docs/kademe_1_final_report.md](docs/kademe_1_final_report.md) — Kademe 1 ve 7+7 algoritma benchmark + blind `TEST` raporu
- [docs/kademe_2_report.md](docs/kademe_2_report.md) — Kademe 2 çok görevli regresyonlar, Apriori kuralları ve 3 parçalı köken raporu
- [docs/hoca_gereksinim_takibi.md](docs/hoca_gereksinim_takibi.md) — Hocanın 30 maddelik isterleri + ara sınav sonrası geri bildirimlerinin güncel V2 karşılık ve kalan işler tablosu
- `outputs/v2_diagrams/01..06_*.{svg,png}` — 6 adet mimari ve ML diyagramı
- `src/build_v2_submission.py` — V2 temiz teslim arşivi (`output/submission/LexiPath_v2_Final.zip`) oluşturucu

---

## Project Authors & Contributors

LexiPath was collaboratively designed and developed
as a university course project by the following team:

- Mustafa Kemal Bozkurt
- Mehmet Ertugrul Ünal
- Eren Katırcıoglu
- Hasan Yunus Zengin

This repository showcases the collaborative work
of the project team.
