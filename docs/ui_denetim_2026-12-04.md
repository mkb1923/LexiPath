# LexiPath arayüz denetimi: tasarım ve erişilebilirlik

**Tarih:** 4 Aralık 2026
**Kapsam:** Tüm ekranlar, masaüstü (1280×800), İngilizce arayüz.
**Hedef:** WCAG 2.1 AA, ayrıca koyu mod.
**Durum:** Bu belge yalnızca rapordur. Kod değişmedi.

Ekran görüntüleri `docs/ui_audit/` klasöründe. Hepsi deneme veritabanıyla alındı, gerçek öğrenci verisine dokunulmadı.

---

## 1. Kısa özet

- **İyi haber:** Uygulamanın iskeleti erişilebilirliğe yakın.
  - Düğmeler gerçek düğme.
  - Form alanlarının etiketi var.
  - Sayfa bölümleri doğru işaretlenmiş.
  - Normal metinlerin çoğu okunaklı (kontrast ≥ 4.5:1).
  - Sayfa %200 yakınlaştırmada bozulmuyor.
- **Asıl sorunlar dört grupta toplanıyor:**
  1. **Öğrenci ekranında model dili.** HistGBDT, DAS3H, Apriori, GMM, "Causal Update" gibi ifadeler öğrenme ekranının yarısını kaplıyor. "Tüm kitle" hedefi için en büyük engel bu.
  2. **Ekran okuyucu kullanan biri cevabının doğru mu yanlış mı olduğunu duymuyor.** Görsel eşleştirme sorusunu da hiç çözemiyor.
  3. **Kontrast düşük.** Odak halkası, giriş kutusu kenarları ve çubuk grafikler gibi "metin olmayan" parçalar 3:1 sınırının altında.
  4. **Bir öğrenme hatası:** Tahmin kutusu bazı sorularda cevabı ekranda gösteriyor (K1).
- **Tema önerim: "Defter ve Mürekkep".** Sıcak kâğıt zemin, koyu mürekkep metin, tek vurgu rengi olarak kiremit turuncusu, karakterli bir başlık fontu. Koyu modu da var. Ayrıntısı bölüm 6'da.

---

## 2. Erişilebilirlik ve "AA" ne demek?

WCAG, web erişilebilirliğinin uluslararası standardı. Dört ilke üzerine kurulu:

| İlke | Anlamı | Bizdeki karşılığı |
|---|---|---|
| **Algılanabilir** | Bilgi göze, kulağa ya da ekran okuyucuya ulaşmalı | Metin kontrastı, resimlerin yazılı karşılığı, grafiklerin metin özeti |
| **Kullanılabilir** | Her şey yalnızca klavyeyle de yapılabilmeli | Tab ile gezme, odağın görünmesi, açılır pencerenin Esc ile kapanması |
| **Anlaşılır** | Dil ve akış öngörülebilir olmalı | Sade ifadeler, hata mesajları, tutarlı sayaçlar |
| **Sağlam** | Yardımcı teknolojiler öğelerin ne olduğunu ve hangi durumda olduğunu anlamalı | Seçili konu kartının "seçili" diye okunması, durum mesajlarının duyurulması |

**Seviyeler:**
- **A:** En temel koşullar. Bunlar yoksa bazı kişiler uygulamayı hiç kullanamaz.
- **AA:** Yaygın hedef. Kamu ve eğitim kurumlarında çoğunlukla zorunlu. Başlıca ölçüler:
  - normal metin için 4.5:1 kontrast
  - büyük metin ve arayüz parçaları için 3:1 kontrast
  - durum mesajlarının ekran okuyucuya duyurulması
  - %200 yakınlaştırmada içerik kaybı olmaması
- **AAA:** Daha sıkı (örneğin 7:1 kontrast). Bütün bir site için genelde hedeflenmez.

**Seçimin (AA + koyu mod) neyi kapsar?**
- Az gören kullanıcılar
- Renk körleri (anlam yalnızca renkle verilmeyecek)
- Yalnızca klavye kullananlar
- Ekran okuyucu (NVDA, Narrator) kullanan görme engelliler

İşitme engelliler için not: Dinleme ve Konuşma modları doğası gereği sese dayanıyor. Bunlar için "bu modu atla" seçeneği yeterli bir uyarlama olur.

**Ölçemediğim kısım:** Gerçek bir ekran okuyucuyla deneme yapamadım. Bulgular kod incelemesine, tarayıcıda yaptığım klavye denemesine ve otomatik kontrast taramasına dayanıyor. Otomatik tarama sorunların yaklaşık üçte birini yakalar. Uygulamadan sonra NVDA ile kısa bir el testi öneririm.

---

## 3. Ekran ekran bulgular

**Öncelik:** 🔴 Kritik (birilerini durduruyor) · 🟠 Yüksek · 🟡 Orta · ⚪ Düşük

### 3.1 Genel çerçeve (sol menü, üst bar, alt bilgi)

| # | Bulgu | Öncelik | Öneri |
|---|---|---|---|
| G1 | Klavye odak halkası (turuncu `#e7aa55`) beyaz zeminde 2.0:1, sayfa zemininde 1.9:1. Odağın nerede olduğu zor görülüyor (WCAG 1.4.11, 2.4.7). | 🔴 | Odak halkası ≥ 3:1 olmalı. Yeni temada mürekkep renginde, 3 px kalınlıkta, araya boşluk bırakılarak çizilsin. |
| G2 | Üst barda "Kademe 2 Multi-Task ML", altta uzun bir model listesi var. Öğrenciye bir şey anlatmıyor. Alt bilgi kontrastı 3.43:1, sınırın altında. | 🟠 | Teknik bilgi "How It Works" sayfasına taşınsın. Alt bilgi ya kaldırılsın ya ≥ 4.5:1 olsun. |
| G3 | Soldaki adım listesi (Chat → Baseline → Rounds → Analytics) hangi adımda olunduğunu yalnızca renkle gösteriyor. Ekran okuyucu "şu anki adım" bilgisini almıyor. | 🟠 | `aria-current="step"` eklensin, tamamlanan adımlara ✓ simgesi konsun. |
| G4 | Ekran değişince (soru → geri bildirim → özet) odak sayfa gövdesine düşüyor. Klavye kullanıcısı sayfanın başından yeniden geziniyor. | 🟠 | Her ekran değişiminde odak yeni ekranın başlığına taşınsın. |
| G5 | Hiçbir yerde koyu mod ve "hareketi azalt" ayarı yok. Kayıt düğmesi nabız gibi atıyor, kartlar üzerine gelince zıplıyor. | 🟡 | Koyu mod ve `prefers-reduced-motion` desteği eklensin (bölüm 6). |
| G6 | Simge olarak emoji kullanılıyor (🔊 💡 🖼). Bilgisayardan bilgisayara farklı görünüyor ve senin "emoji ikon yok" kuralına aykırı. | ⚪ | Tek tip, ince çizgili SVG simgeler kullanılsın. |

### 3.2 Tanışma sohbeti ve resim panosu (`01_sohbet`, `02_resim_panosu`)

| # | Bulgu | Öncelik | Öneri |
|---|---|---|---|
| S1 | Üç kaydırma alanı iç içe: sohbet kutusu, resim ızgarası ve sayfa. Fare tekerleği bazen sayfayı, bazen kutuyu kaydırıyor. Klavyeyle resimlere ulaşmak zor. | 🟠 | Sohbet ve resimler tek akışta olsun, iç kaydırma kaldırılsın. Resimler sohbetin altında tam genişlikte açılsın. |
| S2 | Giriş metninde "TF-IDF + Logistic Regression", "Gaussian Mixture" geçiyor. | 🟠 | Şuna benzer sade bir cümle: "Tell us what you enjoy, and we'll pick the topics you start with." |
| S3 | Kalp düğmesi küçük (yaklaşık 26 px) ve beğeninin durumu yalnızca ♡/♥ farkıyla gösteriliyor. | 🟡 | Düğme alanı büyütülsün (≥ 32 px), beğenilince kartın kenarı ve "Liked" yazısı da değişsin. |
| S4 | Büyütme penceresi Esc ile kapanmıyor, odak pencerenin içinde tutulmuyor. | 🟡 | Esc ile kapanma, açılınca odak pencereye, kapanınca resme geri dönme eklensin. |
| S5 | İlgi çubukları (`#8fb8c9`, açık zeminde 1.8:1) zor seçiliyor. Önerilen konu kalın yazıyla ayrılıyor, bu iyi. | 🟡 | Çubuk rengi ≥ 3:1 olsun. Yüzdeler zaten yazılı, bu korunsun. |

### 3.3 Konu seçimi ve geri dönen öğrenci (`03_konu_secimi`)

| # | Bulgu | Öncelik | Öneri |
|---|---|---|---|
| T1 | Konu kartı seçilince yalnızca kenar rengi ve ✓ değişiyor. Ekran okuyucu "seçili" demiyor. | 🟠 | Kartlara `aria-pressed` eklensin (sözlük sekmelerinde zaten var). |
| T2 | Kart kenarı 1.2:1. Seçilmemiş kartın sınırı neredeyse görünmüyor. | 🟡 | Kenar ≥ 3:1 olsun, ya da kart zemini sayfadan net ayrılsın. |
| T3 | Açıklama metninde "HistGBDT, Extended HLR, 6D K-Means + GMM" gibi ifadeler var. | 🟠 | Tek cümle yeterli: "A short check of 12 words, then practice rounds that adapt to you." |

### 3.4 Soru ekranları: Yazma, Dinleme, Tanılama (`04_tanilama_soru`, `06_tahmin_kutusu`)

| # | Bulgu | Öncelik | Öneri |
|---|---|---|---|
| K1 | **Tahmin kutusu cevabı söylüyor.** Dinleme sorusunda (cevap "gato") kutuda şu cümle yazıyor: "Learners who miss 'conejo' also miss **'gato'**." Yazma sorusunda da aynısı olabilir. | 🔴 | Soru açıkken kutu gizlensin ya da hedef kelime maskelensin. Bu bir öğrenme hatası, tasarım işinden bağımsız hemen düzeltilmeli. |
| Q1 | Ekranın yarısı model bilgisi: tahmin kutusu, "4-Model Committee", DAS3H, "Utility U=0.547", "Model disagreement σ". Öğrencinin gözü soruya değil sayılara gidiyor. | 🟠 | Varsayılan görünümde yalnızca soru kalsın. Model ayrıntıları kapalı bir "Why this word?" çekmecesine ya da bir "Researcher view" anahtarına taşınsın. |
| Q2 | Sağ panelde, daha hiç cevap verilmemişken "Provisional Group G3 · High-Recall Proficient, Confidence 0%" yazıyor. İlk cevaptan sonra G2'ye, sonra G1'e düşüyor. | 🟠 | Güven düşükken grup adı gösterilmesin: "We'll learn your style after a few answers." |
| Q3 | "Demo Time Simulation (+1h … +90d)" çubuğu öğrenciye görünüyor. Bu bir geliştirici aracı. | 🟠 | Bir geliştirici anahtarının arkasına alınsın. |
| Q4 | Giriş kutusu kenarı 1.8:1. Kutu zor seçiliyor (1.4.11). | 🟡 | Kenar ≥ 3:1 olsun. |
| Q5 | İpucu ve "I don't know" düğmeleri, ana "Submit" düğmesiyle aynı görsel ağırlıkta değil, bu iyi. Ama ipucunun hakkı yalnızca "(0/2)" ile gösteriliyor. | ⚪ | "2 hints left" gibi açık bir yazı kullanılsın. |
| Q6 | Aksan tuşları (á é í…) 24 px civarı, küçük. | ⚪ | Masaüstünde ≥ 32 px olsun. |

### 3.5 Geri bildirim (`05_geri_bildirim`)

| # | Bulgu | Öncelik | Öneri |
|---|---|---|---|
| F1 | **Sonuç duyurulmuyor.** Cevap gönderilince odak kayboluyor ve sayfada canlı bölge (`aria-live`) yok. Ekran okuyucu kullanan kişi doğru mu yanlış mı olduğunu bilmiyor (WCAG 4.1.3, AA). | 🔴 | Sonuç başlığı ("Correct", "Not quite") bir durum bölgesine yazılsın ve odak oraya taşınsın. |
| F2 | Geri bildirim ekranında sayaç "Prompt 2 / 6" diyor ve sağ panel sonraki slotu vurguluyor. Oysa ekrandaki geri bildirim 1. sorunun. | 🟡 | Sayaç, geri bildirimi verilen soruyu göstersin. "Next" düğmesine basınca ilerlesin. |
| F3 | "Causal Update" tablosu (Before/After, "Hidden (Diagnostic)") öğrenciye anlamsız. | 🟠 | "Why this word?" çekmecesine taşınsın. |
| F4 | Doğru, yanlış ve yardımlı cevaplar simge ve metinle de ayrılıyor. Anlam yalnızca renge kalmıyor, bu iyi. "For you" notu ve örnek cümle iyi çalışıyor. | ✅ | Korunsun. |

### 3.6 Tanıtım kartı (`07_tanitim_karti`)

| # | Bulgu | Öncelik | Öneri |
|---|---|---|---|
| I1 | Kart "Prompt 2 of 6" diyor, sağ panel ise "#2 Write" slotunu vurguluyor. Öğrenci yazma sorusu beklerken bir tanıtım kartı görüyor. | 🟡 | Kartın üstüne "New word, then a Writing question" yazılsın. |
| I2 | Kelime, resim, ses ve örnek tek bakışta görünüyor. Hiyerarşi iyi. | ✅ | Yeni temada bu kart "sözlük girişi" görünümünün çekirdeği olsun. |

### 3.7 Konuşma (`08_konusma`)

| # | Bulgu | Öncelik | Öneri |
|---|---|---|---|
| P1 | Mikrofonu olmayan ya da konuşamayan biri için yazılı yedek var ("No microphone available?") ama kapalı bir satırda gizli. | 🟡 | Görünür bir "Skip speaking" ya da "I can't speak now" düğmesi eklensin. Bu, AA'da alternatif sağlama gereğini de karşılar. |
| P2 | Kayıt düğmesi yanıp sönüyor, durum yalnızca renk ve animasyonla gösteriliyor. | 🟡 | "Recording… 3 s" gibi bir metin ve canlı bölge eklensin. Hareket azaltma ayarına uyulsun. |
| P3 | Alt başlıkta "Evaluated offline by faster-whisper (es) + MFCC-DTW" yazıyor. | ⚪ | Öğrenciye görünmesin. |

### 3.8 Görsel eşleştirme (`09_gorsel`)

| # | Bulgu | Öncelik | Öneri |
|---|---|---|---|
| V1 | **Ekran okuyucuyla çözülemiyor.** Dört seçeneğin hepsi "Select Card", resimlerin açıklaması "Visual candidate". | 🔴 | Her seçenekte resmin İngilizce adı olsun ("bear", "dog"…). Ekran okuyucu kullanıcıları bu soruyu "anlamı seç" sorusu olarak çözebilsin. Görme engelliler için bu modu kapatma seçeneği de olsun. |
| V2 | Seçenek kenarları 1.5:1. Elenen seçenek (ipucuyla) yalnızca soluklaşarak gösteriliyor. | 🟡 | Kenar ≥ 3:1 olsun. Elenen seçeneğe "Ruled out" yazısı eklensin. |

### 3.9 Tur özeti, analitik ve kelime haritası (`10_ozet`, `11_kelime_haritasi`)

| # | Bulgu | Öncelik | Öneri |
|---|---|---|---|
| A1 | Büyük puan "0/6" diyor, hemen altında "12 recall answers" yazıyor. İki sayı çelişiyor gibi görünüyor. | 🟠 | Tek bir ana sayı gösterilsin, açıklaması yanında dursun: "6 questions this round, 0 correct without help." |
| A2 | "6D Behavioral Profile & Cluster Position", "Empirical-Bayes shrunk", "PCA", "GMM G1 97.8%", "IsoForest Outlier Hint" gibi ifadeler var. Bu ekran öğrenciden çok araştırmacıya hitap ediyor. | 🟠 | Öğrenci görünümünde: bu turda ne gelişti, sıradaki tur neye odaklanacak, kelime haritası. Radar grafiği ve kümeler "Researcher view" görünümüne taşınsın. |
| A3 | Grafikler (radar, güven halkası, birikimli doğruluk) yalnızca resim olarak var, metin karşılığı yok (1.1.1). | 🟡 | Her grafiğin altına bir cümlelik özet ya da gizli bir veri tablosu eklensin. |
| A4 | Kelime haritasında durum hem renk hem yazıyla gösteriliyor, bu iyi. Ama "WL" kısaltması belirsiz. "New" çipi 3.46:1. | 🟡 | "WL" yerine "Writing / Listening" ipucu ya da küçük iki simge kullanılsın. "New" çipi ≥ 4.5:1 olsun. |
| A5 | "Export Learner JSON" öğrenciye anlamsız. | ⚪ | "Download my progress" adı verilsin ya da araştırmacı görünümüne taşınsın. |

### 3.10 Sözlük (`12_sozluk`)

| # | Bulgu | Öncelik | Öneri |
|---|---|---|---|
| D1 | Uygulamanın en sade ve en anlaşılır ekranı. Sekmelerde `aria-pressed`, ses düğmesinde etiket, arama kutusunda etiket var. | ✅ | Yeni temanın görsel dili buradan başlasın. |
| D2 | "last 0 d ago" ifadesi garip duruyor. | ⚪ | "today", "yesterday", "3 days ago" kullanılsın. |
| D3 | Bağlantılı kelimeler küçük ve gri. Hangisinin anlam, hangisinin resim bağı olduğu satırda görünmüyor. | ⚪ | Küçük bir etiket eklensin: "meaning", "looks like". |

### 3.11 How It Works (`13_nasil_calisir`)

| # | Bulgu | Öncelik | Öneri |
|---|---|---|---|
| H1 | Diyagramlar küçük yazılı resimler. Açıklamaları yalnızca başlık, büyütünce de zor okunuyor. | 🟡 | Her diyagramın altına 3–5 maddelik metin özeti eklensin. Resim büyütülebilir olsun. |
| H2 | Sayfa akademik okur için doğru yerde ve doğru içerikte. | ✅ | Öğrenci ekranlarından taşınacak model bilgisi burada toplansın. |

---

## 4. Kontrast ölçümleri (mevcut tema)

| Öğe | Renkler | Oran | Gereken | Sonuç |
|---|---|---|---|---|
| Ana metin | `#18334a` / beyaz | 12+ | 4.5 | ✅ |
| Soluk metin | `#5b7083` / beyaz | 5.13 | 4.5 | ✅ |
| Ana düğme yazısı | beyaz / `#0f766e` | 5.47 | 4.5 | ✅ |
| Alt bilgi | `#768798` / `#f4f7f9` | 3.43 | 4.5 | ❌ |
| "New" kelime çipi | `#7b8c9b` / beyaz | 3.46 | 4.5 | ❌ |
| Odak halkası | `#e7aa55` / beyaz | 2.04 | 3 | ❌ |
| Cevap kutusu kenarı | `#a9c2ce` / `#fcfeff` | 1.84 | 3 | ❌ |
| İsim kutusu kenarı | `#b8cbd8` / `#fbfdff` | 1.64 | 3 | ❌ |
| Görsel seçenek kenarı | `#cbd5e1` / beyaz | 1.48 | 3 | ❌ |
| İlgi çubuğu | `#8fb8c9` / `#e8eef3` | 1.82 | 3 | ❌ |
| İlerleme çubuğu zemini | `#e3ebf1` / beyaz | 1.21 | 3* | ❌ |

\* İlerleme sayısı ayrıca yazıyla da veriliyorsa çubuk zemini için bu şart gevşer. Ancak dolu kısım zemine karşı ≥ 3:1 olmalı.

**Klavye denemesi:**
- Tüm düğmelere Tab ile ulaşılıyor ve Enter ile cevap gönderilebiliyor.
- Eksik olanlar: odak görünürlüğü (G1), ekran değişince odak kaybı (G4) ve büyütme penceresinin Esc ile kapanmaması (S4).

**%200 yakınlaştırma:** Yatay kaydırma çıkmıyor, düzen tek sütuna iniyor. ✅

---

## 5. Öncelik sırası (önerim)

1. **K1: Tahmin kutusundaki cevap sızıntısı.** Küçük bir düzeltme, tema işinden önce hemen yapılabilir.
2. **F1 ve V1: Ekran okuyucu engelleri.** Sonuçlar duyurulsun, görsel seçeneklere isim verilsin.
3. **Öğrenci görünümü ile araştırmacı görünümünün ayrılması** (Q1, Q2, Q3, F3, A2, G2, S2, T3). Arayüzü en çok sadeleştirecek tek karar bu.
4. **Yeni tema ve koyu mod** (bölüm 6). Bununla birlikte G1, Q4, V2, T2 ve S5 kontrast sorunları kendiliğinden çözülür.
5. **Klavye ve durum ayrıntıları** (G3, G4, S4, P1, P2, A3).
6. **Düşük öncelikli metin ve tutarlılık işleri** (G6, Q5, Q6, A4, A5, D2, D3, H1).

---

## 6. Yeni tema önerisi

### Önerilen yön: "Defter ve Mürekkep"

**Görsel karakter:** Bir dil öğrencisinin kâğıt defteri. Sözcükler sözlük girişi gibi dizilir, tek renk vurgu olarak kiremit turuncusu kullanılır (İspanyol çatı kiremidi).

Şu anki tema "turkuaz + lacivert + gölgeli kartlar" düzeninde. Sık görülen bir AI paneli havası veriyor. Yeni yön bundan bilinçli olarak uzaklaşıyor:

- **Zemin:** sıcak kâğıt beyazı.
- **Kartlar:** Gölge yerine ince çizgiler ve bol boşlukla ayrılıyor. Her şeyi kutuya koymak yok.
- **Ekranın kahramanı kelime:** Sorulan İspanyolca kelime büyük bir serif fontla, tanımlığı (el/la) küçük büyük harflerle ve sözlük girişi düzeninde gösteriliyor.
- **İmza detay:** Doğru cevapta kelimenin altına elle çizilmiş gibi bir mürekkep çizgisi çekiliyor. Hareket azaltma açıksa çizgi animasyonsuz görünüyor.
- **Fontlar:**
  - Başlıklar ve hedef kelime: **Fraunces** (karakterli serif).
  - Metin: **Atkinson Hyperlegible** (az gören okurlar için tasarlanmış, harfleri birbirine karışmayan bir font).
  - İkisi de açık lisanslı (OFL). Uygulama çevrimdışı çalıştığı için font dosyalarını projeye eklemek gerekiyor (toplam yaklaşık 200 KB). Bu yeni bir varlık, kararı senin.
- **Durum renkleri:** yeşil = doğru, kırmızı = yanlış, hardal = yardımlı. Her zaman simge ve yazıyla birlikte kullanılacak.

**Renkler (hepsi ölçüldü, AA'yı geçiyor):**

| Rol | Açık mod | Oran (zemine karşı) | Koyu mod | Oran |
|---|---|---|---|---|
| Zemin | `#F7F3EA` kâğıt | — | `#17140F` mürekkep | — |
| Metin | `#1F1B16` | 15.5 | `#EDE6D6` | 14.8 |
| Soluk metin | `#5E554A` | 6.6 | `#B5AB99` | 8.1 |
| Vurgu (tek renk) | `#B3401E` kiremit | 5.2 (üzerinde beyaz: 5.7) | `#E98A62` | 7.2 |
| Çizgi ve kenarlık | `#8A7F70` | 3.5 | `#6F6658` | 3.3 |
| Doğru | `#1E6B3A` | 5.9 | `#7CC79A` | 9.2 |
| Yanlış | `#A3261B` | 6.7 | `#F08A80` | 7.6 |

Tüm renk, font ve boşluk değerleri CSS değişkenlerinde tutulacak. Koyu mod bilgisayarın ayarını izleyecek, üst barda elle değiştirme düğmesi de olacak.

**Yerleşim önerisi:**
- **Soru ekranı:** Ortada tek sütun. Kelime, cevap kutusu ve düğmeler var. Sağ panel varsayılan olarak "Bu tur" mini listesine iner (6 slot ve ilerleme).
- **Model ayrıntıları:** "Why this word?" çekmecesinde ya da üst bardaki **Researcher view** anahtarının arkasında. Akademik sunumda tek tıkla açılır, öğrenciye ise sade görünür.

### Alternatif yönler (kısaca)

- **B: "Gece Pazarı".** Önce koyu tasarlanan, yüksek kontrastlı bir tema. Kömür zemin `#1A1D21`, safran vurgu `#E9A23B` (7.8:1). Daha cesur ve modern. Açık modu ikincil kalır.
- **C: "Azulejo".** Beyaz zemin, kobalt mavisi vurgu ve İspanyol çini desenli ince bir kenar. Tanıdık ve kolay okunur, ama mavi yaygın bir renk olduğu için "her AI'ın yaptığı"na en çok yaklaşan seçenek bu.

---

## 7. Senin kararını bekleyenler

1. **Tema:** A (Defter ve Mürekkep, önerim), B ya da C?
2. **Fontlar:** Fraunces ve Atkinson Hyperlegible dosyaları projeye eklensin mi? Eklenmezse sistem fontuyla devam edilir, ama karakter zayıflar.
3. **Araştırmacı görünümü:** Model bilgileri öğrenci ekranından alınıp bir anahtarın arkasına taşınsın mı? Önerim evet. Akademik sunumda anahtar açılır.
4. **K1 (cevap sızıntısı):** Tema işini beklemeden şimdi düzelteyim mi?

**Uygulama tahmini:** İşçi kullanmadan, aşama aşama yaklaşık 4–6 saatlik iş. Ekranlar ayrı aşamalar halinde yapılır ve her aşamadan sonra açık ve koyu ekran görüntüsüyle kontrol edilir. Sırası:
1. tema değişkenleri ve koyu mod
2. soru, geri bildirim ve tanıtım kartı
3. sohbet ve konu seçimi
4. özet ve sözlük
5. erişilebilirlik ayrıntıları
