# LexiPath novelty: İlgi ↔ Bilgi Döngüsü

**Tarih:** Aralık 2026
**Durum:** Kod tamam. Değerlendirme sahte öğrencilerle ve SLAM DEV üzerinde yapıldı; gerçek kullanıcı verisi yok.

## 1. Tek cümlede

LexiPath öğrencinin konu ilgisini ve kelime bilgisini birbirini besleyen iki ayrı durum olarak izler. Başarı ilgiyi artırır, zorlanma ilgiyi düşürür. Öğrencinin ilgisinin unutma hızını ne kadar değiştirdiği her öğrenci için ayrı öğrenilir. Sistem, sevilmeyen bir konuya olan ilgiyi geliştirmek için de bilinçli adımlar atar.

## 2. Üç mekanizma

### M1. İlgi unutmayı yavaşlatır

Öğrenciye özel bellek düzeltmesine iki yeni katsayı eklendi:

- **c:** ilginin hatırlamaya etkisi
- **d:** ilginin unutma hızına etkisi

Formül: `logit p = logit p_model + a + b·aralık + c·z + d·z·aralık`. Burada `z = 2·(konu ilgisi − 0,5)`.

İlgi nötr olduğunda (z = 0) model eskisiyle birebir aynıdır. Bu SLAM DEV üzerinde ölçüldü: log-loss iki durumda da 0,40244.

### M2. Başarı ilgiyi besler, ilgi zamanla söner

Her konu için iki seviye tutulur:

- **Bireysel ilgi** (yavaş değişir): başlangıçta tanışma sohbetinden ve resim panosundan gelir. Sadece öğrencinin açık "evet/hayır" cevaplarıyla değişir.
- **Anlık ilgi:** öğrencinin cevaplarıyla değişir.
  - Kendi doğru cevabı ilgiyi artırır.
  - Yanlış ilgiyi düşürür; üst üste gelen yanlış daha çok düşürür.
  - Çalışılmayan konunun anlık ilgisi 14 günlük yarı ömürle bireysel seviyesine geri döner.

Bu yapı Hidi & Renninger'in (2006) dört aşamalı ilgi gelişimi modelinin sade bir uyarlamasıdır.

Yardımla verilen cevaplar ilgiyi değiştirmez: ipuçlu cevap, ikinci denemede geçilen konuşma, yazılı konuşma denemesi ve "tekrar bak" kartından hemen sonraki cevap.

Örtük sinyaller sadece kaydedilir, modele girmez: cevap süresi, "bilmiyorum", ek tur, sözlük ziyareti.

### M3. İlgiyi geliştirme

Bu adımlar yalnızca "loop" kademesinde çalışır.

- **Köprü:** İlgi düşükse, o konunun yeni kelimelerinden sevilen bir konudaki bilinen bir kelimeye anlam veya resim bağı olanlar öne alınır.
- **Küçük başarılar:** Düşük ilgili konuda, doğru cevaplanma olasılığı yüksek olan yeni kelimeler ve tekrarlar önce gelir.
- **Seçim hakkı:** Yeni konu eklenirken iki seçenek sunulur: ilgiye en yakın konu ve bilinen kelimelere en çok bağı olan konu.
- **Girişim cezası:** Aynı turda birbirine çok benzeyen kelimeler (yazımı ya da anlamı yakın) yeni kelime olarak yan yana gelmez. Bu fikir LECTOR'a dayanır.
- **Aç bırakmama** (ilk simülasyondan sonra eklendi): İlgi bonusu sevilen konuyu öne alır ama sevilmeyen konuyu geri itmez.

## 3. Değerlendirme

### 3.1 Tasarım

- **Gerçek motor, sahte öğrenci:** Sorular, kartlar, ilgi soruları ve model güncellemeleri uygulamanın kendi kodundan geçer. Sadece öğrenci simüle edilir (`simulate_interest_loop.py`).
- **3 öğrenci tipi:**
  - İlgiye duyarlı: ilgi unutmayı gerçekten yavaşlatır.
  - İlgiden bağımsız: ilgi hiçbir şeyi değiştirmez. "Yanlış alarm" testi bununla yapılır.
  - Kırılgan: yanlışlar ilgiyi sert düşürür; ilgi çok düşerse öğrenci bırakır.
- **4 sistem kademesi:**
  - off: ilgi yok.
  - static: bugünkü LexiPath.
  - loop: yeni döngü.
  - balanced: ilgi ölçülür ama kelime seçimine girmez.
- **Kendini doğrulamaya karşı önlem:** Tek ayar (ilgi katsayılarının önsel gücü, λ) yalnızca ayar grubunda seçildi; seçilen değer λ = 10. Raporlanan sayılar, bu seçim sırasında hiç bakılmamış ayrı bir sahte öğrenci grubundan geliyor.

### 3.2 İlk deneme ve bulgusu (düzeltmeden önce)

İlk denemede model ilgiye duyarlı öğrenci ile ilgiden bağımsız öğrenciyi ayıramadı. İki sebep bulundu:

1. **Maruz kalma karışması:** Kelime seçimi ilgiyi izleyince sevilen konunun kelimeleri daha çok çalışılıyor. Bu yüzden ilgiden bağımsız öğrencide bile "sevdiği konuyu daha iyi hatırlıyor" görüntüsü oluştu.
2. **Konunun aç kalması:** Sevilmeyen konuya yalnızca yeni (zor) kelimeler kalınca o konuda üst üste yanlışlar geldi, ilgi düştü ve kırılgan öğrenciler daha çok bıraktı.

Düzeltmeler: ölçüm için "balanced" kademesi eklendi, aç bırakmama kuralı getirildi, ayar ve rapor grupları ayrıldı. İlk denemenin sonuçları `outputs/v2_models/interest_loop_simulation_v1_first_run.json` dosyasında saklanıyor.

### 3.3 Sonuçlar (rapor grubu)

**Ayarlar:** Rapor grubu her tip için 10 yeni sahte öğrenciden oluşuyor; her öğrenci 30 gün, günde 3 tur çalışıyor (`outputs/v2_models/interest_loop_simulation_report.json`). Aynı öğrenci dört kademede de çalıştırıldı, yani karşılaştırmalar eşleştirilmiş.

**a) Model ilgi etkisini buluyor mu, yanlış alarm veriyor mu?**

Tüm cevaplar havuzlandı ve %95 aralıkla tahmin edildi.

| Kademe | Öğrenci tipi | c (ilgi → hatırlama) | d (ilgi → unutma) |
|---|---|---|---|
| balanced | İlgiye duyarlı | **0,41 ± 0,17** | **0,31 ± 0,26** |
| balanced | İlgiden bağımsız | 0,11 ± 0,16 | 0,00 ± 0,25 |
| loop | İlgiden bağımsız | 0,66 ± 0,15 | 0,47 ± 0,22 |
| static | İlgiden bağımsız | 0,33 ± 0,14 | 0,45 ± 0,19 |

Sonuçlar:

- **Dengeli ölçümde model etkiyi doğru buluyor.** İlgiye duyarlı öğrencide c ve d sıfırdan anlamlı şekilde büyük. İlgiden bağımsız öğrencide ikisi de sıfır, yani model etki uydurmuyor.
- **Seçim ilgiyi izlediğinde etki sahte çıkıyor.** loop ve static kademelerinde ilgiden bağımsız öğrencide bile "etki var" sonucu çıkıyor. Bu, ilk denemede bulduğumuz karışmanın doğrulaması. Pratik sonuç şu: ilginin etkisini ölçmek isteyen bir sistem, ölçüm sırasında seçimi ilgiden bağımsız tutmalı.
- **Öğrenci başına tespit henüz güvenilir değil.** 30 günde, d > 0,10 eşiğini geçen öğrenci oranı ilgiye duyarlılarda %30, bağımsızlarda %40. Etki ancak çok sayıda öğrencinin verisi birlikte kullanıldığında görülüyor.

**b) İlgi terimleri tahmini iyileştiriyor mu?**

Aynı cevaplar üzerinde, her cevap yalnızca öğrencinin önceki cevaplarıyla tahmin edildi. İlgi terimleri öğrencilerin %70–90'ında log-loss'u biraz düşürdü:

- balanced kademesinde ilgiye duyarlı öğrencide −0,0024
- loop kademesinde −0,013

İyileşme ilgiden bağımsız öğrencide de görülüyor. Bu, ilginin o öğrencide neden değil, sadece maruz kalmanın bir göstergesi olarak işe yaradığını gösteriyor.

**c) İlgiye göre seçim öğrenmeyi nasıl etkiliyor?**

"off" kademesinden fark, eşleştirilmiş, %95 aralıkla:

| Öğrenci tipi | static | loop | balanced |
|---|---|---|---|
| İlgiye duyarlı, hatırlanan kelime | **−2,1** [−3,7; −0,4] | −0,7 [−2,5; 1,1] | +1,1 [−1,5; 3,7] |
| İlgiden bağımsız, hatırlanan kelime | **−3,2** [−4,9; −1,7] | −1,0 [−2,7; 0,6] | −0,6 [−2,0; 0,7] |
| Kırılgan, hatırlanan kelime | **−2,4** [−4,5; −0,8] | **−3,5** [−6,2; −1,2] | −1,0 [−2,9; 1,8] |
| Kırılgan, çalışılan gün | **−6,8** [−11; −3,3] | **−10,0** [−15; −4,9] | −1,6 [−6,9; 5,1] |

Sonuçlar:

- **Bugünkü LexiPath'in ilgiye göre seçimi (static), bu simülasyonda öğrenmeyi azaltıyor.** Sevilen konu öne çıkınca diğer konular daha az tekrar ediliyor.
- **Yeni döngü (loop) bu zararın çoğunu gideriyor.** Sevilmeyen konuyu geri itmemek ve kolay tekrarlarla beslemek, ilgiye duyarlı ve bağımsız öğrencide farkı anlamsız seviyeye indiriyor.
- **Kırılgan öğrencide ilgi geliştirme işe yaramadı, aksine zarar verdi.** Bu öğrenci loop kademesinde off kademesine göre 10 gün daha erken bırakıyor. Köprü ve küçük başarı adımları, sevilen konunun öne çıkmasının yarattığı dengesizliği telafi edemiyor.
- **Bu simülasyondaki en iyi tasarım:** ilgiyi ölçmek ve bellek modelinde kullanmak (balanced), ama kelime seçimini ilgiye bırakmamak. Bu sonuca göre uygulamanın varsayılan modu "balanced" yapıldı (10 Aralık 2026). "loop" araştırma modu olarak seçilebilir: `LEXIPATH_INTEREST_MODE=loop`.

**d) SLAM DEV "zarar vermiyor" kontrolü:** İlgi nötrken log-loss değişmiyor, iki durumda da 0,40244 (`outputs/v2_models/interest_no_harm_dev.json`).

### 3.4 Sınır

Bu sonuçlar, kuralları bizim koyduğumuz sahte öğrencilerden geliyor. Gösterdikleri şey şu: model böyle bir döngü varsa bulabiliyor, yoksa uydurmuyor ve tasarım kararlarının sonuçları ölçülebiliyor. Gerçek öğrencilerin de böyle davrandığını göstermiyorlar; bunun için ileride küçük bir pilot gerekiyor.

## 4. İlgili çalışmalar

Yalnızca varlığını doğruladığımız çalışmalar listelendi. "Hiç yapılmamış" yerine "incelediğimiz çalışmalarda bulamadık" diyoruz.

| Çalışma | Ne yapıyor | LexiPath'ten farkı | Novelty'mizle benzeyen / ayrılan yanı |
|---|---|---|---|
| **KMaP**, AIED 2025 (arXiv 2505.14072) | Bilgiyi ve öğrencinin bir sonraki açacağı materyali birlikte modelliyor; çok görevli öğrenme ve kümelere dayalı profiller kullanıyor | Davranışı (materyal seçimi) tahmin ediyor; ilgiyi ölçmüyor, unutmaya bağlamıyor | **Benzer:** bilgi ile davranışı birlikte izlemek. **Ayrılan:** açık + örtük konu ilgisi, ilginin sönmesi, ilgi → unutma, başarı → ilgi döngüsü, ilgiyi geliştirme |
| **Pareto-TAMKOT**, EDM 2024 (KMaP ekibi) | Bilgi ile davranışı birlikte izliyor | Aynı aile; hedef davranış tahmini | **Benzer:** iki durumun birlikte izlenmesi. **Ayrılan:** bizde ikinci durum ilgi ve iki yönlü etki var |
| **Preference Tracing** (2024, 2025) | Kullanıcı tercihini bilgi izleme gibi zaman içinde izliyor (film önerisi için) | Öğrenme ve unutma yok | **Benzer:** ilgiyi zamanla değişen bir durum olarak izlemek. **Ayrılan:** bilgiye ve unutmaya bağlamak |
| **DASKT, Dual-State, EmoKT** (2025) | Sıkılma, kafa karışıklığı gibi anlık duyguları davranıştan tahmin edip bilgi izlemeye ekliyor | Duygu anlık ve tahmin ediliyor | **Benzer:** bilgi dışında ikinci bir öğrenci durumu. **Ayrılan:** bizde konuya bağlı, öğrenciye sorulan, yavaş değişen ilgi |
| **Robust English KT** (2026) | İngilizce öğreniminde profile göre değişen unutma | Unutma ilgiye bağlı değil | **Benzer:** öğrenciye özel unutma. **Ayrılan:** unutma hızının ilgiye göre değişmesi |
| **LECTOR** (arXiv 2508.03275) | Anlamca karışan kelimeleri aralıklı tekrar planına katıyor | İlgi yok | **Benzer:** girişim cezamız bu fikre dayanıyor |
| **UKT**, AAAI 2025 (arXiv 2501.05415) | Bilgi izlemede belirsizliği modelliyor | İlgi yok | **İlgisi:** bizde belirsizlik önsel (λ) ve güven aralıklarıyla ele alınıyor |
| **HLR** (Settles & Meeder 2016), **DKT** (Piech 2015), **Individualized BKT** (Yudelson 2013), **LPKT** (Shen 2021) | Yarı ömür, derin bilgi izleme, öğrenciye özel parametre, öğrenme ve unutma süreci | Bilgi tarafı | LexiPath'in bilgi tarafı bu ailelerin üzerine kurulu; novelty bu tarafta değil |
| **Hidi & Renninger** (2006) | İlginin dört aşamalı gelişim modeli (eğitim psikolojisi) | Bir bilgi izleme modeli değil | M2 ve M3'ün kuramsal temeli |

Literatür taramasının tamamı: https://claude.ai/artifact/RkVqhGRBepubD1dXEEuUcw

## 5. İddia → kod haritası

| İddia | Dosya, fonksiyon |
|---|---|
| İlgi her konu için zaman içinde izleniyor (bireysel ve anlık seviye) | `src/interest_state.py`: `new_state`, `level_at`, `profile_at` |
| Başarı ilgiyi artırır, üst üste yanlış daha çok düşürür | `interest_state.observe_answer`; motorda çağrıldığı yer `tutor_engine._record_graded_attempt` |
| Yardımlı cevaplar ilgiyi değiştirmez | `_record_graded_attempt` içinde `own = not (...)` |
| Açık evet/hayır cevabı her iki seviyeyi de günceller | `interest_state.observe_explicit`; motorda `record_interest_feedback` |
| İlgi kendi yarı ömrüyle söner (14 gün) | `interest_state.INTEREST_HALF_LIFE_DAYS`, `level_at` |
| Örtük sinyaller sadece kaydedilir | `interest_state.log_signal` |
| İlgi unutmayı yavaşlatır, öğrenci başına öğrenilir (c, d) | `src/personal_memory.py`: `fit_personal`, `adjust`, `interest_z`; motorda `score` (personal_adjust çağrısı) |
| İlgi nötrken model eskisiyle aynı | Test `TestInterestKnowledgeLoop.test_neutral_interest_gives_exactly_the_old_model`; `src/evaluate_interest_no_harm.py` → `outputs/v2_models/interest_no_harm_dev.json` |
| Köprü, küçük başarılar | `tutor_engine.interest_development`, `bridge_links` |
| Girişim cezası | `tutor_engine.interference` (yeni kelime seçiminde `_select_practice_candidate`) |
| İki konu arasında seçim | `tutor_engine.topic_suggestion` (`options`) |
| Sevilmeyen konu aç kalmaz | `tutor_engine.interest_bonus` (loop modunda `max(0, ...)`), `EASY_REVIEW_WEIGHT` |
| 4 kademe (off / static / loop / balanced); varsayılan balanced | `tutor_engine.INTEREST_MODES`, `DEFAULT_INTEREST_MODE`, `interest_mode` |
| Simülasyon, ayar ve rapor grupları, eşleştirilmiş karşılaştırma | `src/simulate_interest_loop.py`: `run_one`, `choose_lambda`, `pooled_effect`, `paired_vs_off` |
| Researcher view'da ilgi eğrisi | `tutor_engine.interest_trace`; `web/static/app.js` `interestLoopHtml` |
