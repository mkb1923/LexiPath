# LexiPath: Baştan Sona Proje Anlatımı

Bu metin, LexiPath projesini bir sunum yapar gibi baştan sona anlatır: neyi yaptık, neden yaptık ve sonuç ne oldu. Sayıların hepsi projenin kendi rapor ve sonuç dosyalarından alınmıştır.

---

## 1. Kısaca LexiPath nedir?

LexiPath, İngilizce bilen başlangıç seviyesindeki bir öğrenciye İspanyolca kelime öğreten akıllı bir öğretmen sistemidir (Intelligent Tutoring System, kısaca ITS).

- 100 İspanyolca kelime öğretir. Kelimeler 6 konuya ayrılmıştır: hayvanlar, yiyecek, ev, giyim, insanlar ve seyahat eşyaları.
- 4 farklı yolla soru sorar: yazma (Write), dinleme (Listen), konuşma (Speak) ve resimden seçme (Visual).
- Her öğrencinin her kelimeyi ne kadar bildiğini ve ne kadar hızlı unuttuğunu tahmin eder. Bir sonraki soruyu bu tahmine göre seçer.
- Öğrencinin hangi konulara ilgi duyduğunu bir tanışma sohbeti ve resim panosuyla öğrenir.
- Son aşamada projenin yenilik (novelty) katkısını ekledik: öğrencinin ilgisi ile bilgisi arasındaki karşılıklı ilişkiyi izleyen bir "İlgi ↔ Bilgi Döngüsü".

Uygulama tamamen bilgisayarda, internet olmadan çalışır. Python ve Flask ile yazıldı, tarayıcıda açılır.

---

## 2. Problem ve hocanın istekleri

Bu bir veri madenciliği dersi projesi. Hocamızın ara sınav görevi şunu istiyordu:

1. Akıllı bir öğretmen sistemin gereksinimleri nelerdir?
2. Sistemin işlevlerini gösteren bir blok diyagram çizin. Her blok, denetimli (supervised) ya da denetimsiz (unsupervised) bir öğrenme görevi olsun.
3. Her bloğa giren verinin özelliklerini ve bloktan çıkan sonucun yapısını tanımlayın.
4. Bu diyagramı Python ile uygulayın ve her kod ile çıktı bölümünü açıklayan bir rapor yazın.

Hoca ayrıca iki ipucu verdi:

- **Birinci ipucu:** Öğrenci ile öğretmen arasındaki etkileşimi bir senaryo olarak yazın. Örneğin bir dil öğretmeni önce öğrenciyle sohbet edip hangi konulara ilgi duyduğunu öğrenir, sonra konuları buna göre seçer.
- **İkinci ipucu:** İlgiyi keşfetmenin yolları farklı ortamlara göre değişir: ses, görsel ve metin. Bu üçünden örneklerle bloklardaki görevlere karar verin.

Ara sınavdan sonra hoca iki şeyi daha vurguladı: daha fazla algoritma ve yöntem denenmesi, ve en önemlisi bir **yenilik**. Yeniliği bulmak için okul kütüphanesinde "knowledge tracing" (bilgi izleme) makalelerini taramamızı, onları bizim sistemle aynı ve farklı yönleriyle karşılaştırmamızı istedi.

---

## 3. Birinci sürümden ikinci sürüme geçiş

### 3.1 Birinci sürüm (ara sınav)

İlk sürüm Türkçeden İngilizceye kelime öğretiyordu. 48 kelime vardı, tahmin için 12 özellikli bir lojistik regresyon (LR12) kullanılıyordu ve öğrenciler K-Means ile 4 gruba ayrılıyordu.

Bu sürümde ciddi bir çelişki vardı: öğretilen dil yönü Türkçe → İngilizce idi, ama modeli eğittiğimiz gerçek veri İngilizce bilenlerin İspanyolca öğrenmesine aitti. Yani görev ile veri birbirini tutmuyordu. Ayrıca bazı cevap sızıntıları vardı; örneğin resim sorusunda resmin dosya adı cevabı ele veriyordu.

### 3.2 Neden yeniden kurduk?

Görevin veriyle uyumlu olması gerekiyordu. Bu yüzden sistemi İngilizce → İspanyolca olarak sıfırdan kurduk. Eski sürüm sadece git geçmişinde bir etiket olarak saklanıyor.

### 3.3 Veri: Duolingo SLAM

Modeller gerçek öğrenci verisiyle eğitildi: Duolingo'nun 2018'de yayımladığı SLAM veri setinin İngilizce → İspanyolca bölümünden 500 gerçek öğrenci.

- Eğitim (TRAIN) bölümünde 273.308 cevap var.
- Veri setinin resmi zaman sıralı bölünmesi korundu: eğitim, geliştirme (DEV) ve kilitli test (TEST). Test bölümüne yalnızca bir kez, en sonda bakıldı.
- Seçtiğimiz 100 kelimenin hepsi bu veride geçiyor.

### 3.4 Hatırlama tahmini: HGB

Bir öğrencinin bir kelimeyi şu an hatırlayıp hatırlamadığını tahmin etmek için 7 algoritmayı yarıştırdık: eski LR12, DAS3H-LR, genişletilmiş HLR (yarı ömür modeli), karar ağacı, rastgele orman, yapay sinir ağı (MLP) ve Histogram Gradient Boosting (HGB).

En iyi sonucu HGB verdi:

- Kilitli testte log-loss 0,4060. Eski LR12'de bu değer 0,4192 idi. (Log-loss ne kadar düşükse tahmin o kadar iyi.)
- Fark istatistiksel olarak anlamlı: öğrenci bazında bootstrap ile %95 güven aralığı sıfırı içermiyor.
- Modele bir fizik kuralı koyduk: diğer her şey aynıyken zaman geçtikçe hatırlama olasılığı asla artamaz.

HGB yanında MLP, rastgele orman ve HLR de çalışıyor. Bu dördü bir "komite" oluşturuyor. Aralarındaki görüş ayrılığı ekranda belirsizlik olarak gösteriliyor ama seçimde kullanılmıyor, çünkü ölçtüğümüzde tahmine bilgi eklemediğini gördük.

### 3.5 Diğer denetimli görevler

- **Cevap süresi tahmini:** HGB regresyon ile bir alıştırmanın ne kadar süreceği tahmin ediliyor (geliştirme setinde sıra korelasyonu 0,41).
- **Yeni kelimenin zorluğu:** Hiç görülmemiş bir kelimenin zorluğu, yazımından çıkarılan 9 özellikle ElasticNet ile tahmin ediliyor (785 kelimede korelasyon 0,36).

### 3.6 Denetimsiz görevler ve K-Means'i dürüstçe anlatmak

Öğrencileri 6 boyutlu bir davranış profiliyle tanımladık: yazma doğruluğu, dinleme doğruluğu, tekrarla gelişme, zamanla hatırlama, zor kelimede doğruluk ve oturum istikrarı. Bu profillerde 7 kümeleme yöntemini karşılaştırdık (K-Means, GMM, Ward hiyerarşik, DBSCAN, HDBSCAN, Spectral ve diğerleri) ve PCA ile Isolation Forest kullandık.

Sonunda K-Means ile 3 grup seçtik. Burada dürüst olmamız gerekiyor:

- k = 3 için silüet skoru yaklaşık 0,23. Bu, grupların birbirinden zayıf ayrıldığı anlamına geliyor.
- Karşılaştırma için: aynı şekilde dağılmış tek bir bulut bile kümelendiğinde 0,19 civarında silüet veriyor. Yani bu gruplar doğal kümeler değil; sürekli bir dağılımın üç kademeye bölünmesi.
- Buna karşılık gruplar çok kararlı: farklı başlangıçlarla tekrar kurulduğunda neredeyse aynı çıkıyorlar (ARI 0,97).

Grupların pratik anlamı şu: zayıf, orta ve güçlü öğrenci için farklı bir tur planı. Örneğin zayıf grupta turda 5 tekrar ve 1 yeni kelime, güçlü grupta 2 tekrar ve 4 yeni kelime var. Öğrencinin kendi verisi biriktikçe grup ortalamasının ağırlığı azalıyor, öğrencinin kendi profili öne çıkıyor.

### 3.7 Apriori: bulgu, ama seçimde ağırlığı sıfır

Apriori ile "bu kelimeyi yanlış yapan şu kelimeyi de yanlış yapıyor" türünden 566 kural bulduk. İlk başta bu kurallar kelime seçimini etkiliyordu. Daha sonra aynı öğrenci içinde kontrol ettiğimizde, kural tetiklenen kelimelerin daha fazla hata almadığını gördük. Testteki 1,19 katlık fark aslında öğrencinin genel yeteneğinden kaynaklanıyordu. Bu yüzden Apriori artık sadece tanımlayıcı bir bulgu olarak ekranda gösteriliyor; seçimde ağırlığı sıfır.

Bu, projede birkaç kez yaşadığımız bir dersin örneği: bir model bir şey bulabilir, ama bunun gerçekten işe yaradığını ayrıca ölçmek gerekir.

### 3.8 Ses ve görüntü

- **Konuşma:** Öğrencinin sesi, bilgisayarda çalışan küçük bir konuşma tanıma modeliyle (faster-whisper tiny) ve MFCC + DTW ses benzerliğiyle puanlanıyor.
- **Görüntü:** Her kelimenin resminden 359 boyutlu bir görüntü vektörü çıkarılıyor. Resim sorularında yanlış şıklar, doğru resme en çok benzeyen resimler arasından k-en yakın komşu ile seçiliyor.

---

## 4. İlgiyi öğrenmek: tanışma sohbeti ve resim panosu

Hocanın iki ipucunu doğrudan uyguladık.

### 4.1 Tanışma sohbeti (metin)

Öğrenci ilk açılışta kısa bir sohbet yapıyor; sistem 2 soru soruyor. Örneğin öğrenci "Hafta sonları köpeğimle yürüyüşe çıkıyorum ve yemek yapmayı seviyorum" yazdığında, sistem bunu hayvanlar ve yiyecek konularına bağlıyor.

- Model: TF-IDF (kelime ve harf parçaları) + konu sözlüğü sayımları + küçük bir anlam modeli (MiniLM). Bunların üzerinde her konu için ayrı, olasılığı ayarlanmış lojistik regresyon çalışıyor.
- Eğitim verisi: ekibimizin yazdığı 578 cümle. Bu veri gerçek öğrencilerden gelmiyor; bunu açıkça belirtiyoruz.
- Sonuç: 5 katlı çapraz doğrulamada micro-F1 0,90.
- MiniLM'nin katkısı çok büyük: sözlükteki hiçbir kelimeyi içermeyen 72 cümlelik bir kör sette başarı 0,18'den 0,91'e çıktı. Yani öğrenci "hamster" ya da "sushi" gibi sözlükte olmayan bir şey yazsa bile sistem bunu en yakın konuya bağlayabiliyor.

### 4.2 Resim panosu (görsel)

Sohbetin son turunda 12 resim açılıyor, her konudan 2 tane. Resimler denetimsiz seçiliyor: her konunun en tipik resmi (medoid) ve ona en uzak resim.

Öğrencinin beğenileri ve her resme ne kadar baktığı kaydediliyor. Bakma süreleri, her öğrenci için ayrı kurulan 2 bileşenli bir Gauss karışım modeliyle (GMM) "göz attı" ve "ilgilendi" diye ayrılıyor. Sohbetten ve resimlerden gelen ilgi, noisy-OR yöntemiyle tek bir ilgi profilinde birleşiyor.

### 4.3 Ses ile ilgi

İlk sürümde sohbet sesle de yapılabiliyordu. Kullanımda gereksiz bir adım olduğunu gördük ve sohbeti sadece yazılı yaptık. Ses, öğrenme kısmında konuşma sorularında kullanılmaya devam ediyor.

### 4.4 Denediğimiz ama bıraktığımız: ilgi kümeleri

İlgileri de K-Means ile kümelemeyi planlamıştık. Ekip yazımı veride kümelerin gerçek ilgi gruplarıyla uyumu çok düşük çıktı (NMI yaklaşık 0,10). Anlamsız kümeler üretmek yerine bu adımı bilerek atladık.

### 4.5 Tek akış

Sonunda tanışma tek bir akışa dönüştü: kısa sohbet, sohbetin içinde resimler, ardından "Şu konularla başlıyoruz" onay kartı. Öğrenci isterse konuları değiştirebiliyor ya da sohbeti atlayıp kendisi seçebiliyor.

---

## 5. İlgiye göre kelime seçimi

İlgi profili kelime seçimine küçük bir bonus olarak eklendi. Sevilen konunun kelimeleri biraz öne çıkıyor; panoda beğenilen resmin kelimesi ek puan alıyor. Tanılama testi en çok ilgilenilen konuyla başlıyor. Pratik sırasında turda bir kez "Bu konunun kelimelerini seviyor musun?" diye soruluyor ve cevap ilgi profilini güncelliyor.

Bu, projenin "statik ilgi" denebilecek hâliydi. Novelty bölümünde göreceğimiz gibi, simülasyonda bu yaklaşımın beklenmedik bir yan etkisini bulduk ve varsayılanı değiştirdik.

---

## 6. Gerçek bir öğretmene yaklaşmak: tutor özellikleri

Model iyi tahmin yapıyordu, ama gerçek bir öğretmen gibi davranmak için daha fazlası gerekiyordu. Diğer ML tabanlı öğretmen sistemleriyle (Duolingo, FSRS, BKT/DKT, ALEKS, ASSISTments) bir karşılaştırma yaptık ve eksiklerimizi belirledik. Ardından şu 7 özelliği ekledik.

1. **Sözlük ekranı:** 100 kelimenin hepsi konulara göre; resmi, sesi, örnek cümlesi ve öğrencinin o kelimedeki durumu (yeni, öğreniliyor, tekrar zamanı, öğrenildi). Arama da var.
2. **Yanlış cevaba kişisel açıklama:** Sistem hatanın türünü buluyor: b/v karışması, sessiz h, ñ, rr, eksik/fazla/yer değiştirmiş harf, aksan. Buna öğrencinin geçmişini ekliyor: bu kelimede kaçıncı yanlış, diğer modda nasıl, son ne zaman görüldü, tekrar eden bir hata kalıbı var mı.
3. **Kelimeler arası bağlar:** Anlamca yakın (MiniLM ile), yazımı benzer ve resmi benzer kelimeler gösteriliyor. Bunlar seçimi değiştirmiyor, çünkü anlamca yakın kelimeleri aynı anda öğretmek karıştırmayı artırır.
4. **Öğrenciye özel unutma hızı:** Öğrencinin kendi cevaplarından iki sayı öğreniliyor: genel hatırlama farkı ve uzun aralarda unutma farkı. HGB tahmini bunlarla düzeltiliyor. Geliştirme setinde log-loss 0,40423'ten 0,40377'ye düştü. Küçük ama istatistiksel olarak anlamlı bir iyileşme.
5. **İlgiye göre örnek cümle:** 100 kelime × 6 konu = 600 basit (A1) cümle yazıldı. Öğrencinin net bir favori konusu varsa, örneğin hayvanları seviyorsa, "mesa" (masa) kelimesinin örnek cümlesi bile hayvanlarla ilgili oluyor.
6. **Uyarlamalı tanılama testi:** Başlangıçtaki 12 soruluk test artık sabit değil. Her sorudan sonra öğrencinin yeteneği Rasch modeliyle tahmin ediliyor ve bir sonraki soru en çok bilgi verecek kelimeden seçiliyor. Sonunda "konularındaki N/M kelimeyi muhtemelen biliyorsun" tahmini veriliyor.
7. **Derin bilgi izleme (DKT):** Öğrencinin cevap dizisini sırayla okuyan iki derin öğrenme modeli denedik: DKT (GRU tabanlı) ve SAKT (dikkat tabanlı). Tek başlarına HGB'den biraz kötüydüler (log-loss: HGB 0,4026, DKT 0,4068, SAKT 0,4169). Ama HGB ile DKT'nin ortalaması 0,3937 verdi: projedeki en büyük kazanç. Bu yüzden DKT komiteye beşinci görüş olarak eklendi ve hatırlama tahmini artık ikisinin ortalaması. Uygulama çalışırken derin öğrenme kütüphanesine ihtiyaç duymuyor; ağırlıklar numpy ile çalışıyor.

Bunlara ek olarak sistemin karar kurallarını sanal öğrencilerle uçtan uca denetledik. Bu denetimde 21 sorun bulduk ve hepsini ele aldık. Örnekler:

- Yeni kelimenin tanıtım kartından hemen sonra gelen ilk cevap "kopya" gibi sayılıyordu. Artık doğru cevap 1/4 ağırlıkla, yanlış cevap 2 kat ağırlıkla sayılıyor.
- İpuçlu cevaplar ve ikinci denemede geçilen konuşma soruları ne doğru ne yanlış sayılıyor; hatırlama modelini kirletmiyor.
- Bir kelimenin "öğrenildi" sayılması için hem yazma hem dinlemede geçilmiş olması, 7 gün sonrası için tahmini hatırlamanın en az %80 olması ve ilk görüldükten en az 1 gün sonra temiz bir doğru cevap gerekiyor.
- Üst üste 3 yanlışta tanıtım kartı geri geliyor.

Bir de "önce öğren, sonra sına" düzenlemesi yaptık. Yeni kelimeler turun başında kartlarla gösteriliyor, sınavları en erken 3. soruda geliyor. Turda en fazla 4 yeni kelime var. Tekrar bekleyen kelime sayısı 10'u geçerse tur kendiliğinden sadece tekrar turuna dönüyor.

---

## 7. Arayüzün yenilenmesi

Arayüzü sıfırdan yeniden tasarladık. Önce bir tasarım ve erişilebilirlik denetimi raporu yazdık, sonra uyguladık.

- **Tema "Defter ve Mürekkep":** Sıcak kâğıt zemin, mürekkep rengi metin ve tek vurgu rengi olarak kiremit. Doğru cevapta kelimenin altına bir mürekkep çizgisi çekiliyor.
- **Koyu mod:** Bilgisayarın ayarını izliyor, düğmeyle değiştirilebiliyor.
- **Araştırmacı görünümü:** Model ayrıntıları (tahmin kutusu, zaman simülasyonu, 6 boyutlu profil, kümeler) öğrenciden gizlendi; bir anahtarla açılıyor. Böylece öğrenci sade bir ekran görüyor, hoca ise modelin içini görebiliyor.
- **Erişilebilirlik (WCAG 2.1 AA):** Sonuçlar ekran okuyucuya duyuruluyor, klavye odağı doğru yere gidiyor, renk kontrastları açık ve koyu modda ölçüldü, hareket azaltma ayarına uyuluyor.
- Bu sırada bir cevap sızıntısı daha bulduk ve kapattık: açık yazma/dinleme sorusunda tahmin metni hedef kelimeyi gösteriyordu.

---

## 8. Literatür taraması ve yenilik

### 8.1 Tarama

Hocanın isteği üzerine okul kütüphanesinin veritabanından "knowledge tracing" konulu 500 makalelik bir liste çıkardık. Bunların 469'unu açık bir akademik veritabanıyla (OpenAlex) eşleştirip atıf sayısı ve özetleriyle zenginleştirdik. Ardından 29 makaleyi ayrıntılı okuyup bizim sistemle karşılaştırdık.

### 8.2 Bulduğumuz boşluk

LexiPath'te ilgi o ana kadar sadece kelime seçimini etkiliyordu. Hatırlama ve unutma modeline hiç girmiyordu. İncelediğimiz çalışmalarda da benzer bir şey bulamadık:

- **KMaP ve Pareto-TAMKOT** bilgiyi ve öğrencinin davranışını birlikte izliyor, ama ilgiyi ölçmüyor ve unutmaya bağlamıyor.
- **Preference Tracing** tercihi zamanla değişen bir durum olarak izliyor, ama film önerisi için; öğrenme ve unutma yok.
- **DASKT, EmoKT gibi modeller** sıkılma ve kafa karışıklığı gibi anlık duyguları ekliyor; ama bu duygular tahmin ediliyor, konuya bağlı değil ve yavaş değişmiyor.
- **Robust English KT** öğrenciye özel unutma kullanıyor, ama unutma ilgiye bağlı değil.
- **LECTOR** anlamca karışan kelimeleri tekrar planına katıyor; bizim "girişim cezası" fikrimiz buna dayanıyor.

"Hiç yapılmamış" demiyoruz; "incelediğimiz çalışmalarda bulamadık" diyoruz.

### 8.3 Yenilik: İlgi ↔ Bilgi Döngüsü

Fikir tek cümlede şu: LexiPath öğrencinin konu ilgisini ve kelime bilgisini birbirini besleyen iki ayrı durum olarak izler. Başarı ilgiyi artırır, zorlanma ilgiyi düşürür. İlginin unutma hızını ne kadar değiştirdiği her öğrenci için ayrı öğrenilir. Kuramsal temeli, eğitim psikolojisindeki Hidi ve Renninger'in (2006) dört aşamalı ilgi gelişimi modeli.

Üç mekanizma var:

**M1. İlgi unutmayı yavaşlatır.** Öğrenciye özel bellek düzeltmesine iki katsayı eklendi: c (ilginin hatırlamaya etkisi) ve d (ilginin unutma hızına etkisi). Bunlar her öğrenci için ayrı öğreniliyor. İlgi nötr olduğunda model eskisiyle birebir aynı; bunu SLAM geliştirme setinde ölçtük, log-loss iki durumda da 0,40244.

**M2. Başarı ilgiyi besler, ilgi zamanla söner.** Her konu için iki seviye tutuluyor:
- Bireysel ilgi yavaş değişiyor; sohbet ve resimlerden geliyor, sadece öğrencinin açık evet/hayır cevaplarıyla güncelleniyor.
- Anlık ilgi cevaplarla değişiyor: kendi doğru cevabı artırıyor, yanlış düşürüyor, üst üste yanlış daha çok düşürüyor. Çalışılmayan konunun anlık ilgisi 14 günlük yarı ömürle bireysel seviyesine geri dönüyor.
- Yardımlı cevaplar (ipucu, ikinci deneme vb.) ilgiyi değiştirmiyor.
- Cevap süresi, "bilmiyorum" deme, ek tur yapma, sözlüğe bakma gibi örtük sinyaller şimdilik sadece kaydediliyor.

**M3. İlgiyi geliştirme.** Sevilmeyen bir konuya ilgiyi artırmak için:
- **Köprü kelimeler:** Düşük ilgili konudan, sevilen konudaki bilinen bir kelimeye bağı olan kelimeler öne alınıyor.
- **Küçük başarılar:** Düşük ilgili konuda önce kolay kelimeler ve tekrarlar geliyor.
- **Seçim hakkı:** Yeni konu eklenirken öğrenciye iki seçenek sunuluyor.
- **Girişim cezası:** Birbirine çok benzeyen kelimeler aynı turda yeni kelime olarak yan yana gelmiyor.
- **Aç bırakmama:** Sevilen konu öne alınıyor ama sevilmeyen konu geri itilmiyor.

### 8.4 Nasıl değerlendirdik: simüle öğrenciler

Gerçek öğrenci verimiz olmadığı için değerlendirmeyi sahte öğrencilerle yaptık. Önemli nokta şu: sorular, kartlar ve model güncellemeleri uygulamanın kendi kodundan geçiyor; sadece öğrenci simüle ediliyor.

- **3 öğrenci tipi:** ilgiye duyarlı (ilgi unutmayı gerçekten yavaşlatıyor), ilgiden bağımsız (ilgi hiçbir şeyi değiştirmiyor; "yanlış alarm" testi bununla yapılıyor) ve kırılgan (yanlışlar ilgiyi sert düşürüyor, ilgi çok düşerse bırakıyor).
- **4 sistem kademesi:** off (ilgi yok), static (eski LexiPath), loop (tam döngü) ve balanced (ilgi ölçülüyor ve bellek modelinde kullanılıyor, ama kelime seçimine girmiyor).
- **Kendini kandırmaya karşı önlem:** Tek ayar (λ = 10) ayrı bir ayar grubunda seçildi. Raporlanan sayılar, bu sırada hiç bakılmamış ayrı bir rapor grubundan geliyor: her tip için 10 öğrenci, 30 gün, günde 3 tur. Aynı öğrenci dört kademede de çalıştırıldı, yani karşılaştırmalar eşleştirilmiş.

### 8.5 İlk denemenin dersi

İlk denemede model ilgiye duyarlı öğrenciyi ilgiden bağımsız öğrenciden ayıramadı. İki sebep bulduk:

1. **Maruz kalma karışması:** Seçim ilgiyi izleyince sevilen konunun kelimeleri daha çok çalışılıyor. Bu yüzden ilgiden bağımsız öğrencide bile "sevdiği konuyu daha iyi hatırlıyor" görüntüsü oluşuyor.
2. **Konunun aç kalması:** Sevilmeyen konuya sadece zor yeni kelimeler kalınca üst üste yanlışlar geliyor, ilgi düşüyor ve kırılgan öğrenciler daha çok bırakıyor.

Buna göre "balanced" kademesini ve aç bırakmama kuralını ekledik, ayar ve rapor gruplarını ayırdık. İlk denemenin sonuçlarını da dürüst bir bulgu olarak sakladık.

### 8.6 Sonuçlar

**Model ilgi etkisini buluyor mu?** Balanced kademesinde evet. İlgiye duyarlı öğrencide c = 0,41 ± 0,17 ve d = 0,31 ± 0,26, yani sıfırdan anlamlı şekilde büyük. İlgiden bağımsız öğrencide c = 0,11 ± 0,16 ve d = 0,00 ± 0,25, yani model olmayan bir etkiyi uydurmuyor.

**Seçim ilgiyi izlerse ne oluyor?** Loop ve static kademelerinde ilgiden bağımsız öğrencide bile sahte bir etki çıkıyor (örneğin loop'ta c = 0,66). Pratik sonuç: ilginin etkisini ölçmek isteyen bir sistem, ölçüm sırasında seçimi ilgiden bağımsız tutmalı.

**Öğrenci başına tespit:** 30 günde henüz güvenilir değil. Etki ancak çok sayıda öğrencinin verisi birlikte kullanıldığında görülüyor.

**İlgiye göre seçim öğrenmeyi nasıl etkiliyor?** "off" kademesine göre fark:
- Eski LexiPath'in ilgiye göre seçimi (static) bu simülasyonda öğrenmeyi azaltıyor: hatırlanan kelime sayısı her üç öğrenci tipinde 2 ile 3 kelime arası düşüyor. Sevilen konu öne çıkınca diğer konular daha az tekrar ediliyor.
- Loop bu zararın çoğunu gideriyor; ilgiye duyarlı ve bağımsız öğrencide fark anlamsız seviyeye iniyor.
- Ama kırılgan öğrencide loop işe yaramadı, aksine zarar verdi: bu öğrenci off'a göre ortalama 10 gün daha erken bırakıyor.
- Balanced kademesinde hiçbir öğrenci tipinde anlamlı bir zarar yok.

**Karar:** Simülasyondaki en iyi tasarım, ilgiyi ölçüp bellek modelinde kullanmak ama kelime seçimini ilgiye bırakmamak. Bu yüzden uygulamanın varsayılan modu 10 Aralık'ta "balanced" yapıldı. Tam döngü "loop" araştırma modu olarak açılabiliyor.

**Zarar vermiyor kontrolü:** İlgi nötrken gerçek SLAM verisinde tahmin değişmiyor (log-loss 0,40244 = 0,40244).

**Testler:** Projede şu an 171 otomatik test var ve hepsi geçiyor.

---

## 9. Zayıf yönler ve sınırlar

Bunları açıkça söylüyoruz:

- **Gerçek öğrenci verisi yok.** Tahminlerin uygulamadaki isabeti gerçek öğrencilerle ölçülmedi. Uygulamayı 11 deneme kullanıcısıyla denedik; bu veri çok az. Ekip üyelerimizden biri sistemi kendisi kullanarak İspanyolca kelime öğrendi.
- **Novelty sonuçları simülasyondan geliyor.** Öğrencilerin kurallarını biz koyduk. Simülasyon, böyle bir döngü varsa modelin onu bulabildiğini, yoksa uydurmadığını gösteriyor; gerçek öğrencilerin böyle davrandığını göstermiyor.
- **Öğrenci başına ilgi etkisi** 30 günde güvenilir biçimde tespit edilemiyor.
- **K-Means grupları zayıf ayrışıyor** (silüet yaklaşık 0,23); bunlar doğal kümeler değil, kademeler.
- **İlgi modelinin eğitim verisi ekip yazımı.** Katalogda olmayan ilgiler (spor, anime gibi) ancak en yakın konuya bağlanabiliyor.
- **Konuşma puanlama eşikleri** sentetik seslerle ayarlandı; öğretmen etiketli gerçek ses verisi yok.
- **SLAM'deki tekrar aralıkları kısa** (medyan yaklaşık yarım gün). Bu yüzden uzun vadeli unutma veriden iyi öğrenilemiyor; 28 günü aşan aralıklarda HLR ile uzatma yapılıyor.

---

## 10. Kalan işler

- Blok diyagramın son hâliyle yeniden çizilmesi (novelty ve yeni özelliklerle).
- Öğrenci–öğretmen etkileşim senaryosunun yazılması.
- Türkçe final raporu (kapak, kod ve çıktı bölümleri, ilgili çalışmalar bölümü).
- Diğer sistemlerle karşılaştırma slaytı ve kongre tarzı sunum.
- Teslim paketinin (ZIP) hazırlanıp temiz bir klasörde denenmesi.
- Kodun GitHub'a gönderilmesi (yerelde kayıtlı, henüz gönderilmedi).
- İleride: küçük bir gerçek kullanıcı pilotu.

---

## 11. Özet: ne yaptık, neden yaptık, sonuç ne?

- **Ne yaptık?** İngilizce bilenlere İspanyolca kelime öğreten, gerçek Duolingo verisiyle eğitilmiş, ilgiyi sohbet ve resimle öğrenen, 4 farklı yolla soru soran bir akıllı öğretmen sistem kurduk. Üzerine yeni bir fikir ekledik: ilgi ile bilginin birbirini etkilediği bir döngü.
- **Neden yaptık?** Hoca her bloğu bir makine öğrenmesi görevi olan, ilgiyi farklı yollarla keşfeden ve literatüre göre yeni bir şey getiren bir sistem istedi. İlk sürümde görev ile veri uyumsuzdu; bunu düzeltmek için sistemi sıfırdan kurduk.
- **Sonuç ne?** Hatırlama tahmini eski modele göre anlamlı biçimde iyileşti (test log-loss 0,4192 → 0,4060; HGB + DKT ortalamasıyla geliştirme setinde 0,3937). İlgi sohbeti sözlük dışı cümlelerde bile 0,91 F1 ile çalışıyor. Novelty simülasyonu iki önemli bulgu verdi: ilgi etkisi ancak seçim ilgiden bağımsızken doğru ölçülebiliyor, ve ilgiye göre kelime seçmek öğrenmeye zarar verebiliyor. Bu bulguya dayanarak uygulamanın varsayılanını "balanced" yaptık. Bunu en büyük dersimiz olarak görüyoruz: her fikri ölçtük ve işe yaramayanı, ne kadar çekici görünse de, geri çektik.
