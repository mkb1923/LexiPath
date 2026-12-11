# LexiPath — Rapor

**Hedef:** İngilizce bilen başlangıç öğrencisine İspanyolca kelime öğreten, unutmayı ve öğrenci davranışını modelleyen uyarlamalı tutor.

## 2026-12-02 / 03 — Tutor mantığı denetimi ve düzeltmeler
- Model ve tutor denetimi yapıldı, bulgular düzeltildi (b5e9861).
- Tanıtım kartından hemen sonraki cevap: doğru 1/4, yanlış 2 kat sayılıyor (2cf648d).
- Sanal öğrencilerle yolculuk denetimi: 21 sorun bulundu.
  - 4 yüksek + 2 orta düzeltildi (eb49f71): görsel görev, ipuçlu cevap, "öğrenildi" kuralı, konuşma tekrarı, aksanlı kelimede ilgi sorusu, tanılamada bilinmeyen kelimeye kart.
  - 3 orta düzeltildi (493f5c3): tanılamada ipucu yok, durum yazma+dinlemenin zayıfına bakıyor, ilgi soruları konular arasında dönüyor.
  - Kalan 12 sorun düzeltildi (7c2a404): yazılı yedek cevap, profil güveni, ipucu sonrası kontrol, kalibrasyon ayrımı, ilerleme ekranı, karıştırma kuyruğu, kartın hemen ardından "tekrar" görünmesi, "öğrenildi" için 1 gün şartı, 3 yanlışta kartın geri gelmesi, konuşma ipucu, zaman sıfırlama. Çift sayım bulgusu (#20) bilinçli tasarım olarak bırakıldı.

## 2026-12-03 — İlgi modeline anlam benzerliği
- Küçük, çevrimdışı bir metin anlam modeli (MiniLM, 23 MB) eklendi: sözlükte olmayan kelimeler en yakın ilgi konusuna bağlanıyor.
- Sözlük kelimesi içermeyen kör sette başarı (F1) 0,18 → 0,91. Model dosyası yoksa eski model devreye giriyor.
- Commit edildi, GitHub'a gönderildi.

## 2026-12-03 — Yeni özellikler (sırayla)
- 1. Sözlük ekranı: tüm 100 kelime konulara göre; resim, ses, örnek cümle, durum, arama.
- 2. Yanlış cevaba kişisel açıklama: hata türü (b/v, sessiz h, ñ, rr, eksik/fazla/yer değiştirmiş harf, aksan) + öğrencinin geçmişi (kaçıncı yanlış, öteki mod, son görülme, tekrar eden hata kalıbı).
- 3. Kelimeler arası bağ: anlamca yakın (MiniLM), yazımı benzer, resmi benzer kelimeler; tanıtım kartı, geri bildirim ve sözlükte gösteriliyor. Seçimi değiştirmiyor (anlamca yakın kelimeleri birlikte öğretmek karıştırmayı artırır).
- 4. Öğrenciye özel unutma hızı: öğrencinin kendi cevaplarından iki sayı (genel hatırlama farkı, uzun aralarda unutma farkı) öğrenilip HGB tahmini düzeltiliyor. SLAM DEV'de (TEST'e dokunulmadan) log-loss 0,40423 → 0,40377; küçük ama anlamlı (%95 GA −0,00093…−0,00011). Yeni öğrencide etkisi sıfırdan başlıyor, cevap biriktikçe büyüyor.
- 5. İlgiye göre örnek cümle: 100 kelime × 6 konu = 600 A1 cümle (çevrimdışı yazıldı, otomatik + elle kontrol, `data/v2/interest_examples_es.json`). Öğrencinin net bir favori konusu varsa (ilgi ≥ 0,40) tanıtım kartı, geri bildirim, ipucu ve sözlükte o konudaki cümle gösteriliyor.
- 6. Uyarlamalı tanılama: 12 soru, konu ve yazma/dinleme dengesi aynı; her slottaki kelime o ana kadarki cevaplara göre seçiliyor (Rasch yetenek tahmini, en bilgilendirici kelime). Sonunda "konularındaki N/M kelimeyi muhtemelen biliyorsun" tahmini.
- 7. Derin bilgi izleme: öğrencinin cevap dizisini sırayla okuyan iki model denendi (DKT = GRU, SAKT = dikkat). SLAM DEV'de tek başına HGB'den biraz kötü (log-loss HGB 0,4026; DKT 0,4068; SAKT 0,4169), ama HGB ile DKT'nin yarı yarıya ortalaması 0,3937: şimdiye kadarki en büyük kazanç (%95 GA −0,0117…−0,0065). DKT, HGB silinmeden komiteye beşinci görüş olarak eklendi; hatırlama tahmini artık ikisinin ortalaması. Uygulama torch'a ihtiyaç duymuyor (ağırlıklar numpy ile çalışıyor, `outputs/v2_models/dkt_v1.npz`). torch yalnızca yeniden eğitim için gerekli (`python src/experiment_dkt.py`, ardından `--export`). SAKT bellek sorunu yüzünden son 256 cevapla sınırlandı.
- Commit edildi (a38a9b1, GitHub'a gönderildi); o gün 156 test geçiyordu.

## 2026-12-04 — Arayüz: denetim ve yeni tema
- Denetim raporu: `docs/ui_denetim_2026-12-04.md` (ekran görüntüleri `docs/ui_audit/`; `yeni_*` dosyaları yeni hali).
- Tema "Defter ve Mürekkep": sıcak kâğıt zemin, mürekkep metin, tek vurgu rengi kiremit (`#B3401E`, koyuda `#E98A62`). Fontlar Fraunces (başlık ve kelime) + Atkinson Hyperlegible (metin), `web/static/fonts/`, OFL lisansı `LICENSES/`. İmza detay: doğru cevapta kelimenin altına mürekkep çizgisi. Tüm değerler `style.css` başındaki değişkenlerde.
- Koyu mod: sistemi izliyor, üst bardaki düğmeyle değiştirilebiliyor.
- Researcher view anahtarı: model bilgileri (tahmin kutusu, zaman simülasyonu, 6D profil, kümeler, nedensel tablo) öğrenciden gizli, anahtarla açılıyor.
- Cevap sızıntısı düzeltildi: açık yazma/dinleme sorusunda tahmin metni hedef kelimeyi göstermiyor (sunucuda maskeleniyor).
- Erişilebilirlik (WCAG 2.1 AA): sonuç ekran okuyucuya duyuruluyor, ekran değişince odak başlığa/cevap kutusuna gidiyor, görsel seçeneklerin adı var, konu kartları "seçili" okunuyor, resim penceresi Esc ile kapanıyor, hareket azaltma ayarına uyuluyor, tüm metin ve kontrol kontrastları açık ve koyu modda ölçüldü.
- Commit edildi (a38a9b1, GitHub'a gönderildi).

## 2026-12-04 — Yeni kelime: önce öğren, sonra sına
- Sorun (erto'nun gözlemi): Yeni kelime çoğunlukla dinleme sorusuna düşüyordu ve tanıtım kartından hemen sonra geldiği için öğrenci az önce gördüğü kelimeyi yazıyordu. Ayrıca her turda en az 1 yeni kelime zorunluydu.
- Şimdi: Turun yeni kelimeleri en başta kartlarla gösteriliyor ("New word 1 of 3"). Sınavları en erken 3. soruda geliyor ve ipucu yok. İlk sınav sırasıyla yazma, resim, konuşma oluyor; dinleme en sona kalıyor (gerekirse yazma ile dinleme yer değiştiriyor, sayıları aynı kalıyor). Turda en fazla 4 yeni kelime var.
- Bu ilk sınav gerçek bir hatırlama sayılıyor (`after_study_card`), kopya gibi 1/4 ağırlıkla değil. "Mastered" için 1 gün şartı aynen duruyor.
- Yeni kelime durdurma:
  - (a) Turun sonunda "No new words this round" kutusu var.
  - (b) Öğretilmiş kelimelerden 10'dan fazlası tekrar bekliyorsa tur otomatik olarak sadece tekrar oluyor ve nedeni yazıyor.
- 3 kez üst üste yanlışta gelen "tekrar bak" kartı eskisi gibi sorudan hemen önce çıkıyor.
- Commit edildi (a38a9b1, GitHub'a gönderildi).

## 2026-12-09 / 10 — Novelty: İlgi ↔ Bilgi Döngüsü
- Ayrıntılı rapor (ilgili çalışmalar, sonuçlar, iddia → kod haritası): `docs/novelty_ilgi_bilgi_dongusu.md`.
- M1: İlginin unutmaya etkisi öğrenci başına öğreniliyor (`personal_memory.py`, c ve d). İlgi nötrken model aynı kalıyor; SLAM DEV log-loss 0,40244 = 0,40244.
- M2: Her konu için iki katmanlı ilgi tutuluyor (`interest_state.py`): başarı artırıyor, üst üste yanlış düşürüyor, açık cevaplar güncelliyor, 14 günlük yarı ömürle sönüyor. Örtük sinyaller sadece kaydediliyor.
- M3: Köprü kelime, küçük başarılar (yeni kelimede ve tekrarda), iki konu arasında seçim, girişim cezası; sevilmeyen konu geri itilmiyor.
- 4 kademe: off / static / loop / balanced (`TutorEngine.interest_mode`). 10 Aralık: erto'nun kararıyla varsayılan balanced; loop araştırma modu (`LEXIPATH_INTEREST_MODE=loop`).
- Simülasyon (`simulate_interest_loop.py`): 3 öğrenci tipi, ayar grubu (λ=10 burada seçildi) ve görülmemiş rapor grubu (10 öğrenci × 30 gün).
  - Dengeli ölçümde model ilgi etkisini buluyor ve etki olmayan öğrencide uydurmuyor (havuzlanmış tahmin).
  - Seçim ilgiyi izlediğinde maruz kalma karışması sahte bir etki üretiyor.
  - İlgiye göre seçim (static) hatırlamayı düşürüyor. loop bu zararın çoğunu gideriyor, ama kırılgan öğrencide daha erken bırakmaya yol açıyor.
- İlk deneme (düzeltmeden önceki) ayrı dosyada saklandı ve raporda dürüst bulgu olarak yer alıyor.
- Commit edildi (7efb3e8 ve d195f26, GitHub'a gönderildi); 171 test geçiyor.

## Mevcut durum
- 171 test geçiyor. Uygulama `Baslat.cmd` ile açılıyor.
- Sınırlılık: tahminlerin isabeti gerçek öğrenci verisiyle ölçülmedi; erto sistemi kendisi kullanarak İspanyolca kelime öğrendi.
