# LexiPath — Rapor

**Hedef:** İngilizce bilen başlangıç öğrencisine İspanyolca kelime öğreten, unutmayı ve öğrenci davranışını modelleyen uyarlamalı tutor.

## 2026-12-02 / 03 — Tutor mantığı denetimi ve düzeltmeler
- Model ve tutor denetimi yapıldı, bulgular düzeltildi (b5e9861).
- Tanıtım kartından hemen sonraki cevap: doğru 1/4, yanlış 2 kat sayılıyor (2cf648d).
- Sanal öğrencilerle yolculuk denetimi: 21 sorun bulundu.
  - 4 yüksek + 2 orta düzeltildi (eb49f71): görsel görev, ipuçlu cevap, "öğrenildi" kuralı, konuşma tekrarı, aksanlı kelimede ilgi sorusu, tanılamada bilinmeyen kelimeye kart.
  - 3 orta düzeltildi (493f5c3): tanılamada ipucu yok, durum yazma+dinlemenin zayıfına bakıyor, ilgi soruları konular arasında dönüyor.
  - Kalan 12 sorun düzeltildi (7c2a404): yazılı yedek cevap, profil güveni, ipucu sonrası kontrol, kalibrasyon ayrımı, ilerleme ekranı, karıştırma kuyruğu, kartın hemen ardından "tekrar" görünmesi, "öğrenildi" için 1 gün şartı, 3 yanlışta kartın geri gelmesi, konuşma ipucu, zaman sıfırlama. Çift sayım bulgusu (#20) bilinçli tasarım olarak bırakıldı.

## Mevcut durum
- 138 test geçiyor. Uygulama `Baslat.cmd` ile açılıyor.
- Açık: ilgi modeli sözlük dışı kelimelerde zayıf; gerçek öğrenci verisiyle kalibrasyon ölçülmeli.
