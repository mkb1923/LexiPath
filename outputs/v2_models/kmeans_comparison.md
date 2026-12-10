# K-Means eski ve yeni ayar karşılaştırması

Eski: StandardScaler, 6 ölçü, 1901 kayıt. Yeni: 36 sorudan az cevaplı kayıtlar çıkarıldı (1399 kayıt), RobustScaler, PCA ile 3 boyut.
Silüet ve CH: yüksek iyi. DB: düşük iyi. "6 ölçü" sütunları aynı grupların orijinal 6 ölçüde ölçülmüş halidir.

| Ayar | k | Silüet | Silüet (6 ölçü) | DB | DB (6 ölçü) | CH | CH (6 ölçü) | ARI | En küçük grup |
|---|---|---|---|---|---|---|---|---|---|
| Eski | 2 | 0.320 | 0.320 | 1.36 | 1.36 | 861 | 861 | 0.997 | %34.7 |
| Eski | 3 | 0.233 | 0.233 | 1.56 | 1.56 | 648 | 648 | 0.968 | %10.2 |
| Eski | 4 | 0.194 | 0.194 | 1.61 | 1.61 | 562 | 562 | 0.972 | %8.8 |
| Eski | 5 | 0.164 | 0.164 | 1.64 | 1.64 | 493 | 493 | 0.748 | %5.6 |
| Eski | 6 | 0.169 | 0.169 | 1.68 | 1.68 | 446 | 446 | 0.827 | %4.6 |
| Yeni | 2 | 0.386 | 0.327 | 1.11 | 1.31 | 895 | 690 | 0.988 | %34.0 |
| Yeni | 3 | 0.323 | 0.262 | 1.15 | 1.50 | 763 | 526 | 1.000 | %8.9 |
| Yeni | 4 | 0.308 | 0.225 | 1.14 | 1.58 | 706 | 443 | 0.986 | %7.4 |
| Yeni | 5 | 0.249 | 0.169 | 1.18 | 1.63 | 647 | 392 | 0.994 | %6.3 |
| Yeni | 6 | 0.238 | 0.143 | 1.20 | 1.66 | 599 | 340 | 0.639 | %4.4 |

## k=3 grupları (eski ayar)

| Ölçü | Grup 1 (%10) | Grup 2 (%41) | Grup 3 (%49) | Gruplar arası fark (η²) |
|---|---|---|---|---|
| Yazma doğruluğu | 0.63 | 0.75 | 0.84 | 0.39 |
| Dinleme doğruluğu | 0.61 | 0.79 | 0.89 | 0.52 |
| Tekrarla gelişme | 0.11 | 0.12 | 0.05 | 0.16 |
| Zamanla hatırlama | 0.75 | 0.85 | 0.87 | 0.33 |
| Zor kelime doğruluğu | 0.48 | 0.64 | 0.78 | 0.61 |
| Oturum istikrarı | 0.60 | 0.66 | 0.75 | 0.42 |
| Tur planı (tam güven) | 2 yazma/2 dinleme, 5 tekrar/1 yeni | 2 yazma/2 dinleme, 3 tekrar/3 yeni | 2 yazma/2 dinleme, 2 tekrar/4 yeni | |
| Tur planı (%50 güven) | 2 yazma/2 dinleme, 4 tekrar/2 yeni | 2 yazma/2 dinleme, 3 tekrar/3 yeni | 2 yazma/2 dinleme, 3 tekrar/3 yeni | |

## k=3 grupları (yeni ayar)

| Ölçü | Grup 1 (%9) | Grup 2 (%40) | Grup 3 (%51) | Gruplar arası fark (η²) |
|---|---|---|---|---|
| Yazma doğruluğu | 0.64 | 0.72 | 0.84 | 0.38 |
| Dinleme doğruluğu | 0.59 | 0.78 | 0.90 | 0.55 |
| Tekrarla gelişme | 0.10 | 0.12 | 0.05 | 0.17 |
| Zamanla hatırlama | 0.70 | 0.85 | 0.89 | 0.51 |
| Zor kelime doğruluğu | 0.47 | 0.62 | 0.79 | 0.59 |
| Oturum istikrarı | 0.60 | 0.65 | 0.74 | 0.38 |
| Tur planı (tam güven) | 2 yazma/2 dinleme, 5 tekrar/1 yeni | 2 yazma/2 dinleme, 4 tekrar/2 yeni | 2 yazma/2 dinleme, 2 tekrar/4 yeni | |
| Tur planı (%50 güven) | 2 yazma/2 dinleme, 4 tekrar/2 yeni | 2 yazma/2 dinleme, 3 tekrar/3 yeni | 2 yazma/2 dinleme, 2 tekrar/4 yeni | |
