# Megazeka-Pi v1 — değerlendirme (2026-12-12)

Taban `unsloth/Qwen3.5-4B`, LoRA r16/alpha 32, 20.000 sentetik örnek, 2 epoch = 2500 adım, Colab Pro **L4** (bf16).
Ölçümler `colab/megazeka_pi_q35_4b.ipynb` ile aynı oturumda yapıldı; ham dosyalar bu klasörde (`puan-*.json`, `tahminler/`).

## Eğitim
- Süre 4.690 sn (~78 dk), 0,533 adım/sn (değerlendirmeler dahil), tepe VRAM 11.953 MiB.
- Doğrulama kaybı: 250 → 0,0041 · 500 → 0,0012 · 1000 → 0,0018 · 1500 → 0,0009 · 2000 → 0,00029 · 2500 → **0,00026** (en iyisi son adım; `v1-q35-4b` ile `v1-q35-4b-best` aynı dosya, sha256 `88aad7ad…`).
- Duman testi: 20 adım, maske 20.000/20.000, kararlı ~1,45 sn/adım, 11,5 GB.

## Sonuçlar (katı puan: `Cevap:` satırı + her ara eşitlik + π kuralı)

| Küme | Taban (katı) | Taban (esnek, alt sınır) | **v1** | v1 hatalı ara eşitlikli | v1 π ihlali |
|---|---:|---:|---:|---:|---:|
| Sentetik test, ilk 200 | 0/200 | 112/200 | **198/200** | 2 | 0 |
| Sentetik test, 1.000 | — | — | **995/1000** | 5 | 0 |
| Kör `gercek1`, 120 | 1/120 | 86/120 | **118/120** | 0 | 0 |
| Kör, eğitimle ortak işlem yapısı olmayan 56 | — | — | **56/56** | 0 | 0 |

- **Taban katı puanı biçim yüzünden ~0:** taban serbest metin + LaTeX yazıyor, `Cevap:` satırı yok (200'de 163, 120'de 104 okunamadı). Matematiği ölçmek için ayrıca **esnek okuma** yapıldı (son kalın ifade ya da son satırdaki sayı / π ifadesi). Bu okuyucu bazı doğru cevapları kaçırıyor (`**90 metredir**` gibi yazımlar elle bakınca doğru çıktı), yani esnek sayılar **alt sınır**dır.
- Tabanın elle görülen gerçek hatası: π verilmeyen sorularda kendiliğinden 3,14 alıp sayı vermek (`9π` yerine `28,26`, `36π` yerine `113,04`). v1'de π kuralı ihlali 0 (kör testte π verilmemiş 29/29).
- v1 kör testte π kırılımı: 3 → 39/41, 3,14 → 32/32, verilmemiş → 29/29, 22/7 → 18/18. 368 ara eşitliğin hepsi doğru.

## v1'in yanlışları
**Kör test (2):** ikisi de şablon dışı anlatımda soruyu yanlış okuma; hesap doğru.
- `gercek1-075` "Yarım daire şeklindeki bir bahçenin çapı 30 m'dir. Bahçenin etrafı tek sıra telle çevrilecekse kaç m tel gerekir? (π = 3)" → model tam daire çiti gibi `Ç = π · d = 90` yazdı; doğrusu yarım daire çevresi 45 + 30 = **75**. (Çit soruları veride hep tam daire.)
- `gercek1-110` "Saat 3.00'ten 3.40'a kadar uzunluğu 9 cm olan yelkovanın ucu kaç cm yol alır? (π = 3)" → süreyi 20 dakika okudu (doğrusu 40), sonuç 18; doğrusu **36**. (Veride süre hep "x dakikada" diye veriliyor.)

**Sentetik test (5/1000):** hepsi büyük sayılarla aritmetik hatası, model biçimi ve π kuralını doğru uyguluyor.
- `3,14 · 3481 = 10928,34` (doğrusu 10930,34), `3,14 · 383,24 = 1205,3736` (1203,3736), `(22/7) · 1764 = 56424/7` (5544), `1386 − 3168/7 = 6544/7` (6534/7), `10648/7 − 3168/7 = 1200` (7480/7). Türler: alan 48/50, halka 69/70, alan farkı 58/60; 22/7 kırılımı 51/54.

## Değerlendirme
- Hedeflenen davranış (kurallı adım adım çözüm, π kuralı, ara eşitliklerin doğruluğu) kör testte tutuyor: 118/120, temiz 56/56, π ihlali ve hatalı ara eşitlik 0.
- Taban zaten matematiğin çoğunu biliyor (esnek ≥ 86/120); v1'in kazancı asıl olarak biçim, π kuralı ve tutarlılıkta.
- Zayıf yanlar: (1) şablon dışı anlatım (yarım daireye çit, saat aralığından süre), (2) 3-4 basamaklı çarpmada ve 22/7'li kesir çıkarmasında arada bir hesap hatası.
- v1.1 için aday: yarım/çeyrek daire çit ve "saat a'dan b'ye" süre şablonları; büyük sayılı çarpmayı ara adımlara bölmek; 22/7'de 7'nin katı yarıçap ağırlığı.
