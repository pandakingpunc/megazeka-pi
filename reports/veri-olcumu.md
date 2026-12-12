# Megazeka-Pi v1 — Veri Ölçümü Raporu

Tüm sayılar aşağıdaki komutlarla yerel ortamda (Python 3.12 `.venv`, GPU'suz) doğrudan ölçülmüştür:

```powershell
.\.venv\Scripts\python.exe -X utf8 -m megazeka_pi.uret --out data --seed 42 --train 20000 --val 500 --test 1000 --ornek 20
.\.venv\Scripts\python.exe -X utf8 -m megazeka_pi.denetle --data data
.\.venv\Scripts\python.exe -X utf8 scripts/veri_olcumu.py
```

Ham ölçüm çıktısı: `reports/veri-olcumu.json`.

> **2026-12-12 güncellemesi (Claude):** tam ondalığa dönen sonuçlar artık π=3 ve π verilmemiş sorularda da ondalık yazılıyor (`217/2` yerine `108,5`, `7/2` yerine `3,5`); kesir yalnız π=22/7'de ve sonu gelmeyen bölmelerde kalıyor. Tablodaki sha256 ve boyutlar yeni veriye göre; örnek sayıları ve token uzunlukları değişmedi. Bölüm 4'teki 12 örnek ilk sürümden.

## 1. Bölüm Özeti, Sızıntı Denetimi ve SHA-256

| Bölüm | Örnek | Benzersiz `anahtar` | Doğrulanan ara eşitlik | Boyut (bayt) | SHA-256 (LF satır sonu) |
|---|---:|---:|---:|---:|---|
| `train` | 20.000 | 14.790 | 63.932 | 12.351.177 | `7618d44eb4f59d0034e1dcc716be80e0d17a99ce8387a775ccaccd4bd263753e` |
| `val` | 500 | 500 | 1.602 | 306.255 | `a61b71e7f1568696922392ad6011adc84625bfa2e22953cd8f431c369d967eee` |
| `test` | 1.000 | 1.000 | 3.160 | 615.508 | `607db09a6b2abd88f257caac4ca808145ecef113b4978e9430fa637c222f388c` |
| **Toplam** | **21.500** | **16.290** | **68.694** | **13.272.940** | Bölümler arası `anahtar` kesişimi: **0** |

- Tüm 21.500 örnek ve 68.694 ara eşitlik bağımsız `megazeka_pi/denetle.py` doğrulayıcısından hatasız geçmiştir.
- `train`, `val` ve `test` arasında ortak `anahtar` (`kind|pi|sayılar`) ve ortak soru metni yoktur (`0` sızıntı).
- `train` yarıçap/çap sayı dağılımı (22.600 değer): **15.165** (%67,1) 1–30 arası tam sayı, **5.140** (%22,7) ondalık (`0,5`–`29,5`, `1,2`–`15,8`), **2.295** (%10,2) 31–60 arası tam sayı.

## 2. Tür × π Dağılımı (`train`, 20.000 örnek)

| Soru türü (`kind`) | `π = 3` | `π = 3,14` | `π = 22/7` | `π` verilmemiş | Toplam |
|---|---:|---:|---:|---:|---:|
| `cap_yaricap` | 360 | 280 | 40 | 120 | 800 |
| `cevre` | 450 | 350 | 50 | 150 | 1.000 |
| `alan` | 450 | 350 | 50 | 150 | 1.000 |
| `ters_cevre` | 450 | 350 | 50 | 150 | 1.000 |
| `ters_alan` | 450 | 350 | 50 | 150 | 1.000 |
| `dilim_alani` | 630 | 490 | 70 | 210 | 1.400 |
| `yay_uzunlugu` | 630 | 490 | 70 | 210 | 1.400 |
| `dilim_cevresi` | 540 | 420 | 60 | 180 | 1.200 |
| `halka_alani` | 630 | 490 | 70 | 210 | 1.400 |
| `yarim_ceyrek_alan` | 540 | 420 | 60 | 180 | 1.200 |
| `yarim_ceyrek_cevre` | 540 | 420 | 60 | 180 | 1.200 |
| `sozel_tekerlek_yol` | 630 | 490 | 70 | 210 | 1.400 |
| `sozel_tekerlek_tur` | 540 | 420 | 60 | 180 | 1.200 |
| `sozel_dilim_pizza` | 540 | 420 | 60 | 180 | 1.200 |
| `sozel_cit` | 540 | 420 | 60 | 180 | 1.200 |
| `sozel_saat` | 540 | 420 | 60 | 180 | 1.200 |
| `sozel_alan_farki` | 540 | 420 | 60 | 180 | 1.200 |
| **Toplam (`train`)** | **9.000 (%45,0)** | **7.000 (%35,0)** | **1.000 (%5,0)** | **3.000 (%15,0)** | **20.000** |

`val` (500): `π=3` 229 (%45,8), `π=3,14` 171 (%34,2), `π=22/7` 29 (%5,8), verilmemiş 71 (%14,2).  
`test` (1.000): `π=3` 454 (%45,4), `π=3,14` 346 (%34,6), `π=22/7` 54 (%5,4), verilmemiş 146 (%14,6).

## 3. Token Uzunlukları (`unsloth/Qwen3.5-4B` tokenizer)

Ölçüm yöntemi: `AutoTokenizer.from_pretrained("unsloth/Qwen3.5-4B")` (yalnız tokenizer dosyaları, model ağırlığı indirilmedi), `apply_chat_template(messages, tokenize=False, add_generation_prompt=False)` ardından `tokenizer(..., add_special_tokens=False, truncation=False)`.

Sohbet şablonu yanıt ön eki doğrulandı: `<|im_start|>assistant\n<think>\n\n</think>\n\n`.

| Bölüm | En az | Medyan | Ortalama | P95 | P99 | En çok |
|---|---:|---:|---:|---:|---:|---:|
| `train` (toplam ChatML) | 86 | 186 | 183,0 | 233 | 252 | **281** |
| `val` (toplam ChatML) | 99 | 187 | 182,4 | 231 | 250 | **264** |
| `test` (toplam ChatML) | 98 | 185 | 182,4 | 231 | 250 | **262** |
| **Genel (21.500 örnek)** | **86** | **186** | **183,0** | **233** | **252** | **281** |
| Yalnız asistan cevabı (21.500) | 61 | 136 | 132,3 | 176 | 193 | **206** |

**`max_seq_length` önerisi:** Ölçülen en uzun eğitim örneği **281 token** olduğu için `configs/v1-q35-4b.json` dosyasında **`max_seq_length = 512`** seçilmiştir (en uzun örneğin 1,82 katı; uzun gerçek sözel sorulara da pay bırakır, Kesir'deki 1792'ye göre L4'te belirgin hız ve bellek avantajı sağlar). Çıkarım için `max_new_tokens = 384` (en uzun asistan yanıtı 206 tokenın ~1,86 katı) yeterlidir.

## 4. 12 Rastgele Örnek (`train`, `random.Random(2026)`, olduğu gibi)

### Örnek 1 (`train-03904` · `yarim_ceyrek_alan` · `π = 3,14`)
**Soru:**
```text
Bir yarım dairenin yarıçapı 30 cm'dir. Alanı kaç cm² bulunur? (π yerine 3,14 alınız)
```
**Çözüm:**
```text
Verilenler: r = 30 cm, π = 3,14
İstenen: yarım dairenin alanı
Formül: Alan = (π · r²) ÷ 2
Yerine koyma: Alan = (3,14 · 30²) ÷ 2
30² = 900
900 ÷ 2 = 450
450 · 3,14 = 1413
Cevap: 1413 cm²
```

### Örnek 2 (`train-10469` · `yarim_ceyrek_alan` · `π = 3,14`)
**Soru:**
```text
Yarıçap uzunluğu 4 cm olan bir çeyrek daire şeklindeki kartonun alanı kaç cm² olur? π yerine 3,14 kullanın.
```
**Çözüm:**
```text
Verilenler: r = 4 cm, π = 3,14
İstenen: çeyrek dairenin alanı
Formül: Alan = (π · r²) ÷ 4
Yerine koyma: Alan = (3,14 · 4²) ÷ 4
4² = 16
16 ÷ 4 = 4
4 · 3,14 = 12,56
Cevap: 12,56 cm²
```

### Örnek 3 (`train-16467` · `dilim_cevresi` · `π = 3,14`)
**Soru:**
```text
Yarıçapı 39 cm ve merkez açısı 240° olan daire diliminin çevresi kaç cm'dir? π = 3,14 alınız.
```
**Çözüm:**
```text
Verilenler: r = 39 cm, α = 240°, π = 3,14
İstenen: daire diliminin çevresi
Formül: Ç = (α / 360) · 2 · π · r + 2 · r
Yerine koyma: Ç = (240 / 360) · 2 · 3,14 · 39 + 2 · 39
240 / 360 = 2/3
2 · 39 = 78
(2/3) · 78 = 52
52 · 3,14 = 163,28
163,28 + 78 = 241,28
Cevap: 241,28 cm
```

### Örnek 4 (`train-16772` · `cevre` · `π = 3`)
**Soru:**
```text
Bir yuvarlak tepsinin yarıçapı 30 cm'dir. Çevresi kaç cm bulunur? π = 3 alınız.
```
**Çözüm:**
```text
Verilenler: r = 30 cm, π = 3
İstenen: çemberin çevresi
Formül: Ç = 2 · π · r
Yerine koyma: Ç = 2 · 3 · 30
2 · 30 = 60
3 · 60 = 180
Cevap: 180 cm
```

### Örnek 5 (`train-03364` · `sozel_cit` · `π = 3`)
**Soru:**
```text
Yarıçapı 1,2 m olan yuvarlak havuzun çevresi 5 kat şerit ile sarılacaktır. En az kaç m şerit kullanılmalıdır? pi = 3 alınız.
```
**Çözüm:**
```text
Verilenler: r = 1,2 m, sıra sayısı = 5, π = 3
İstenen: gereken toplam çit uzunluğu
Formül: Ç = 2 · π · r ve Uzunluk = Ç · sıra
Yerine koyma: Ç = 2 · 3 · 1,2
2 · 1,2 = 2,4
3 · 2,4 = 7,2
7,2 · 5 = 36
Cevap: 36 m
```

### Örnek 6 (`train-07317` · `dilim_cevresi` · `π = 3,14`)
**Soru:**
```text
Kanka şunu yapamadım, merkez açısı 90°, yarıçapı 6,4 cm olan bir daire diliminin çevre uzunluğu kaç cm olur? (π = 3,14)
```
**Çözüm:**
```text
Verilenler: r = 6,4 cm, α = 90°, π = 3,14
İstenen: daire diliminin çevresi
Formül: Ç = (α / 360) · 2 · π · r + 2 · r
Yerine koyma: Ç = (90 / 360) · 2 · 3,14 · 6,4 + 2 · 6,4
90 / 360 = 1/4
2 · 6,4 = 12,8
(1/4) · 12,8 = 3,2
3,2 · 3,14 = 10,048
10,048 + 12,8 = 22,848
Cevap: 22,848 cm
```

### Örnek 7 (`train-19695` · `cap_yaricap` · `π` verilmemiş)
**Soru:**
```text
d = 7 cm, yarıçap kaç?
```
**Çözüm:**
```text
Verilenler: d = 7 cm
İstenen: çemberin yarıçapı
Formül: r = d ÷ 2
Yerine koyma: r = 7 ÷ 2
7 ÷ 2 = 7/2
Cevap: 7/2 cm
```

### Örnek 8 (`train-18238` · `sozel_tekerlek_yol` · `π = 3`)
**Soru:**
```text
tekerlek d = 46 cm, 100 tur, alınan yol? π=3
```
**Çözüm:**
```text
Verilenler: d = 46 cm, tur sayısı = 100, π = 3
İstenen: tekerleğin aldığı toplam yol
Formül: Ç = π · d ve Yol = Ç · tur
Yerine koyma: Ç = 3 · 46
3 · 46 = 138
138 · 100 = 13800
Cevap: 13800 cm
```

### Örnek 9 (`train-13783` · `yarim_ceyrek_cevre` · `π = 3,14`)
**Soru:**
```text
r = 1 cm, çeyrek daire çevresi? π = 3,14
```
**Çözüm:**
```text
Verilenler: r = 1 cm, π = 3,14
İstenen: çeyrek dairenin çevresi
Formül: Ç = (2 · π · r) ÷ 4 + 2 · r
Yerine koyma: Ç = (2 · 3,14 · 1) ÷ 4 + 2 · 1
2 · 1 = 2
2 ÷ 4 = 0,5
0,5 · 3,14 = 1,57
1,57 + 2 = 3,57
Cevap: 3,57 cm
```

### Örnek 10 (`train-18762` · `sozel_tekerlek_tur` · `π = 3,14`)
**Soru:**
```text
π ≈ 3,14 kabul ederek, 301,44 cm uzunluğundaki bir yolda yarıçapı 6 cm olan oyuncak araba tekerleği kaç tur döner?
```
**Çözüm:**
```text
Verilenler: r = 6 cm, yol = 301,44 cm, π = 3,14
İstenen: tekerleğin attığı tur sayısı
Formül: Ç = 2 · π · r ve Tur = Yol ÷ Ç
Yerine koyma: Ç = 2 · 3,14 · 6
2 · 6 = 12
3,14 · 12 = 37,68
Yerine koyma: Tur = 301,44 ÷ 37,68
301,44 ÷ 37,68 = 8
Cevap: 8 tur
```

### Örnek 11 (`train-17951` · `sozel_cit` · `π = 3,14`)
**Soru:**
```text
Yarıçapı 14 m olan dairesel çocuk parkının etrafına 2 sıra şerit çekilecektir. Toplam kaç m şerit gerekir? (π yerine 3,14 alınız)
```
**Çözüm:**
```text
Verilenler: r = 14 m, sıra sayısı = 2, π = 3,14
İstenen: gereken toplam çit uzunluğu
Formül: Ç = 2 · π · r ve Uzunluk = Ç · sıra
Yerine koyma: Ç = 2 · 3,14 · 14
2 · 14 = 28
3,14 · 28 = 87,92
87,92 · 2 = 175,84
Cevap: 175,84 m
```

### Örnek 12 (`train-16086` · `halka_alani` · `π = 3,14`)
**Soru:**
```text
Eş merkezli iki çemberin yarıçapları 3 m ve 2 m'dir. (π ≈ 3,14) arada kalan halkanın alanı kaç m² olur?
```
**Çözüm:**
```text
Verilenler: R = 3 m, r = 2 m, π = 3,14
İstenen: daire halkasının alanı
Formül: Alan = π · (R² − r²)
Yerine koyma: Alan = 3,14 · (3² − 2²)
3² = 9
2² = 4
9 − 4 = 5
3,14 · 5 = 15,7
Cevap: 15,7 m²
```
