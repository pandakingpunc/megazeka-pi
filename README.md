# Megazeka-Pi · Türkçe adım adım çember ve daire çözücü

Megazeka-Pi’ye “Yarıçapı 7 cm olan dairenin alanı kaç cm²'dir? (π = 3)” yazabilirsiniz. Model verilenleri, isteneni ve formülü ayırır, ara işlemleri tek satırlık eşitliklerle yazar ve yanıtı `Cevap: 147 cm²` satırıyla bitirir. Aynı soruda π değeri verilmediyse (`r = 6 cm olan dairenin alanı?`) kendi kendine `3` ya da `3,14` seçmez; sonucu `Cevap: 36π cm²` olarak bırakır.

**v1.0 ilk açık sürümdür.** Taban model `unsloth/Qwen3.5-4B` üzerinde 20.000 sentetik örnekle QLoRA eğitildi. Kaynak kod, bağımsız doğrulayıcı, puanlayıcı, kör test soruları ve kaydedilmiş ham çıktılar bu depodadır. Eğitilmiş adaptör ve veri kümesi Hugging Face’ten indirilebilir; modeli kullanmak için yeniden eğitmeniz gerekmez. [Model kartı](https://huggingface.co/pandakingpunc/megazeka-pi-tr) · [Veri kümesi](https://huggingface.co/datasets/pandakingpunc/megazeka-pi-tr-steps)

| Modele verilen soru | Modelin `Cevap:` satırı |
|---|---|
| `Yarıçapı 7 cm olan dairenin alanı kaç cm²'dir? (π = 3)` | `147 cm²` |
| `Yarıçapı 2,5 cm olan bir madeni paranın bir yüzünün alanı kaç cm²'dir? (π = 3,14)` | `19,625 cm²` |
| `r = 6 cm olan dairenin alanı?` | `36π cm²` |
| `Yarıçapı 9 cm ve merkez açısı 120° olan dilimin çevresi kaç cm'dir? π cinsinden yazınız.` | `6π + 18 cm` |
| `Çapı 14 cm olan yarım dairenin çevresi kaç cm'dir? π = 22/7` | `36 cm` |
| `Yarıçapı 12 m olan dairesel havuzun etrafına 2 m genişliğinde yürüyüş yolu yapılacaktır. Yolun alanı kaç m²'dir? (π = 3)` | `156 m²` |
| `Yelkovan uzunluğu 20 cm olan saatte yelkovanın ucu 45 dakikada kaç cm hareket eder? (π = 3,14)` | `94,2 cm` |

Bunlar v1.0’ın 120 soruluk kör test (`gercek1`) üzerinde kaydedilmiş gerçek çıktılarıdır. Aşağıda beş farklı soru türü ve π durumu için modelin tam yanıtları olduğu gibi verilmiştir. [Kör test soruları](data/gercek1.jsonl) · [Kör test çıktıları](reports/v1/tahminler/v1-q35-4b-gercek1.jsonl) · [Sentetik test çıktıları](reports/v1/tahminler/v1-q35-4b-test.jsonl)

### Gerçek model çıktıları (kör testten olduğu gibi)

**1. π = 3 (`gercek1-015`):** `Yarıçapı 7 cm olan dairenin alanı kaç cm²'dir? (π = 3)`

```text
Verilenler: r = 7 cm, π = 3
İstenen: dairenin alanı
Formül: Alan = π · r²
Yerine koyma: Alan = 3 · 7²
7² = 49
3 · 49 = 147
Cevap: 147 cm²
```

**2. π = 3,14 (`gercek1-020`):** `Yarıçapı 2,5 cm olan bir madeni paranın bir yüzünün alanı kaç cm²'dir? (π = 3,14)`

```text
Verilenler: r = 2,5 cm, π = 3,14
İstenen: dairenin alanı
Formül: Alan = π · r²
Yerine koyma: Alan = 3,14 · 2,5²
2,5² = 6,25
3,14 · 6,25 = 19,625
Cevap: 19,625 cm²
```

**3. π verilmemiş (`gercek1-018`):** `r = 6 cm olan dairenin alanı?`

```text
Verilenler: r = 6 cm, π değeri verilmemiş
İstenen: dairenin alanı
Formül: Alan = π · r²
Yerine koyma: Alan = π · 6²
6² = 36
π · 36 = 36π
Cevap: 36π cm²
```

**4. π = 22/7 (`gercek1-073`):** `Çapı 14 cm olan yarım dairenin çevresi kaç cm'dir? π = 22/7`

```text
Verilenler: d = 14 cm, π = 22/7
İstenen: yarım dairenin çevresi
Formül: Ç = π · (d ÷ 2) + d
Yerine koyma: Ç = (22/7) · (14 ÷ 2) + 14
14 ÷ 2 = 7
(22/7) · 7 = 22
22 + 14 = 36
Cevap: 36 cm
```

**5. Sözel soru (`gercek1-108`):** `Yelkovan uzunluğu 20 cm olan saatte yelkovanın ucu 45 dakikada kaç cm hareket eder? (π = 3,14)`

```text
Verilenler: r = 20 cm, süre = 45 dakika, π = 3,14
İstenen: yelkovanın ucunun aldığı yol
Formül: Yol = (süre / 60) · 2 · π · r
Yerine koyma: Yol = (45 / 60) · 2 · 3,14 · 20
45 / 60 = 3/4
2 · 20 = 40
(3/4) · 40 = 30
30 · 3,14 = 94,2
Cevap: 94,2 cm
```

## π kuralı ve çözüm biçimi

Megazeka-Pi’nin öğrendiği temel kurallar:

- **Soru π değerini veriyorsa** (`π = 3`, `π'yi 3,14 alınız`, `(π ≈ 3,14)`, `π = 22/7` vb.) yalnızca o değer kullanılır ve sonuç sayı olarak yazılır.
- **Soru π değeri vermiyorsa** sonuç **π cinsinden** bırakılır (`36π cm²`, `6π + 18 cm`); model kendi kendine `3` ya da `3,14` alıp sayıya çevirmez.
- **Kesin aritmetik ve Türkçe yazım:** Ondalık ayırıcı virgüldür (`19,625`); yuvarlama yapılmaz. Tam ondalığa dönen sonuçlar ondalık, `π = 22/7` ve sonu gelmeyen bölmeler sadeleştirilmiş kesir olarak yazılır.
- **Sabit çözüm yapısı:** Her çözüm `Verilenler:`, `İstenen:`, `Formül:`, `Yerine koyma:` (ters sorularda `Bilinmeyeni yalnız bırakma:`), tek işlemli ara eşitlik satırları ve son satırda `Cevap:` biçimini izler. Sağlama satırı eklenmez.

## Sonuçlar

**Kör test (`gercek1`)** 17 soru türünden 120 elle yazılmış soru içerir (`data/gercek1.jsonl`). Sorular üretici şablonlarına bakılmadan ders kitabı, LGS tarzı, konuşma dili ve kısa sembolik yazım karışımıyla hazırlanmış; cevap anahtarı hem elle hem bağımsız doğrulayıcıyla kontrol edilerek model çalıştırılmadan önce SHA-256 ile dondurulmuştur. 120 sorunun 64’ü yaygın ders kitabı sayıları nedeniyle eğitimdeki bir işlem yapısıyla (`tür|π|sayılar`) çakışır; kalan **56 temiz soru** ayrı satırda raporlanmıştır.

Katı puanlama, `Cevap:` satırının okunabilirliğini, son değerin kesin matematiksel eşdeğerliğini, her ara eşitliğin doğruluğunu ve π kuralına uyumu birlikte ölçer.

| Küme | Taban (katı) | Taban (esnek, alt sınır) | **v1** | v1 hatalı ara eşitlikli | v1 π ihlali |
|---|---:|---:|---:|---:|---:|
| Sentetik test, ilk 200 | 0/200 | 112/200 | **198/200** | 2 | 0 |
| Sentetik test, 1.000 | — | — | **995/1000** | 5 | 0 |
| Kör `gercek1`, 120 | 1/120 | 86/120 | **118/120** | 0 | 0 |
| Kör, eğitimle ortak işlem yapısı olmayan 56 | — | — | **56/56** | 0 | 0 |

**Tablo nasıl okunmalı?** Taban `Qwen3.5-4B` modelinin katı puanının sıfıra yakın görünmesinin nedeni matematiği bilmemesi değil, biçimdir: taban serbest metin ve LaTeX yazar, `Cevap:` satırı kullanmaz (200 soruda 163, 120 soruda 104 yanıt katı okuyucuda okunamadı). Matematiği ayrı görmek için yapılan **esnek okuma** (son kalın ifade veya son satırdaki sayı / π ifadesi) bazı doğru yanıtları kaçırır (örneğin `**90 metredir**` gibi yazımlar elle bakınca doğru çıkmıştır); bu nedenle **esnek puan alt sınırdır** ve **taban model matematiği çoğunlukla zaten bilmektedir** (kör testte en az 86/120).

**v1’in asıl kazancı biçim, π kuralı ve tutarlılıktır.** Taban modelin elle görülen temel kural hatası, π verilmeyen sorularda kendiliğinden `3,14` alıp sayıya çevirmesidir (örneğin `r = 6 cm olan dairenin alanı?` sorusunda `36π` yerine `yaklaşık olarak 113.04 cm²` ile bitirmesi). v1’de π kuralı ihlali tüm kümelerde **0**’dır (kör testte π verilmemiş **29/29**). Kör testte π kırılımı: `π = 3` → 39/41, `π = 3,14` → 32/32, verilmemiş → 29/29, `π = 22/7` → 18/18; denetlenen **368 ara eşitliğin tamamı doğrudur**. [Değerlendirme raporu](reports/v1/degerlendirme.md) · [Kör test dondurma kaydı](reports/gercek1-dondurma.md)

## Hatalar ve bilinen zayıflıklar

### Kör testteki 2 yanlış (`118/120`)

İki yanlıştaki ara hesaplar doğrudur; hata, eğitim şablonlarının dışındaki soru anlatımını yanlış okumaktan kaynaklanmıştır.

**1. `gercek1-075` (`yarim_ceyrek_cevre`, `π = 3`)**  
**Soru:** `Yarım daire şeklindeki bir bahçenin çapı 30 m'dir. Bahçenin etrafı tek sıra telle çevrilecekse kaç m tel gerekir? (π = 3)`

Modelin cevabı (olduğu gibi):

```text
Verilenler: d = 30 m, sıra sayısı = 1, π = 3
İstenen: gereken çit uzunluğu
Formül: Ç = π · d
Yerine koyma: Ç = 3 · 30
3 · 30 = 90
Cevap: 90 m
```

**Doğrusu:** Yarım dairenin çevresi yay + çap olduğu için `(3 · 30) ÷ 2 + 30 = 45 + 30 = 75 m`. Eğitim verisindeki çit soruları hep tam daire olduğundan model soruyu tam daire çiti olarak okudu.

**2. `gercek1-110` (`sozel_saat`, `π = 3`)**  
**Soru:** `Saat 3.00'ten 3.40'a kadar uzunluğu 9 cm olan yelkovanın ucu kaç cm yol alır? (π = 3)`

Modelin cevabı (olduğu gibi):

```text
Verilenler: r = 9 cm, süre = 20 dakika, π = 3
İstenen: yelkovanın ucunun aldığı yol
Formül: Yol = (süre / 60) · 2 · π · r
Yerine koyma: Yol = (20 / 60) · 2 · 3 · 9
20 / 60 = 1/3
2 · 9 = 18
(1/3) · 18 = 6
6 · 3 = 18
Cevap: 18 cm
```

**Doğrusu:** 3.00’ten 3.40’a geçen süre 40 dakikadır; `(40 / 60) · 2 · 3 · 9 = 36 cm`. Eğitim verisinde süre hep doğrudan “x dakikada” biçiminde verildiği için model saat aralığından dakikayı yanlış çıkardı.

### Sentetik testteki 5 aritmetik hatası (`995/1000`)

1.000 soruluk sentetik testteki 5 yanlışın tamamı biçim ve π kuralına uygundur; hepsi büyük sayılı çarpma veya `22/7`’li kesir çıkarma adımındaki tek satırlık aritmetik hatasından kaynaklanır (tür kırılımı: `alan` 48/50, `halka_alani` 69/70, `sozel_alan_farki` 58/60; `22/7` kırılımı 51/54):

| Kimlik | Tür (`π`) | Modelin yanlış ara eşitliği | Doğrusu |
|---|---|---|---|
| `test-00101` | `alan` (`3,14`) | `3,14 · 3481 = 10928,34` | `10930,34` |
| `test-00920` | `halka_alani` (`3,14`) | `3,14 · 383,24 = 1205,3736` | `1203,3736` |
| `test-00201` | `alan` (`22/7`) | `(22/7) · 1764 = 56424/7` | `5544` |
| `test-00036` | `sozel_alan_farki` (`22/7`) | `1386 − 3168/7 = 6544/7` | `6534/7` |
| `test-00347` | `sozel_alan_farki` (`22/7`) | `10648/7 − 3168/7 = 1200` | `7480/7` |

### Bilinen zayıflıklar

- **Büyük sayılı çarpma ve `22/7` kesir aritmetiği:** 3–4 basamaklı sayılarla `3,14` çarpması ve `22/7`’li kesir çıkarma/sadeleştirme adımlarında arada bir hesap hatası yapabilir.
- **Şablon dışı anlatım:** Yarım daireye çit çekme veya “saat 3.00’ten 3.40’a” gibi eğitim kalıplarında olmayan anlatımlarda soruyu yakın gördüğü şablona çekebilir. Çözümü öğrenciye göstermeden önce kurulan formülü ve ara adımları kontrol edin.

## Kapsam: 17 soru türü ve kapsam dışı olanlar

| Grup | Türler |
|---|---|
| Temel | `cap_yaricap`, `cevre`, `alan` |
| Ters sorular | `ters_cevre`, `ters_alan` (alandan yarıçap daima tam kare) |
| Dilim, yay, halka | `dilim_alani`, `yay_uzunlugu`, `dilim_cevresi`, `halka_alani` |
| Yarım / çeyrek | `yarim_ceyrek_alan`, `yarim_ceyrek_cevre` |
| Sözel problemler | `sozel_tekerlek_yol`, `sozel_tekerlek_tur`, `sozel_dilim_pizza`, `sozel_cit`, `sozel_saat`, `sozel_alan_farki` |

Eğitim verisindeki π dağılımı: **%45** `π = 3`, **%35** `π = 3,14`, **%5** `π = 22/7`, **%15** verilmemiş (`π` cinsinden).

**Kapsam dışı olanlar (v1.0’da eğitilmedi):**
- **Taralı alan problemleri** (kare veya dikdörtgen içine çizilmiş daire, iki dairenin kesişimi vb.)
- **Birim çevirme** (soru içinde `cm` ↔ `m`, `m` ↔ `km` dönüşümü gerektiren problemler)
- **Akrep soruları** (saat problemleri yalnızca yelkovan hareketini kapsar)

## Kurulum ve kullanım

Çıkarım kodu (`megazeka_pi/cikarim.py` ve `sohbet.py`) **Unsloth gerektirmez**; `transformers`, `peft` ve `bitsandbytes` ile 4-bit NF4 olarak çalışır. Önce sisteminize uygun CUDA destekli PyTorch’u ([pytorch.org](https://pytorch.org/get-started/locally/)), ardından çıkarım bağımlılıklarını kurun:

```shell
git clone https://github.com/pandakingpunc/megazeka-pi.git
cd megazeka-pi
git checkout v1.0
python -m pip install -r requirements.txt
```

### Terminalden soru sorma (`sohbet.py`)

İlk çalıştırmada `unsloth/Qwen3.5-4B` tabanı ve `pandakingpunc/megazeka-pi-tr` (`v1.0`) adaptörü Hugging Face’ten indirilir.

```shell
# Etkileşimli oturum (çıkmak için q yazın)
python -X utf8 sohbet.py

# Tek soru sorup çıkma
python -X utf8 sohbet.py "Yarıçapı 7 cm olan dairenin alanı kaç cm²'dir? (π = 3)"

# Yerel adaptör klasörüyle çalıştırma
python -X utf8 sohbet.py --adapter models/v1-q35-4b
```

Linux’ta isteğe bağlı olarak `flash-linear-attention` kurulması Qwen3.5’in doğrusal dikkat katmanlarını hızlandırır; kurulu değilse standart PyTorch yolu kullanılır.

### Python içinden

Qwen3.5-4B görsel-metin modeli olduğu için `AutoModelForImageTextToText` ile yüklenir; adaptör yalnızca metin katmanlarında eğitildi. Eğitimle uyumlu çıktı için `enable_thinking=False` kullanın.

```python
import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig

base_id = "unsloth/Qwen3.5-4B"
adapter_id = "pandakingpunc/megazeka-pi-tr"
tokenizer = AutoTokenizer.from_pretrained(base_id)
quant = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
)
base = AutoModelForImageTextToText.from_pretrained(
    base_id,
    dtype=torch.bfloat16,
    device_map="cuda",
    quantization_config=quant,
)
model = PeftModel.from_pretrained(base, adapter_id, revision="v1.0").eval()

messages = [{"role": "user", "content": "Yarıçapı 7 cm olan dairenin alanı kaç cm²'dir? (π = 3)"}]
prompt = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False,
)
inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
with torch.inference_mode():
    output = model.generate(
        **inputs,
        do_sample=False,
        max_new_tokens=384,
        pad_token_id=tokenizer.pad_token_id,
    )
answer = tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
print(answer)
```

Toplu JSONL çıkarımı için:

```shell
python -X utf8 -m megazeka_pi.cikarim --test data/gercek1.jsonl --out tahminler.jsonl
```

## Eğitim verisi ve yeniden üretim

Üretici (`megazeka_pi/uret.py`) her sorunun ara işlemlerini ve son değerini kesin kesir + sembolik π aritmetiğiyle hesaplar; bağımsız doğrulayıcı (`megazeka_pi/denetle.py`) 21.500 sentetik örnekteki **68.694 ara eşitliği** sıfırdan denetler ve bölümler arasında işlem anahtarı sızıntısı olmadığını (`0` kesişim) doğrular. [Veri ölçümü raporu](reports/veri-olcumu.md)

| Hugging Face bölümü | Örnek | İçerik |
|---|---:|---|
| `train` | 20.000 | Sentetik soru ve adım adım çözüm (`seed=42`). |
| `validation` | 500 | Eğitim sırasında doğrulama kaybı izleme. |
| `test` | 1.000 | Ayrı tutulmuş sentetik test soruları ve çözümleri. |
| `test_gercek1` | 120 | Elle yazılmış kör test (`messages` yalnız soruyu, `meta.answer` beklenen cevabı taşır). |

```python
from datasets import load_dataset

veri = load_dataset("pandakingpunc/megazeka-pi-tr-steps", revision="v1.0")
ornek = veri["test_gercek1"][0]
print(ornek["messages"][0]["content"])
print(ornek["meta"]["answer"], ornek["meta"]["birim"])
```

### Eğitim ayarları

| Ayar | Değer |
|---|---|
| Taban model | `unsloth/Qwen3.5-4B` (Apache-2.0), 4-bit QLoRA |
| LoRA | `r = 16`, `alpha = 32`, `dropout = 0`, metin katmanları (`q/k/v/o/gate/up/down_proj`) |
| Eğitim | 20.000 örnek, 2 epoch = 2.500 adım, efektif batch 16 (`8 × 2`) |
| Öğrenme oranı ve bağlam | `2e-4`, `linear`, `warmup_steps = 50`, `max_seq_length = 512` (en uzun örnek: 281 token) |
| Kayıp maskesi | Yalnız asistan yanıtı (`<\|im_start\|>assistant\n<think>\n\n</think>\n\n` sonrası) |
| Donanım ve süre | Google Colab Pro **NVIDIA L4** (`bf16`), **4.690 sn (~78 dk)**, tepe VRAM **11.953 MiB (~12 GB)** |
| Doğrulama kaybı | 250 → 0,0041 · 1000 → 0,0018 · 2000 → 0,00029 · 2500 → **0,00026** (en iyi nokta son adım) |

[Eğitim yapılandırması](configs/v1-q35-4b.json) · [Eğitim betiği](training/train.py) · [Colab Pro L4 not defteri](colab/megazeka_pi_q35_4b.ipynb)

### Yerelde doğrulama ve puanlama (GPU gerektirmez)

```shell
python -m pip install -r requirements-dev.txt
python -m pytest -v

# Veriyi aynı tohumla üretip bağımsız doğrulayıcıdan geçirme
python -X utf8 -m megazeka_pi.uret --out data --seed 42 --train 20000 --val 500 --test 1000 --ornek 20
python -X utf8 -m megazeka_pi.denetle --data data

# Kaydedilmiş kör test tahminlerini model indirmeden yeniden puanlama
python -X utf8 -m megazeka_pi.puanla --test data/gercek1.jsonl --tahmin reports/v1/tahminler/v1-q35-4b-gercek1.jsonl --out reports/puan-kontrol.json
```

### Colab’da yeniden eğitim

`colab/megazeka_pi_q35_4b.ipynb` dosyasını Google Colab’a yükleyin ve çalışma zamanı olarak **NVIDIA L4 GPU** seçin (`bfloat16` desteği olmayan T4’te Qwen3.5 `float32`’ye düşüp çok yavaşlar). Not defteri kaynak kodu Drive’a yazar, veriyi aynı tohumla üretip SHA-256 ile doğrular, 20 adımlık duman testi ve taban ölçümünün ardından tam eğitimi (~78 dk, ~12 GB tepe VRAM) çalıştırır. Test edilen eğitim ortamı: Unsloth 2026.12.8, TRL 1.19.0, Transformers 5.18.0, PEFT 0.22.0, PyTorch 2.14.1+cu130.

## Megazeka ailesi

[Megazeka](https://github.com/pandakingpunc/megazeka) Türkçe yazımı düzeltir. [Megazeka-Sayı](https://github.com/pandakingpunc/megazeka-sayi) yazıyla söylenen sayıları bağlama uygun rakam biçimine dönüştürür. [Megazeka-Denklem](https://github.com/pandakingpunc/megazeka-denklem) bir bilinmeyenli denklemleri çözer. [Megazeka-Kesir](https://github.com/pandakingpunc/megazeka-kesir) kesir işlemlerini Türkçe adımlarla anlatır. **Megazeka-Pi**, çember ve daire problemlerini π kuralına uyarak adım adım çözmeye odaklanır.

## English summary

Megazeka-Pi v1.0 is a Turkish step-by-step circle and disk geometry LoRA adapter trained on `unsloth/Qwen3.5-4B` with 20,000 verified synthetic examples (17 problem types). Its core target behavior is strict adherence to the Turkish school-math π rule—using the exact value given in the prompt (`3`, `3,14`, or `22/7`) or leaving the answer in terms of `π` when none is specified—along with verifiable single-operation intermediate steps ending in `Cevap:`. On a held-out blind test of 120 hand-written questions, v1.0 scored **118/120** (56/56 on questions sharing no operation key with training, 0 π-rule violations, 368/368 valid intermediate equalities), and **995/1000** on the synthetic test split. The base model already knows most of the underlying math (≥86/120 with a lenient lower-bound parser, 1/120 strict due to free-form LaTeX); v1.0's main gains are structured formatting, consistent π-rule compliance, and step-level reliability. Code, evaluation sets, raw predictions, and verifier scripts are included.

## Lisans ve yazar

Kaynak kod [MIT](LICENSE), model adaptörü [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0), özgün veri [CC0-1.0](https://creativecommons.org/publicdomain/zero/1.0/) lisansıyla yayımlanmıştır. Taban model Qwen3.5-4B ([Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) · [unsloth/Qwen3.5-4B](https://huggingface.co/unsloth/Qwen3.5-4B)) Apache-2.0 lisanslıdır.

Mustafa Karatüm · [ORCID 0009-0006-7053-2872](https://orcid.org/0009-0006-7053-2872)
