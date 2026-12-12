"""Colab Pro L4 not defterini yerel dosyalardan otomatik uretir.

Kullanim (proje kokunden):
  python -X utf8 colab/notebook_olustur.py

Cikti:
  colab/megazeka_pi_q35_4b.ipynb
    - megazeka_pi/*.py ve training/train.py %%writefile ile otomatik gomulur (elle kopyalama yok).
    - configs/v1-q35-4b.json ve pilot ayari gomulur.
    - Veri ayni tohumla not defterinin icinde uretilir ve yerel sha256 ile karsilastirilir.
    - nbformat ile dogrulanir, tum kod hucreleri compile() ile denetlenir, LF satir sonuyla yazilir.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import nbformat

KOK = Path(__file__).resolve().parents[1]
CIKTI = KOK / "colab" / "megazeka_pi_q35_4b.ipynb"


def sha256_dosya(yol: Path) -> str:
    return hashlib.sha256(yol.read_bytes()).hexdigest()


def lf_oku(yol: Path) -> str:
    return yol.read_text(encoding="utf-8").replace("\r\n", "\n").replace("\r", "\n")


def md(metin: str) -> dict:
    return nbformat.v4.new_markdown_cell(metin.strip("\n"))


def kod(metin: str) -> dict:
    return nbformat.v4.new_code_cell(metin.strip("\n"))


def hucreleri_derle(nb) -> None:
    """Tum kod hucrelerini Python compile() ile denetler (%%writefile govdeleri dahil)."""
    for idx, hucre in enumerate(nb.cells):
        if hucre.cell_type != "code":
            continue
        kaynak = hucre.source
        satirlar = kaynak.splitlines()
        if not satirlar:
            continue
        if satirlar[0].startswith("%%writefile "):
            hedef = satirlar[0].split(None, 1)[1].strip()
            govde = "\n".join(satirlar[1:]) + "\n"
            if hedef.endswith(".py"):
                compile(govde, f"cell[{idx}]:{hedef}", "exec")
            elif hedef.endswith(".json"):
                json.loads(govde)
            continue

        temiz = []
        for s in satirlar:
            if s.lstrip().startswith(("!", "%")):
                girinti = s[: len(s) - len(s.lstrip())]
                temiz.append(f"{girinti}pass  # ipython")
            else:
                temiz.append(s)
        compile("\n".join(temiz) + "\n", f"cell[{idx}]", "exec")


def main() -> None:
    ayar = json.loads(lf_oku(KOK / "configs" / "v1-q35-4b.json"))
    pilot = {
        **ayar,
        "warmup_steps": 5,
        "eval_steps": 10,
        "save_steps": 10,
        "not": "Duman testi: 20 adim, 16 val ornegi.",
    }

    veri_hashleri = {}
    veri_satirlari = {}
    for ad in ("train", "val", "test"):
        yol = KOK / "data" / f"{ad}.jsonl"
        if not yol.is_file():
            raise FileNotFoundError(
                f"Yerel veri dosyasi yok: {yol}. Once `python -X utf8 -m megazeka_pi.uret` calistirin."
            )
        veri_hashleri[f"{ad}.jsonl"] = sha256_dosya(yol)
        veri_satirlari[ad] = sum(1 for s in yol.open(encoding="utf-8") if s.strip())

    toplam_adim = (
        math.ceil(math.ceil(veri_satirlari["train"] / ayar["batch_size"]) / ayar["gradient_accumulation"])
        * ayar["epochs"]
    )
    paket_dosyalari = sorted((KOK / "megazeka_pi").glob("*.py"))
    gercek1_yol = KOK / "data" / "gercek1.jsonl"
    gercek1_metin = gercek1_yol.read_bytes().decode("utf-8")
    gercek1_sha = sha256_dosya(gercek1_yol)
    train_py = lf_oku(KOK / "training" / "train.py")

    hucreler = [
        md(f"""
# Megazeka-Pi v1 · Qwen3.5-4B egitimi (Colab Pro L4)

Turkce cember ve daire problemlerini adim adim ve **π kuralina** uyarak cozen LoRA egitimi (`unsloth/Qwen3.5-4B`, Apache-2.0).

- **Donanim:** Calisma zamani turu olarak **L4** secin (`bfloat16`). T4'te `bfloat16` yoktur; Qwen3.5 `float32`'ye duser ve cok yavaslar.
- **Akis:**
  1. GPU + Drive baglantisi (`MyDrive/megazeka-pi-colab/`)
  2. Kurulum (`unsloth`, `flash-linear-attention`)
  3. Paket (`megazeka_pi/*.py`), `training/train.py` ve ayarlarin otomatik yazilmasi
  4. Verinin ayni tohumla (`seed={ayar['seed']}`) uretilmesi ve yerel SHA-256 ile birebir dogrulanmasi
  5. **Duman testi** (20 adim, ilk 20 adimda adim suresi ve tepe VRAM)
  6. **Egitim oncesi taban olcumu** (taban Qwen3.5-4B, 200 test ornegi + 120 soruluk kor test `gercek1`, `enable_thinking=False`)
  7. **Tam egitim** ({toplam_adim} adim, checkpoint Drive'a; koparsa 1-3'u calistirip `DEVAM = True` ile surdur)
  8. **Egitim sonrasi olcum** (ayni 200 ornek karsilastirmasi + tam {veri_satirlari['test']} orneklik test)
  9. `soru(...)` etkilesimli deneme hucresi

Bu not defteri `colab/notebook_olustur.py` ile yerel dosyalardan otomatik uretildi; duzenlemeleri yerel kaynak dosyalarda yapip yeniden uretin.
"""),
        kod("""
# 1) GPU + Drive
!nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
import os
from google.colab import drive
drive.mount('/content/drive')
KOK = '/content/drive/MyDrive/megazeka-pi-colab'
for d in ('megazeka_pi', 'training', 'configs', 'data', 'models', 'reports/tahminler'):
    os.makedirs(f'{KOK}/{d}', exist_ok=True)
os.environ['UNSLOTH_COMPILE_LOCATION'] = '/content/unsloth_compiled_cache'  # Drive'a degil yerel diske
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['PYTHONUTF8'] = '1'
os.chdir(KOK)
print('KOK =', KOK)
"""),
        kod("""
# 2) Kurulum (Unsloth + Qwen3.5 dogrusal dikkat cekirdekleri)
!pip install -q --upgrade unsloth
!pip install -q flash-linear-attention
import importlib.metadata as im
for p in ('unsloth', 'unsloth_zoo', 'trl', 'transformers', 'peft', 'bitsandbytes', 'torch', 'flash-linear-attention'):
    try:
        print(f'{p:24s}', im.version(p))
    except Exception as e:
        print(f'{p:24s} YOK ({e})')
"""),
        md("## 3) Yerel kaynak dosyalarin yazilmasi (`megazeka_pi/*.py`, `training/train.py`, ayarlar)\n\nAsagidaki hucreler `colab/notebook_olustur.py` tarafindan yerel dosyalardan otomatik gomulmustur."),
    ]

    for py_yol in paket_dosyalari:
        icerik = lf_oku(py_yol).rstrip("\n")
        hucreler.append(kod(f"%%writefile megazeka_pi/{py_yol.name}\n{icerik}"))

    hucreler.append(kod(f"%%writefile training/train.py\n{train_py.rstrip(chr(10))}"))

    hucreler.append(
        kod(f"""
# Ayar dosyalari (configs/v1-q35-4b.json ve pilot)
import json
AYAR = {ayar!r}
PILOT = {pilot!r}
with open('configs/v1-q35-4b.json', 'w', encoding='utf-8', newline='\\n') as f:
    json.dump(AYAR, f, ensure_ascii=False, indent=2)
with open('configs/pilot-q35-4b.json', 'w', encoding='utf-8', newline='\\n') as f:
    json.dump(PILOT, f, ensure_ascii=False, indent=2)
print('Ayarlar yazildi: max_seq_length =', AYAR['max_seq_length'], '| epochs =', AYAR['epochs'])
""")
    )

    hucreler.append(
        kod(f"""
# 4) Veri uretimi (ayni tohum) + yerel SHA-256 karsilastirmasi + bagimsiz denetim
import hashlib, os, subprocess, sys

BEKLENEN_SHA = {veri_hashleri!r}
TOHUM = {ayar['seed']!r}
TRAIN_N = {veri_satirlari['train']!r}
VAL_N = {veri_satirlari['val']!r}
TEST_N = {veri_satirlari['test']!r}

def sha_dosya(yol):
    return hashlib.sha256(open(yol, 'rb').read()).hexdigest()

eksik_veya_farkli = any(
    not os.path.isfile(f'data/{{ad}}') or sha_dosya(f'data/{{ad}}') != beklenen
    for ad, beklenen in BEKLENEN_SHA.items()
)
if eksik_veya_farkli:
    subprocess.run(
        [
            sys.executable, '-X', 'utf8', '-m', 'megazeka_pi.uret',
            '--out', 'data', '--seed', str(TOHUM),
            '--train', str(TRAIN_N), '--val', str(VAL_N), '--test', str(TEST_N),
        ],
        check=True,
    )
else:
    print('Veri dosyalari Drive uzerinde mevcut ve SHA-256 uyumlu.')

for ad, beklenen in BEKLENEN_SHA.items():
    gercek = sha_dosya(f'data/{{ad}}')
    assert gercek == beklenen, f'{{ad}} SHA-256 uyusmuyor! beklenen={{beklenen}} gercek={{gercek}}'
    satir = sum(1 for s in open(f'data/{{ad}}', encoding='utf-8') if s.strip())
    print(f'{{ad:12s}} SHA-256 OK ({{satir}} satir)  {{gercek[:16]}}...')

!python -X utf8 -m megazeka_pi.denetle --data data
""")
    )

    hucreler.append(
        kod(f"""
# 4b) KOR TEST gercek1 (120 elle yazilmis soru, cevap anahtari donduruldu; egitimde kullanilmaz)
import hashlib
GERCEK1 = {gercek1_metin!r}
with open('data/gercek1.jsonl', 'wb') as f:
    f.write(GERCEK1.encode('utf-8'))
_g1 = hashlib.sha256(open('data/gercek1.jsonl', 'rb').read()).hexdigest()
assert _g1 == {gercek1_sha!r}, f'gercek1 SHA-256 uyusmuyor: {{_g1}}'
print('gercek1.jsonl SHA-256 OK', _g1[:16], '...', GERCEK1.count(chr(10)), 'soru')
""")
    )

    hucreler.append(
        kod(f"""
# 5) DUMAN TESTI: 20 adim, 16 val ornegi -> maske denetimi + ilk 20 adim sure/tepe VRAM + kayit
!rm -f reports/gecmis-pilot-q35-4b.jsonl
!python -X utf8 training/train.py --config configs/pilot-q35-4b.json --ad pilot-q35-4b --max-steps 20 --max-val-examples 16 2>&1 | tee reports/pilot-q35-4b.log | grep -v -E "^\\s*$|it/s\\]$"
import json
a = json.load(open('models/pilot-q35-4b/egitim_ayari.json', encoding='utf-8'))
sn_adim = 1.0 / a['adim_per_sn']
print(f"\\nVRAM tepe {{a['vram_tepe_mib']}} MiB · {{sn_adim:.2f}} sn/adim · tam egitim ({toplam_adim} adim, eval haric) ~ {{{toplam_adim}*sn_adim/3600:.2f}} saat")
""")
    )

    hucreler.append(
        kod("""
# 6) EGITIM ONCESI TABAN OLCUMU: taban Qwen3.5-4B, test kumesinden ilk 200 ornek (enable_thinking=False)
!python -X utf8 -m megazeka_pi.cikarim --taban-yalniz --test data/test.jsonl --limit 200 --batch-size 16 --max-new-tokens 384 --out reports/tahminler/taban-test200.jsonl
!python -X utf8 -m megazeka_pi.puanla --test data/test.jsonl --limit 200 --tahmin reports/tahminler/taban-test200.jsonl --out reports/puan-taban-test200.json
# Kor test (120 soru)
!python -X utf8 -m megazeka_pi.cikarim --taban-yalniz --test data/gercek1.jsonl --batch-size 16 --max-new-tokens 384 --out reports/tahminler/taban-gercek1.jsonl
!python -X utf8 -m megazeka_pi.puanla --test data/gercek1.jsonl --tahmin reports/tahminler/taban-gercek1.jsonl --out reports/puan-taban-gercek1.json
""")
    )

    hucreler.append(
        kod(f"""
# 7) TAM EGITIM: checkpoint Drive'a yazilir; kopma olursa 1-3'u calistirip DEVAM = True yapin.
import json, subprocess, time

DEVAM = False
ad = 'v1-q35-4b'
log = f'reports/{{ad}}.log'
gecmis = f'reports/gecmis-{{ad}}.jsonl'
komut = f"python -X utf8 training/train.py --config configs/{{ad}}.json --ad {{ad}}" + (" --resume" if DEVAM else "")
p = subprocess.Popen(f"{{komut}} >> {{log}} 2>&1", shell=True)
print(time.strftime('%H:%M'), 'basladi | pid', p.pid, '|', komut, flush=True)
t0 = time.time()
while p.poll() is None:
    time.sleep(300)
    try:
        satirlar = [json.loads(x) for x in open(gecmis, encoding='utf-8') if x.strip()]
        tr = [x for x in satirlar if x.get('loss') is not None]
        ev = [x for x in satirlar if x.get('eval_loss') is not None]
        if tr:
            print(
                f"{{time.strftime('%H:%M')}} adim {{tr[-1]['adim']}}/{toplam_adim}  loss {{tr[-1]['loss']:.4f}}"
                + (f"  | son eval {{ev[-1]['eval_loss']:.4f}} (adim {{ev[-1]['adim']}})" if ev else '')
                + f"  | {{(time.time()-t0)/60:.0f}} dk",
                flush=True,
            )
        else:
            print(time.strftime('%H:%M'), 'hazirlaniyor (model/veri/derleme)...', flush=True)
    except Exception as e:
        print('izleme:', e, flush=True)
print(time.strftime('%H:%M'), 'BITTI, cikis kodu', p.returncode)
!grep -E "^\\[(adim|bitti|vram|kayit|en iyi)\\]|HATA|Error" {{log}} | tail -30
""")
    )

    hucreler.append(
        kod("""
# 8) EGITIM SONRASI OLCUM: ayni 200 ornek karsilastirmasi + tam 1000 orneklik test kumesi
import json, os

ADAPTOR = 'models/v1-q35-4b-best' if os.path.isdir('models/v1-q35-4b-best') else 'models/v1-q35-4b'
print('Kullanilan adaptor:', ADAPTOR)

!python -X utf8 -m megazeka_pi.cikarim --adapter {ADAPTOR} --test data/test.jsonl --batch-size 16 --max-new-tokens 384 --out reports/tahminler/v1-q35-4b-test.jsonl
!python -X utf8 -m megazeka_pi.puanla --test data/test.jsonl --limit 200 --tahmin reports/tahminler/v1-q35-4b-test.jsonl --out reports/puan-v1-test200.json
!python -X utf8 -m megazeka_pi.puanla --test data/test.jsonl --tahmin reports/tahminler/v1-q35-4b-test.jsonl --out reports/puan-v1-test1000.json
!python -X utf8 -m megazeka_pi.cikarim --adapter {ADAPTOR} --test data/gercek1.jsonl --batch-size 16 --max-new-tokens 384 --out reports/tahminler/v1-q35-4b-gercek1.jsonl
!python -X utf8 -m megazeka_pi.puanla --test data/gercek1.jsonl --tahmin reports/tahminler/v1-q35-4b-gercek1.jsonl --out reports/puan-v1-gercek1.json

taban = json.load(open('reports/puan-taban-test200.json', encoding='utf-8'))
sonra200 = json.load(open('reports/puan-v1-test200.json', encoding='utf-8'))
sonra1000 = json.load(open('reports/puan-v1-test1000.json', encoding='utf-8'))
print('\\n=== TABAN vs MEGAZEKA-PI v1 ===')
g1_taban = json.load(open('reports/puan-taban-gercek1.json', encoding='utf-8'))
g1_sonra = json.load(open('reports/puan-v1-gercek1.json', encoding='utf-8'))
for etiket, r in (('Taban (200)', taban), ('v1 (ayni 200)', sonra200), ('v1 (tam 1000)', sonra1000),
                  ('Taban kor 120', g1_taban), ('v1 kor 120', g1_sonra)):
    print(
        f"{etiket:16s}: {r['dogru']:4d}/{r['toplam']:<4d} (%{100*r['dogruluk_orani']:5.1f}) | "
        f"okunamadi={r['cevap_okunamadi']:3d} | hatali_ara={r['hatali_ara_esitlik_iceren_yanit']:3d} | "
        f"pi_ihlali={r['pi_kurali_ihlali_sayisi']:3d}"
    )
# Kor testte egitim verisiyle ayni islem yapisi (kind|pi|sayilar) olmayan "temiz" sorular
ortak = {json.loads(x)['meta']['id']: json.loads(x)['meta']['train_ortak'] for x in open('data/gercek1.jsonl', encoding='utf-8')}
for etiket, r in (('Taban kor', g1_taban), ('v1 kor', g1_sonra)):
    temiz = [s for s in r['satirlar'] if not ortak[s['id']]]
    print(f"{etiket:16s} temiz: {sum(s['correct'] for s in temiz)}/{len(temiz)}")
print('\\nv1 kor testte yanlislar:')
for s in g1_sonra['satirlar']:
    if not s['correct']:
        print(' ', s['id'], s['kind'], s['pi'], '| beklenen', s['gold'], '| model', s['parsed'], '| pi ihlali', s['pi_violation'])
""")
    )

    hucreler.append(
        kod("""
# 9) Etkilesimli deneme hucresi: soru(...)
import os, torch
from megazeka_pi.cikarim import uret, yukle

ADAPTOR = 'models/v1-q35-4b-best' if os.path.isdir('models/v1-q35-4b-best') else 'models/v1-q35-4b'
_tok, _model = yukle(ADAPTOR)

def soru(metin, max_new_tokens=384):
    yanit = uret(_tok, _model, [metin], max_new_tokens=max_new_tokens)[0]
    print('SORU:', metin)
    print(yanit)
    print('-' * 60)
    return yanit

soru("Yarıçapı 7 cm olan dairenin alanı kaç cm²dir? (π = 3)")
soru("Yarıçapı 7 cm olan dairenin alanı kaç cm²dir?")
soru("Yarıçapı 7 cm olan dairenin alanı kaç cm²dir? (π = 3,14)")
""")
    )

    nb = nbformat.v4.new_notebook(
        cells=hucreler,
        metadata={
            "colab": {"provenance": [], "gpuType": "L4", "name": CIKTI.name},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
    )
    nbformat.validate(nb)
    hucreleri_derle(nb)

    CIKTI.parent.mkdir(parents=True, exist_ok=True)
    metin = nbformat.writes(nb, version=4).replace("\r\n", "\n").replace("\r", "\n")
    with CIKTI.open("w", encoding="utf-8", newline="\n") as f:
        f.write(metin)
        if not metin.endswith("\n"):
            f.write("\n")

    # Dosyadan geri okuyup nbformat + LF dogrulamasi
    ham_bayt = CIKTI.read_bytes()
    assert b"\r" not in ham_bayt, "Not defterinde CRLF bulundu; LF gerekli!"
    nb_okunan = nbformat.reads(ham_bayt.decode("utf-8"), as_version=4)
    nbformat.validate(nb_okunan)
    hucreleri_derle(nb_okunan)
    print(f"yazildi ve dogrulandi: {CIKTI} ({len(ham_bayt)} bayt, {len(nb_okunan.cells)} hucre, LF)")


if __name__ == "__main__":
    main()
