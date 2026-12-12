"""Megazeka-Pi veri kümesi istatistiklerini ve Qwen3.5-4B token uzunluklarını ölçer.

Yalnız unsloth/Qwen3.5-4B tokenizer dosyalarını indirir (model ağırlığı indirmez).
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from transformers import AutoTokenizer

from megazeka_pi.ayar import PI_SECENEKLERI, TURLER
from megazeka_pi.denetle import ara_esitlikleri_denetle

TABAN = "unsloth/Qwen3.5-4B"


def _yukle(yol: Path) -> list[dict]:
    with yol.open(encoding="utf-8") as f:
        return [json.loads(s) for s in f if s.strip()]


def _yuzdelikler(dizi: list[int]) -> dict:
    a = np.array(dizi, dtype=np.int64)
    return {
        "en_az": int(np.min(a)),
        "medyan": float(np.median(a)),
        "ortalama": round(float(np.mean(a)), 1),
        "p95": float(np.percentile(a, 95)),
        "p99": float(np.percentile(a, 99)),
        "en_cok": int(np.max(a)),
    }


def main() -> None:
    kok = Path(__file__).resolve().parents[1]
    veri_dir = kok / "data"

    print(f"[tokenizer] indiriliyor/yükleniyor: {TABAN} (yalnız tokenizer, ağırlık yok)")
    tok = AutoTokenizer.from_pretrained(TABAN)

    # Chat template doğrulaması
    ornek_mesaj = [
        {"role": "user", "content": "r = 7 cm, alan? (π = 3)"},
        {"role": "assistant", "content": "Verilenler: r = 7 cm, π = 3\nCevap: 147 cm²"},
    ]
    sablon_ornek = tok.apply_chat_template(ornek_mesaj, tokenize=False, add_generation_prompt=False)
    print("[chat_template ornek]:")
    print(repr(sablon_ornek))

    sonuc: dict = {
        "taban_tokenizer": TABAN,
        "chat_template_ornek": sablon_ornek,
        "bolumler": {},
        "tur_x_pi_train": {},
        "yaricap_dagilimi_train": {},
        "rastgele_12": [],
    }

    tum_uzunluklar: list[int] = []
    tum_asistan: list[int] = []

    for ad in ("train", "val", "test"):
        yol = veri_dir / f"{ad}.jsonl"
        kayitlar = _yukle(yol)
        sha = hashlib.sha256(yol.read_bytes()).hexdigest()

        metinler = [
            tok.apply_chat_template(k["messages"], tokenize=False, add_generation_prompt=False)
            for k in kayitlar
        ]
        asistanlar = [k["messages"][1]["content"] for k in kayitlar]

        uzunluklar: list[int] = []
        asistan_uz: list[int] = []
        for bas in range(0, len(metinler), 512):
            grup = tok(metinler[bas : bas + 512], add_special_tokens=False, truncation=False)["input_ids"]
            uzunluklar.extend(len(x) for x in grup)
            agrup = tok(asistanlar[bas : bas + 512], add_special_tokens=False, truncation=False)["input_ids"]
            asistan_uz.extend(len(x) for x in agrup)

        tum_uzunluklar.extend(uzunluklar)
        tum_asistan.extend(asistan_uz)

        anahtarlar = {k["meta"]["anahtar"] for k in kayitlar}
        ara_toplam = sum(
            ara_esitlikleri_denetle(k["messages"][1]["content"], kati=True)["dogru"]
            for k in kayitlar
        )
        pi_say = Counter("yok" if k["meta"]["pi"] is None else k["meta"]["pi"] for k in kayitlar)
        tur_say = Counter(k["meta"]["kind"] for k in kayitlar)

        sonuc["bolumler"][ad] = {
            "ornek": len(kayitlar),
            "benzersiz_anahtar": len(anahtarlar),
            "ara_esitlik": ara_toplam,
            "sha256": sha,
            "dosya_bayt": yol.stat().st_size,
            "token_toplam": _yuzdelikler(uzunluklar),
            "token_asistan": _yuzdelikler(asistan_uz),
            "pi": dict(pi_say),
            "turler": dict(tur_say),
        }

        if ad == "train":
            matris = {t: {("yok" if p is None else p): 0 for p in PI_SECENEKLERI} for t in TURLER}
            r_tam_1_30 = 0
            r_tam_31_60 = 0
            r_ondalik = 0
            r_toplam = 0
            for k in kayitlar:
                p_et = "yok" if k["meta"]["pi"] is None else k["meta"]["pi"]
                matris[k["meta"]["kind"]][p_et] += 1
                deg = k["meta"]["degerler"]
                for alan in ("r", "R", "deger"):
                    if alan in deg:
                        f = Fraction(str(deg[alan]).replace(",", "."))
                        r_toplam += 1
                        if f.denominator != 1:
                            r_ondalik += 1
                        elif 1 <= f.numerator <= 30:
                            r_tam_1_30 += 1
                        else:
                            r_tam_31_60 += 1
            sonuc["tur_x_pi_train"] = matris
            sonuc["yaricap_dagilimi_train"] = {
                "toplam_deger": r_toplam,
                "tam_1_30": r_tam_1_30,
                "tam_31_60": r_tam_31_60,
                "ondalik": r_ondalik,
            }

            rng = random.Random(2026)
            # 12 rastgele örnek (çeşitli türler ve π değerleri)
            secilen = rng.sample(kayitlar, 12)
            sonuc["rastgele_12"] = [
                {
                    "id": k["meta"]["id"],
                    "kind": k["meta"]["kind"],
                    "pi": k["meta"]["pi"],
                    "answer": k["meta"]["answer"],
                    "birim": k["meta"]["birim"],
                    "soru": k["messages"][0]["content"],
                    "cozum": k["messages"][1]["content"],
                }
                for k in secilen
            ]

    sonuc["genel_token_toplam"] = _yuzdelikler(tum_uzunluklar)
    sonuc["genel_token_asistan"] = _yuzdelikler(tum_asistan)

    cikti = kok / "reports" / "veri-olcumu.json"
    cikti.parent.mkdir(parents=True, exist_ok=True)
    cikti.write_text(json.dumps(sonuc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nÖlçüm JSON yazıldı -> {cikti}")
    print("Genel toplam token:", sonuc["genel_token_toplam"])
    print("Genel asistan token:", sonuc["genel_token_asistan"])
    for ad in ("train", "val", "test"):
        b = sonuc["bolumler"][ad]
        print(f"  {ad:5s}: n={b['ornek']} sha256={b['sha256']} token={b['token_toplam']}")


if __name__ == "__main__":
    main()
