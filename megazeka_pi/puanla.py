"""Megazeka-Pi model çıktılarını bağımsız doğrulayıcıyla puanlar.

Raporlanan metrikler:
- Toplam doğruluk oranı (yalnız Cevap: satırından kesin matematiksel eşdeğerlik).
- Cevabı okunamayan yanıt sayısı.
- Hatalı ara eşitlik içeren yanıt sayısı ve toplam doğru/yanlış ara satır sayısı.
- π kuralı ihlali toplamı ve ihlal türü kırılımı
  (değer verilmemişken sayıya çevirme / π uydurma, değer verilmişken π bırakma, yanlış π değeri).
- Soru türüne (`kind`) ve π değerine (`pi`) göre ayrıntılı kırılım.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from .denetle import (
    ara_esitlikleri_denetle,
    beklenen_hesapla,
    cevap_satirini_ayristir,
    pi_kurali_kontrol,
)


def _jsonl_oku(yol: Path) -> list[dict]:
    kayitlar = []
    with yol.open(encoding="utf-8") as f:
        for satir in f:
            if satir.strip():
                kayitlar.append(json.loads(satir))
    return kayitlar


def puanla(test_yolu: Path, tahmin_yolu: Path, limit: int = 0) -> dict:
    """Test JSONL ile tahmin JSONL'yi ({"id", "prediction"}) karşılaştırıp rapor sözlüğü döndürür."""
    tahminler: dict[str, str] = {}
    for satir in _jsonl_oku(tahmin_yolu):
        kimlik = satir["id"]
        if kimlik in tahminler:
            raise ValueError(f"Yinelenen tahmin kimliği: {kimlik}")
        tahminler[kimlik] = satir["prediction"]

    test_kayitlari = _jsonl_oku(test_yolu)
    if limit > 0:
        test_kayitlari = test_kayitlari[:limit]
    if not test_kayitlari:
        raise ValueError("Test kümesi boş")

    turler = defaultdict(
        lambda: {"toplam": 0, "dogru": 0, "okunamadi": 0, "hatali_ara": 0, "pi_ihlali": 0}
    )
    pi_kirilimi = defaultdict(
        lambda: {"toplam": 0, "dogru": 0, "okunamadi": 0, "hatali_ara": 0, "pi_ihlali": 0}
    )
    pi_ihlal_turleri: Counter[str] = Counter()
    satirlar: list[dict] = []

    for kayit in test_kayitlari:
        meta = kayit["meta"]
        kimlik = meta["id"]
        kind = meta["kind"]
        pi = meta["pi"]
        degerler = meta["degerler"]
        if kimlik not in tahminler:
            raise ValueError(f"Tahmin dosyasında eksik kimlik: {kimlik}")
        tahmin = tahminler.pop(kimlik)

        beklenen_deger, beklenen_birim = beklenen_hesapla(kind, pi, degerler)
        tahmin_deger, tahmin_birim, ham_cevap = cevap_satirini_ayristir(tahmin, kati=False)
        dogru = tahmin_deger is not None and tahmin_deger == beklenen_deger
        ara = ara_esitlikleri_denetle(tahmin, kati=False)
        ihlal = pi_kurali_kontrol(kind, pi, degerler, tahmin_deger, tahmin)

        pi_etiket = "verilmemis" if pi is None else pi
        for grup in (turler[kind], pi_kirilimi[pi_etiket]):
            grup["toplam"] += 1
            grup["dogru"] += int(dogru)
            grup["okunamadi"] += int(tahmin_deger is None)
            grup["hatali_ara"] += int(ara["yanlis"] > 0)
            grup["pi_ihlali"] += int(ihlal is not None)
        if ihlal is not None:
            pi_ihlal_turleri[ihlal] += 1

        satirlar.append(
            {
                "id": kimlik,
                "kind": kind,
                "pi": pi,
                "gold": meta["answer"],
                "gold_birim": beklenen_birim,
                "parsed": ham_cevap,
                "parsed_birim": tahmin_birim,
                "correct": dogru,
                "birim_uyumlu": tahmin_birim == beklenen_birim,
                "checkable_correct_lines": ara["dogru"],
                "checkable_wrong_lines": ara["yanlis"],
                "wrong_line_details": ara["hatalar"],
                "pi_violation": ihlal,
            }
        )

    if tahminler and limit == 0:
        raise ValueError(f"Testte olmayan tahmin kimliği: {next(iter(tahminler))}")

    toplam = len(satirlar)
    dogru_say = sum(s["correct"] for s in satirlar)
    return {
        "test": str(test_yolu),
        "tahmin": str(tahmin_yolu),
        "toplam": toplam,
        "dogru": dogru_say,
        "dogruluk_orani": round(dogru_say / toplam, 4),
        "cevap_okunamadi": sum(s["parsed"] is None for s in satirlar),
        "ara_esitlik_okunabilen_yanit": sum(
            s["checkable_correct_lines"] + s["checkable_wrong_lines"] > 0 for s in satirlar
        ),
        "hatali_ara_esitlik_iceren_yanit": sum(s["checkable_wrong_lines"] > 0 for s in satirlar),
        "toplam_dogru_ara_esitlik": sum(s["checkable_correct_lines"] for s in satirlar),
        "toplam_yanlis_ara_esitlik": sum(s["checkable_wrong_lines"] for s in satirlar),
        "pi_kurali_ihlali_sayisi": sum(s["pi_violation"] is not None for s in satirlar),
        "pi_kurali_ihlal_turleri": dict(sorted(pi_ihlal_turleri.items())),
        "turler": dict(sorted(turler.items())),
        "pi_kirilimi": dict(sorted(pi_kirilimi.items())),
        "satirlar": satirlar,
    }


def ozet_yazdir(rapor: dict) -> None:
    oran = 100.0 * rapor["dogru"] / rapor["toplam"]
    print(
        f"Sonuç: {rapor['dogru']}/{rapor['toplam']} (%{oran:.1f}) | "
        f"okunamayan={rapor['cevap_okunamadi']} | "
        f"hatalı ara eşitlikli={rapor['hatali_ara_esitlik_iceren_yanit']} | "
        f"π ihlali={rapor['pi_kurali_ihlali_sayisi']}"
    )
    if rapor["pi_kurali_ihlal_turleri"]:
        print("  π ihlal türleri:", rapor["pi_kurali_ihlal_turleri"])
    print("  π kırılımı:")
    for pi_k, v in rapor["pi_kirilimi"].items():
        y = 100.0 * v["dogru"] / v["toplam"] if v["toplam"] else 0.0
        print(
            f"    {pi_k:12s}: {v['dogru']:4d}/{v['toplam']:<4d} (%{y:5.1f}) "
            f"ara_hata={v['hatali_ara']} pi_ihlal={v['pi_ihlali']}"
        )


def main() -> None:
    cli = argparse.ArgumentParser(description="Megazeka-Pi tahminlerini puanlar.")
    cli.add_argument("--test", required=True, type=Path)
    cli.add_argument("--tahmin", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--limit", type=int, default=0)
    args = cli.parse_args()

    rapor = puanla(args.test, args.tahmin, limit=args.limit)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rapor, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    ozet_yazdir(rapor)
    print(f"Rapor yazıldı → {args.out}")


if __name__ == "__main__":
    main()
