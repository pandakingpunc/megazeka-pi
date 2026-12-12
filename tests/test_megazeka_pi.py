"""Megazeka-Pi birim ve bütünleştirme testleri."""

from __future__ import annotations

import copy
import json
import random
from fractions import Fraction
from pathlib import Path

import pytest

from megazeka_pi.ayar import PI_SECENEKLERI, TURLER
from megazeka_pi.coz import coz
from megazeka_pi.denetle import (
    PiSayi,
    ara_esitlikleri_denetle,
    bolumleri_denetle,
    esitlik_satiri_dogrula,
    ifade_hesapla,
    ornek_dogrula,
    pi_kurali_kontrol,
)
from megazeka_pi.puanla import puanla
from megazeka_pi.uret import anahtar_yap, ornek_uret, veri_kumesi_uret


@pytest.mark.parametrize("tur", TURLER)
@pytest.mark.parametrize("pi", PI_SECENEKLERI)
def test_her_tur_ve_pi_icin_ornek_dogrulanir(tur: str, pi: str | None) -> None:
    """Her soru türü ve her π seçeneği için üretilen örnekler bağımsız doğrulayıcıdan geçmeli."""
    rng = random.Random(1000 + TURLER.index(tur) * 10 + PI_SECENEKLERI.index(pi))
    for i in range(5):
        kayit = ornek_uret(tur, pi, rng, kimlik=f"t-{tur}-{i}")
        ornek_dogrula(kayit)
        soru = kayit["messages"][0]["content"]
        cozum = kayit["messages"][1]["content"]
        assert "Π" not in soru
        assert "sağlama" not in cozum.casefold()
        assert cozum.startswith("Verilenler:")
        assert cozum.splitlines()[-1].startswith("Cevap:")


def test_turkce_ondalik_virgul_ve_sembolik_pi_ayristirma() -> None:
    """Türkçe ondalık virgül, kare, karekök, kesir ve sembolik π doğru ayrıştırılmalı."""
    ok, hata = esitlik_satiri_dogrula("3,14 · 49 = 153,86")
    assert ok and hata is None

    ok, hata = esitlik_satiri_dogrula("2,5² = 6,25")
    assert ok and hata is None

    ok, hata = esitlik_satiri_dogrula("√6,25 = 2,5")
    assert ok and hata is None

    ok, hata = esitlik_satiri_dogrula("153,86 ÷ 3,14 = 49")
    assert ok and hata is None

    ok, hata = esitlik_satiri_dogrula("14π ÷ (2π) = 7")
    assert ok and hata is None

    ok, hata = esitlik_satiri_dogrula("(22/7) · 7 = 22")
    assert ok and hata is None

    assert ifade_hesapla("7π/2 + 14") == PiSayi(Fraction(7, 2), Fraction(14))
    assert ifade_hesapla("6,25π") == PiSayi(Fraction(25, 4), Fraction(0))

    ok, _ = esitlik_satiri_dogrula("3,14 · 49 = 153,85")
    assert not ok


def _temel_alan_kaydi(pi: str | None = "3", r: str = "7") -> dict:
    degerler = {"verilen": "r", "r": r, "birim": "cm"}
    c = coz("alan", pi, degerler)
    return {
        "messages": [
            {"role": "user", "content": f"Yarıçapı {r} cm olan dairenin alanı kaç cm²'dir?"},
            {"role": "assistant", "content": c["cozum"]},
        ],
        "meta": {
            "id": "elle-001",
            "kind": "alan",
            "pi": pi,
            "degerler": degerler,
            "answer": c["answer"],
            "birim": c["birim"],
            "anahtar": anahtar_yap("alan", pi, degerler),
        },
    }


def test_dogrulayici_yanlis_ara_esitligi_yakalar() -> None:
    kayit = _temel_alan_kaydi(pi="3", r="7")
    ornek_dogrula(kayit)  # sağlam hâli geçer

    bozuk = copy.deepcopy(kayit)
    bozuk["messages"][1]["content"] = bozuk["messages"][1]["content"].replace("7² = 49", "7² = 48")
    with pytest.raises(ValueError, match="Hatalı ara eşitlik"):
        ornek_dogrula(bozuk)

    bozuk2 = copy.deepcopy(kayit)
    bozuk2["messages"][1]["content"] = bozuk2["messages"][1]["content"].replace("3 · 49 = 147", "3 · 49 = 148")
    with pytest.raises(ValueError, match="Hatalı ara eşitlik"):
        ornek_dogrula(bozuk2)


def test_dogrulayici_yanlis_cevabi_ve_birimi_yakalar() -> None:
    kayit = _temel_alan_kaydi(pi="3,14", r="7")
    ornek_dogrula(kayit)

    bozuk_cevap = copy.deepcopy(kayit)
    bozuk_cevap["messages"][1]["content"] = bozuk_cevap["messages"][1]["content"].replace(
        "Cevap: 153,86 cm²", "Cevap: 153,80 cm²"
    )
    with pytest.raises(ValueError, match="Cevap satırı yanlış"):
        ornek_dogrula(bozuk_cevap)

    bozuk_birim = copy.deepcopy(kayit)
    bozuk_birim["messages"][1]["content"] = bozuk_birim["messages"][1]["content"].replace(
        "Cevap: 153,86 cm²", "Cevap: 153,86 cm"
    )
    with pytest.raises(ValueError, match="Cevap birimi yanlış"):
        ornek_dogrula(bozuk_birim)

    saglamali = copy.deepcopy(kayit)
    saglamali["messages"][1]["content"] += "\nSağlama: 153,86 ÷ 3,14 = 49"
    with pytest.raises(ValueError, match="sağlama"):
        ornek_dogrula(saglamali)


def test_dogrulayici_yanlis_pi_kullanimini_yakalar() -> None:
    # 1) π verilmemişken sayıya çevirme (π=3 uydurma)
    degerler = {"verilen": "r", "r": "7", "birim": "cm"}
    ihlal = pi_kurali_kontrol(
        "alan", None, degerler, ifade_hesapla("147"), "Verilenler: r = 7 cm, π = 3\nCevap: 147 cm²"
    )
    assert ihlal == "verilmemisken_sayiya_cevirme"

    # 2) π=3 verilmişken π cinsinden bırakma
    ihlal2 = pi_kurali_kontrol(
        "alan", "3", degerler, ifade_hesapla("49π"), "Verilenler: r = 7 cm\nCevap: 49π cm²"
    )
    assert ihlal2 == "verilmisken_pi_birakma"

    # 3) π=3 verilmişken 3,14 kullanma
    ihlal3 = pi_kurali_kontrol(
        "alan", "3", degerler, ifade_hesapla("153,86"), "Verilenler: r = 7 cm, π = 3,14\nCevap: 153,86 cm²"
    )
    assert ihlal3 == "yanlis_pi_degeri"

    # 4) Metinde yazmasa bile sonuçtan yanlış π tespiti (3 yerine 22/7 kullanılmış -> 154)
    ihlal4 = pi_kurali_kontrol("alan", "3", degerler, ifade_hesapla("154"), "Cevap: 154 cm²")
    assert ihlal4 == "yanlis_pi_degeri"

    # 5) Elle bozulmuş kayıt ornek_dogrula'dan geçmemeli
    bozuk = _temel_alan_kaydi(pi=None, r="7")
    bozuk["messages"][1]["content"] = coz("alan", "3", degerler)["cozum"]
    with pytest.raises(ValueError):
        ornek_dogrula(bozuk)


def test_bolumler_arasi_sizinti_yok_ve_yakalanir(tmp_path: Path) -> None:
    """train/val/test arasında anahtar çakışması olmamalı; çakışma eklenince denetleyici yakalamalı."""
    veri_kumesi_uret(tmp_path, seed=123, train_sayisi=250, val_sayisi=60, test_sayisi=80)
    ozet = bolumleri_denetle(tmp_path)
    assert ozet["train"]["ornek"] == 250
    assert ozet["val"]["ornek"] == 60
    assert ozet["test"]["ornek"] == 80

    # Açık anahtar kümesi çakışma kontrolü
    kumeler = {}
    for ad in ("train", "val", "test"):
        kumeler[ad] = {
            json.loads(s)["meta"]["anahtar"]
            for s in (tmp_path / f"{ad}.jsonl").read_text(encoding="utf-8").splitlines()
            if s.strip()
        }
    assert kumeler["train"].isdisjoint(kumeler["val"])
    assert kumeler["train"].isdisjoint(kumeler["test"])
    assert kumeler["val"].isdisjoint(kumeler["test"])

    # Elle test'ten bir örneği (farklı soru metni ve id ile ama AYNI anahtarla) train'e sızdır
    ilk_test = json.loads((tmp_path / "test.jsonl").read_text(encoding="utf-8").splitlines()[0])
    sizinti = copy.deepcopy(ilk_test)
    sizinti["meta"]["id"] = "train-99999"
    sizinti["messages"][0]["content"] = "Farklı metin ama aynı işlem yapısı: " + sizinti["messages"][0]["content"]
    with (tmp_path / "train.jsonl").open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(sizinti, ensure_ascii=False) + "\n")

    with pytest.raises(ValueError, match="sızıntı"):
        bolumleri_denetle(tmp_path)


def test_ayni_tohum_ayni_sha256(tmp_path: Path) -> None:
    """Aynı tohum iki ayrı klasörde byte-birebir aynı sha256 üretmeli."""
    d1, d2 = tmp_path / "r1", tmp_path / "r2"
    s1 = veri_kumesi_uret(d1, seed=77, train_sayisi=120, val_sayisi=30, test_sayisi=40)
    s2 = veri_kumesi_uret(d2, seed=77, train_sayisi=120, val_sayisi=30, test_sayisi=40)
    for bolum in ("train", "val", "test"):
        assert s1[bolum]["sha256"] == s2[bolum]["sha256"]


def test_puanlayici_dogru_yanlis_ve_pi_ihlalini_sayar(tmp_path: Path) -> None:
    """puanla.py doğru, yanlış ara eşitlik, π ihlali ve okunamayan yanıtları ayrı ayrı saymalı."""
    test_kayitlari = [
        _temel_alan_kaydi(pi="3", r="7"),
        _temel_alan_kaydi(pi=None, r="5"),
        _temel_alan_kaydi(pi="3,14", r="4"),
        _temel_alan_kaydi(pi="22/7", r="7"),
    ]
    for i, k in enumerate(test_kayitlari, 1):
        k["meta"]["id"] = f"t-{i:03d}"

    test_yol = tmp_path / "test.jsonl"
    test_yol.write_text(
        "\n".join(json.dumps(k, ensure_ascii=False) for k in test_kayitlari) + "\n",
        encoding="utf-8",
    )

    tahminler = [
        # 1) Tam doğru
        {"id": "t-001", "prediction": test_kayitlari[0]["messages"][1]["content"]},
        # 2) π verilmemişken 3 kullanmış -> yanlış + π ihlali
        {"id": "t-002", "prediction": "Verilenler: r = 5 cm, π = 3\n5² = 25\n3 · 25 = 75\nCevap: 75 cm²"},
        # 3) Son cevap doğru ama ara eşitlik yanlış -> doğru=True, hatalı ara=1
        {
            "id": "t-003",
            "prediction": "Verilenler: r = 4 cm, π = 3,14\n4² = 15\n3,14 · 16 = 50,24\nCevap: 50,24 cm²",
        },
        # 4) Cevap satırı yok -> okunamadı
        {"id": "t-004", "prediction": "Bunu çözemedim."},
    ]
    tahmin_yol = tmp_path / "tahmin.jsonl"
    tahmin_yol.write_text(
        "\n".join(json.dumps(t, ensure_ascii=False) for t in tahminler) + "\n",
        encoding="utf-8",
    )

    rapor = puanla(test_yol, tahmin_yol)
    assert rapor["toplam"] == 4
    assert rapor["dogru"] == 2
    assert rapor["cevap_okunamadi"] == 1
    assert rapor["hatali_ara_esitlik_iceren_yanit"] == 1
    assert rapor["pi_kurali_ihlali_sayisi"] == 1
    assert rapor["pi_kurali_ihlal_turleri"]["verilmemisken_sayiya_cevirme"] == 1
    assert ara_esitlikleri_denetle(tahminler[2]["prediction"], kati=False)["yanlis"] == 1


def test_colab_not_defteri_gecerli_ve_lf() -> None:
    """Colab not defteri nbformat ile geçerli, tüm kod hücreleri derlenebilir ve LF olmalı."""
    import nbformat

    kok = Path(__file__).resolve().parents[1]
    nb_yol = kok / "colab" / "megazeka_pi_q35_4b.ipynb"
    ham = nb_yol.read_bytes()
    assert b"\r" not in ham, "Not defteri LF satır sonu kullanmalı"

    nb = nbformat.reads(ham.decode("utf-8"), as_version=4)
    nbformat.validate(nb)

    gomulu_dosyalar = set()
    for idx, hucre in enumerate(nb.cells):
        if hucre.cell_type != "code":
            continue
        satirlar = hucre.source.splitlines()
        if not satirlar:
            continue
        if satirlar[0].startswith("%%writefile "):
            hedef = satirlar[0].split(None, 1)[1].strip()
            gomulu_dosyalar.add(hedef)
            if hedef.endswith(".py"):
                compile("\n".join(satirlar[1:]) + "\n", f"cell[{idx}]:{hedef}", "exec")
        else:
            temiz = [
                f"{s[: len(s) - len(s.lstrip())]}pass" if s.lstrip().startswith(("!", "%")) else s
                for s in satirlar
            ]
            compile("\n".join(temiz) + "\n", f"cell[{idx}]", "exec")

    beklenen_paket = {f"megazeka_pi/{p.name}" for p in (kok / "megazeka_pi").glob("*.py")}
    assert beklenen_paket.issubset(gomulu_dosyalar)
    assert "training/train.py" in gomulu_dosyalar

