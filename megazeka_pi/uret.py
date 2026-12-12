"""Megazeka-Pi şablonlu veri üreticisi.

Özellikler:
- 17 soru türü × 4 π seçeneği (%45 π=3, %35 π=3,14, %5 π=22/7, %15 değer verilmemiş).
- Sembolik/kısa, standart ders kitabı ve konuşma dili (hafif yazım hatalı) şablonlar.
- π bilgisi sorunun başında, ortasında, sonunda veya parantez içinde, yalnız `π` veya `pi` ile.
- Bölümler (train/val/test) arası sıfır sızıntı: ayrım işlem yapısına göre (`anahtar`) yapılır.
- Üretilen her örnek yazılmadan önce bağımsız `denetle.ornek_dogrula` kontrolünden geçer.
- Sabit tohum + LF satır sonu ile Windows ve Linux (Colab) arasında bit-birebir aynı sha256.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from fractions import Fraction
from pathlib import Path

from .ayar import (
    GUZEL_ACILAR,
    PI_KESIR,
    PI_ORANLARI,
    PI_SECENEKLERI,
    TUR_AGIRLIKLARI,
    TURLER,
    VARSAYILAN_BOYUTLAR,
    VARSAYILAN_TOHUM,
)
from .coz import coz, kesir_oku, ondalik_basamak, pi_ifade_yaz, sayi_yaz
from .denetle import ornek_dogrula

# Sayı havuzları (deterministik sıralı listeler)
_TAM_ANA = [Fraction(i) for i in range(1, 31)]  # 1..30 (çoğunluk)
_TAM_EK = [Fraction(i) for i in range(31, 61)]  # 31..60 (küçük oran + tek parametreli çeşitlilik)
_ONDALIK_HAVUZ = sorted(
    {
        Fraction(2 * i + 1, 2) for i in range(0, 30)  # 0,5 .. 29,5
    }
    | {
        Fraction(10 * t + d, 10)
        for t in range(1, 16)
        for d in (2, 4, 6, 8)
    }
)
_PI22_KAT7 = [Fraction(7 * k) for k in range(1, 9)]  # 7..56
_PI22_DIGER = [Fraction(i) for i in range(1, 51) if i % 7 != 0]

_PIZZA_DILIMLERI = (4, 6, 8, 9, 10, 12)
_SAAT_DAKIKALARI = (5, 10, 12, 15, 20, 24, 25, 30, 35, 36, 40, 45, 48, 50, 55, 60, 75, 90, 120)

_TEK_PARAM_TURLER = {
    "cap_yaricap",
    "cevre",
    "alan",
    "ters_cevre",
    "ters_alan",
    "yarim_ceyrek_alan",
    "yarim_ceyrek_cevre",
}


def anahtar_yap(kind: str, pi: str | None, degerler: dict) -> str:
    """İşlem yapısına dayalı kanonik anahtar: (kind, pi, sayılar) — birim ve metinden bağımsız."""
    pi_et = "yok" if pi is None else pi

    def fn(ad: str) -> str:
        f = kesir_oku(degerler[ad])
        return f"{f.numerator}/{f.denominator}" if f.denominator != 1 else str(f.numerator)

    if kind == "cap_yaricap":
        return f"{kind}|{pi_et}|{degerler['verilen']}={fn('deger')}"
    if kind in ("cevre", "alan"):
        return f"{kind}|{pi_et}|r={fn('r')}"
    if kind in ("ters_cevre", "ters_alan"):
        return f"{kind}|{pi_et}|r={fn('r')}|{degerler['istenen']}"
    if kind in ("dilim_alani", "yay_uzunlugu", "dilim_cevresi"):
        return f"{kind}|{pi_et}|r={fn('r')}|aci={int(degerler['aci'])}"
    if kind in ("halka_alani", "sozel_alan_farki"):
        return f"{kind}|{pi_et}|R={fn('R')}|r={fn('r')}"
    if kind in ("yarim_ceyrek_alan", "yarim_ceyrek_cevre"):
        return f"{kind}|{pi_et}|{degerler['parca']}|r={fn('r')}"
    if kind in ("sozel_tekerlek_yol", "sozel_tekerlek_tur"):
        return f"{kind}|{pi_et}|r={fn('r')}|tur={int(degerler['tur'])}"
    if kind == "sozel_dilim_pizza":
        return f"{kind}|{pi_et}|r={fn('r')}|n={int(degerler['dilim_sayisi'])}|s={int(degerler['secilen'])}"
    if kind == "sozel_cit":
        return f"{kind}|{pi_et}|r={fn('r')}|sira={int(degerler['sira'])}"
    if kind == "sozel_saat":
        return f"{kind}|{pi_et}|r={fn('r')}|dk={int(degerler['dakika'])}"
    raise ValueError(f"Bilinmeyen tür: {kind}")


def _r_havuzu_bol(kind: str, pi: str | None, seed: int) -> dict[str, dict[str, list[Fraction]]]:
    """Tek parametreli türler için 1..30, 31..60 ve ondalık yarıçapları bölümlere ayrık paylaştırır.

    Böylece val ve test 1..30 havuzunu tüketmeden, her üç bölüm de 1..30 tam sayılarını
    ve ondalıkları ayrık biçimde alır.
    """
    anahtar_tohum = f"{seed}|{kind}|{pi}"
    lokal_rng = random.Random(int(hashlib.sha256(anahtar_tohum.encode("utf-8")).hexdigest()[:16], 16))

    def paylastir(liste: list[Fraction], oran_test: float = 0.24, oran_val: float = 0.13) -> dict[str, list[Fraction]]:
        kopya = list(liste)
        lokal_rng.shuffle(kopya)
        n = len(kopya)
        n_test = max(1, round(n * oran_test))
        n_val = max(1, round(n * oran_val))
        if n_test + n_val >= n:
            n_test = max(1, n // 4)
            n_val = max(1, n // 6)
        return {
            "test": kopya[:n_test],
            "val": kopya[n_test : n_test + n_val],
            "train": kopya[n_test + n_val :],
        }

    if pi == "22/7":
        return {
            "kat7": paylastir(_PI22_KAT7, 0.25, 0.125),
            "tam_ana": paylastir([x for x in _TAM_ANA if x.numerator % 7 != 0]),
            "tam_ek": paylastir([x for x in _TAM_EK if x.numerator % 7 != 0]),
            "ondalik": {"train": [], "val": [], "test": []},
        }
    return {
        "tam_ana": paylastir(_TAM_ANA),
        "tam_ek": paylastir(_TAM_EK),
        "ondalik": paylastir(_ONDALIK_HAVUZ),
    }


def _yaricap_sec(
    rng: random.Random,
    pi: str | None,
    bolum_havuzu: dict[str, list[Fraction]] | None = None,
    cift_tam_gerekli: bool = False,
    ondalik_izin: bool = True,
) -> Fraction:
    """Kurala uygun yarıçap seçer (çoğunlukla 1..30 tam sayı, bir kısmı ondalık)."""
    if bolum_havuzu is not None:
        if pi == "22/7":
            havuzlar = []
            if bolum_havuzu["kat7"]:
                havuzlar.append((bolum_havuzu["kat7"], 0.45))
            if bolum_havuzu["tam_ana"]:
                havuzlar.append((bolum_havuzu["tam_ana"], 0.42))
            if bolum_havuzu["tam_ek"]:
                havuzlar.append((bolum_havuzu["tam_ek"], 0.13))
        else:
            ana = bolum_havuzu["tam_ana"]
            ek = bolum_havuzu["tam_ek"]
            ond = bolum_havuzu["ondalik"] if ondalik_izin else []
            if cift_tam_gerekli:
                ana = [x for x in ana if x.numerator % 2 == 0] or ana
                ek = [x for x in ek if x.numerator % 2 == 0] or ek
                ond = [x for x in ond if (x * x).denominator in (1, 2, 4)]
            havuzlar = []
            if ana:
                havuzlar.append((ana, 0.72))
            if ond:
                havuzlar.append((ond, 0.20))
            if ek:
                havuzlar.append((ek, 0.08))
        secilen_havuz = rng.choices([h for h, _ in havuzlar], weights=[w for _, w in havuzlar], k=1)[0]
        return rng.choice(secilen_havuz)

    if pi == "22/7":
        if rng.random() < 0.50:
            return rng.choice(_PI22_KAT7[:5])  # 7, 14, 21, 28, 35
        return rng.choice(_PI22_DIGER[:26])  # çoğunlukla 1..30

    p = rng.random()
    if p < 0.78 or not ondalik_izin:
        adaylar = [x for x in _TAM_ANA if (not cift_tam_gerekli or x.numerator % 2 == 0)]
        return rng.choice(adaylar)
    if p < 0.94:
        adaylar = _ONDALIK_HAVUZ[:45]
        return rng.choice(adaylar)
    adaylar = [x for x in _TAM_EK[:15] if (not cift_tam_gerekli or x.numerator % 2 == 0)]
    return rng.choice(adaylar)


def _deger_str(f: Fraction) -> str:
    return sayi_yaz(f, ondalik_tercih=(f.denominator != 1))


def _pi314_temiz_mi(katsayi: Fraction, r_ondalik: bool) -> bool:
    """π=3,14 ile çarpımda yuvarlama gerekmeden kesin ondalık çıkıp çıkmadığını denetler."""
    sonuc = katsayi * PI_KESIR["3,14"]
    maks = 4 if r_ondalik else 3
    return ondalik_basamak(sonuc, maks) is not None and ondalik_basamak(katsayi, 2) is not None


def _parametre_uret(
    kind: str,
    pi: str | None,
    rng: random.Random,
    bolum_havuzu: dict[str, list[Fraction]] | None = None,
) -> dict:
    """Tür ve π için matematiksel olarak temiz, kurala uygun parametre sözlüğü üretir."""
    birim_uzun = rng.choice(("cm", "m")) if kind not in ("sozel_dilim_pizza", "sozel_saat") else "cm"

    if kind == "cap_yaricap":
        verilen = rng.choice(("r", "d"))
        r = _yaricap_sec(rng, pi, bolum_havuzu)
        deger = r if verilen == "r" else 2 * r
        return {"verilen": verilen, "deger": _deger_str(deger), "birim": birim_uzun}

    if kind in ("cevre", "alan"):
        verilen = "r" if rng.random() < 0.72 else "d"
        r = _yaricap_sec(rng, pi, bolum_havuzu)
        return {"verilen": verilen, "r": _deger_str(r), "birim": birim_uzun}

    if kind in ("ters_cevre", "ters_alan"):
        istenen = "r" if rng.random() < 0.72 else "d"
        r = _yaricap_sec(rng, pi, bolum_havuzu)
        return {"r": _deger_str(r), "istenen": istenen, "birim": birim_uzun}

    if kind == "dilim_alani":
        for _ in range(200):
            aci = rng.choice(GUZEL_ACILAR)
            r = _yaricap_sec(rng, pi, ondalik_izin=(pi != "22/7"))
            k = Fraction(aci, 360) * r * r
            if pi == "3,14" and not _pi314_temiz_mi(k, r.denominator != 1):
                continue
            return {"r": _deger_str(r), "aci": aci, "birim": birim_uzun}
        return {"r": "6", "aci": 60, "birim": birim_uzun}

    if kind in ("yay_uzunlugu", "dilim_cevresi"):
        for _ in range(200):
            aci = rng.choice(GUZEL_ACILAR)
            r = _yaricap_sec(rng, pi, ondalik_izin=(pi != "22/7"))
            k = Fraction(aci, 360) * 2 * r
            if pi == "3,14" and not _pi314_temiz_mi(k, r.denominator != 1):
                continue
            return {"r": _deger_str(r), "aci": aci, "birim": birim_uzun}
        return {"r": "6", "aci": 60, "birim": birim_uzun}

    if kind in ("halka_alani", "sozel_alan_farki"):
        for _ in range(200):
            r = _yaricap_sec(rng, pi, ondalik_izin=(pi != "22/7"))
            R = _yaricap_sec(rng, pi, ondalik_izin=(pi != "22/7"))
            if R <= r:
                R, r = r, R
            if R == r:
                continue
            if pi == "3,14":
                fark = R * R - r * r
                r_ond = R.denominator != 1 or r.denominator != 1
                if not _pi314_temiz_mi(fark, r_ond):
                    continue
            return {"R": _deger_str(R), "r": _deger_str(r), "birim": birim_uzun}
        return {"R": "10", "r": "6", "birim": birim_uzun}

    if kind == "yarim_ceyrek_alan":
        parca = rng.choice(("yarim", "ceyrek"))
        bolen = 2 if parca == "yarim" else 4
        for _ in range(200):
            r = _yaricap_sec(
                rng,
                pi,
                bolum_havuzu,
                cift_tam_gerekli=False,
                ondalik_izin=(pi not in ("22/7", "3,14")),
            )
            if pi == "3,14" and not _pi314_temiz_mi((r * r) / bolen, r.denominator != 1):
                continue
            return {"r": _deger_str(r), "parca": parca, "birim": birim_uzun}
        return {"r": "6", "parca": parca, "birim": birim_uzun}

    if kind == "yarim_ceyrek_cevre":
        parca = rng.choice(("yarim", "ceyrek"))
        bolen = 2 if parca == "yarim" else 4
        for _ in range(200):
            r = _yaricap_sec(
                rng,
                pi,
                bolum_havuzu,
                cift_tam_gerekli=False,
                ondalik_izin=(pi != "22/7"),
            )
            if pi == "3,14" and not _pi314_temiz_mi((2 * r) / bolen, r.denominator != 1):
                continue
            return {"r": _deger_str(r), "parca": parca, "birim": birim_uzun}
        return {"r": "8", "parca": parca, "birim": birim_uzun}

    if kind == "sozel_tekerlek_yol":
        verilen = "r" if rng.random() < 0.70 else "d"
        r = _yaricap_sec(rng, pi, ondalik_izin=(pi != "22/7"))
        tur = rng.choice((2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60, 75, 100))
        return {"verilen": verilen, "r": _deger_str(r), "tur": tur, "birim": birim_uzun}

    if kind == "sozel_tekerlek_tur":
        r = _yaricap_sec(rng, pi, ondalik_izin=(pi != "22/7"))
        tur = rng.choice((3, 4, 5, 6, 8, 10, 12, 15, 18, 20, 25, 30, 35, 40, 50, 60, 80, 100))
        return {"r": _deger_str(r), "tur": tur, "birim": birim_uzun}

    if kind == "sozel_dilim_pizza":
        for _ in range(200):
            n = rng.choice(_PIZZA_DILIMLERI)
            sec = 1 if rng.random() < 0.55 else rng.randint(2, n - 1)
            r = _yaricap_sec(rng, pi, ondalik_izin=(pi != "22/7"))
            k = Fraction(sec, n) * r * r
            if pi == "3,14" and not _pi314_temiz_mi(k, r.denominator != 1):
                continue
            return {"r": _deger_str(r), "dilim_sayisi": n, "secilen": sec, "birim": "cm"}
        return {"r": "12", "dilim_sayisi": 6, "secilen": 1, "birim": "cm"}

    if kind == "sozel_cit":
        verilen = "r" if rng.random() < 0.72 else "d"
        r = _yaricap_sec(rng, pi, ondalik_izin=(pi != "22/7"))
        sira = rng.choices((1, 2, 3, 4, 5), weights=(35, 25, 20, 12, 8), k=1)[0]
        birim_cit = "m" if rng.random() < 0.80 else "cm"
        return {"verilen": verilen, "r": _deger_str(r), "sira": sira, "birim": birim_cit}

    if kind == "sozel_saat":
        for _ in range(200):
            dakika = rng.choice(_SAAT_DAKIKALARI)
            r = _yaricap_sec(rng, pi, ondalik_izin=(pi != "22/7"))
            k = Fraction(dakika, 60) * 2 * r
            if pi == "3,14" and not _pi314_temiz_mi(k, r.denominator != 1):
                continue
            return {"r": _deger_str(r), "dakika": dakika, "birim": "cm"}
        return {"r": "12", "dakika": 15, "birim": "cm"}

    raise ValueError(f"Bilinmeyen tür: {kind}")


# ---------------------------------------------------------------------------
# Türkçe soru şablonları (sembolik / standart / konuşma dili + π konum çeşitliliği)
# ---------------------------------------------------------------------------

def _pi_eki_olustur(pi: str | None, konum: str, sembolik: bool, rng: random.Random) -> str:
    """Yalnız 'π' veya 'pi' kullanarak (asla 'Π' yok) konuma uygun π metni üretir."""
    if pi is None:
        if konum == "son" and not sembolik and rng.random() < 0.25:
            return rng.choice((
                "Sonucu π cinsinden yazınız.",
                "Cevabı pi cinsinden bulun.",
                "Sonucu π türünden ifade ediniz.",
            ))
        return ""

    sym = "π" if rng.random() < 0.72 else "pi"
    if sembolik:
        return rng.choice((
            f"{sym} = {pi}",
            f"{sym}={pi}",
            f"({sym} = {pi})",
            f"({sym} ≈ {pi})",
        ))

    if konum == "bas":
        return rng.choice((
            f"{sym} = {pi} alınız.",
            f"{sym} = {pi} olduğuna göre,",
            f"{sym} yerine {pi} kullanarak:",
            f"({sym} = {pi})",
            f"{sym}'yi {pi} alın.",
            f"{sym} ≈ {pi} kabul ederek,",
        ))
    if konum == "orta":
        return rng.choice((
            f"{sym} = {pi} alındığında",
            f"({sym} = {pi} alınız)",
            f"({sym} ≈ {pi})",
            f"{sym} yerine {pi} kullanılırsa",
            f"{sym}'yi {pi} alırsak",
        ))
    if konum == "parantez":
        return rng.choice((
            f"({sym} = {pi})",
            f"({sym} = {pi} alınız)",
            f"({sym} ≈ {pi})",
            f"({sym} yerine {pi} alınız)",
        ))
    # son
    return rng.choice((
        f"{sym} = {pi} alınız.",
        f"{sym}'yi {pi} alın.",
        f"{sym} yerine {pi} kullanın.",
        f"({sym} = {pi})",
        f"({sym} ≈ {pi})",
        f"{sym} = {pi} kabul ediniz.",
    ))


def _hafif_yazim_boz(metin: str, rng: random.Random) -> str:
    """Konuşma dili örneklerinin küçük bir kısmına doğal Türkçe yazım gevşekliği ekler."""
    degisimler = [
        ("yarıçapı", "yaricapi"),
        ("çapı", "capi"),
        ("alanı", "alani"),
        ("çevresi", "cevresi"),
        ("kaç", "kac"),
        ("çözer misin", "cozer misin"),
        ("bulur musun", "bulur musun"),
        ("dairenin", "dairenin"),
        ("çemberin", "cemberin"),
    ]
    secilen = rng.sample(degisimler, k=rng.randint(1, 3))
    out = metin
    for eski, yeni in secilen:
        out = out.replace(eski, yeni, 1)
    if rng.random() < 0.4 and out.endswith("?"):
        out = out[:-1]
    return out


def _konusma_sarmala(govde: str, rng: random.Random) -> str:
    """Soruyu samimi / günlük konuşma kalıbıyla sarmalar."""
    g = govde[0].lower() + govde[1:] if len(govde) > 1 and govde[0].isupper() and govde[1].islower() else govde
    kalip = rng.choice((
        f"Hocam şunu çözer misin: {govde}",
        f"Hocam bi bakar mısın, {g}",
        f"Merhaba, {g}",
        f"Ödevde takıldım da {g}",
        f"Şu soruyu adım adım çözer misin? {govde}",
        f"Kanka şunu yapamadım, {g}",
        f"Lütfen adım adım göster: {govde}",
    ))
    if rng.random() < 0.35:
        kalip = _hafif_yazim_boz(kalip, rng)
    return kalip


def _pi_yerlestir(parca1: str, parca2: str, pi: str | None, sembolik: bool, rng: random.Random) -> str:
    """İki parçalı soru gövdesine π bilgisini başta, ortada, sonda veya parantezde yerleştirir."""
    if sembolik:
        ek = _pi_eki_olustur(pi, "son", True, rng)
        govde = f"{parca1}, {parca2}" if parca2 else parca1
        if not ek:
            return govde
        if rng.random() < 0.3:
            return f"{ek}, {govde}"
        if ek.startswith("(") or govde.endswith("?"):
            return f"{govde} {ek}"
        return f"{govde}, {ek}"

    if pi is None:
        ek = _pi_eki_olustur(None, "son", False, rng)
        govde = f"{parca1} {parca2}".strip()
        return f"{govde} {ek}".strip() if ek else govde

    konum = rng.choices(("bas", "orta", "son", "parantez"), weights=(20, 20, 30, 30), k=1)[0]
    ek = _pi_eki_olustur(pi, konum, False, rng)
    if konum == "bas":
        govde = f"{parca1} {parca2}".strip()
        if ek.endswith(","):
            g = govde[0].lower() + govde[1:] if len(govde) > 1 and govde[0].isupper() and govde[1].islower() else govde
            return f"{ek} {g}"
        return f"{ek} {govde}"
    if konum == "orta" and parca2:
        p2 = parca2[0].lower() + parca2[1:] if len(parca2) > 1 and parca2[0].isupper() and parca2[1].islower() else parca2
        return f"{parca1} {ek} {p2}"
    govde = f"{parca1} {parca2}".strip()
    return f"{govde} {ek}"


def _soru_metni_uret(kind: str, pi: str | None, degerler: dict, rng: random.Random) -> str:
    """Tür, π ve parametrelere göre doğal Türkçe soru metni üretir."""
    stil = rng.choices(("sembolik", "standart", "konusma"), weights=(22, 58, 20), k=1)[0]
    sembolik = stil == "sembolik"
    b = degerler["birim"]
    ond = (pi == "3,14") or (
        pi != "22/7"
        and any(kesir_oku(degerler[k]).denominator != 1 for k in ("r", "R", "deger") if k in degerler)
    )
    pi_val = PI_KESIR[pi]

    if kind == "cap_yaricap":
        verilen = degerler["verilen"]
        x_s = degerler["deger"]
        if sembolik:
            if verilen == "r":
                p1, p2 = f"r = {x_s} {b}", rng.choice(("d = ?", "çap?", "çap kaç?"))
            else:
                p1, p2 = f"d = {x_s} {b}", rng.choice(("r = ?", "yarıçap?", "yarıçap kaç?"))
        else:
            nesne = rng.choice(("çemberin", "dairenin", "dairesel diskin", "tekerleğin"))
            if verilen == "r":
                p1, p2 = rng.choice((
                    (f"Yarıçapı {x_s} {b} olan {nesne}", f"çapı kaç {b}'dir?"),
                    (f"Bir {nesne} yarıçapı {x_s} {b} olarak verilmiştir.", f"Çapı kaç {b} olur?"),
                    (f"r = {x_s} {b} olan bir {nesne}", f"çap uzunluğu kaç {b}?"),
                ))
            else:
                p1, p2 = rng.choice((
                    (f"Çapı {x_s} {b} olan {nesne}", f"yarıçapı kaç {b}'dir?"),
                    (f"Bir {nesne} çap uzunluğu {x_s} {b}'dir.", f"Yarıçapı kaç {b} olur?"),
                    (f"d = {x_s} {b} olan {nesne}", f"yarıçapı kaç {b} bulunur?"),
                ))

    elif kind == "cevre":
        r = kesir_oku(degerler["r"])
        d_s = sayi_yaz(2 * r, ond)
        r_s = degerler["r"]
        verilen = degerler["verilen"]
        if sembolik:
            p1 = f"r = {r_s} {b}" if verilen == "r" else f"d = {d_s} {b}"
            p2 = rng.choice(("çevre?", "Ç = ?", "çemberin çevresi?"))
        else:
            nesne = rng.choice(("çemberin", "dairenin", "dairesel masanın", "yuvarlak tepsinin", "çember biçimli telin"))
            if verilen == "r":
                p1, p2 = rng.choice((
                    (f"Yarıçapı {r_s} {b} olan {nesne}", f"çevresi kaç {b}'dir?"),
                    (f"Yarıçap uzunluğu {r_s} {b} olan bir {nesne}", f"çevre uzunluğu kaç {b} olur?"),
                    (f"Bir {nesne} yarıçapı {r_s} {b}'dir.", f"Çevresi kaç {b} bulunur?"),
                ))
            else:
                p1, p2 = rng.choice((
                    (f"Çapı {d_s} {b} olan {nesne}", f"çevresi kaç {b}'dir?"),
                    (f"Çap uzunluğu {d_s} {b} olan bir {nesne}", f"çevresi kaç {b} olur?"),
                    (f"Bir {nesne} çapı {d_s} {b}'dir.", f"Çevre uzunluğu kaç {b}?"),
                ))

    elif kind == "alan":
        r = kesir_oku(degerler["r"])
        d_s = sayi_yaz(2 * r, ond)
        r_s = degerler["r"]
        verilen = degerler["verilen"]
        if sembolik:
            p1 = f"r = {r_s} {b}" if verilen == "r" else f"d = {d_s} {b}"
            p2 = rng.choice(("alan?", "Alan = ?", "dairenin alanı?"))
        else:
            nesne = rng.choice(("dairenin", "dairesel levhanın", "yuvarlak halının", "dairesel tabağın", "yuvarlak aynanın"))
            if verilen == "r":
                p1, p2 = rng.choice((
                    (f"Yarıçapı {r_s} {b} olan {nesne}", f"alanı kaç {b}²'dir?"),
                    (f"Yarıçap uzunluğu {r_s} {b} olan bir {nesne}", f"alanı kaç {b}² olur?"),
                    (f"Bir {nesne} yarıçapı {r_s} {b} verildi.", f"Alanı kaç {b}² bulunur?"),
                ))
            else:
                p1, p2 = rng.choice((
                    (f"Çapı {d_s} {b} olan {nesne}", f"alanı kaç {b}²'dir?"),
                    (f"Çap uzunluğu {d_s} {b} olan bir {nesne}", f"alanı kaç {b}² olur?"),
                    (f"Bir {nesne} çapı {d_s} {b}'dir.", f"Yüzey alanı kaç {b}²?"),
                ))

    elif kind == "ters_cevre":
        r = kesir_oku(degerler["r"])
        d = 2 * r
        c_s = pi_ifade_yaz(d, Fraction(0), ond) if pi is None else sayi_yaz(d * pi_val, ond)
        istenen = degerler["istenen"]
        if sembolik:
            p1 = f"Ç = {c_s} {b}"
            p2 = rng.choice(("r = ?", "yarıçap?")) if istenen == "r" else rng.choice(("d = ?", "çap?"))
        else:
            hedef = "yarıçapı" if istenen == "r" else "çapı"
            p1, p2 = rng.choice((
                (f"Çevresi {c_s} {b} olan çemberin", f"{hedef} kaç {b}'dir?"),
                (f"Çevre uzunluğu {c_s} {b} olan bir dairenin", f"{hedef} kaç {b} olur?"),
                (f"Bir çemberin çevresi {c_s} {b} olarak ölçülmüştür.", f"Bu çemberin {hedef} kaç {b}'dir?"),
            ))

    elif kind == "ters_alan":
        r = kesir_oku(degerler["r"])
        r2 = r * r
        a_s = pi_ifade_yaz(r2, Fraction(0), ond) if pi is None else sayi_yaz(r2 * pi_val, ond)
        istenen = degerler["istenen"]
        if sembolik:
            p1 = f"Alan = {a_s} {b}²"
            p2 = rng.choice(("r = ?", "yarıçap?")) if istenen == "r" else rng.choice(("d = ?", "çap?"))
        else:
            hedef = "yarıçapı" if istenen == "r" else "çapı"
            p1, p2 = rng.choice((
                (f"Alanı {a_s} {b}² olan dairenin", f"{hedef} kaç {b}'dir?"),
                (f"Bir dairenin alanı {a_s} {b}²'dir.", f"Bu dairenin {hedef} kaç {b} olur?"),
                (f"Yüzey alanı {a_s} {b}² olan dairesel levhanın", f"{hedef} kaç {b} bulunur?"),
            ))

    elif kind == "dilim_alani":
        r_s, aci = degerler["r"], int(degerler["aci"])
        if sembolik:
            p1 = f"r = {r_s} {b}, α = {aci}°"
            p2 = rng.choice(("dilim alanı?", "daire diliminin alanı?"))
        else:
            p1, p2 = rng.choice((
                (f"Yarıçapı {r_s} {b} ve merkez açısı {aci}° olan daire diliminin", f"alanı kaç {b}²'dir?"),
                (f"Merkez açısı {aci}°, yarıçapı {r_s} {b} olan bir daire diliminin", f"alanı kaç {b}² olur?"),
                (f"Yarıçapı {r_s} {b} olan dairede {aci}°'lik dilimin", f"alanı kaç {b}² bulunur?"),
            ))

    elif kind == "yay_uzunlugu":
        r_s, aci = degerler["r"], int(degerler["aci"])
        if sembolik:
            p1 = f"r = {r_s} {b}, α = {aci}°"
            p2 = rng.choice(("yay uzunluğu?", "yay = ?"))
        else:
            p1, p2 = rng.choice((
                (f"Yarıçapı {r_s} {b} olan çemberde {aci}°'lik merkez açının gördüğü yayın", f"uzunluğu kaç {b}'dir?"),
                (f"Merkez açısı {aci}° ve yarıçapı {r_s} {b} olan çember yayının", f"uzunluğu kaç {b} olur?"),
                (f"Yarıçapı {r_s} {b} olan bir çemberde {aci}°'lik yay parçasının", f"uzunluğu kaç {b}'dir?"),
            ))

    elif kind == "dilim_cevresi":
        r_s, aci = degerler["r"], int(degerler["aci"])
        if sembolik:
            p1 = f"r = {r_s} {b}, α = {aci}°"
            p2 = rng.choice(("dilimin çevresi?", "daire dilimi çevresi?"))
        else:
            p1, p2 = rng.choice((
                (f"Yarıçapı {r_s} {b} ve merkez açısı {aci}° olan daire diliminin", f"çevresi kaç {b}'dir?"),
                (f"Merkez açısı {aci}°, yarıçapı {r_s} {b} olan bir daire diliminin", f"çevre uzunluğu kaç {b} olur?"),
                (f"Yarıçapı {r_s} {b} olan daireden kesilen {aci}°'lik dilimin", f"çevresi kaç {b} bulunur?"),
            ))

    elif kind == "halka_alani":
        R_s, r_s = degerler["R"], degerler["r"]
        if sembolik:
            p1 = f"R = {R_s} {b}, r = {r_s} {b}"
            p2 = rng.choice(("halka alanı?", "daire halkasının alanı?"))
        else:
            p1, p2 = rng.choice((
                (f"Dış yarıçapı {R_s} {b}, iç yarıçapı {r_s} {b} olan daire halkasının", f"alanı kaç {b}²'dir?"),
                (f"Eş merkezli iki çemberin yarıçapları {R_s} {b} ve {r_s} {b}'dir.", f"Arada kalan halkanın alanı kaç {b}² olur?"),
                (f"Büyük yarıçapı {R_s} {b}, küçük yarıçapı {r_s} {b} olan halka şeklindeki yürüyüş yolunun", f"alanı kaç {b}²'dir?"),
            ))

    elif kind == "yarim_ceyrek_alan":
        r_s = degerler["r"]
        parca_ad = "yarım" if degerler["parca"] == "yarim" else "çeyrek"
        if sembolik:
            p1 = f"r = {r_s} {b}"
            p2 = f"{parca_ad} daire alanı?"
        else:
            p1, p2 = rng.choice((
                (f"Yarıçapı {r_s} {b} olan {parca_ad} dairenin", f"alanı kaç {b}²'dir?"),
                (f"Yarıçap uzunluğu {r_s} {b} olan bir {parca_ad} daire şeklindeki kartonun", f"alanı kaç {b}² olur?"),
                (f"Bir {parca_ad} dairenin yarıçapı {r_s} {b}'dir.", f"Alanı kaç {b}² bulunur?"),
            ))

    elif kind == "yarim_ceyrek_cevre":
        r_s = degerler["r"]
        parca_ad = "yarım" if degerler["parca"] == "yarim" else "çeyrek"
        if sembolik:
            p1 = f"r = {r_s} {b}"
            p2 = f"{parca_ad} daire çevresi?"
        else:
            p1, p2 = rng.choice((
                (f"Yarıçapı {r_s} {b} olan {parca_ad} dairenin", f"çevresi kaç {b}'dir?"),
                (f"Yarıçapı {r_s} {b} olan {parca_ad} daire biçimindeki parkın", f"çevre uzunluğu kaç {b} olur?"),
                (f"Bir {parca_ad} dairenin yarıçapı {r_s} {b}'dir.", f"Çevresi kaç {b} bulunur?"),
            ))

    elif kind == "sozel_tekerlek_yol":
        r = kesir_oku(degerler["r"])
        r_s, d_s = degerler["r"], sayi_yaz(2 * r, ond)
        tur = int(degerler["tur"])
        verilen = degerler["verilen"]
        arac = rng.choice(("bisiklet tekerleği", "araba tekerleği", "el arabası tekerleği", "traktör tekerleği"))
        if sembolik:
            boyut = f"r = {r_s} {b}" if verilen == "r" else f"d = {d_s} {b}"
            p1, p2 = f"tekerlek {boyut}, {tur} tur", "alınan yol?"
        else:
            boyut_yazi = f"Yarıçapı {r_s} {b}" if verilen == "r" else f"Çapı {d_s} {b}"
            p1, p2 = rng.choice((
                (f"{boyut_yazi} olan bir {arac} {tur} tam tur döndüğünde", f"kaç {b} yol alır?"),
                (f"{boyut_yazi} olan {arac} yolda {tur} tur atıyor.", f"Toplam kaç {b} ilerler?"),
                (f"Bir {arac}nin {'yarıçapı' if verilen == 'r' else 'çapı'} {r_s if verilen == 'r' else d_s} {b}'dir.", f"{tur} tur sonunda aldığı yol kaç {b} olur?"),
            ))

    elif kind == "sozel_tekerlek_tur":
        r = kesir_oku(degerler["r"])
        r_s = degerler["r"]
        tur = int(degerler["tur"])
        yol_s = pi_ifade_yaz(2 * r * tur, Fraction(0), ond) if pi is None else sayi_yaz(2 * r * pi_val * tur, ond)
        arac = rng.choice(("bisiklet tekerleği", "tekerlek", "oyuncak araba tekerleği", "silindir"))
        if sembolik:
            p1, p2 = f"r = {r_s} {b}, yol = {yol_s} {b}", "kaç tur?"
        else:
            p1, p2 = rng.choice((
                (f"Yarıçapı {r_s} {b} olan bir {arac}, {yol_s} {b}'lik yolu gitmek için", "kaç tam tur atmalıdır?"),
                (f"Yarıçapı {r_s} {b} olan {arac} toplam {yol_s} {b} ilerlemiştir.", "Bu sırada kaç tur dönmüştür?"),
                (f"{yol_s} {b} uzunluğundaki bir yolda yarıçapı {r_s} {b} olan {arac}", "kaç tur döner?"),
            ))

    elif kind == "sozel_dilim_pizza":
        r_s = degerler["r"]
        n = int(degerler["dilim_sayisi"])
        sec = int(degerler["secilen"])
        yiyecek = rng.choice(("pizza", "pasta", "börek", "tart"))
        if sembolik:
            p1 = f"{yiyecek} r = {r_s} {b}, {n} eş dilim"
            p2 = f"{sec} dilim alanı?"
        else:
            if sec == 1:
                p1, p2 = rng.choice((
                    (f"Yarıçapı {r_s} {b} olan daire şeklindeki bir {yiyecek} {n} eş dilime bölünüyor.", f"Bir dilimin alanı kaç {b}²'dir?"),
                    (f"Yarıçapı {r_s} {b} olan {yiyecek} {n} eşit parçaya ayrılmıştır.", f"Her bir dilimin alanı kaç {b}² olur?"),
                ))
            else:
                p1, p2 = rng.choice((
                    (f"Yarıçapı {r_s} {b} olan daire biçimindeki {yiyecek} {n} eş dilime ayrılıyor.", f"{sec} diliminin toplam alanı kaç {b}²'dir?"),
                    (f"Yarıçapı {r_s} {b} olan bir {yiyecek} {n} eşit dilime kesildi ve {sec} dilimi yendi.", f"Yenen kısmın alanı kaç {b}² olur?"),
                ))

    elif kind == "sozel_cit":
        r = kesir_oku(degerler["r"])
        r_s, d_s = degerler["r"], sayi_yaz(2 * r, ond)
        sira = int(degerler["sira"])
        verilen = degerler["verilen"]
        yer = rng.choice(("dairesel bahçenin", "yuvarlak havuzun", "dairesel çocuk parkının", "daire şeklindeki tarlanın"))
        malzeme = rng.choice(("çit", "tel", "halat", "şerit"))
        if sembolik:
            boyut = f"r = {r_s} {b}" if verilen == "r" else f"d = {d_s} {b}"
            p1, p2 = f"{boyut}, {sira} sıra {malzeme}", "toplam uzunluk?"
        else:
            boyut_yazi = f"Yarıçapı {r_s} {b}" if verilen == "r" else f"Çapı {d_s} {b}"
            if sira == 1:
                p1, p2 = rng.choice((
                    (f"{boyut_yazi} olan {yer} etrafına 1 sıra {malzeme} çekilecektir.", f"Kaç {b} {malzeme} gerekir?"),
                    (f"{boyut_yazi} olan {yer} çevresi tek sıra {malzeme} ile çevrilmek isteniyor.", f"Gereken {malzeme} uzunluğu kaç {b}'dir?"),
                ))
            else:
                p1, p2 = rng.choice((
                    (f"{boyut_yazi} olan {yer} etrafına {sira} sıra {malzeme} çekilecektir.", f"Toplam kaç {b} {malzeme} gerekir?"),
                    (f"{boyut_yazi} olan {yer} çevresi {sira} kat {malzeme} ile sarılacaktır.", f"En az kaç {b} {malzeme} kullanılmalıdır?"),
                ))

    elif kind == "sozel_saat":
        r_s = degerler["r"]
        dk = int(degerler["dakika"])
        sure_yazi = {
            15: rng.choice(("15 dakikada", "çeyrek saatte")),
            30: rng.choice(("30 dakikada", "yarım saatte")),
            60: rng.choice(("60 dakikada", "1 saatte")),
            120: rng.choice(("120 dakikada", "2 saatte")),
        }.get(dk, f"{dk} dakikada")
        if sembolik:
            p1, p2 = f"yelkovan r = {r_s} {b}, {dk} dk", "ucunun aldığı yol?"
        else:
            p1, p2 = rng.choice((
                (f"Bir duvar saatindeki yelkovanın uzunluğu {r_s} {b}'dir.", f"Yelkovanın ucu {sure_yazi} kaç {b} yol alır?"),
                (f"Uzunluğu {r_s} {b} olan saat yelkovanının ucu {sure_yazi}", f"kaç {b} mesafe kat eder?"),
                (f"Yelkovanı {r_s} {b} uzunluğunda olan bir saatte yelkovan ucu {sure_yazi}", f"kaç {b} hareket eder?"),
            ))

    elif kind == "sozel_alan_farki":
        R_s, r_s = degerler["R"], degerler["r"]
        if sembolik:
            p1, p2 = f"iki daire R = {R_s} {b}, r = {r_s} {b}", "alan farkı?"
        else:
            p1, p2 = rng.choice((
                (f"Yarıçapları {R_s} {b} ve {r_s} {b} olan iki dairenin", f"alanları farkı kaç {b}²'dir?"),
                (f"İki dairesel masadan birinin yarıçapı {R_s} {b}, diğerinin yarıçapı {r_s} {b}'dir.", f"Büyük masanın alanı küçükten kaç {b}² fazladır?"),
                (f"Yarıçapı {R_s} {b} olan daire ile yarıçapı {r_s} {b} olan daire arasındaki", f"alan farkı kaç {b}² olur?"),
            ))
    else:
        raise ValueError(f"Bilinmeyen tür: {kind}")

    metin = _pi_yerlestir(p1, p2, pi, sembolik, rng)
    if stil == "konusma":
        metin = _konusma_sarmala(metin, rng)
    assert "Π" not in metin, f"Büyük Pi (Π) yasak: {metin}"
    assert "<|im_start|>" not in metin and "<|im_end|>" not in metin
    return metin


def ornek_uret(
    kind: str,
    pi: str | None,
    rng: random.Random,
    kimlik: str = "ornek-00001",
    bolum_havuzu: dict[str, list[Fraction]] | None = None,
) -> dict:
    """Tek bir doğrulanmış soru + adım adım çözüm + meta kaydı üretir."""
    degerler = _parametre_uret(kind, pi, rng, bolum_havuzu)
    soru = _soru_metni_uret(kind, pi, degerler, rng)
    cozum_bilgi = coz(kind, pi, degerler)
    anahtar = anahtar_yap(kind, pi, degerler)
    kayit = {
        "messages": [
            {"role": "user", "content": soru},
            {"role": "assistant", "content": cozum_bilgi["cozum"]},
        ],
        "meta": {
            "id": kimlik,
            "kind": kind,
            "pi": pi,
            "degerler": degerler,
            "answer": cozum_bilgi["answer"],
            "birim": cozum_bilgi["birim"],
            "anahtar": anahtar,
        },
    }
    ornek_dogrula(kayit)
    return kayit


def _kota_dagit(toplam: int, agirliklar: dict) -> dict:
    """En büyük kalan yöntemiyle tam sayı kota dağıtır."""
    top_ag = sum(agirliklar.values())
    ham = {k: toplam * v / top_ag for k, v in agirliklar.items()}
    taban = {k: int(v) for k, v in ham.items()}
    kalan = toplam - sum(taban.values())
    sirali = sorted(agirliklar.keys(), key=lambda k: (-(ham[k] - taban[k]), str(k)))
    for k in sirali[:kalan]:
        taban[k] += 1
    return taban


def veri_kumesi_uret(
    cikti_klasoru: Path,
    seed: int = VARSAYILAN_TOHUM,
    train_sayisi: int = VARSAYILAN_BOYUTLAR["train"],
    val_sayisi: int = VARSAYILAN_BOYUTLAR["val"],
    test_sayisi: int = VARSAYILAN_BOYUTLAR["test"],
    ornek_dosya_sayisi: int = 0,
) -> dict:
    """train, val ve test JSONL dosyalarını deterministik ve sızıntısız biçimde üretir."""
    cikti_klasoru.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    # Tek parametreli türler için ayrık yarıçap havuzları
    tek_havuzlar = {
        (tur, pi): _r_havuzu_bol(tur, pi, seed)
        for tur in sorted(_TEK_PARAM_TURLER)
        for pi in PI_SECENEKLERI
    }

    # Bölümler arası anahtar takibi (test ve val önce üretilir; anahtarları train'e yasaklanır)
    diger_bolum_anahtarlari: set[str] = set()
    gorulen_sorular: set[str] = set()
    bolum_sonuclari: dict[str, dict] = {}

    for bolum_ad, hedef_toplam in (("test", test_sayisi), ("val", val_sayisi), ("train", train_sayisi)):
        tur_kotalari = _kota_dagit(hedef_toplam, TUR_AGIRLIKLARI)
        bolum_kayitlari: list[dict] = []
        bolum_anahtarlari: set[str] = set()
        bolum_anahtar_sayac: Counter[str] = Counter()

        for tur in TURLER:
            pi_kotalari = _kota_dagit(tur_kotalari[tur], PI_ORANLARI)
            for pi in PI_SECENEKLERI:
                hedef = pi_kotalari[pi]
                if hedef <= 0:
                    continue
                havuz = None
                if tur in _TEK_PARAM_TURLER:
                    ham_h = tek_havuzlar[(tur, pi)]
                    havuz = {k: v[bolum_ad] for k, v in ham_h.items()}

                uretilen = 0
                deneme = 0
                maks_deneme = max(4000, hedef * 120)
                while uretilen < hedef:
                    deneme += 1
                    if deneme > maks_deneme:
                        raise RuntimeError(
                            f"{bolum_ad}/{tur}/pi={pi}: kota dolmadı ({uretilen}/{hedef})"
                        )
                    kayit = ornek_uret(tur, pi, rng, kimlik="gecici", bolum_havuzu=havuz)
                    soru = kayit["messages"][0]["content"]
                    anahtar = kayit["meta"]["anahtar"]

                    # Bölümler arası sızıntı kesinlikle yasak
                    if anahtar in diger_bolum_anahtarlari:
                        continue
                    # Aynı soru metni hiçbir bölümde tekrar edemez
                    if soru in gorulen_sorular:
                        continue
                    # val ve test içinde her anahtar benzersiz olmalı
                    if bolum_ad in ("test", "val") and anahtar in bolum_anahtarlari:
                        continue
                    # train içinde çok parametreli türlerde de benzersizliği koru;
                    # tek parametreli türlerde önce görülmemiş anahtarları doldur
                    if bolum_ad == "train" and tur not in _TEK_PARAM_TURLER and anahtar in bolum_anahtarlari:
                        if deneme < maks_deneme * 0.7:
                            continue
                    if bolum_ad == "train" and tur in _TEK_PARAM_TURLER:
                        # Aşırı tek bir sayıya yığılmayı önle
                        sinir = max(4, (hedef // 12) + 3)
                        if bolum_anahtar_sayac[anahtar] >= sinir and deneme < maks_deneme * 0.8:
                            continue

                    gorulen_sorular.add(soru)
                    bolum_anahtarlari.add(anahtar)
                    bolum_anahtar_sayac[anahtar] += 1
                    bolum_kayitlari.append(kayit)
                    uretilen += 1

        # Bölümü deterministik karıştır ve kimlikleri ata
        rng.shuffle(bolum_kayitlari)
        for no, kayit in enumerate(bolum_kayitlari, start=1):
            kayit["meta"]["id"] = f"{bolum_ad}-{no:05d}"
            # Dosyaya yazmadan önce son kez doğrula
            ornek_dogrula(kayit)

        diger_bolum_anahtarlari.update(bolum_anahtarlari)

        yol = cikti_klasoru / f"{bolum_ad}.jsonl"
        with yol.open("w", encoding="utf-8", newline="\n") as f:
            for kayit in bolum_kayitlari:
                f.write(json.dumps(kayit, ensure_ascii=False) + "\n")

        sha = hashlib.sha256(yol.read_bytes()).hexdigest()
        bolum_sonuclari[bolum_ad] = {
            "yol": str(yol),
            "ornek": len(bolum_kayitlari),
            "benzersiz_anahtar": len(bolum_anahtarlari),
            "sha256": sha,
        }

        if bolum_ad == "test" and ornek_dosya_sayisi > 0:
            ornek_yol = cikti_klasoru / "ornek.jsonl"
            with ornek_yol.open("w", encoding="utf-8", newline="\n") as f:
                for kayit in bolum_kayitlari[:ornek_dosya_sayisi]:
                    f.write(json.dumps(kayit, ensure_ascii=False) + "\n")

    return bolum_sonuclari


def main() -> None:
    cli = argparse.ArgumentParser(description="Megazeka-Pi veri kümesi üreticisi.")
    cli.add_argument("--out", type=Path, default=Path("data"))
    cli.add_argument("--seed", type=int, default=VARSAYILAN_TOHUM)
    cli.add_argument("--train", type=int, default=VARSAYILAN_BOYUTLAR["train"])
    cli.add_argument("--val", type=int, default=VARSAYILAN_BOYUTLAR["val"])
    cli.add_argument("--test", type=int, default=VARSAYILAN_BOYUTLAR["test"])
    cli.add_argument("--ornek", type=int, default=0, help="İsteğe bağlı küçük data/ornek.jsonl satır sayısı")
    args = cli.parse_args()

    sonuc = veri_kumesi_uret(
        args.out,
        seed=args.seed,
        train_sayisi=args.train,
        val_sayisi=args.val,
        test_sayisi=args.test,
        ornek_dosya_sayisi=args.ornek,
    )
    for ad in ("train", "val", "test"):
        b = sonuc[ad]
        print(
            f"{ad:5s}: {b['ornek']:6d} örnek | {b['benzersiz_anahtar']:6d} benzersiz anahtar | "
            f"sha256={b['sha256']}"
        )


if __name__ == "__main__":
    main()
