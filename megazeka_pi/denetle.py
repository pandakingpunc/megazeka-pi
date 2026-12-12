"""Megazeka-Pi bağımsız doğrulayıcısı.

Üreticiden (coz.py) bağımsızdır:
- fractions.Fraction ve doğrusal sembolik π (a·π + b) ile cevabı sıfırdan yeniden hesaplar.
- Çözümdeki her ara eşitliği ayrıştırıp doğrular.
- Cevap satırını meta ile karşılaştırır ve π kuralı ihlallerini yakalar.
- train/val/test bölümleri arasında anahtar sızıntısı olmadığını denetler.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from .ayar import CEVAP_ONEKLERI, PI_SECENEKLERI, TURLER, YAPISAL_ONEKLER

_PI_KESIR_BAGIMSIZ = {
    "3": Fraction(3),
    "3,14": Fraction(314, 100),
    "22/7": Fraction(22, 7),
    None: None,
}

_ALTERNATIF_PILER = {
    "3": Fraction(3),
    "3,14": Fraction(314, 100),
    "22/7": Fraction(22, 7),
    "3,1416": Fraction(31416, 10000),
    "3,14159": Fraction(314159, 100000),
}

_BIRIMLER = (
    "santimetrekare",
    "metrekare",
    "santimetre",
    "metre",
    "mm²",
    "dm²",
    "km²",
    "cm²",
    "m²",
    "mm2",
    "dm2",
    "km2",
    "cm2",
    "m2",
    "mm",
    "dm",
    "km",
    "cm",
    "m",
    "tur",
    "°",
)
_BIRIM_NORM = {
    "cm2": "cm²",
    "m2": "m²",
    "mm2": "mm²",
    "dm2": "dm²",
    "km2": "km²",
    "santimetrekare": "cm²",
    "metrekare": "m²",
    "santimetre": "cm",
    "metre": "m",
}


@dataclass(frozen=True)
class PiSayi:
    """a*π + b biçimindeki kesin değer (a, b ∈ Q)."""

    pi: Fraction = Fraction(0)
    sabit: Fraction = Fraction(0)

    def __add__(self, diger: PiSayi) -> PiSayi:
        return PiSayi(self.pi + diger.pi, self.sabit + diger.sabit)

    def __sub__(self, diger: PiSayi) -> PiSayi:
        return PiSayi(self.pi - diger.pi, self.sabit - diger.sabit)

    def __neg__(self) -> PiSayi:
        return PiSayi(-self.pi, -self.sabit)

    def __mul__(self, diger: PiSayi) -> PiSayi:
        if self.pi != 0 and diger.pi != 0:
            raise ValueError("π² içeren çarpım desteklenmiyor")
        if self.pi == 0:
            return PiSayi(self.sabit * diger.pi, self.sabit * diger.sabit)
        return PiSayi(self.pi * diger.sabit, self.sabit * diger.sabit)

    def __truediv__(self, diger: PiSayi) -> PiSayi:
        if diger.pi == 0:
            if diger.sabit == 0:
                raise ZeroDivisionError("Sıfıra bölme")
            return PiSayi(self.pi / diger.sabit, self.sabit / diger.sabit)
        # (a*π) / (c*π) = a/c
        if self.sabit == 0 and diger.sabit == 0:
            return PiSayi(Fraction(0), self.pi / diger.pi)
        # (k*(c*π + d)) / (c*π + d) = k
        if diger.sabit != 0:
            oran = self.pi / diger.pi
            if oran * diger.sabit == self.sabit:
                return PiSayi(Fraction(0), oran)
        raise ValueError(f"π içeren geçersiz bölme: ({self}) / ({diger})")

    def kare(self) -> PiSayi:
        if self.pi != 0:
            raise ValueError("π içeren ifadenin karesi desteklenmiyor")
        return PiSayi(Fraction(0), self.sabit * self.sabit)

    def karekok(self) -> PiSayi:
        if self.pi != 0 or self.sabit < 0:
            raise ValueError(f"Geçersiz karekök: {self}")
        p = math.isqrt(self.sabit.numerator)
        q = math.isqrt(self.sabit.denominator)
        if p * p != self.sabit.numerator or q * q != self.sabit.denominator:
            raise ValueError(f"Tam kare olmayan karekök: {self.sabit}")
        return PiSayi(Fraction(0), Fraction(p, q))

    def sayi_ile_degerlendir(self, pi_degeri: Fraction) -> Fraction:
        return self.pi * pi_degeri + self.sabit


def _frac(x: str | int | Fraction) -> Fraction:
    if isinstance(x, Fraction):
        return x
    if isinstance(x, int):
        return Fraction(x)
    return Fraction(str(x).strip().replace(",", "."))


_TOKEN_RE = re.compile(
    r"""
    (?P<BOSLUK>\s+)
    | (?P<SAYI>\d+(?:[.,]\d+)?)
    | (?P<PI>π|\bpi\b)
    | (?P<KARE>²|\^\s*2)
    | (?P<KOK>√)
    | (?P<TOPLA>\+)
    | (?P<CIKAR>[-−–])
    | (?P<CARP>[*·×])
    | (?P<BOL>[/÷:])
    | (?P<SOL>\()
    | (?P<SAG>\))
    """,
    re.VERBOSE | re.IGNORECASE,
)


def _sozcukle(metin: str) -> list[tuple[str, str]]:
    s = metin.strip()
    if not s:
        raise ValueError("Boş ifade")
    # Basit LaTeX temizliği (model çıktıları için)
    s = re.sub(r"\\(?:d|t)?frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"((\1)/(\2))", s)
    s = s.replace(r"\pi", "π").replace(r"\cdot", "·").replace(r"\times", "×").replace(r"\div", "÷")
    s = s.replace(r"\left", "").replace(r"\right", "").replace("$", "").replace("**", "")

    jetonlar: list[tuple[str, str]] = []
    pos = 0
    while pos < len(s):
        m = _TOKEN_RE.match(s, pos)
        if not m:
            raise ValueError(f"Tanınmayan karakter ({s[pos]!r}) ifade içinde: {metin!r}")
        tur = m.lastgroup
        if tur != "BOSLUK":
            jetonlar.append((tur, m.group()))
        pos = m.end()
    return jetonlar


class _Ayristirici:
    def __init__(self, jetonlar: list[tuple[str, str]]):
        self.jetonlar = jetonlar
        self.i = 0

    def bak(self) -> tuple[str, str] | None:
        return self.jetonlar[self.i] if self.i < len(self.jetonlar) else None

    def al(self, beklenen: str | None = None) -> tuple[str, str]:
        j = self.bak()
        if j is None:
            raise ValueError("İfade beklenmedik şekilde bitti")
        if beklenen and j[0] != beklenen:
            raise ValueError(f"{beklenen} bekleniyordu, {j} geldi")
        self.i += 1
        return j

    def ifade(self) -> PiSayi:
        val = self.terim()
        while (j := self.bak()) is not None and j[0] in ("TOPLA", "CIKAR"):
            self.al()
            sag = self.terim()
            val = val + sag if j[0] == "TOPLA" else val - sag
        return val

    def terim(self) -> PiSayi:
        val = self.tekli()
        while (j := self.bak()) is not None and j[0] in ("CARP", "BOL"):
            self.al()
            sag = self.tekli()
            val = val * sag if j[0] == "CARP" else val / sag
        return val

    def tekli(self) -> PiSayi:
        j = self.bak()
        if j is None:
            raise ValueError("Eksik terim")
        if j[0] == "TOPLA":
            self.al()
            return self.tekli()
        if j[0] == "CIKAR":
            self.al()
            return -self.tekli()
        if j[0] == "KOK":
            self.al()
            return self.tekli().karekok()
        return self.monom()

    def monom(self) -> PiSayi:
        val = self.kuvvet()
        # Örtük çarpma: 49π, 2π, (1/6)π, 2(3+4)
        while (j := self.bak()) is not None and j[0] in ("PI", "SOL"):
            if j[0] == "PI":
                self.al()
                val = val * PiSayi(Fraction(1), Fraction(0))
            else:
                val = val * self.kuvvet()
        return val

    def kuvvet(self) -> PiSayi:
        val = self.atom()
        while (j := self.bak()) is not None and j[0] == "KARE":
            self.al()
            val = val.kare()
        return val

    def atom(self) -> PiSayi:
        j = self.bak()
        if j is None:
            raise ValueError("Eksik sayı veya ifade")
        if j[0] == "SAYI":
            self.al()
            return PiSayi(Fraction(0), Fraction(j[1].replace(",", ".")))
        if j[0] == "PI":
            self.al()
            return PiSayi(Fraction(1), Fraction(0))
        if j[0] == "SOL":
            self.al("SOL")
            val = self.ifade()
            self.al("SAG")
            return val
        raise ValueError(f"Beklenmeyen jeton: {j}")


def ifade_hesapla(metin: str) -> PiSayi:
    """Türkçe matematiksel ifadeyi (virgüllü ondalık, kesir, π, ², √) kesin PiSayi'ya çevirir."""
    jetonlar = _sozcukle(metin)
    ayr = _Ayristirici(jetonlar)
    sonuc = ayr.ifade()
    if ayr.bak() is not None:
        raise ValueError(f"İfade sonunda fazla jeton: {ayr.bak()} ({metin!r})")
    return sonuc


def beklenen_hesapla(kind: str, pi: str | None, degerler: dict) -> tuple[PiSayi, str]:
    """coz.py'den bağımsız olarak problem cevabını (PiSayi, birim) biçiminde hesaplar."""
    if kind not in TURLER:
        raise ValueError(f"Geçersiz tür: {kind}")
    if pi not in PI_SECENEKLERI:
        raise ValueError(f"Geçersiz π: {pi!r}")

    pi_s = PiSayi(Fraction(1), Fraction(0)) if pi is None else PiSayi(Fraction(0), _PI_KESIR_BAGIMSIZ[pi])
    b = degerler["birim"]

    if kind == "cap_yaricap":
        x = _frac(degerler["deger"])
        if degerler["verilen"] == "r":
            return PiSayi(Fraction(0), x * 2), b
        if degerler["verilen"] == "d":
            return PiSayi(Fraction(0), x / 2), b
        raise ValueError("cap_yaricap verilen r veya d olmalı")

    if kind == "cevre":
        r = _frac(degerler["r"])
        return pi_s * PiSayi(Fraction(0), r * 2), b

    if kind == "alan":
        r = _frac(degerler["r"])
        return pi_s * PiSayi(Fraction(0), r * r), f"{b}²"

    if kind == "ters_cevre":
        r = _frac(degerler["r"])
        istenen = degerler["istenen"]
        if istenen == "r":
            return PiSayi(Fraction(0), r), b
        if istenen == "d":
            return PiSayi(Fraction(0), r * 2), b
        raise ValueError("ters_cevre istenen r veya d olmalı")

    if kind == "ters_alan":
        r = _frac(degerler["r"])
        istenen = degerler["istenen"]
        if istenen == "r":
            return PiSayi(Fraction(0), r), b
        if istenen == "d":
            return PiSayi(Fraction(0), r * 2), b
        raise ValueError("ters_alan istenen r veya d olmalı")

    if kind == "dilim_alani":
        r = _frac(degerler["r"])
        aci = int(degerler["aci"])
        return pi_s * PiSayi(Fraction(0), Fraction(aci, 360) * r * r), f"{b}²"

    if kind == "yay_uzunlugu":
        r = _frac(degerler["r"])
        aci = int(degerler["aci"])
        return pi_s * PiSayi(Fraction(0), Fraction(aci, 360) * 2 * r), b

    if kind == "dilim_cevresi":
        r = _frac(degerler["r"])
        aci = int(degerler["aci"])
        yay = pi_s * PiSayi(Fraction(0), Fraction(aci, 360) * 2 * r)
        return yay + PiSayi(Fraction(0), 2 * r), b

    if kind == "halka_alani":
        R = _frac(degerler["R"])
        r = _frac(degerler["r"])
        if R <= r:
            raise ValueError(f"Halka için R > r olmalı: R={R}, r={r}")
        return pi_s * PiSayi(Fraction(0), R * R - r * r), f"{b}²"

    if kind == "yarim_ceyrek_alan":
        r = _frac(degerler["r"])
        bolen = 2 if degerler["parca"] == "yarim" else 4
        return pi_s * PiSayi(Fraction(0), (r * r) / bolen), f"{b}²"

    if kind == "yarim_ceyrek_cevre":
        r = _frac(degerler["r"])
        bolen = 2 if degerler["parca"] == "yarim" else 4
        yay = pi_s * PiSayi(Fraction(0), (2 * r) / bolen)
        return yay + PiSayi(Fraction(0), 2 * r), b

    if kind == "sozel_tekerlek_yol":
        r = _frac(degerler["r"])
        tur = int(degerler["tur"])
        return pi_s * PiSayi(Fraction(0), 2 * r * tur), b

    if kind == "sozel_tekerlek_tur":
        tur = int(degerler["tur"])
        return PiSayi(Fraction(0), Fraction(tur)), "tur"

    if kind == "sozel_dilim_pizza":
        r = _frac(degerler["r"])
        n = int(degerler["dilim_sayisi"])
        sec = int(degerler["secilen"])
        return pi_s * PiSayi(Fraction(0), Fraction(sec, n) * r * r), f"{b}²"

    if kind == "sozel_cit":
        r = _frac(degerler["r"])
        sira = int(degerler["sira"])
        return pi_s * PiSayi(Fraction(0), 2 * r * sira), b

    if kind == "sozel_saat":
        r = _frac(degerler["r"])
        dakika = int(degerler["dakika"])
        return pi_s * PiSayi(Fraction(0), Fraction(dakika, 60) * 2 * r), b

    if kind == "sozel_alan_farki":
        R = _frac(degerler["R"])
        r = _frac(degerler["r"])
        if R <= r:
            raise ValueError(f"Alan farkı için R > r olmalı: R={R}, r={r}")
        return pi_s * PiSayi(Fraction(0), R * R - r * r), f"{b}²"

    raise ValueError(f"Beklenmeyen tür: {kind}")


def esitlik_satiri_dogrula(satir: str) -> tuple[bool, str | None]:
    """Tek bir aritmetik eşitlik satırını (a = b veya a = b = c) doğrular."""
    parcalar = [p.strip() for p in satir.split("=")]
    if len(parcalar) < 2 or any(not p for p in parcalar):
        return False, f"Geçersiz eşitlik biçimi: {satir!r}"
    try:
        degerler = [ifade_hesapla(p) for p in parcalar]
    except (ValueError, ZeroDivisionError) as exc:
        return False, f"Ayrıştırma/hesap hatası ({exc}): {satir!r}"
    ilk = degerler[0]
    for d in degerler[1:]:
        if d != ilk:
            return False, f"Yanlış ara eşitlik: {satir!r} ({ilk} != {d})"
    return True, None


_ARITMETIK_SATIR_RE = re.compile(
    r"^[\d.,+\-−–*·×/÷:()²^√π\s]*(?:pi[\d.,+\-−–*·×/÷:()²^√π\s]*)*$",
    re.IGNORECASE,
)


def _salt_aritmetik_taraf_mi(parca: str) -> bool:
    p = parca.strip()
    if not p or not any(ch.isdigit() or ch == "π" for ch in p):
        return False
    # LaTeX işaretlerini sadeleştirip yalnızca sayı/π/işleç kaldığını kontrol et
    p2 = re.sub(r"\\(?:d|t)?frac|\\pi|\\cdot|\\times|\\div|\\left|\\right|\{|\}|\$|\*\*", "", p)
    return bool(_ARITMETIK_SATIR_RE.fullmatch(p2))


def ara_esitlikleri_denetle(metin: str, kati: bool = True) -> dict:
    """Çözüm metnindeki ara eşitlikleri denetler.

    kati=True: üretilen eğitim/test verisi için tüm yapısal olmayan satırlar geçerli eşitlik olmalı.
    kati=False: model çıktıları için salt aritmetik eşitlik içeren satırları denetler.
    """
    dogru = 0
    yanlis = 0
    hatalar: list[str] = []
    satirlar = [s.strip() for s in metin.splitlines() if s.strip()]

    for satir in satirlar:
        if any(satir.startswith(onek) for onek in YAPISAL_ONEKLER):
            continue
        if kati:
            ok, hata = esitlik_satiri_dogrula(satir)
            if ok:
                dogru += 1
            else:
                yanlis += 1
                hatalar.append(hata or f"Hatalı satır: {satir!r}")
        else:
            if "=" not in satir:
                continue
            parcalar = satir.split("=")
            if len(parcalar) >= 2 and all(_salt_aritmetik_taraf_mi(p) for p in parcalar):
                ok, hata = esitlik_satiri_dogrula(satir)
                if ok:
                    dogru += 1
                else:
                    yanlis += 1
                    hatalar.append(hata or f"Hatalı satır: {satir!r}")

    return {"dogru": dogru, "yanlis": yanlis, "hatalar": hatalar}


_CEVAP_SATIRI_RE = re.compile(
    r"^(?:[-•*]\s*|#+\s*|\*\*)*(?:cevap|sonu[çc]|yanıt|answer)\s*[:=]\s*(.*)$",
    re.IGNORECASE,
)


def _birim_ayir(ifade: str) -> tuple[str, str | None]:
    s = ifade.strip().rstrip(".!")
    s = re.sub(r"\*\*|`", "", s).strip()
    # Türkçe ekleri temizle: "147 cm²'dir", "42 cm'dir" (ayrı "tur" birimine dokunma)
    s = re.sub(
        r"(?<=[\w²'’])['’](?:dir|dır|dur|dür|tir|tır|tur|tür)\s*$",
        "",
        s,
        flags=re.IGNORECASE,
    ).strip()
    s = re.sub(
        r"(?<=[a-zA-ZçğıöşüÇĞİÖŞÜ²])(?:dir|dır|dur|dür|tir|tır|tur|tür)\s*$",
        "",
        s,
        flags=re.IGNORECASE,
    ).strip()
    for birim in _BIRIMLER:
        m = re.search(rf"(?:\s+|(?<=[\dπ]))({re.escape(birim)})$", s, flags=re.IGNORECASE)
        if m:
            ham = m.group(1).lower()
            if ham.endswith("²"):
                norm = ham
            else:
                norm = _BIRIM_NORM.get(ham, ham)
            kalan = s[: m.start()].strip()
            return kalan, norm
    return s, None


def cevap_satirini_ayristir(metin: str, kati: bool = True) -> tuple[PiSayi | None, str | None, str | None]:
    """Metinden Cevap: satırını bulup (PiSayi, birim, ham_deger) döndürür."""
    satirlar = [s.strip() for s in metin.splitlines() if s.strip()]
    if not satirlar:
        return None, None, None

    if kati:
        son = satirlar[-1]
        if not son.startswith("Cevap:"):
            return None, None, None
        icerik = son[len("Cevap:") :].strip()
        deger_str, birim = _birim_ayir(icerik)
        try:
            return ifade_hesapla(deger_str), birim, deger_str
        except (ValueError, ZeroDivisionError):
            return None, birim, deger_str

    # Model çıktısı için sondan geriye Cevap:/Sonuç: satırını ara
    for i in range(len(satirlar) - 1, -1, -1):
        m = _CEVAP_SATIRI_RE.match(satirlar[i])
        if m:
            icerik = m.group(1).strip()
            if not icerik and i + 1 < len(satirlar):
                icerik = satirlar[i + 1].strip()
            # "Cevap: Alan = 147 cm²" gibi durumlarda son '=' sonrasını al
            if "=" in icerik:
                icerik = icerik.rsplit("=", 1)[-1].strip()
            icerik = re.sub(r"\\boxed\{([^{}]*)\}", r"\1", icerik)
            icerik = re.sub(r"\\text\{([^{}]*)\}", r" \1", icerik)
            deger_str, birim = _birim_ayir(icerik)
            try:
                return ifade_hesapla(deger_str), birim, deger_str
            except (ValueError, ZeroDivisionError):
                return None, birim, deger_str
    return None, None, None


_PI_ATAMA_RE = re.compile(
    r"(?:^|[\s,(;:])(?:π|\bpi\b)\s*[=≈]\s*(3[.,]14159\d*|3[.,]1416|3[.,]14|22/7|3)(?!\d|[.,]\d|\s*π|\s*pi\b|\s*/)",
    re.IGNORECASE,
)


def pi_kurali_kontrol(
    kind: str,
    pi: str | None,
    degerler: dict,
    tahmin_deger: PiSayi | None,
    tahmin_metin: str,
) -> str | None:
    """π kuralı ihlali varsa türünü, yoksa None döndürür."""
    beklenen, _ = beklenen_hesapla(kind, pi, degerler)

    # 1) Değer verilmemişken sayıya çevirme / π uydurma
    if pi is None:
        if tahmin_deger is not None and beklenen.pi != 0 and tahmin_deger.pi == 0:
            return "verilmemisken_sayiya_cevirme"
        if _PI_ATAMA_RE.search(tahmin_metin):
            return "verilmemisken_pi_uydurma"
        return None

    # 2) Değer verilmişken π cinsinden bırakma
    if tahmin_deger is not None and beklenen.pi == 0 and tahmin_deger.pi != 0:
        return "verilmisken_pi_birakma"

    # 3) Verilen π yerine başka bir π değeri kullanma
    atamalar = [m.group(1).replace(".", ",") for m in _PI_ATAMA_RE.finditer(tahmin_metin)]
    if atamalar and any(a != pi for a in atamalar):
        return "yanlis_pi_degeri"

    if tahmin_deger is not None and tahmin_deger != beklenen and tahmin_deger.pi == 0:
        # Sembolik cevabı diğer π değerleriyle değerlendirip eşleşme kontrolü yap
        sembolik, _ = beklenen_hesapla(kind, None, degerler)
        if sembolik.pi != 0:
            for alt_ad, alt_val in _ALTERNATIF_PILER.items():
                if alt_ad == pi:
                    continue
                if sembolik.sayi_ile_degerlendir(alt_val) == tahmin_deger.sabit:
                    return "yanlis_pi_degeri"
    return None


def ornek_dogrula(kayit: dict) -> None:
    """Tek bir JSONL kaydını (messages + meta) katı biçimde doğrular; hata varsa ValueError fırlatır."""
    mesajlar = kayit.get("messages")
    meta = kayit.get("meta")
    if not isinstance(mesajlar, list) or not isinstance(meta, dict):
        raise ValueError("messages veya meta eksik/geçersiz")

    roller = [m.get("role") for m in mesajlar]
    if roller not in (["user", "assistant"], ["user"]):
        raise ValueError(f"Beklenmeyen mesaj rolleri: {roller}")
    if any(not isinstance(m.get("content"), str) or not m["content"].strip() for m in mesajlar):
        raise ValueError("Boş mesaj içeriği")

    gerekli_meta = {"id", "kind", "pi", "degerler", "answer", "birim", "anahtar"}
    eksik = gerekli_meta - set(meta.keys())
    if eksik:
        raise ValueError(f"Eksik meta alanları: {sorted(eksik)}")

    kind = meta["kind"]
    pi = meta["pi"]
    degerler = meta["degerler"]
    meta_answer = meta["answer"]
    meta_birim = meta["birim"]

    beklenen_deger, beklenen_birim = beklenen_hesapla(kind, pi, degerler)
    if meta_birim != beklenen_birim:
        raise ValueError(f"Meta birim uyuşmuyor: {meta_birim!r} != {beklenen_birim!r}")

    meta_val = ifade_hesapla(meta_answer)
    if meta_val != beklenen_deger:
        raise ValueError(f"Meta cevap uyuşmuyor: {meta_answer!r} ({meta_val}) != {beklenen_deger}")

    if len(mesajlar) == 2:
        cozum = mesajlar[1]["content"]
        satirlar = [s.strip() for s in cozum.splitlines() if s.strip()]
        if not satirlar or not satirlar[0].startswith(CEVAP_ONEKLERI):
            raise ValueError(f"Çözüm {CEVAP_ONEKLERI} ile başlamıyor")
        if "sağlama" in cozum.casefold():
            raise ValueError("Çözümde sağlama satırı yasak")

        cevap_deger, cevap_birim, _ = cevap_satirini_ayristir(cozum, kati=True)
        if cevap_deger is None:
            raise ValueError("Son satır geçerli bir 'Cevap:' satırı değil")
        if cevap_deger != beklenen_deger:
            raise ValueError(f"Cevap satırı yanlış: {cevap_deger} != {beklenen_deger}")
        if cevap_birim != beklenen_birim:
            raise ValueError(f"Cevap birimi yanlış: {cevap_birim!r} != {beklenen_birim!r}")

        ara = ara_esitlikleri_denetle(cozum, kati=True)
        if ara["yanlis"] > 0:
            raise ValueError(f"Hatalı ara eşitlikler: {ara['hatalar']}")
        if ara["dogru"] == 0:
            raise ValueError("Çözümde en az bir doğrulanabilir ara eşitlik olmalı")

        ihlal = pi_kurali_kontrol(kind, pi, degerler, cevap_deger, cozum)
        if ihlal is not None:
            raise ValueError(f"π kuralı ihlali: {ihlal}")


def bolumleri_denetle(klasor: Path, bolumler: tuple[str, ...] = ("train", "val", "test")) -> dict:
    """Veri klasöründeki tüm JSONL bölümlerini ve bölümler arası sızıntıyı denetler."""
    kimlikler: set[str] = set()
    sorular: set[str] = set()
    bolum_anahtarlari: dict[str, set[str]] = {}
    ozet: dict[str, dict] = {}

    for bolum in bolumler:
        yol = klasor / f"{bolum}.jsonl"
        if not yol.is_file():
            raise FileNotFoundError(f"Bölüm dosyası bulunamadı: {yol}")
        anahtarlar: set[str] = set()
        tur_say = Counter()
        pi_say = Counter()
        ara_toplam = 0
        satir_sayisi = 0

        with yol.open(encoding="utf-8") as f:
            for no, satir in enumerate(f, start=1):
                if not satir.strip():
                    continue
                kayit = json.loads(satir)
                try:
                    ornek_dogrula(kayit)
                except Exception as exc:
                    raise ValueError(f"{bolum}:{no} ({kayit.get('meta', {}).get('id')}): {exc}") from exc

                meta = kayit["meta"]
                kimlik = meta["id"]
                soru = kayit["messages"][0]["content"]
                anahtar = meta["anahtar"]

                if kimlik in kimlikler:
                    raise ValueError(f"{bolum}:{no}: yinelenen kimlik {kimlik}")
                if soru in sorular:
                    raise ValueError(f"{bolum}:{no}: yinelenen soru metni ({kimlik})")
                if bolum in ("val", "test") and anahtar in anahtarlar:
                    raise ValueError(f"{bolum}:{no}: bölüm içi yinelenen anahtar {anahtar}")

                for onceki_bolum, onceki_kume in bolum_anahtarlari.items():
                    if anahtar in onceki_kume:
                        raise ValueError(
                            f"Bölümler arası sızıntı: {anahtar} hem {onceki_bolum} hem {bolum} içinde!"
                        )

                kimlikler.add(kimlik)
                sorular.add(soru)
                anahtarlar.add(anahtar)
                tur_say[meta["kind"]] += 1
                pi_say[str(meta["pi"])] += 1
                if len(kayit["messages"]) == 2:
                    ara = ara_esitlikleri_denetle(kayit["messages"][1]["content"], kati=True)
                    ara_toplam += ara["dogru"]
                satir_sayisi += 1

        bolum_anahtarlari[bolum] = anahtarlar
        ozet[bolum] = {
            "ornek": satir_sayisi,
            "benzersiz_anahtar": len(anahtarlar),
            "ara_esitlik": ara_toplam,
            "turler": dict(sorted(tur_say.items())),
            "pi": dict(sorted(pi_say.items())),
        }

    return ozet


def main() -> None:
    cli = argparse.ArgumentParser(description="Megazeka-Pi veri kümesini bağımsız olarak denetler.")
    cli.add_argument("--data", type=Path, default=Path("data"))
    args = cli.parse_args()
    ozet = bolumleri_denetle(args.data)
    for bolum, bilgi in ozet.items():
        print(
            f"{bolum:5s}: {bilgi['ornek']:6d} örnek, {bilgi['benzersiz_anahtar']:6d} benzersiz anahtar, "
            f"{bilgi['ara_esitlik']:7d} doğrulanan ara eşitlik"
        )
    print("Doğrulama hatası ve bölümler arası anahtar çakışması yok.")


if __name__ == "__main__":
    main()
