"""Megazeka-Pi adım adım çözüm üreticisi (kesin kesir ve sembolik π aritmetiği)."""

from __future__ import annotations

import math
from fractions import Fraction

from .ayar import PI_KESIR, PI_SECENEKLERI, TURLER


def kesir_oku(deger: str | int | Fraction) -> Fraction:
    """Türkçe virgüllü ondalık, kesir veya tam sayıyı Fraction'a çevirir."""
    if isinstance(deger, Fraction):
        return deger
    if isinstance(deger, int):
        return Fraction(deger)
    s = str(deger).strip().replace(",", ".")
    return Fraction(s)


def ondalik_basamak(f: Fraction, maks_basamak: int = 4) -> int | None:
    """Sonlu ondalık ise gereken en az basamak sayısını döndürür; değilse None."""
    d = f.denominator
    iki = 0
    while d % 2 == 0:
        d //= 2
        iki += 1
    bes = 0
    while d % 5 == 0:
        d //= 5
        bes += 1
    if d != 1:
        return None
    basamak = max(iki, bes)
    return basamak if basamak <= maks_basamak else None


def sayi_yaz(f: Fraction, ondalik_tercih: bool = False, maks_basamak: int = 4) -> str:
    """Fraction değerini proje kuralına göre Türkçe metne çevirir."""
    if f.denominator == 1:
        return str(f.numerator)
    if ondalik_tercih:
        bas = ondalik_basamak(f, maks_basamak)
        if bas is not None:
            isaret = "-" if f < 0 else ""
            af = abs(f)
            olcek = 10**bas
            tam_deger = af.numerator * (olcek // af.denominator)
            tam_kisim, ondalik_kisim = divmod(tam_deger, olcek)
            ondalik_str = f"{ondalik_kisim:0{bas}d}".rstrip("0")
            if not ondalik_str:
                return f"{isaret}{tam_kisim}"
            return f"{isaret}{tam_kisim},{ondalik_str}"
    return f"{f.numerator}/{f.denominator}"


def terim_yaz(f: Fraction, ondalik_tercih: bool = False, maks_basamak: int = 4) -> str:
    """Çarpma/bölmede kesir ise parantez içine alarak yazar."""
    s = sayi_yaz(f, ondalik_tercih, maks_basamak)
    return f"({s})" if "/" in s else s


def pi_ifade_yaz(
    pi_katsayi: Fraction,
    sabit: Fraction = Fraction(0),
    ondalik_tercih: bool = False,
    maks_basamak: int = 4,
) -> str:
    """pi_katsayi * π + sabit ifadesini kurallı biçimde yazar."""
    if pi_katsayi == 0:
        return sayi_yaz(sabit, ondalik_tercih, maks_basamak)

    if pi_katsayi == 1:
        pi_str = "π"
    elif pi_katsayi == -1:
        pi_str = "-π"
    elif pi_katsayi.denominator == 1:
        pi_str = f"{pi_katsayi.numerator}π"
    elif ondalik_tercih and ondalik_basamak(pi_katsayi, maks_basamak) is not None:
        pi_str = f"{sayi_yaz(pi_katsayi, True, maks_basamak)}π"
    else:
        pi_str = f"{pi_katsayi.numerator}π/{pi_katsayi.denominator}"

    if sabit == 0:
        return pi_str
    if sabit > 0:
        return f"{pi_str} + {sayi_yaz(sabit, ondalik_tercih, maks_basamak)}"
    return f"{pi_str} − {sayi_yaz(-sabit, ondalik_tercih, maks_basamak)}"


def pi_carpan_parantez(pi_katsayi: Fraction, ondalik_tercih: bool = False) -> str:
    """Bölmede bölen π içeriyorsa (2π) gibi parantezli yazar."""
    if pi_katsayi == 1:
        return "π"
    return f"({pi_ifade_yaz(pi_katsayi, Fraction(0), ondalik_tercih)})"


def tam_karekok(f: Fraction) -> Fraction:
    """Tam kare rasyonel sayının kesin karekökünü döndürür."""
    if f < 0:
        raise ValueError(f"Negatif sayının karekökü alınamaz: {f}")
    p = math.isqrt(f.numerator)
    q = math.isqrt(f.denominator)
    if p * p != f.numerator or q * q != f.denominator:
        raise ValueError(f"Tam kare değil: {f}")
    return Fraction(p, q)


def _ondalik_tercih_mi(pi: str | None, degerler: dict) -> bool:
    """Tam ondalığa dönen sonuçlar her zaman ondalık yazılır (108,5; 3,5); yalnız π=22/7 kesirde kalır."""
    return pi != "22/7"


def _pi_verilen_metni(pi: str | None) -> str:
    return "π değeri verilmemiş" if pi is None else f"π = {pi}"


def _pi_sembol(pi: str | None) -> str:
    if pi is None:
        return "π"
    return f"({pi})" if "/" in pi else pi


def _pi_carp_satiri(
    katsayi: Fraction,
    pi: str | None,
    ond: bool,
    once_pi: bool = False,
) -> tuple[str, str]:
    """katsayi ile π (veya π değerini) çarpar; (satır, sonuç_metni) döndürür."""
    if pi is None:
        sonuc_str = pi_ifade_yaz(katsayi, Fraction(0), ond)
        k_t = terim_yaz(katsayi, ond)
        if once_pi:
            return f"π · {k_t} = {sonuc_str}", sonuc_str
        return f"{k_t} · π = {sonuc_str}", sonuc_str
    pi_val = PI_KESIR[pi]
    sonuc = katsayi * pi_val
    sonuc_str = sayi_yaz(sonuc, ond)
    pi_t = _pi_sembol(pi)
    k_t = terim_yaz(katsayi, ond)
    if once_pi:
        return f"{pi_t} · {k_t} = {sonuc_str}", sonuc_str
    return f"{k_t} · {pi_t} = {sonuc_str}", sonuc_str


def coz(kind: str, pi: str | None, degerler: dict) -> dict:
    """Verilen problem için adım adım Türkçe çözüm, normalize cevap ve birimi üretir."""
    if kind not in TURLER:
        raise ValueError(f"Bilinmeyen soru türü: {kind}")
    if pi not in PI_SECENEKLERI:
        raise ValueError(f"Bilinmeyen π seçeneği: {pi!r}")

    ond = _ondalik_tercih_mi(pi, degerler)
    pi_val = PI_KESIR[pi]
    pi_ver = _pi_verilen_metni(pi)
    pi_sem = _pi_sembol(pi)
    b = degerler["birim"]
    satirlar: list[str] = []

    if kind == "cap_yaricap":
        verilen = degerler["verilen"]
        x = kesir_oku(degerler["deger"])
        ek_pi = "" if pi is None else f", π = {pi}"
        if verilen == "r":
            d = 2 * x
            x_s, d_s = sayi_yaz(x, ond), sayi_yaz(d, ond)
            satirlar = [
                f"Verilenler: r = {x_s} {b}{ek_pi}",
                "İstenen: çemberin çapı",
                "Formül: d = 2 · r",
                f"Yerine koyma: d = 2 · {x_s}",
                f"2 · {x_s} = {d_s}",
                f"Cevap: {d_s} {b}",
            ]
            cevap, birim = d_s, b
        else:
            r = x / 2
            x_s, r_s = sayi_yaz(x, ond), sayi_yaz(r, ond)
            satirlar = [
                f"Verilenler: d = {x_s} {b}{ek_pi}",
                "İstenen: çemberin yarıçapı",
                "Formül: r = d ÷ 2",
                f"Yerine koyma: r = {x_s} ÷ 2",
                f"{x_s} ÷ 2 = {r_s}",
                f"Cevap: {r_s} {b}",
            ]
            cevap, birim = r_s, b

    elif kind == "cevre":
        verilen = degerler["verilen"]
        r = kesir_oku(degerler["r"])
        d = 2 * r
        r_s, d_s = sayi_yaz(r, ond), sayi_yaz(d, ond)
        if verilen == "r":
            satirlar = [
                f"Verilenler: r = {r_s} {b}, {pi_ver}",
                "İstenen: çemberin çevresi",
                "Formül: Ç = 2 · π · r",
                f"Yerine koyma: Ç = 2 · {pi_sem} · {r_s}",
                f"2 · {r_s} = {d_s}",
            ]
            carp_sat, sonuc_s = _pi_carp_satiri(d, pi, ond, once_pi=True)
            satirlar.append(carp_sat)
            satirlar.append(f"Cevap: {sonuc_s} {b}")
        else:
            satirlar = [
                f"Verilenler: d = {d_s} {b}, {pi_ver}",
                "İstenen: çemberin çevresi",
                "Formül: Ç = π · d",
                f"Yerine koyma: Ç = {pi_sem} · {d_s}",
            ]
            carp_sat, sonuc_s = _pi_carp_satiri(d, pi, ond, once_pi=True)
            satirlar.append(carp_sat)
            satirlar.append(f"Cevap: {sonuc_s} {b}")
        cevap, birim = sonuc_s, b

    elif kind == "alan":
        verilen = degerler["verilen"]
        r = kesir_oku(degerler["r"])
        d = 2 * r
        r2 = r * r
        r_s, d_s, r2_s = sayi_yaz(r, ond), sayi_yaz(d, ond), sayi_yaz(r2, ond)
        alan_birim = f"{b}²"
        if verilen == "r":
            satirlar = [
                f"Verilenler: r = {r_s} {b}, {pi_ver}",
                "İstenen: dairenin alanı",
                "Formül: Alan = π · r²",
                f"Yerine koyma: Alan = {pi_sem} · {terim_yaz(r, ond)}²",
                f"{terim_yaz(r, ond)}² = {r2_s}",
            ]
        else:
            satirlar = [
                f"Verilenler: d = {d_s} {b}, {pi_ver}",
                "İstenen: dairenin alanı",
                "Formül: r = d ÷ 2 ve Alan = π · r²",
                f"Yerine koyma: r = {d_s} ÷ 2",
                f"{d_s} ÷ 2 = {r_s}",
                f"Yerine koyma: Alan = {pi_sem} · {terim_yaz(r, ond)}²",
                f"{terim_yaz(r, ond)}² = {r2_s}",
            ]
        carp_sat, sonuc_s = _pi_carp_satiri(r2, pi, ond, once_pi=True)
        satirlar.append(carp_sat)
        satirlar.append(f"Cevap: {sonuc_s} {alan_birim}")
        cevap, birim = sonuc_s, alan_birim

    elif kind == "ters_cevre":
        r = kesir_oku(degerler["r"])
        d = 2 * r
        istenen = degerler["istenen"]
        r_s, d_s = sayi_yaz(r, ond), sayi_yaz(d, ond)
        if pi is None:
            c_str = pi_ifade_yaz(d, Fraction(0), ond)
        else:
            c_str = sayi_yaz(d * pi_val, ond)

        if istenen == "r":
            satirlar = [
                f"Verilenler: Ç = {c_str} {b}, {pi_ver}",
                "İstenen: çemberin yarıçapı",
                "Formül: Ç = 2 · π · r",
                f"Yerine koyma: {c_str} = 2 · {pi_sem} · r",
            ]
            if pi is None:
                c_sol = f"({c_str})" if "/" in c_str else c_str
                satirlar.append(f"Bilinmeyeni yalnız bırakma: r = {c_sol} ÷ (2π)")
                satirlar.append(f"{c_sol} ÷ (2π) = {r_s}")
            else:
                iki_pi = 2 * pi_val
                iki_pi_s = sayi_yaz(iki_pi, ond)
                iki_pi_t = terim_yaz(iki_pi, ond)
                c_sol = f"({c_str})" if "/" in c_str else c_str
                satirlar.append(f"2 · {pi_sem} = {iki_pi_s}")
                satirlar.append(f"Bilinmeyeni yalnız bırakma: r = {c_sol} ÷ {iki_pi_t}")
                satirlar.append(f"{c_sol} ÷ {iki_pi_t} = {r_s}")
            satirlar.append(f"Cevap: {r_s} {b}")
            cevap, birim = r_s, b
        else:
            c_sol = f"({c_str})" if "/" in c_str else c_str
            satirlar = [
                f"Verilenler: Ç = {c_str} {b}, {pi_ver}",
                "İstenen: çemberin çapı",
                "Formül: Ç = π · d",
                f"Yerine koyma: {c_str} = {pi_sem} · d",
                f"Bilinmeyeni yalnız bırakma: d = {c_sol} ÷ {pi_sem}",
                f"{c_sol} ÷ {pi_sem} = {d_s}",
                f"Cevap: {d_s} {b}",
            ]
            cevap, birim = d_s, b

    elif kind == "ters_alan":
        r = kesir_oku(degerler["r"])
        d = 2 * r
        r2 = r * r
        istenen = degerler["istenen"]
        r_s, d_s, r2_s = sayi_yaz(r, ond), sayi_yaz(d, ond), sayi_yaz(r2, ond)
        alan_str = pi_ifade_yaz(r2, Fraction(0), ond) if pi is None else sayi_yaz(r2 * pi_val, ond)
        alan_sol = f"({alan_str})" if "/" in alan_str else alan_str
        formul = "Alan = π · r²" if istenen == "r" else "Alan = π · r² ve d = 2 · r"
        istenen_metin = "dairenin yarıçapı" if istenen == "r" else "dairenin çapı"
        satirlar = [
            f"Verilenler: Alan = {alan_str} {b}², {pi_ver}",
            f"İstenen: {istenen_metin}",
            f"Formül: {formul}",
            f"Yerine koyma: {alan_str} = {pi_sem} · r²",
            f"Bilinmeyeni yalnız bırakma: r² = {alan_sol} ÷ {pi_sem}",
            f"{alan_sol} ÷ {pi_sem} = {r2_s}",
            f"√{terim_yaz(r2, ond)} = {r_s}",
        ]
        if istenen == "d":
            satirlar.append(f"2 · {r_s} = {d_s}")
            satirlar.append(f"Cevap: {d_s} {b}")
            cevap, birim = d_s, b
        else:
            satirlar.append(f"Cevap: {r_s} {b}")
            cevap, birim = r_s, b

    elif kind == "dilim_alani":
        r = kesir_oku(degerler["r"])
        aci = int(degerler["aci"])
        oran = Fraction(aci, 360)
        r2 = r * r
        k = oran * r2
        r_s, r2_s, k_s = sayi_yaz(r, ond), sayi_yaz(r2, ond), sayi_yaz(k, ond)
        oran_s = sayi_yaz(oran, False)
        oran_t = terim_yaz(oran, False)
        satirlar = [
            f"Verilenler: r = {r_s} {b}, α = {aci}°, {pi_ver}",
            "İstenen: daire diliminin alanı",
            "Formül: Alan = (α / 360) · π · r²",
            f"Yerine koyma: Alan = ({aci} / 360) · {pi_sem} · {terim_yaz(r, ond)}²",
            f"{aci} / 360 = {oran_s}",
            f"{terim_yaz(r, ond)}² = {r2_s}",
            f"{oran_t} · {terim_yaz(r2, ond)} = {k_s}",
        ]
        carp_sat, sonuc_s = _pi_carp_satiri(k, pi, ond, once_pi=False)
        satirlar.append(carp_sat)
        satirlar.append(f"Cevap: {sonuc_s} {b}²")
        cevap, birim = sonuc_s, f"{b}²"

    elif kind == "yay_uzunlugu":
        r = kesir_oku(degerler["r"])
        aci = int(degerler["aci"])
        oran = Fraction(aci, 360)
        d = 2 * r
        k = oran * d
        r_s, d_s, k_s = sayi_yaz(r, ond), sayi_yaz(d, ond), sayi_yaz(k, ond)
        oran_s = sayi_yaz(oran, False)
        oran_t = terim_yaz(oran, False)
        satirlar = [
            f"Verilenler: r = {r_s} {b}, α = {aci}°, {pi_ver}",
            "İstenen: yayın uzunluğu",
            "Formül: Yay = (α / 360) · 2 · π · r",
            f"Yerine koyma: Yay = ({aci} / 360) · 2 · {pi_sem} · {r_s}",
            f"{aci} / 360 = {oran_s}",
            f"2 · {r_s} = {d_s}",
            f"{oran_t} · {terim_yaz(d, ond)} = {k_s}",
        ]
        carp_sat, sonuc_s = _pi_carp_satiri(k, pi, ond, once_pi=False)
        satirlar.append(carp_sat)
        satirlar.append(f"Cevap: {sonuc_s} {b}")
        cevap, birim = sonuc_s, b

    elif kind == "dilim_cevresi":
        r = kesir_oku(degerler["r"])
        aci = int(degerler["aci"])
        oran = Fraction(aci, 360)
        d = 2 * r
        k = oran * d
        r_s, d_s, k_s = sayi_yaz(r, ond), sayi_yaz(d, ond), sayi_yaz(k, ond)
        oran_s = sayi_yaz(oran, False)
        oran_t = terim_yaz(oran, False)
        satirlar = [
            f"Verilenler: r = {r_s} {b}, α = {aci}°, {pi_ver}",
            "İstenen: daire diliminin çevresi",
            "Formül: Ç = (α / 360) · 2 · π · r + 2 · r",
            f"Yerine koyma: Ç = ({aci} / 360) · 2 · {pi_sem} · {r_s} + 2 · {r_s}",
            f"{aci} / 360 = {oran_s}",
            f"2 · {r_s} = {d_s}",
            f"{oran_t} · {terim_yaz(d, ond)} = {k_s}",
        ]
        carp_sat, yay_s = _pi_carp_satiri(k, pi, ond, once_pi=False)
        satirlar.append(carp_sat)
        if pi is None:
            sonuc_s = pi_ifade_yaz(k, d, ond)
        else:
            sonuc_val = k * pi_val + d
            sonuc_s = sayi_yaz(sonuc_val, ond)
            satirlar.append(f"{yay_s} + {d_s} = {sonuc_s}")
        satirlar.append(f"Cevap: {sonuc_s} {b}")
        cevap, birim = sonuc_s, b

    elif kind == "halka_alani":
        R = kesir_oku(degerler["R"])
        r = kesir_oku(degerler["r"])
        R2, r2 = R * R, r * r
        fark = R2 - r2
        R_s, r_s = sayi_yaz(R, ond), sayi_yaz(r, ond)
        R2_s, r2_s, fark_s = sayi_yaz(R2, ond), sayi_yaz(r2, ond), sayi_yaz(fark, ond)
        satirlar = [
            f"Verilenler: R = {R_s} {b}, r = {r_s} {b}, {pi_ver}",
            "İstenen: daire halkasının alanı",
            "Formül: Alan = π · (R² − r²)",
            f"Yerine koyma: Alan = {pi_sem} · ({terim_yaz(R, ond)}² − {terim_yaz(r, ond)}²)",
            f"{terim_yaz(R, ond)}² = {R2_s}",
            f"{terim_yaz(r, ond)}² = {r2_s}",
            f"{R2_s} − {r2_s} = {fark_s}",
        ]
        carp_sat, sonuc_s = _pi_carp_satiri(fark, pi, ond, once_pi=True)
        satirlar.append(carp_sat)
        satirlar.append(f"Cevap: {sonuc_s} {b}²")
        cevap, birim = sonuc_s, f"{b}²"

    elif kind == "yarim_ceyrek_alan":
        r = kesir_oku(degerler["r"])
        parca = degerler["parca"]
        bolen = 2 if parca == "yarim" else 4
        ad_metin = "yarım dairenin alanı" if parca == "yarim" else "çeyrek dairenin alanı"
        r2 = r * r
        k = r2 / bolen
        r_s, r2_s, k_s = sayi_yaz(r, ond), sayi_yaz(r2, ond), sayi_yaz(k, ond)
        satirlar = [
            f"Verilenler: r = {r_s} {b}, {pi_ver}",
            f"İstenen: {ad_metin}",
            f"Formül: Alan = (π · r²) ÷ {bolen}",
            f"Yerine koyma: Alan = ({pi_sem} · {terim_yaz(r, ond)}²) ÷ {bolen}",
            f"{terim_yaz(r, ond)}² = {r2_s}",
            f"{terim_yaz(r2, ond)} ÷ {bolen} = {k_s}",
        ]
        carp_sat, sonuc_s = _pi_carp_satiri(k, pi, ond, once_pi=False)
        satirlar.append(carp_sat)
        satirlar.append(f"Cevap: {sonuc_s} {b}²")
        cevap, birim = sonuc_s, f"{b}²"

    elif kind == "yarim_ceyrek_cevre":
        r = kesir_oku(degerler["r"])
        parca = degerler["parca"]
        d = 2 * r
        r_s, d_s = sayi_yaz(r, ond), sayi_yaz(d, ond)
        if parca == "yarim":
            satirlar = [
                f"Verilenler: r = {r_s} {b}, {pi_ver}",
                "İstenen: yarım dairenin çevresi",
                "Formül: Ç = π · r + 2 · r",
                f"Yerine koyma: Ç = {pi_sem} · {r_s} + 2 · {r_s}",
            ]
            carp_sat, yay_s = _pi_carp_satiri(r, pi, ond, once_pi=True)
            satirlar.append(carp_sat)
            satirlar.append(f"2 · {r_s} = {d_s}")
            if pi is None:
                sonuc_s = pi_ifade_yaz(r, d, ond)
            else:
                sonuc_s = sayi_yaz(r * pi_val + d, ond)
                satirlar.append(f"{yay_s} + {d_s} = {sonuc_s}")
        else:
            k = d / 4
            k_s = sayi_yaz(k, ond)
            satirlar = [
                f"Verilenler: r = {r_s} {b}, {pi_ver}",
                "İstenen: çeyrek dairenin çevresi",
                "Formül: Ç = (2 · π · r) ÷ 4 + 2 · r",
                f"Yerine koyma: Ç = (2 · {pi_sem} · {r_s}) ÷ 4 + 2 · {r_s}",
                f"2 · {r_s} = {d_s}",
                f"{terim_yaz(d, ond)} ÷ 4 = {k_s}",
            ]
            carp_sat, yay_s = _pi_carp_satiri(k, pi, ond, once_pi=False)
            satirlar.append(carp_sat)
            if pi is None:
                sonuc_s = pi_ifade_yaz(k, d, ond)
            else:
                sonuc_s = sayi_yaz(k * pi_val + d, ond)
                satirlar.append(f"{yay_s} + {d_s} = {sonuc_s}")
        satirlar.append(f"Cevap: {sonuc_s} {b}")
        cevap, birim = sonuc_s, b

    elif kind == "sozel_tekerlek_yol":
        verilen = degerler["verilen"]
        r = kesir_oku(degerler["r"])
        tur = int(degerler["tur"])
        d = 2 * r
        r_s, d_s = sayi_yaz(r, ond), sayi_yaz(d, ond)
        if verilen == "r":
            satirlar = [
                f"Verilenler: r = {r_s} {b}, tur sayısı = {tur}, {pi_ver}",
                "İstenen: tekerleğin aldığı toplam yol",
                "Formül: Ç = 2 · π · r ve Yol = Ç · tur",
                f"Yerine koyma: Ç = 2 · {pi_sem} · {r_s}",
                f"2 · {r_s} = {d_s}",
            ]
        else:
            satirlar = [
                f"Verilenler: d = {d_s} {b}, tur sayısı = {tur}, {pi_ver}",
                "İstenen: tekerleğin aldığı toplam yol",
                "Formül: Ç = π · d ve Yol = Ç · tur",
                f"Yerine koyma: Ç = {pi_sem} · {d_s}",
            ]
        if pi is None:
            k = d * tur
            k_s = sayi_yaz(k, ond)
            sonuc_s = pi_ifade_yaz(k, Fraction(0), ond)
            satirlar.append(f"{d_s} · {tur} = {k_s}")
            satirlar.append(f"{terim_yaz(k, ond)} · π = {sonuc_s}")
        else:
            carp_sat, c_s = _pi_carp_satiri(d, pi, ond, once_pi=True)
            c_val = d * pi_val
            yol_val = c_val * tur
            sonuc_s = sayi_yaz(yol_val, ond)
            satirlar.append(carp_sat)
            satirlar.append(f"{terim_yaz(c_val, ond)} · {tur} = {sonuc_s}")
        satirlar.append(f"Cevap: {sonuc_s} {b}")
        cevap, birim = sonuc_s, b

    elif kind == "sozel_tekerlek_tur":
        r = kesir_oku(degerler["r"])
        tur = int(degerler["tur"])
        d = 2 * r
        r_s, d_s = sayi_yaz(r, ond), sayi_yaz(d, ond)
        if pi is None:
            c_s = pi_ifade_yaz(d, Fraction(0), ond)
            yol_s = pi_ifade_yaz(d * tur, Fraction(0), ond)
            c_bolen = pi_carpan_parantez(d, ond)
            yol_sol = f"({yol_s})" if "/" in yol_s else yol_s
            satirlar = [
                f"Verilenler: r = {r_s} {b}, yol = {yol_s} {b}, {pi_ver}",
                "İstenen: tekerleğin attığı tur sayısı",
                "Formül: Ç = 2 · π · r ve Tur = Yol ÷ Ç",
                f"Yerine koyma: Ç = 2 · π · {r_s}",
                f"2 · {r_s} = {d_s}",
                f"{terim_yaz(d, ond)} · π = {c_s}",
                f"Yerine koyma: Tur = {yol_sol} ÷ {c_bolen}",
                f"{yol_sol} ÷ {c_bolen} = {tur}",
                f"Cevap: {tur} tur",
            ]
        else:
            c_val = d * pi_val
            yol_val = c_val * tur
            yol_s = sayi_yaz(yol_val, ond)
            satirlar = [
                f"Verilenler: r = {r_s} {b}, yol = {yol_s} {b}, {pi_ver}",
                "İstenen: tekerleğin attığı tur sayısı",
                "Formül: Ç = 2 · π · r ve Tur = Yol ÷ Ç",
                f"Yerine koyma: Ç = 2 · {pi_sem} · {r_s}",
                f"2 · {r_s} = {d_s}",
            ]
            carp_sat, _ = _pi_carp_satiri(d, pi, ond, once_pi=True)
            satirlar.append(carp_sat)
            yol_t = terim_yaz(yol_val, ond)
            c_t = terim_yaz(c_val, ond)
            satirlar.append(f"Yerine koyma: Tur = {yol_t} ÷ {c_t}")
            satirlar.append(f"{yol_t} ÷ {c_t} = {tur}")
            satirlar.append(f"Cevap: {tur} tur")
        cevap, birim = str(tur), "tur"

    elif kind == "sozel_dilim_pizza":
        r = kesir_oku(degerler["r"])
        n = int(degerler["dilim_sayisi"])
        sec = int(degerler["secilen"])
        r2 = r * r
        oran = Fraction(sec, n)
        k = oran * r2
        r_s, r2_s, k_s = sayi_yaz(r, ond), sayi_yaz(r2, ond), sayi_yaz(k, ond)
        istenen_metin = "1 dilimin alanı" if sec == 1 else f"{sec} dilimin toplam alanı"
        if sec == 1:
            satirlar = [
                f"Verilenler: r = {r_s} {b}, eş dilim sayısı = {n}, {pi_ver}",
                f"İstenen: {istenen_metin}",
                f"Formül: Alan = (π · r²) ÷ {n}",
                f"Yerine koyma: Alan = ({pi_sem} · {terim_yaz(r, ond)}²) ÷ {n}",
                f"{terim_yaz(r, ond)}² = {r2_s}",
                f"{terim_yaz(r2, ond)} ÷ {n} = {k_s}",
            ]
        else:
            satirlar = [
                f"Verilenler: r = {r_s} {b}, eş dilim sayısı = {n}, seçilen dilim = {sec}, {pi_ver}",
                f"İstenen: {istenen_metin}",
                f"Formül: Alan = ({sec} / {n}) · π · r²",
                f"Yerine koyma: Alan = ({sec} / {n}) · {pi_sem} · {terim_yaz(r, ond)}²",
            ]
            if math.gcd(sec, n) > 1:
                satirlar.append(f"{sec} / {n} = {sayi_yaz(oran, False)}")
            satirlar.append(f"{terim_yaz(r, ond)}² = {r2_s}")
            satirlar.append(f"{terim_yaz(oran, False)} · {terim_yaz(r2, ond)} = {k_s}")
        carp_sat, sonuc_s = _pi_carp_satiri(k, pi, ond, once_pi=False)
        satirlar.append(carp_sat)
        satirlar.append(f"Cevap: {sonuc_s} {b}²")
        cevap, birim = sonuc_s, f"{b}²"

    elif kind == "sozel_cit":
        verilen = degerler["verilen"]
        r = kesir_oku(degerler["r"])
        sira = int(degerler["sira"])
        d = 2 * r
        r_s, d_s = sayi_yaz(r, ond), sayi_yaz(d, ond)
        if verilen == "r":
            ver_boyut = f"r = {r_s} {b}"
            formul_c = "Ç = 2 · π · r"
            yer_c = f"Ç = 2 · {pi_sem} · {r_s}"
        else:
            ver_boyut = f"d = {d_s} {b}"
            formul_c = "Ç = π · d"
            yer_c = f"Ç = {pi_sem} · {d_s}"

        if sira == 1:
            satirlar = [
                f"Verilenler: {ver_boyut}, sıra sayısı = 1, {pi_ver}",
                "İstenen: gereken çit uzunluğu",
                f"Formül: {formul_c}",
                f"Yerine koyma: {yer_c}",
            ]
            if verilen == "r":
                satirlar.append(f"2 · {r_s} = {d_s}")
            carp_sat, sonuc_s = _pi_carp_satiri(d, pi, ond, once_pi=True)
            satirlar.append(carp_sat)
        else:
            satirlar = [
                f"Verilenler: {ver_boyut}, sıra sayısı = {sira}, {pi_ver}",
                "İstenen: gereken toplam çit uzunluğu",
                f"Formül: {formul_c} ve Uzunluk = Ç · sıra",
                f"Yerine koyma: {yer_c}",
            ]
            if verilen == "r":
                satirlar.append(f"2 · {r_s} = {d_s}")
            if pi is None:
                k = d * sira
                k_s = sayi_yaz(k, ond)
                sonuc_s = pi_ifade_yaz(k, Fraction(0), ond)
                satirlar.append(f"{d_s} · {sira} = {k_s}")
                satirlar.append(f"{terim_yaz(k, ond)} · π = {sonuc_s}")
            else:
                carp_sat, _ = _pi_carp_satiri(d, pi, ond, once_pi=True)
                c_val = d * pi_val
                toplam = c_val * sira
                sonuc_s = sayi_yaz(toplam, ond)
                satirlar.append(carp_sat)
                satirlar.append(f"{terim_yaz(c_val, ond)} · {sira} = {sonuc_s}")
        satirlar.append(f"Cevap: {sonuc_s} {b}")
        cevap, birim = sonuc_s, b

    elif kind == "sozel_saat":
        r = kesir_oku(degerler["r"])
        dakika = int(degerler["dakika"])
        oran = Fraction(dakika, 60)
        d = 2 * r
        k = oran * d
        r_s, d_s, k_s = sayi_yaz(r, ond), sayi_yaz(d, ond), sayi_yaz(k, ond)
        oran_s = sayi_yaz(oran, False)
        oran_t = terim_yaz(oran, False)
        satirlar = [
            f"Verilenler: r = {r_s} {b}, süre = {dakika} dakika, {pi_ver}",
            "İstenen: yelkovanın ucunun aldığı yol",
            "Formül: Yol = (süre / 60) · 2 · π · r",
            f"Yerine koyma: Yol = ({dakika} / 60) · 2 · {pi_sem} · {r_s}",
            f"{dakika} / 60 = {oran_s}",
            f"2 · {r_s} = {d_s}",
            f"{oran_t} · {terim_yaz(d, ond)} = {k_s}",
        ]
        carp_sat, sonuc_s = _pi_carp_satiri(k, pi, ond, once_pi=False)
        satirlar.append(carp_sat)
        satirlar.append(f"Cevap: {sonuc_s} {b}")
        cevap, birim = sonuc_s, b

    elif kind == "sozel_alan_farki":
        R = kesir_oku(degerler["R"])
        r = kesir_oku(degerler["r"])
        R2, r2 = R * R, r * r
        R_s, r_s = sayi_yaz(R, ond), sayi_yaz(r, ond)
        R2_s, r2_s = sayi_yaz(R2, ond), sayi_yaz(r2, ond)
        satirlar = [
            f"Verilenler: R = {R_s} {b}, r = {r_s} {b}, {pi_ver}",
            "İstenen: iki dairenin alan farkı",
            "Formül: Fark = π · R² − π · r²",
            f"Yerine koyma: Fark = {pi_sem} · {terim_yaz(R, ond)}² − {pi_sem} · {terim_yaz(r, ond)}²",
            f"{terim_yaz(R, ond)}² = {R2_s}",
            f"{terim_yaz(r, ond)}² = {r2_s}",
        ]
        if pi is None:
            fark = R2 - r2
            fark_s = sayi_yaz(fark, ond)
            sonuc_s = pi_ifade_yaz(fark, Fraction(0), ond)
            satirlar.append(f"{R2_s} − {r2_s} = {fark_s}")
            satirlar.append(f"{terim_yaz(fark, ond)} · π = {sonuc_s}")
        else:
            a1 = pi_val * R2
            a2 = pi_val * r2
            fark = a1 - a2
            a1_s, a2_s, sonuc_s = sayi_yaz(a1, ond), sayi_yaz(a2, ond), sayi_yaz(fark, ond)
            satirlar.append(f"{pi_sem} · {terim_yaz(R2, ond)} = {a1_s}")
            satirlar.append(f"{pi_sem} · {terim_yaz(r2, ond)} = {a2_s}")
            satirlar.append(f"{a1_s} − {a2_s} = {sonuc_s}")
        satirlar.append(f"Cevap: {sonuc_s} {b}²")
        cevap, birim = sonuc_s, f"{b}²"

    else:
        raise AssertionError(f"İşlenmeyen tür: {kind}")

    return {
        "cozum": "\n".join(satirlar),
        "answer": cevap,
        "birim": birim,
    }
