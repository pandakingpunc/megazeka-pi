"""Kör test kümesi gercek1 (120 soru) — Claude'un elle yazdığı sorular ve elle hesaplanmış cevaplar.

Sorular üretici şablonlarından bağımsız yazıldı (ders kitabı, LGS tarzı, konuşma dili, kısa sembolik).
Her sorunun elle hesaplanan cevabı (`el`) denetle.beklenen_hesapla ile ikinci kez hesaplanır;
iki yol uyuşmazsa dosya yazılmaz. Çıktı: data/gercek1.jsonl (+ sha256).

Kullanım: python -X utf8 scripts/gercek1_olustur.py
"""
from __future__ import annotations

import hashlib
import json
import sys
from fractions import Fraction
from pathlib import Path

KOK = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(KOK))

from megazeka_pi.coz import pi_ifade_yaz  # noqa: E402
from megazeka_pi.denetle import beklenen_hesapla  # noqa: E402
from megazeka_pi.uret import anahtar_yap  # noqa: E402

N = None  # π verilmemiş

# (soru, kind, pi, degerler, elle hesaplanan cevap)  — cevap: "147", "36π", "6π + 24", "20 tur"
S = [
    # --- cap_yaricap
    ("Çapı 18 cm olan bir dairenin yarıçapı kaç cm'dir?", "cap_yaricap", N, {"verilen": "d", "deger": "18", "birim": "cm"}, "9"),
    ("Yarıçapı 12,5 m olan çemberin çapı kaç metredir?", "cap_yaricap", N, {"verilen": "r", "deger": "12,5", "birim": "m"}, "25"),
    ("hocam yarıçap 9 cm ise çap kaç olur", "cap_yaricap", N, {"verilen": "r", "deger": "9", "birim": "cm"}, "18"),
    ("Bir bisiklet tekerleğinin çapı 64 cm'dir. Tekerleğin yarıçapı kaç cm'dir?", "cap_yaricap", N, {"verilen": "d", "deger": "64", "birim": "cm"}, "32"),
    ("Çemberin yarıçapı 0,8 m olduğuna göre çapı kaç m?", "cap_yaricap", N, {"verilen": "r", "deger": "0,8", "birim": "m"}, "1,6"),
    ("Bir saat kadranının çapı 30 cm ise yarıçapı kaç cm'dir? (π = 3 alınız)", "cap_yaricap", "3", {"verilen": "d", "deger": "30", "birim": "cm"}, "15"),
    ("d = 45 mm ise r = ?", "cap_yaricap", N, {"verilen": "d", "deger": "45", "birim": "mm"}, "22,5"),
    # --- cevre
    ("Yarıçapı 7 cm olan çemberin çevresi kaç cm'dir? (π = 22/7)", "cevre", "22/7", {"verilen": "r", "r": "7", "birim": "cm"}, "44"),
    ("Çapı 20 cm olan bir çemberin çevresi kaç cm'dir? (π'yi 3,14 alınız)", "cevre", "3,14", {"verilen": "d", "r": "10", "birim": "cm"}, "62,8"),
    ("Yarıçapı 15 m olan dairesel koşu pistinin çevresi kaç metredir? π = 3 alınız.", "cevre", "3", {"verilen": "r", "r": "15", "birim": "m"}, "90"),
    ("r = 4,5 cm olan çemberin çevre uzunluğu nedir?", "cevre", N, {"verilen": "r", "r": "4,5", "birim": "cm"}, "9π"),
    ("Çapı 1,2 m olan yuvarlak masanın kenar uzunluğu kaç metredir? (π ≈ 3,14)", "cevre", "3,14", {"verilen": "d", "r": "0,6", "birim": "m"}, "3,768"),
    ("yarıçapı 11 cm olan çemberin çevresini bulur musun pi 3 al", "cevre", "3", {"verilen": "r", "r": "11", "birim": "cm"}, "66"),
    ("Çapı 50 cm olan bir tepsinin çevresi kaç cm'dir? Cevabı π cinsinden yazınız.", "cevre", N, {"verilen": "d", "r": "25", "birim": "cm"}, "50π"),
    # --- alan
    ("Yarıçapı 7 cm olan dairenin alanı kaç cm²'dir? (π = 3)", "alan", "3", {"verilen": "r", "r": "7", "birim": "cm"}, "147"),
    ("Yarıçapı 10 m olan dairesel bir çim alanın alanı kaç m²'dir? (π = 3,14)", "alan", "3,14", {"verilen": "r", "r": "10", "birim": "m"}, "314"),
    ("Çapı 14 cm olan dairenin alanını π = 22/7 alarak bulunuz.", "alan", "22/7", {"verilen": "d", "r": "7", "birim": "cm"}, "154"),
    ("r = 6 cm olan dairenin alanı?", "alan", N, {"verilen": "r", "r": "6", "birim": "cm"}, "36π"),
    ("Çapı 9 m olan dairesel havuzun taban alanı kaç m²'dir? π'yi 3 alınız.", "alan", "3", {"verilen": "d", "r": "4,5", "birim": "m"}, "60,75"),
    ("Yarıçapı 2,5 cm olan bir madeni paranın bir yüzünün alanı kaç cm²'dir? (π = 3,14)", "alan", "3,14", {"verilen": "r", "r": "2,5", "birim": "cm"}, "19,625"),
    ("yarıçapı 13 m olan dairenin alanı nedir π cinsinden", "alan", N, {"verilen": "r", "r": "13", "birim": "m"}, "169π"),
    # --- ters_cevre
    ("Çevresi 48 cm olan çemberin yarıçapı kaç cm'dir? (π = 3)", "ters_cevre", "3", {"r": "8", "istenen": "r", "birim": "cm"}, "8"),
    ("Çevresi 31,4 m olan çemberin çapı kaç m'dir? (π = 3,14)", "ters_cevre", "3,14", {"r": "5", "istenen": "d", "birim": "m"}, "10"),
    ("Çevresi 88 cm olan bir çemberin yarıçapı kaç cm'dir? (π = 22/7 alınız)", "ters_cevre", "22/7", {"r": "14", "istenen": "r", "birim": "cm"}, "14"),
    ("Çevre uzunluğu 18π cm olan çemberin yarıçapı kaç cm'dir?", "ters_cevre", N, {"r": "9", "istenen": "r", "birim": "cm"}, "9"),
    ("Bir bisiklet tekerleğinin çevresi 180 cm'dir. π = 3 alınırsa tekerleğin çapı kaç cm'dir?", "ters_cevre", "3", {"r": "30", "istenen": "d", "birim": "cm"}, "60"),
    ("Çevresi 56,52 m olan dairesel bahçenin yarıçapı kaç metredir? (π = 3,14)", "ters_cevre", "3,14", {"r": "9", "istenen": "r", "birim": "m"}, "9"),
    ("çevresi 40π m olan çemberin çapı?", "ters_cevre", N, {"r": "20", "istenen": "d", "birim": "m"}, "40"),
    # --- ters_alan
    ("Alanı 108 cm² olan dairenin yarıçapı kaç cm'dir? (π = 3)", "ters_alan", "3", {"r": "6", "istenen": "r", "birim": "cm"}, "6"),
    ("Alanı 78,5 m² olan dairenin yarıçapı kaç m'dir? (π = 3,14)", "ters_alan", "3,14", {"r": "5", "istenen": "r", "birim": "m"}, "5"),
    ("Alanı 64π cm² olan dairenin çapı kaç cm'dir?", "ters_alan", N, {"r": "8", "istenen": "d", "birim": "cm"}, "16"),
    ("Alanı 616 cm² olan dairenin yarıçapı kaç cm'dir? π = 22/7 alınız.", "ters_alan", "22/7", {"r": "14", "istenen": "r", "birim": "cm"}, "14"),
    ("Dairesel bir halının alanı 27 m²'dir. π = 3 alındığında halının yarıçapı kaç m'dir?", "ters_alan", "3", {"r": "3", "istenen": "r", "birim": "m"}, "3"),
    ("Alanı 1256 cm² olan yuvarlak masanın çapı kaç cm'dir? (π ≈ 3,14)", "ters_alan", "3,14", {"r": "20", "istenen": "d", "birim": "cm"}, "40"),
    ("alanı 2,25π m² olan dairenin yarıçapı ne kadar", "ters_alan", N, {"r": "1,5", "istenen": "r", "birim": "m"}, "1,5"),
    # --- dilim_alani
    ("Yarıçapı 6 cm ve merkez açısı 60° olan daire diliminin alanı kaç cm²'dir? (π = 3)", "dilim_alani", "3", {"r": "6", "aci": 60, "birim": "cm"}, "18"),
    ("Yarıçapı 10 cm olan bir dairede 72°'lik merkez açılı dilimin alanı kaç cm²'dir? (π = 3,14)", "dilim_alani", "3,14", {"r": "10", "aci": 72, "birim": "cm"}, "62,8"),
    ("Merkez açısı 90°, yarıçapı 8 m olan daire diliminin alanını π cinsinden bulunuz.", "dilim_alani", N, {"r": "8", "aci": 90, "birim": "m"}, "16π"),
    ("Yarıçapı 14 cm olan dairenin 45°'lik diliminin alanı kaç cm²? π = 22/7", "dilim_alani", "22/7", {"r": "14", "aci": 45, "birim": "cm"}, "77"),
    ("Merkez açısının ölçüsü 120° olan ve yarıçapı 9 cm olan daire diliminin alanı kaç cm²'dir? π yerine 3 kullanınız.", "dilim_alani", "3", {"r": "9", "aci": 120, "birim": "cm"}, "81"),
    ("r = 12 m, α = 150° olan dilimin alanı? π = 3,14", "dilim_alani", "3,14", {"r": "12", "aci": 150, "birim": "m"}, "188,4"),
    ("Yarıçapı 5 cm olan daireden 36°'lik bir dilim kesiliyor. Dilimin alanı kaç cm²'dir?", "dilim_alani", N, {"r": "5", "aci": 36, "birim": "cm"}, "2,5π"),
    # --- yay_uzunlugu
    ("Yarıçapı 12 cm olan çemberde 60°'lik merkez açının gördüğü yayın uzunluğu kaç cm'dir? (π = 3)", "yay_uzunlugu", "3", {"r": "12", "aci": 60, "birim": "cm"}, "12"),
    ("Yarıçapı 10 m olan çemberde 90°'lik yayın uzunluğu kaç metredir? (π = 3,14)", "yay_uzunlugu", "3,14", {"r": "10", "aci": 90, "birim": "m"}, "15,7"),
    ("Yarıçapı 21 cm olan çemberde merkez açısı 120° olan yayın uzunluğunu bulunuz. (π = 22/7)", "yay_uzunlugu", "22/7", {"r": "21", "aci": 120, "birim": "cm"}, "44"),
    ("Merkez açısı 40° ve yarıçapı 18 cm olan yayın uzunluğu kaç cm'dir? Sonucu π cinsinden yazın.", "yay_uzunlugu", N, {"r": "18", "aci": 40, "birim": "cm"}, "4π"),
    ("r = 15 cm, merkez açı 270° ise yay uzunluğu? π=3", "yay_uzunlugu", "3", {"r": "15", "aci": 270, "birim": "cm"}, "67,5"),
    ("Yarıçapı 4 m olan dairesel bir pistte 135°'lik yay boyunca koşan Ali kaç metre koşmuş olur? (π = 3,14)", "yay_uzunlugu", "3,14", {"r": "4", "aci": 135, "birim": "m"}, "9,42"),
    ("180 derecelik yay, yarıçap 7 cm, uzunluk ne? pi cinsinden", "yay_uzunlugu", N, {"r": "7", "aci": 180, "birim": "cm"}, "7π"),
    # --- dilim_cevresi
    ("Yarıçapı 6 cm, merkez açısı 90° olan daire diliminin çevresi kaç cm'dir? (π = 3)", "dilim_cevresi", "3", {"r": "6", "aci": 90, "birim": "cm"}, "21"),
    ("Yarıçapı 10 cm olan bir pizzadan 72°'lik bir dilim kesiliyor. Bu dilimin çevresi kaç cm'dir? (π = 3,14)", "dilim_cevresi", "3,14", {"r": "10", "aci": 72, "birim": "cm"}, "32,56"),
    ("Merkez açısı 60° ve yarıçapı 21 m olan daire diliminin çevre uzunluğu kaç m'dir? π = 22/7", "dilim_cevresi", "22/7", {"r": "21", "aci": 60, "birim": "m"}, "64"),
    ("Yarıçapı 9 cm ve merkez açısı 120° olan dilimin çevresi kaç cm'dir? π cinsinden yazınız.", "dilim_cevresi", N, {"r": "9", "aci": 120, "birim": "cm"}, "6π + 18"),
    ("r = 8 cm, α = 45°, dilimin çevresi? (π = 3)", "dilim_cevresi", "3", {"r": "8", "aci": 45, "birim": "cm"}, "22"),
    ("Yarıçapı 20 m olan daire biçimindeki parktan 36°'lik dilim şeklinde bir bölüm ayrılıp etrafı çitle çevrilecek. Kaç metre çit gerekir? (π = 3,14)", "dilim_cevresi", "3,14", {"r": "20", "aci": 36, "birim": "m"}, "52,56"),
    ("Merkez açısı 240°, yarıçapı 3 cm olan dilimin çevresi kaç cm? π'yi 3 al", "dilim_cevresi", "3", {"r": "3", "aci": 240, "birim": "cm"}, "18"),
    # --- halka_alani
    ("Dış yarıçapı 10 cm, iç yarıçapı 6 cm olan halkanın alanı kaç cm²'dir? (π = 3)", "halka_alani", "3", {"R": "10", "r": "6", "birim": "cm"}, "192"),
    ("İç yarıçapı 4 m, dış yarıçapı 5 m olan halka şeklindeki yolun alanı kaç m²'dir? (π = 3,14)", "halka_alani", "3,14", {"R": "5", "r": "4", "birim": "m"}, "28,26"),
    ("Dış çapı 28 cm, iç çapı 14 cm olan bir halkanın alanını π = 22/7 alarak bulunuz.", "halka_alani", "22/7", {"R": "14", "r": "7", "birim": "cm"}, "462"),
    ("R = 9 cm ve r = 3 cm olan iç içe iki daire arasında kalan halkanın alanı π cinsinden kaç cm²'dir?", "halka_alani", N, {"R": "9", "r": "3", "birim": "cm"}, "72π"),
    ("Yarıçapı 12 m olan dairesel havuzun etrafına 2 m genişliğinde yürüyüş yolu yapılacaktır. Yolun alanı kaç m²'dir? (π = 3)", "halka_alani", "3", {"R": "14", "r": "12", "birim": "m"}, "156"),
    ("Bir CD'nin dış yarıçapı 6 cm, ortadaki deliğin yarıçapı 1 cm'dir. CD'nin bir yüzünün alanı kaç cm²'dir? (π = 3,14)", "halka_alani", "3,14", {"R": "6", "r": "1", "birim": "cm"}, "109,9"),
    ("dış r 7,5 m iç r 2,5 m halka alanı kaç m² olur π yi 3 al", "halka_alani", "3", {"R": "7,5", "r": "2,5", "birim": "m"}, "150"),
    # --- yarim_ceyrek_alan
    ("Yarıçapı 8 cm olan yarım dairenin alanı kaç cm²'dir? (π = 3)", "yarim_ceyrek_alan", "3", {"r": "8", "parca": "yarim", "birim": "cm"}, "96"),
    ("Yarıçapı 10 m olan çeyrek dairenin alanı kaç m²'dir? (π = 3,14)", "yarim_ceyrek_alan", "3,14", {"r": "10", "parca": "ceyrek", "birim": "m"}, "78,5"),
    ("Çapı 28 cm olan yarım dairenin alanı kaç cm²'dir? (π = 22/7)", "yarim_ceyrek_alan", "22/7", {"r": "14", "parca": "yarim", "birim": "cm"}, "308"),
    ("Yarıçapı 6 cm olan çeyrek dairenin alanı π cinsinden kaç cm²'dir?", "yarim_ceyrek_alan", N, {"r": "6", "parca": "ceyrek", "birim": "cm"}, "9π"),
    ("Bir odanın köşesine yarıçapı 2 m olan çeyrek daire şeklinde halı serilmiştir. Halının alanı kaç m²'dir? π = 3 alınız.", "yarim_ceyrek_alan", "3", {"r": "2", "parca": "ceyrek", "birim": "m"}, "3"),
    ("Yarıçapı 5 cm olan yarım daire biçimindeki kartonun alanı kaç cm²? π=3,14", "yarim_ceyrek_alan", "3,14", {"r": "5", "parca": "yarim", "birim": "cm"}, "39,25"),
    ("çapı 12 m olan yarım dairenin alanı", "yarim_ceyrek_alan", N, {"r": "6", "parca": "yarim", "birim": "m"}, "18π"),
    # --- yarim_ceyrek_cevre
    ("Yarıçapı 10 cm olan yarım dairenin çevresi kaç cm'dir? (π = 3)", "yarim_ceyrek_cevre", "3", {"r": "10", "parca": "yarim", "birim": "cm"}, "50"),
    ("Yarıçapı 4 m olan çeyrek dairenin çevresi kaç m'dir? (π = 3,14)", "yarim_ceyrek_cevre", "3,14", {"r": "4", "parca": "ceyrek", "birim": "m"}, "14,28"),
    ("Çapı 14 cm olan yarım dairenin çevresi kaç cm'dir? π = 22/7", "yarim_ceyrek_cevre", "22/7", {"r": "7", "parca": "yarim", "birim": "cm"}, "36"),
    ("Yarıçapı 12 cm olan çeyrek dairenin çevresini π cinsinden yazınız.", "yarim_ceyrek_cevre", N, {"r": "12", "parca": "ceyrek", "birim": "cm"}, "6π + 24"),
    ("Yarım daire şeklindeki bir bahçenin çapı 30 m'dir. Bahçenin etrafı tek sıra telle çevrilecekse kaç m tel gerekir? (π = 3)", "yarim_ceyrek_cevre", "3", {"r": "15", "parca": "yarim", "birim": "m"}, "75"),
    ("Yarıçapı 2,5 cm olan yarım dairenin çevresi? π = 3,14", "yarim_ceyrek_cevre", "3,14", {"r": "2,5", "parca": "yarim", "birim": "cm"}, "12,85"),
    ("çeyrek daire r=20 cm çevresi kaç π 3 alınsın", "yarim_ceyrek_cevre", "3", {"r": "20", "parca": "ceyrek", "birim": "cm"}, "70"),
    # --- sozel_tekerlek_yol
    ("Yarıçapı 30 cm olan bir bisiklet tekerleği 50 tur attığında kaç cm yol alır? (π = 3)", "sozel_tekerlek_yol", "3", {"verilen": "r", "r": "30", "tur": 50, "birim": "cm"}, "9000"),
    ("Yarıçapı 35 cm olan bir araba tekerleği 100 tur dönerse araba kaç cm yol gider? (π = 22/7)", "sozel_tekerlek_yol", "22/7", {"verilen": "r", "r": "35", "tur": 100, "birim": "cm"}, "22000"),
    ("Çapı 60 cm olan bir tekerlek 20 tam tur atıyor. Tekerlek kaç cm yol almıştır? (π = 3,14)", "sozel_tekerlek_yol", "3,14", {"verilen": "d", "r": "30", "tur": 20, "birim": "cm"}, "3768"),
    ("Yarıçapı 0,5 m olan bir tekerlek 40 tur atarsa kaç metre yol alır? π = 3 alınız.", "sozel_tekerlek_yol", "3", {"verilen": "r", "r": "0,5", "tur": 40, "birim": "m"}, "120"),
    ("Yarıçapı 25 cm olan tekerlek 12 tur atınca aldığı yol π cinsinden kaç cm'dir?", "sozel_tekerlek_yol", N, {"verilen": "r", "r": "25", "tur": 12, "birim": "cm"}, "600π"),
    ("Bir çocuğun oyuncak arabasının tekerleğinin yarıçapı 3 cm'dir. Tekerlek 15 tur döndüğünde araba kaç cm ilerler? π'yi 3,14 al", "sozel_tekerlek_yol", "3,14", {"verilen": "r", "r": "3", "tur": 15, "birim": "cm"}, "282,6"),
    ("tekerleğin çapı 70 cm 10 tur atıyor kaç cm yol alır pi 22/7", "sozel_tekerlek_yol", "22/7", {"verilen": "d", "r": "35", "tur": 10, "birim": "cm"}, "2200"),
    # --- sozel_tekerlek_tur
    ("Yarıçapı 20 cm olan bir tekerlek 2400 cm yol aldığında kaç tur atar? (π = 3)", "sozel_tekerlek_tur", "3", {"r": "20", "tur": 20, "yol": "2400", "birim": "cm"}, "20 tur"),
    ("Yarıçapı 35 cm olan tekerlek 4400 cm yolu kaç turda alır? (π = 22/7)", "sozel_tekerlek_tur", "22/7", {"r": "35", "tur": 20, "yol": "4400", "birim": "cm"}, "20 tur"),
    ("Yarıçapı 50 cm olan bir tekerlek 6280 cm yol gittiğinde kaç tam tur atmış olur? (π = 3,14)", "sozel_tekerlek_tur", "3,14", {"r": "50", "tur": 20, "yol": "6280", "birim": "cm"}, "20 tur"),
    ("Çapı 40 cm olan bisiklet tekerleği 3600 cm yolda kaç tur döner? π = 3 alınız.", "sozel_tekerlek_tur", "3", {"r": "20", "tur": 30, "yol": "3600", "birim": "cm"}, "30 tur"),
    ("Yarıçapı 10 m olan dairesel pistte 1884 m koşan bir atlet kaç tur atmıştır? (π = 3,14)", "sozel_tekerlek_tur", "3,14", {"r": "10", "tur": 30, "yol": "1884", "birim": "m"}, "30 tur"),
    ("Yarıçapı 7 cm olan bir makaranın etrafına sarılmış 880 cm ip tamamen açıldığında makara kaç tur döner? (π = 22/7)", "sozel_tekerlek_tur", "22/7", {"r": "7", "tur": 20, "yol": "880", "birim": "cm"}, "20 tur"),
    ("Yarıçapı 15 m olan dairesel parkın çevresinde 900 m yürüyen Ayşe parkın etrafında kaç tur atmıştır? π = 3", "sozel_tekerlek_tur", "3", {"r": "15", "tur": 10, "yol": "900", "birim": "m"}, "10 tur"),
    # --- sozel_dilim_pizza
    ("Yarıçapı 20 cm olan bir pizza 8 eş dilime bölünmüştür. 3 dilimin toplam alanı kaç cm²'dir? (π = 3)", "sozel_dilim_pizza", "3", {"r": "20", "dilim_sayisi": 8, "secilen": 3, "birim": "cm"}, "450"),
    ("Yarıçapı 14 cm olan bir pasta 4 eş parçaya ayrılıyor. Bir parçanın alanı kaç cm²'dir? (π = 22/7)", "sozel_dilim_pizza", "22/7", {"r": "14", "dilim_sayisi": 4, "secilen": 1, "birim": "cm"}, "154"),
    ("Yarıçapı 10 cm olan pizzanın 5 eş diliminden 2'si yenmiştir. Yenen kısmın alanı kaç cm²'dir? (π = 3,14)", "sozel_dilim_pizza", "3,14", {"r": "10", "dilim_sayisi": 5, "secilen": 2, "birim": "cm"}, "125,6"),
    ("Yarıçapı 12 cm olan bir turta 6 eş dilime kesiliyor. 5 dilimin alanı π cinsinden kaç cm²'dir?", "sozel_dilim_pizza", N, {"r": "12", "dilim_sayisi": 6, "secilen": 5, "birim": "cm"}, "120π"),
    ("Çapı 30 cm olan pizza 10 eş dilime bölündü. Mehmet 4 dilim yedi. Mehmet'in yediği kısım kaç cm²? π = 3", "sozel_dilim_pizza", "3", {"r": "15", "dilim_sayisi": 10, "secilen": 4, "birim": "cm"}, "270"),
    ("Yarıçapı 8 cm olan bir pastanın 4 eş diliminden 3'ü kaldı. Kalan kısmın alanı kaç cm²? π=3,14", "sozel_dilim_pizza", "3,14", {"r": "8", "dilim_sayisi": 4, "secilen": 3, "birim": "cm"}, "150,72"),
    ("12 eş dilimli pizzanın yarıçapı 18 cm, 1 dilimin alanı kaç cm² (π 3 al)", "sozel_dilim_pizza", "3", {"r": "18", "dilim_sayisi": 12, "secilen": 1, "birim": "cm"}, "81"),
    # --- sozel_cit
    ("Yarıçapı 15 m olan dairesel bir bahçenin etrafı 3 sıra tel ile çevrilecektir. Kaç m tel gerekir? (π = 3)", "sozel_cit", "3", {"verilen": "r", "r": "15", "sira": 3, "birim": "m"}, "270"),
    ("Çapı 14 m olan dairesel bir havuzun etrafına 2 sıra şerit çekilecek. Kaç m şerit gerekir? (π = 22/7)", "sozel_cit", "22/7", {"verilen": "d", "r": "7", "sira": 2, "birim": "m"}, "88"),
    ("Yarıçapı 10 m olan dairesel tarlanın çevresi 4 sıra tel örgüyle çevrilecek. Gereken tel kaç metredir? (π = 3,14)", "sozel_cit", "3,14", {"verilen": "r", "r": "10", "sira": 4, "birim": "m"}, "251,2"),
    ("Yarıçapı 25 m olan dairesel bir alanın çevresine tek sıra çit yapılacaktır. Gereken çit uzunluğunu π cinsinden bulunuz.", "sozel_cit", N, {"verilen": "r", "r": "25", "sira": 1, "birim": "m"}, "50π"),
    ("Yarıçapı 6 m olan yuvarlak bir çiçek tarhının çevresine 5 sıra taş dizilecek. Taş sıralarının toplam uzunluğu kaç metredir? π = 3 alınız.", "sozel_cit", "3", {"verilen": "r", "r": "6", "sira": 5, "birim": "m"}, "180"),
    ("Çapı 8 m olan dairesel bahçeyi 3 sıra telle çevirmek için kaç m tel lazım, pi 3,14", "sozel_cit", "3,14", {"verilen": "d", "r": "4", "sira": 3, "birim": "m"}, "75,36"),
    ("r 12 m olan dairesel arazi 2 sıra tel π=3 kaç m tel", "sozel_cit", "3", {"verilen": "r", "r": "12", "sira": 2, "birim": "m"}, "144"),
    # --- sozel_saat
    ("Yelkovanı 10 cm uzunluğunda olan bir saatte yelkovanın ucu 15 dakikada kaç cm yol alır? (π = 3)", "sozel_saat", "3", {"r": "10", "dakika": 15, "birim": "cm"}, "15"),
    ("Bir duvar saatinin yelkovanı 14 cm'dir. Yelkovanın ucu 30 dakikada kaç cm yol alır? (π = 22/7)", "sozel_saat", "22/7", {"r": "14", "dakika": 30, "birim": "cm"}, "44"),
    ("Yelkovan uzunluğu 20 cm olan saatte yelkovanın ucu 45 dakikada kaç cm hareket eder? (π = 3,14)", "sozel_saat", "3,14", {"r": "20", "dakika": 45, "birim": "cm"}, "94,2"),
    ("Yelkovanı 12 cm olan saatte, yelkovanın ucunun 20 dakikada aldığı yol π cinsinden kaç cm'dir?", "sozel_saat", N, {"r": "12", "dakika": 20, "birim": "cm"}, "8π"),
    ("Saat 3.00'ten 3.40'a kadar uzunluğu 9 cm olan yelkovanın ucu kaç cm yol alır? (π = 3)", "sozel_saat", "3", {"r": "9", "dakika": 40, "birim": "cm"}, "36"),
    ("yelkovan 5 cm 60 dakikada ucu kaç cm gider pi 3,14", "sozel_saat", "3,14", {"r": "5", "dakika": 60, "birim": "cm"}, "31,4"),
    ("Bir kule saatinin yelkovanı 1,5 m'dir. Yelkovanın ucu 10 dakikada kaç metre yol alır? π = 3 alınız.", "sozel_saat", "3", {"r": "1,5", "dakika": 10, "birim": "m"}, "1,5"),
    ("Yelkovanı 6 cm olan bir kol saatinde yelkovanın ucu 50 dakikada kaç cm yol alır?", "sozel_saat", N, {"r": "6", "dakika": 50, "birim": "cm"}, "10π"),
    # --- sozel_alan_farki
    ("Yarıçapları 10 cm ve 8 cm olan iki dairenin alanları farkı kaç cm²'dir? (π = 3)", "sozel_alan_farki", "3", {"R": "10", "r": "8", "birim": "cm"}, "108"),
    ("Yarıçapı 7 cm olan daire ile yarıçapı 14 cm olan daire arasındaki alan farkı kaç cm²'dir? (π = 22/7)", "sozel_alan_farki", "22/7", {"R": "14", "r": "7", "birim": "cm"}, "462"),
    ("Büyük pizzanın yarıçapı 20 cm, küçük pizzanın yarıçapı 15 cm'dir. Büyük pizza küçükten kaç cm² daha büyüktür? (π = 3,14)", "sozel_alan_farki", "3,14", {"R": "20", "r": "15", "birim": "cm"}, "549,5"),
    ("Yarıçapları 9 m ve 5 m olan iki dairesel havuzun taban alanları arasındaki fark π cinsinden kaç m²'dir?", "sozel_alan_farki", N, {"R": "9", "r": "5", "birim": "m"}, "56π"),
    ("Çapı 24 cm olan tava ile çapı 20 cm olan tavanın taban alanları farkı kaç cm²'dir? π = 3", "sozel_alan_farki", "3", {"R": "12", "r": "10", "birim": "cm"}, "132"),
    ("Yarıçapı 6 cm olan bir daire, yarıçapı 4 cm olan daireden kaç cm² büyüktür? π'yi 3,14 alın.", "sozel_alan_farki", "3,14", {"R": "6", "r": "4", "birim": "cm"}, "62,8"),
    ("r1=11 cm r2=1 cm iki dairenin alan farkı π=3", "sozel_alan_farki", "3", {"R": "11", "r": "1", "birim": "cm"}, "360"),
]


def el_cevap_oku(s: str):
    """Elle yazılan cevabı (a·π + b) çiftine çevirir: '6π + 24', '2,5π', '147', '20 tur'."""
    s = s.replace(" tur", "").strip()
    a, b = Fraction(0), Fraction(0)
    for parca in s.split(" + "):
        parca = parca.strip()
        if parca.endswith("π"):
            k = parca[:-1]
            a += Fraction(k.replace(",", ".")) if k else Fraction(1)
        else:
            b += Fraction(parca.replace(",", "."))
    return a, b


def main() -> None:
    assert len(S) == 120, len(S)
    satirlar, hatalar = [], []
    for i, (soru, kind, pi, deg, el) in enumerate(S, 1):
        deger, birim = beklenen_hesapla(kind, pi, deg)
        if el_cevap_oku(el) != (deger.pi, deger.sabit):
            hatalar.append(f"{i}: el={el} kod={deger}")
            continue
        cevap = pi_ifade_yaz(deger.pi, deger.sabit, ondalik_tercih=(pi != "22/7"))
        satirlar.append({
            "messages": [{"role": "user", "content": soru}],
            "meta": {"id": f"gercek1-{i:03d}", "kind": kind, "pi": pi, "degerler": deg,
                     "answer": cevap, "birim": birim, "anahtar": anahtar_yap(kind, pi, deg)},
        })
    if hatalar:
        raise SystemExit("Elle hesap ile kod uyuşmuyor:\n" + "\n".join(hatalar))
    # Eğitim verisiyle aynı işlem yapısı (kind|pi|sayılar): ders kitabı sayıları ortak olabilir; ayrı raporlanır.
    train = KOK / "data" / "train.jsonl"
    if not train.exists():
        raise SystemExit("Önce data/train.jsonl üretilmeli (megazeka_pi.uret)")
    tr_anahtar = {json.loads(x)["meta"]["anahtar"] for x in train.open(encoding="utf-8")}
    for s in satirlar:
        s["meta"]["train_ortak"] = s["meta"]["anahtar"] in tr_anahtar
    print(f"train ile ortak işlem yapısı: {sum(s['meta']['train_ortak'] for s in satirlar)}/{len(satirlar)}")
    yol = KOK / "data" / "gercek1.jsonl"
    metin = "".join(json.dumps(s, ensure_ascii=False) + "\n" for s in satirlar)
    yol.write_bytes(metin.encode("utf-8"))
    print(f"{yol.name}: {len(satirlar)} soru, sha256={hashlib.sha256(metin.encode('utf-8')).hexdigest()}")


if __name__ == "__main__":
    main()
