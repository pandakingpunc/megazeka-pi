"""Megazeka-Pi v1 ortak ayarları: π oranları, soru türleri, sayı biçimleme kuralları."""

from fractions import Fraction

VARSAYILAN_TOHUM = 42
VARSAYILAN_BOYUTLAR = {
    "train": 20000,
    "val": 500,
    "test": 1000,
}

# π değerlerinin veri kümesindeki hedef oranları (toplam = 1.00)
PI_ORANLARI = {
    "3": 0.45,
    "3,14": 0.35,
    "22/7": 0.05,
    None: 0.15,
}
PI_SECENEKLERI = ("3", "3,14", "22/7", None)

PI_KESIR = {
    "3": Fraction(3),
    "3,14": Fraction(314, 100),
    "22/7": Fraction(22, 7),
    None: None,
}

# Soru türleri ve yüzdelik ağırlıkları (toplam = 100)
TUR_AGIRLIKLARI = {
    "cap_yaricap": 4,
    "cevre": 5,
    "alan": 5,
    "ters_cevre": 5,
    "ters_alan": 5,
    "dilim_alani": 7,
    "yay_uzunlugu": 7,
    "dilim_cevresi": 6,
    "halka_alani": 7,
    "yarim_ceyrek_alan": 6,
    "yarim_ceyrek_cevre": 6,
    "sozel_tekerlek_yol": 7,
    "sozel_tekerlek_tur": 6,
    "sozel_dilim_pizza": 6,
    "sozel_cit": 6,
    "sozel_saat": 6,
    "sozel_alan_farki": 6,
}
TURLER = tuple(TUR_AGIRLIKLARI.keys())

# 360'ı bölen ya da okul matematiğinde sık kullanılan güzel açılar
GUZEL_ACILAR = (30, 45, 60, 72, 90, 120, 135, 150, 180, 210, 240, 270, 300)

# Tek yerde tanımlı sayı biçimleme ve kesinlik kuralı
SAYI_BICIM_KURALI = {
    "ondalik_ayirici": ",",
    "yuvarlama": False,
    "pi_314_maks_ondalik_tam_r": 2,
    "pi_314_maks_ondalik_ondalik_r": 4,
    "kesir_bicimi": "sadelesmis",  # p/q (payda 1 ise tam sayı)
    "aciklama": (
        "Tüm ara işlemler ve son cevaplar fractions.Fraction ile tam hesaplanır; yuvarlama yapılmaz. "
        "Sonuç tam sayıysa tam sayı yazılır. π=3,14 (veya ondalık girdi) ile sonlu ondalık çıkıyorsa "
        "Türkçe virgüllü tam ondalık (örn. 153,86), aksi hâlde sadeleştirilmiş kesir (örn. 44/7) yazılır. "
        "π=22/7 ile tam sayı olmayan sonuçlar sadeleştirilmiş kesir olarak verilir. "
        "π değeri verilmemişse sonuç π cinsinden (örn. 49π, 7π/2, 2π + 12) yazılır."
    ),
}

# Türkçe çıktı başlıkları (doğrulayıcı ve eğitim maske kontrolü için)
CEVAP_ONEKLERI = ("Verilenler:",)
YAPISAL_ONEKLER = (
    "Verilenler:",
    "İstenen:",
    "Formül:",
    "Yerine koyma:",
    "Bilinmeyeni yalnız bırakma:",
    "Cevap:",
)
