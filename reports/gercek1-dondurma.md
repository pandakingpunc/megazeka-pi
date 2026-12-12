# gercek1 kör test kümesi — dondurma kaydı

- Tarih: 2026-12-12, yazan: Claude (ana oturum). Sorular üretici şablonlarına bakılmadan elle yazıldı; ders kitabı / LGS tarzı, konuşma dili, kısa sembolik yazım karışık.
- Dosya: `data/gercek1.jsonl`, 120 soru, **sha256 `fd45f59701003e515d1bfee76e8a906bb87b66a1a8ec3ffbf1d94186d829ddbb`**. Üreten: `scripts/gercek1_olustur.py`.
- Cevap anahtarı iki yoldan: her sorunun cevabı elle hesaplandı (`el` alanı) ve `denetle.beklenen_hesapla` ile ayrıca hesaplandı; 120/120 uyuştu, uyuşmazlıkta dosya yazılmıyor.
- π dağılımı: 3 → 41, 3,14 → 32, verilmemiş → 29, 22/7 → 18. 17 türün her birinden 7 soru (yelkovan 8).
- Şablon dışı yanlar: `mm` birimi, 40° ve 50 dakika gibi veri havuzunda olmayan değerler, "3.00'ten 3.40'a" gibi süre anlatımı, havuz etrafına yol (halka), çapla verilen çoğu soru.
- Eğitim verisiyle ortak işlem yapısı (`kind|pi|sayılar`): **64/120** (ders kitabı sayıları, r=7 π=3 alan gibi). Defter sonucu tüm 120 ve 56 "temiz" soru için ayrı verir (`meta.train_ortak`).
- Puanlayıcı denemesi: üreticinin kendi çözümleri tahmin olarak verildiğinde 120/120; ilk denemede `mm` birimi okunamadığı için 119 çıktı, `denetle.py` birim listesine mm/dm/km eklendi.
- Bu küme eğitimde ve model seçiminde kullanılmaz; yalnız taban ve eğitim sonrası ölçümde.
