"""Megazeka-Pi çıkarım betiği (transformers + peft + bitsandbytes, Unsloth gerekmez).

Qwen3.5-4B taban modeli 4-bit NF4 (bfloat16 hesaplama) olarak yüklenir ve
``enable_thinking=False`` ile deterministik (greedy) yanıt üretilir.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

KOK = Path(__file__).resolve().parent.parent
TABAN = "unsloth/Qwen3.5-4B"
YAYIN_ADAPTORU = "pandakingpunc/megazeka-pi-tr"
VARSAYILAN_SURUM = {YAYIN_ADAPTORU: "v1.0"}
MAKS_YENI_TOKEN = 384


def yukle(
    adapter: str | None = YAYIN_ADAPTORU,
    surum: str | None = None,
    taban: str = TABAN,
    max_seq_length: int | None = None,
):
    """Adaptörün taban modelini 4-bit NF4 (bfloat16) olarak yükler.

    Varsayılan olarak Hugging Face'teki ``pandakingpunc/megazeka-pi-tr`` (``v1.0``)
    adaptörünü yükler. ``adapter`` parametresine yerel bir PEFT klasörü verilebilir;
    ``adapter=None`` (veya boş metin) verilirse yalnız taban model yüklenir.
    """
    del max_seq_length  # transformers çıkarımında sabit bağlam sınırı gerekmez
    import torch
    from transformers import AutoTokenizer

    adapter_yolu = adapter or None
    revision = (surum or VARSAYILAN_SURUM.get(adapter_yolu)) if adapter_yolu else None
    taban_adi = taban
    if adapter_yolu:
        from peft import PeftConfig

        taban_adi = PeftConfig.from_pretrained(adapter_yolu, revision=revision).base_model_name_or_path

    tokenizer = AutoTokenizer.from_pretrained(taban_adi, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    if "qwen3.5" in taban_adi.lower():
        # Qwen3.5 görsel-metin modelidir; adaptör yalnızca metin katmanlarında eğitildi.
        # Eğitimdeki gibi 4-bit NF4 yüklenir, hesaplama bfloat16 yapılır.
        from transformers import AutoModelForImageTextToText, BitsAndBytesConfig

        model = AutoModelForImageTextToText.from_pretrained(
            taban_adi,
            device_map="cuda",
            dtype=torch.bfloat16,
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            ),
        )
    else:
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(
            taban_adi,
            device_map="cuda",
            dtype=torch.bfloat16,
        )

    if adapter_yolu:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_yolu, revision=revision)
    return tokenizer, model.eval()


def uret(tokenizer, model, sorular: list[str], max_new_tokens: int = MAKS_YENI_TOKEN) -> list[str]:
    """Sorular listesi için deterministik (greedy) yanıtlar üretir (enable_thinking=False)."""
    import torch

    metinler = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": soru}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for soru in sorular
    ]
    girdiler = tokenizer(
        metinler,
        return_tensors="pt",
        padding=True,
        add_special_tokens=False,
    ).to(model.device)
    with torch.inference_mode():
        cikti = model.generate(
            **girdiler,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    yeni_tokenlar = cikti[:, girdiler["input_ids"].shape[1] :]
    return [
        metin.strip()
        for metin in tokenizer.batch_decode(yeni_tokenlar, skip_special_tokens=True)
    ]


def sorulari_oku(yol: Path, limit: int = 0) -> list[tuple[str, str]]:
    kayitlar: list[tuple[str, str]] = []
    with yol.open(encoding="utf-8") as dosya:
        for satir_no, satir in enumerate(dosya, start=1):
            if not satir.strip():
                continue
            try:
                kayit = json.loads(satir)
                soru = next(m["content"] for m in kayit["messages"] if m["role"] == "user")
                if not isinstance(soru, str) or not soru.strip():
                    raise ValueError("kullanıcı mesajı boş/geçersiz")
                kayitlar.append((kayit["meta"]["id"], soru))
            except (ValueError, KeyError, TypeError, StopIteration) as hata:
                raise ValueError(f"{yol}:{satir_no}: geçersiz test kaydı") from hata
            if limit and len(kayitlar) >= limit:
                break
    return kayitlar


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Megazeka-Pi JSONL çıkarım betiği.")
    parser.add_argument(
        "--adapter",
        default=YAYIN_ADAPTORU,
        help=f"PEFT adaptör klasörü veya Hugging Face depo adı (varsayılan: {YAYIN_ADAPTORU})",
    )
    parser.add_argument(
        "--surum",
        default=None,
        help="Hugging Face sürüm etiketi (yayın deposu için varsayılan: v1.0)",
    )
    parser.add_argument(
        "--taban-yalniz",
        action="store_true",
        help="Adaptör yüklemeden yalnız taban modeli çalıştır",
    )
    parser.add_argument(
        "--taban",
        default=TABAN,
        help=f"Adaptör yoksa kullanılacak taban model (varsayılan: {TABAN})",
    )
    parser.add_argument("--test", type=Path, default=KOK / "data" / "gercek1.jsonl")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-new-tokens", type=int, default=MAKS_YENI_TOKEN)
    parser.add_argument("--max-seq-length", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--limit", type=int, default=0, help="0 tüm kayıtları işler")
    args = parser.parse_args(argv)

    if args.batch_size <= 0 or args.max_new_tokens <= 0 or args.limit < 0:
        parser.error("batch-size ve max-new-tokens pozitif, limit en az 0 olmalı.")
    if args.test.resolve() == args.out.resolve():
        parser.error("Test ve çıktı yolları farklı olmalı.")

    try:
        kayitlar = sorulari_oku(args.test, args.limit)
    except (OSError, ValueError) as hata:
        parser.error(str(hata))
    if not kayitlar:
        parser.error("Test dosyası boş.")

    adapter = None if args.taban_yalniz else (args.adapter or None)
    tokenizer, model = yukle(
        adapter=adapter,
        surum=args.surum,
        taban=args.taban,
        max_seq_length=args.max_seq_length,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as dosya:
        for bas in range(0, len(kayitlar), args.batch_size):
            grup = kayitlar[bas : bas + args.batch_size]
            tahminler = uret(tokenizer, model, [s for _, s in grup], args.max_new_tokens)
            for (kimlik, _), tahmin in zip(grup, tahminler, strict=True):
                dosya.write(json.dumps({"id": kimlik, "prediction": tahmin}, ensure_ascii=False) + "\n")
            dosya.flush()
            print(f"{bas + len(grup)}/{len(kayitlar)}", flush=True)


if __name__ == "__main__":
    main()
