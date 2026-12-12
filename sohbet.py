"""Megazeka-Pi'ye terminalden tek soru sor veya etkileşimli oturum aç."""

from __future__ import annotations

import argparse

from megazeka_pi.cikarim import MAKS_YENI_TOKEN, YAYIN_ADAPTORU, uret, yukle


def argumanlari_coz(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "soru",
        nargs="?",
        help="Tek bir çember/daire sorusu; verilmezse etkileşimli Soru> döngüsü açılır.",
    )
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
        "--max-new-tokens",
        type=int,
        default=MAKS_YENI_TOKEN,
        help=f"Üretilecek en fazla yeni token sayısı (varsayılan: {MAKS_YENI_TOKEN})",
    )
    args = parser.parse_args(argv)
    if args.max_new_tokens <= 0:
        parser.error("Yeni token sayısı pozitif olmalı.")
    return args


def main(argv: list[str] | None = None) -> None:
    args = argumanlari_coz(argv)
    tokenizer, model = yukle(args.adapter, args.surum)

    if args.soru is not None:
        soru = args.soru.strip()
        if soru:
            (cevap,) = uret(tokenizer, model, [soru], args.max_new_tokens)
            print(cevap)
        return

    print("Çember veya daire sorunuzu yazın. Çıkmak için q yazın.")
    while True:
        try:
            soru = input("\nSoru> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if soru.lower() in {"q", "çık", "cik", "exit"}:
            break
        if soru:
            (cevap,) = uret(tokenizer, model, [soru], args.max_new_tokens)
            print(cevap)


if __name__ == "__main__":
    main()
