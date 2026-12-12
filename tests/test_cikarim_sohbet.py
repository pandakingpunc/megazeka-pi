"""Unsloth'suz çıkarım (megazeka_pi.cikarim) ve sohbet.py için GPU'suz birim testleri."""

from __future__ import annotations

import ast
import contextlib
import json
import sys
import types
from pathlib import Path
from unittest.mock import patch

import pytest

from megazeka_pi import cikarim
import sohbet


def test_cikarim_ve_sohbet_unsloth_icermiyor() -> None:
    """Yayın çıkarım kodları Unsloth'a bağımlı olmamalı."""
    kok = Path(__file__).resolve().parents[1]
    for yol in (kok / "megazeka_pi" / "cikarim.py", kok / "sohbet.py"):
        kaynak = yol.read_text(encoding="utf-8")
        agac = ast.parse(kaynak, filename=str(yol))
        for dugum in ast.walk(agac):
            if isinstance(dugum, ast.Import):
                assert all(alias.name.split(".")[0] != "unsloth" for alias in dugum.names)
            elif isinstance(dugum, ast.ImportFrom) and dugum.module:
                assert dugum.module.split(".")[0] != "unsloth"


def _sahte_moduller(base_model_name: str = "unsloth/Qwen3.5-4B"):
    cagrilar: dict[str, list] = {
        "peft_config": [],
        "tokenizer": [],
        "image_text_model": [],
        "causal_lm": [],
        "peft_model": [],
        "bnb": [],
    }

    sahte_torch = types.ModuleType("torch")
    sahte_torch.bfloat16 = "bf16"
    sahte_torch.inference_mode = contextlib.nullcontext

    class SahteTokenizer:
        pad_token_id = 0
        eos_token_id = 2

        @classmethod
        def from_pretrained(cls, model_id, **kw):
            cagrilar["tokenizer"].append((model_id, kw))
            return cls()

        def apply_chat_template(self, messages, **kw):
            cagrilar.setdefault("chat_template", []).append((messages, kw))
            return f"<user>{messages[0]['content']}<assistant>"

        def __call__(self, texts, **kw):
            cagrilar.setdefault("tokenize", []).append((texts, kw))

            class _Shape:
                shape = (len(texts), 5)

            class _Batch(dict):
                def to(self, device):
                    cagrilar.setdefault("to_device", []).append(device)
                    return self

            return _Batch({"input_ids": _Shape()})

        def batch_decode(self, tokenlar, **kw):
            cagrilar.setdefault("batch_decode", []).append((tokenlar, kw))
            return ["  Verilenler: r = 7 cm, π = 3\nCevap: 147 cm²  "]

    class SahteModel:
        device = "cuda:0"
        eval_cagrildi = False

        def eval(self):
            self.eval_cagrildi = True
            return self

        def generate(self, **kw):
            cagrilar.setdefault("generate", []).append(kw)

            class _Out:
                def __getitem__(self, item):
                    return item

            return _Out()

    class SahteImageText:
        @classmethod
        def from_pretrained(cls, model_id, **kw):
            cagrilar["image_text_model"].append((model_id, kw))
            return SahteModel()

    class SahteCausal:
        @classmethod
        def from_pretrained(cls, model_id, **kw):
            cagrilar["causal_lm"].append((model_id, kw))
            return SahteModel()

    class SahteBnB:
        def __init__(self, **kw):
            self.kw = kw
            cagrilar["bnb"].append(kw)

    sahte_transformers = types.ModuleType("transformers")
    sahte_transformers.AutoTokenizer = SahteTokenizer
    sahte_transformers.AutoModelForImageTextToText = SahteImageText
    sahte_transformers.AutoModelForCausalLM = SahteCausal
    sahte_transformers.BitsAndBytesConfig = SahteBnB

    class SahtePeftConfig:
        def __init__(self, name):
            self.base_model_name_or_path = name

        @classmethod
        def from_pretrained(cls, adapter, revision=None):
            cagrilar["peft_config"].append((adapter, revision))
            return cls(base_model_name)

    class SahtePeftModel:
        @classmethod
        def from_pretrained(cls, base, adapter, revision=None):
            cagrilar["peft_model"].append((adapter, revision))
            return base

    sahte_peft = types.ModuleType("peft")
    sahte_peft.PeftConfig = SahtePeftConfig
    sahte_peft.PeftModel = SahtePeftModel

    moduller = {
        "torch": sahte_torch,
        "transformers": sahte_transformers,
        "peft": sahte_peft,
    }
    return moduller, cagrilar


def test_yukle_varsayilan_hf_v1_ve_4bit_nf4() -> None:
    """Varsayılan yukle() HF deposundan v1.0 etiketini, 4-bit NF4 Qwen3.5 ile yüklemeli."""
    moduller, cagrilar = _sahte_moduller()
    with patch.dict(sys.modules, moduller):
        tok, model = cikarim.yukle()

    assert model.eval_cagrildi
    assert cagrilar["peft_config"] == [("pandakingpunc/megazeka-pi-tr", "v1.0")]
    assert cagrilar["peft_model"] == [("pandakingpunc/megazeka-pi-tr", "v1.0")]
    assert cagrilar["tokenizer"] == [("unsloth/Qwen3.5-4B", {"padding_side": "left"})]
    assert len(cagrilar["image_text_model"]) == 1
    assert cagrilar["causal_lm"] == []
    assert cagrilar["bnb"] == [
        {
            "load_in_4bit": True,
            "bnb_4bit_quant_type": "nf4",
            "bnb_4bit_use_double_quant": True,
            "bnb_4bit_compute_dtype": "bf16",
        }
    ]
    assert tok.pad_token_id == 0


def test_yukle_yerel_klasor_ve_taban_yalniz() -> None:
    """Yerel klasörde sürüm None olmalı; adapter=None ile PEFT yüklenmemeli."""
    moduller, cagrilar = _sahte_moduller()
    with patch.dict(sys.modules, moduller):
        cikarim.yukle("models/v1-q35-4b")
    assert cagrilar["peft_config"] == [("models/v1-q35-4b", None)]
    assert cagrilar["peft_model"] == [("models/v1-q35-4b", None)]

    moduller2, cagrilar2 = _sahte_moduller()
    with patch.dict(sys.modules, moduller2):
        cikarim.yukle(adapter=None)
    assert cagrilar2["peft_config"] == []
    assert cagrilar2["peft_model"] == []
    assert len(cagrilar2["image_text_model"]) == 1


def test_uret_enable_thinking_false_ve_greedy() -> None:
    """uret() enable_thinking=False ve do_sample=False ile çağırmalı."""
    moduller, cagrilar = _sahte_moduller()
    with patch.dict(sys.modules, moduller):
        tok, model = cikarim.yukle()
        yanitlar = cikarim.uret(tok, model, ["r = 7 cm, alan? (π = 3)"], max_new_tokens=200)

    assert yanitlar == ["Verilenler: r = 7 cm, π = 3\nCevap: 147 cm²"]
    assert cagrilar["chat_template"][0][1]["enable_thinking"] is False
    assert cagrilar["chat_template"][0][1]["add_generation_prompt"] is True
    assert cagrilar["generate"][0]["do_sample"] is False
    assert cagrilar["generate"][0]["max_new_tokens"] == 200


def test_sorulari_oku(tmp_path: Path) -> None:
    yol = tmp_path / "mini.jsonl"
    satirlar = [
        {"messages": [{"role": "user", "content": "Soru 1"}], "meta": {"id": "m-1"}},
        {"messages": [{"role": "user", "content": "Soru 2"}], "meta": {"id": "m-2"}},
    ]
    yol.write_text("\n".join(json.dumps(s) for s in satirlar) + "\n", encoding="utf-8")
    assert cikarim.sorulari_oku(yol, limit=1) == [("m-1", "Soru 1")]
    assert cikarim.sorulari_oku(yol, limit=0) == [("m-1", "Soru 1"), ("m-2", "Soru 2")]


def test_sohbet_tek_soru_ve_etkilesimli(capsys) -> None:
    """sohbet.py hem tek komut satırı sorusunu hem de etkileşimli Soru> akışını desteklemeli."""
    with (
        patch.object(sohbet, "yukle", return_value=("tok", "mdl")) as m_yukle,
        patch.object(sohbet, "uret", return_value=["Cevap: 147 cm²"]) as m_uret,
    ):
        sohbet.main(["Yarıçapı 7 cm olan dairenin alanı? (π = 3)"])

    m_yukle.assert_called_once_with("pandakingpunc/megazeka-pi-tr", None)
    m_uret.assert_called_once_with("tok", "mdl", ["Yarıçapı 7 cm olan dairenin alanı? (π = 3)"], 384)
    assert "Cevap: 147 cm²" in capsys.readouterr().out

    girdiler = iter(["r = 6 cm, alan?", "q"])
    with (
        patch.object(sohbet, "yukle", return_value=("tok", "mdl")) as m_yukle2,
        patch.object(sohbet, "uret", return_value=["Cevap: 36π cm²"]) as m_uret2,
        patch("builtins.input", side_effect=lambda _: next(girdiler)),
    ):
        sohbet.main(["--adapter", "models/v1-q35-4b", "--max-new-tokens", "256"])

    m_yukle2.assert_called_once_with("models/v1-q35-4b", None)
    m_uret2.assert_called_once_with("tok", "mdl", ["r = 6 cm, alan?"], 256)
    assert "Cevap: 36π cm²" in capsys.readouterr().out


def test_sohbet_gecersiz_token_sayisi() -> None:
    with pytest.raises(SystemExit):
        sohbet.argumanlari_coz(["--max-new-tokens", "0"])
