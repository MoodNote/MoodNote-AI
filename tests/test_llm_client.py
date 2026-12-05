from types import SimpleNamespace

import pytest
import torch
from transformers import BatchEncoding

from src.data.synthetic.llm_client import HFClient

MESSAGES = [{"role": "user", "content": "Viết một đoạn nhật ký."}]
EOS = 2


class FakeTokenizer:
    """Encodes every prompt as 3 tokens; decodes a row as its token ids joined by spaces."""

    eos_token = "</s>"
    pad_token_id = 0

    def __init__(self, pad_token: str | None = None) -> None:
        self.pad_token = pad_token
        self.template_kwargs: list[dict] = []
        self.call_kwargs: list[dict] = []

    def apply_chat_template(self, messages, **kwargs):
        self.template_kwargs.append(kwargs)
        return messages[-1]["content"]

    def __call__(self, prompts, **kwargs):
        self.call_kwargs.append(kwargs)
        return BatchEncoding({"input_ids": torch.ones((len(prompts), 3), dtype=torch.long)})

    def batch_decode(self, rows, skip_special_tokens):
        assert skip_special_tokens
        return [" ".join(map(str, row.tolist())) for row in rows]


class FakeCausalLM:
    """Appends `new_tokens` to the prompt ids; records the generate keyword arguments."""

    device = "cpu"

    def __init__(self, new_tokens: list[list[int]], eos_token_id: int | list[int] = EOS) -> None:
        self.generation_config = SimpleNamespace(eos_token_id=eos_token_id)
        self.new_tokens = torch.tensor(new_tokens)
        self.generate_kwargs: dict = {}

    def generate(self, input_ids, **kwargs):
        self.generate_kwargs = kwargs
        return torch.cat([input_ids, self.new_tokens], dim=1)


@pytest.fixture
def load(monkeypatch):
    """
    Patch the transformers names HFClient imports lazily so it builds on the given fakes.
    Returns a function taking (tokenizer, model) and returning the recorded calls.
    """

    def setup(tokenizer: FakeTokenizer, model: FakeCausalLM) -> dict:
        calls = {"seeds": []}

        def tokenizer_from_pretrained(model_id, **kwargs):
            calls["tokenizer"] = (model_id, kwargs)
            return tokenizer

        def model_from_pretrained(model_id, **kwargs):
            calls["model"] = (model_id, kwargs)
            return model

        monkeypatch.setattr(
            "transformers.AutoTokenizer", SimpleNamespace(from_pretrained=tokenizer_from_pretrained)
        )
        monkeypatch.setattr(
            "transformers.AutoModelForCausalLM",
            SimpleNamespace(from_pretrained=model_from_pretrained),
        )
        monkeypatch.setattr("transformers.BitsAndBytesConfig", lambda **kwargs: kwargs)
        monkeypatch.setattr("transformers.set_seed", calls["seeds"].append)
        return calls

    return setup


@pytest.mark.parametrize("load_in_4bit", [True, False])
def test_init_loads_a_left_padded_tokenizer_and_the_model(load, load_in_4bit):
    tokenizer = FakeTokenizer()
    calls = load(tokenizer, FakeCausalLM([[EOS]]))

    client = HFClient("org/model", load_in_4bit=load_in_4bit)

    assert calls["tokenizer"] == ("org/model", {"padding_side": "left"})
    assert tokenizer.pad_token == "</s>"  # no pad token: batched generation pads with EOS
    model_id, kwargs = calls["model"]
    assert (model_id, kwargs["device_map"], kwargs["dtype"]) == ("org/model", "auto", torch.float16)
    nf4 = {
        "load_in_4bit": True,
        "bnb_4bit_quant_type": "nf4",
        "bnb_4bit_compute_dtype": torch.float16,
    }
    assert kwargs["quantization_config"] == (nf4 if load_in_4bit else None)
    assert client.eos_ids == {EOS}


def test_init_keeps_a_pad_token_and_every_eos_id(load):
    load(FakeTokenizer(pad_token="<pad>"), FakeCausalLM([[EOS]], eos_token_id=[EOS, 9]))
    client = HFClient("org/model")
    assert client.tokenizer.pad_token == "<pad>"
    assert client.eos_ids == {EOS, 9}


def test_generate_returns_the_new_tokens_and_whether_they_hit_the_cap(load):
    tokenizer = FakeTokenizer()
    load(tokenizer, FakeCausalLM([[5, EOS, 0], [5, 6, 7]]))

    outputs = HFClient("org/model").generate([MESSAGES, MESSAGES], max_new_tokens=3)

    # Prompt ids are cut off; only the second row ran out of tokens before EOS.
    assert outputs == [(f"5 {EOS} 0", False), ("5 6 7", True)]
    assert (
        tokenizer.template_kwargs
        == [{"tokenize": False, "add_generation_prompt": True, "enable_thinking": False}] * 2
    )
    assert tokenizer.call_kwargs == [
        {"return_tensors": "pt", "padding": True, "add_special_tokens": False}
    ]


@pytest.mark.parametrize(
    ("temperature", "sampling"),
    [
        (0.0, {"do_sample": False, "temperature": None, "top_p": None}),
        (0.8, {"do_sample": True, "temperature": 0.8, "top_p": 0.9}),
    ],
)
def test_generate_is_greedy_at_temperature_zero(load, temperature, sampling):
    model = FakeCausalLM([[EOS]])
    calls = load(FakeTokenizer(), model)

    HFClient("org/model").generate(
        [MESSAGES],
        max_new_tokens=8,
        temperature=temperature,
        top_p=0.9,
        repetition_penalty=1.05,
        seed=7,
    )

    assert model.generate_kwargs == sampling | {
        "max_new_tokens": 8,
        "repetition_penalty": 1.05,
        "pad_token_id": FakeTokenizer.pad_token_id,
    }
    assert calls["seeds"] == [7]
