"""
Batched chat generation with a Hugging Face causal LM (Colab T4, 4-bit) or with a model behind
the OpenRouter API. Both clients have the same `generate`.

torch/transformers are imported lazily so modules that only read generated JSONL do not pay
the import cost.
"""

import os
import time
from pathlib import Path
from typing import Any

import httpx

OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
# Tries per request. A 429, a 5xx or a network error is retried after 2, 4, 8 s; any other HTTP
# error is raised at once.
OPENROUTER_ATTEMPTS = 4
# Only providers that keep no data and do not collect it, as in the Backend's safety check.
OPENROUTER_PROVIDER = {"zdr": True, "data_collection": "deny"}


def dotenv_value(name: str, path: str | Path = ".env") -> str | None:
    """The value of `name` in a KEY=value .env file, or None if the file or key is missing."""
    env = Path(path)
    if not env.exists():
        return None
    for line in env.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.partition("=")
        if sep and key.strip() == name:
            return value.strip().strip("'\"") or None
    return None


class OpenRouterClient:
    """Chat model behind the OpenRouter API, with the same `generate` as HFClient."""

    def __init__(self, model_id: str, timeout: float = 120.0) -> None:
        """
        Args:
            model_id: OpenRouter model id (e.g. "google/gemma-4-26b-a4b-it")
            timeout: Seconds per request

        Raises:
            RuntimeError: If OPENROUTER_API_KEY is neither in the environment nor in .env
        """
        key = os.environ.get("OPENROUTER_API_KEY") or dotenv_value("OPENROUTER_API_KEY")
        if not key:
            raise RuntimeError("OPENROUTER_API_KEY is not set (environment or .env)")
        self.model_id = model_id
        # No redirects: one could carry the text to another host.
        self._http = httpx.Client(
            headers={"Authorization": f"Bearer {key}"}, timeout=timeout, follow_redirects=False
        )

    def generate(
        self,
        batch_messages: list[list[dict[str, str]]],
        *,
        max_new_tokens: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
        seed: int = 0,
    ) -> list[tuple[str, bool]]:
        """
        Generate one reply per conversation, one request each.

        Args: as HFClient.generate; the seed is sent with every request of the batch.

        Returns:
            list of (reply text, truncated) — truncated means the reply stopped at max_new_tokens
        """
        # ponytail: one request at a time (~1 s each); a thread pool if runs grow past a few
        # thousand requests.
        return [
            self._complete(
                {
                    "model": self.model_id,
                    "messages": messages,
                    "max_tokens": max_new_tokens,
                    "temperature": temperature,
                    "top_p": top_p,
                    "repetition_penalty": repetition_penalty,
                    "seed": seed,
                    "reasoning": {"enabled": False},
                    "provider": OPENROUTER_PROVIDER,
                }
            )
            for messages in batch_messages
        ]

    def _complete(self, body: dict[str, Any]) -> tuple[str, bool]:
        """Send one chat completion request, retrying 429s, 5xxs and network errors."""
        attempt = 1
        while True:
            try:
                response = self._http.post(OPENROUTER_URL, json=body)
                response.raise_for_status()
            except httpx.HTTPError as err:
                status = err.response.status_code if isinstance(err, httpx.HTTPStatusError) else 0
                if attempt == OPENROUTER_ATTEMPTS or (400 <= status < 500 and status != 429):
                    raise
            else:
                answer = response.json()
                # OpenRouter can answer 200 with an error from the provider and no choices.
                if "choices" not in answer:
                    raise RuntimeError(f"OpenRouter returned no choices: {answer.get('error')}")
                choice = answer["choices"][0]
                return choice["message"]["content"] or "", choice.get("finish_reason") == "length"
            time.sleep(2**attempt)
            attempt += 1


class HFClient:
    """Chat-model wrapper used for both generation and cross-LLM auditing."""

    def __init__(self, model_id: str, load_in_4bit: bool = True) -> None:
        """
        Load tokenizer and model.

        Args:
            model_id: Hugging Face model id (e.g. "Qwen/Qwen3-8B")
            load_in_4bit: Quantize to 4-bit NF4 with bitsandbytes (needed for 8B on a T4)
        """
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.model_id = model_id
        # Left padding: batched generation appends new tokens on the right.
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        quantization = (
            BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,  # T4 has no bf16
            )
            if load_in_4bit
            else None
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, device_map="auto", dtype=torch.float16, quantization_config=quantization
        )

        eos = self.model.generation_config.eos_token_id
        self.eos_ids = set(eos if isinstance(eos, list) else [eos])

    def generate(
        self,
        batch_messages: list[list[dict[str, str]]],
        *,
        max_new_tokens: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        repetition_penalty: float = 1.0,
        seed: int = 0,
    ) -> list[tuple[str, bool]]:
        """
        Generate one reply per conversation.

        Args:
            batch_messages: One chat (list of role/content messages) per output
            max_new_tokens: Generation length cap
            temperature: Sampling temperature; 0 means greedy decoding
            top_p: Nucleus sampling threshold (ignored when greedy)
            repetition_penalty: Repetition penalty (1.0 = off)
            seed: Seed set right before generating, so a resumed run repeats the same batch

        Returns:
            list of (reply text, truncated) — truncated means max_new_tokens was hit before EOS
        """
        import torch
        from transformers import set_seed

        set_seed(seed)
        prompts = [
            # enable_thinking=False turns off Qwen3's <think> block; Llama's template ignores it.
            self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            for messages in batch_messages
        ]
        # The chat template already contains the BOS token.
        inputs = self.tokenizer(
            prompts, return_tensors="pt", padding=True, add_special_tokens=False
        ).to(self.model.device)

        do_sample = temperature > 0
        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                # Greedy: None also clears the model's default sampling knobs.
                temperature=temperature if do_sample else None,
                top_p=top_p if do_sample else None,
                repetition_penalty=repetition_penalty,
                pad_token_id=self.tokenizer.pad_token_id,
            )

        new_tokens = output[:, inputs["input_ids"].shape[1] :]
        texts = self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        truncated = [not self.eos_ids.intersection(row.tolist()) for row in new_tokens]
        return list(zip(texts, truncated, strict=True))


def make_client(
    provider: str, model_id: str, load_in_4bit: bool = True
) -> HFClient | OpenRouterClient:
    """
    The client of one model.

    Args:
        provider: "openrouter" for the OpenRouter API, "hf" for a local Hugging Face model
        model_id: OpenRouter or Hugging Face model id
        load_in_4bit: Quantize a Hugging Face model to 4-bit (ignored for OpenRouter)
    """
    if provider == "openrouter":
        return OpenRouterClient(model_id)
    return HFClient(model_id, load_in_4bit=load_in_4bit)
