"""Modular Transformer LLM Manager supporting local Hugging Face models and external APIs."""

from __future__ import annotations

import logging
import os
import platform
import threading
from typing import Any, Dict, List, Optional

import httpx
import torch
from langchain_core.runnables import RunnableLambda
from transformers import AutoModelForCausalLM, AutoTokenizer

from backend.app.config import get_settings
from backend.app.core.embeddings import detect_compute_device
from backend.app.models.schemas import CandidateModelInfo, ProviderType
from backend.app.utils.security import redact_secret

logger = logging.getLogger(__name__)


class ModelInferenceError(RuntimeError):
    """Raised when the configured LLM cannot be loaded or fails during generation."""


def get_hardware_info() -> Dict[str, Any]:
    """Inspect system CPU, RAM, and PyTorch accelerator availability."""
    ram_bytes = 0
    try:
        ram_bytes = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, ValueError, OSError):
        ram_bytes = 0

    ram_gb = round(ram_bytes / (1024**3), 2) if ram_bytes > 0 else 8.0
    cuda_available = torch.cuda.is_available()
    mps_available = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
    recommended_device = detect_compute_device("auto")

    cuda_vram_gb = None
    if cuda_available:
        try:
            cuda_vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        except Exception:
            cuda_vram_gb = None

    return {
        "os": platform.system(),
        "architecture": platform.machine(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "total_ram_gb": ram_gb,
        "cuda_available": cuda_available,
        "cuda_vram_gb": cuda_vram_gb,
        "mps_available": mps_available,
        "recommended_device": recommended_device,
    }


def get_candidate_models(hardware: Optional[Dict[str, Any]] = None) -> List[CandidateModelInfo]:
    """Return supported Qwen2.5-Coder, DeepSeek-Coder, and Code Llama models with feasibility flags."""
    hw = hardware or get_hardware_info()
    ram_gb = float(hw.get("total_ram_gb") or 8.0)
    cuda_vram = hw.get("cuda_vram_gb") or 0.0
    effective_mem = max(ram_gb, float(cuda_vram))

    catalog = [
        (
            "Qwen/Qwen2.5-Coder-0.5B-Instruct",
            "Qwen2.5-Coder",
            "Qwen2.5-Coder 0.5B Instruct",
            "0.5B",
            2.5,
            "Ultra-lightweight code Transformer ideal for 8GB RAM laptops (CPU/MPS). Fast local inference.",
        ),
        (
            "Qwen/Qwen2.5-Coder-1.5B-Instruct",
            "Qwen2.5-Coder",
            "Qwen2.5-Coder 1.5B Instruct",
            "1.5B",
            4.5,
            "Compact code generation & explanation model with strong accuracy on 8GB+ machines.",
        ),
        (
            "deepseek-ai/deepseek-coder-1.3b-instruct",
            "DeepSeek-Coder",
            "DeepSeek-Coder 1.3B Instruct",
            "1.3B",
            4.0,
            "Lightweight DeepSeek code Transformer suitable for local execution on consumer hardware.",
        ),
        (
            "Qwen/Qwen2.5-Coder-7B-Instruct",
            "Qwen2.5-Coder",
            "Qwen2.5-Coder 7B Instruct",
            "7B",
            15.0,
            "High-capability 7B coding model; recommended via external API or >=16GB GPU/RAM.",
        ),
        (
            "deepseek-ai/deepseek-coder-6.7b-instruct",
            "DeepSeek-Coder",
            "DeepSeek-Coder 6.7B Instruct",
            "6.7B",
            14.5,
            "Full-scale DeepSeek-Coder 6.7B; recommended via external API or >=16GB GPU/RAM.",
        ),
        (
            "codellama/CodeLlama-7b-Instruct-hf",
            "Code Llama",
            "Code Llama 7B Instruct",
            "7B",
            15.0,
            "Meta Code Llama 7B Instruct; recommended via external API or >=16GB GPU/RAM.",
        ),
    ]

    return [
        CandidateModelInfo(
            model_id=model_id,
            family=family,
            display_name=display_name,
            parameter_size=params,
            recommended_min_ram_gb=min_ram,
            local_feasible=effective_mem >= min_ram,
            description=desc,
            supported_providers=[
                ProviderType.LOCAL_HF.value,
                ProviderType.HF_INFERENCE.value,
                ProviderType.OPENAI_COMPATIBLE.value,
            ],
        )
        for model_id, family, display_name, params, min_ram, desc in catalog
    ]


class ModelManager:
    """Manages active Transformer LLM loading, unloading, and inference across providers."""

    def __init__(self) -> None:
        settings = get_settings()
        self.provider: ProviderType = ProviderType(settings.llm_provider)
        self.model_id: str = settings.llm_model_id
        self.device: str = detect_compute_device(settings.llm_device)
        self.max_new_tokens: int = settings.llm_max_new_tokens
        self.temperature: float = settings.llm_temperature
        self.top_p: float = settings.llm_top_p
        self.timeout_seconds: int = settings.llm_timeout_seconds

        # Optional runtime overrides for external API (stored in memory only)
        self._hf_api_token: str = settings.hf_api_token
        self._api_base_url: str = settings.llm_api_base_url
        self._api_key: str = settings.llm_api_key

        self._tokenizer: Any = None
        self._model: Any = None
        self._load_error: Optional[str] = None
        self._lock = threading.Lock()

    def is_ready(self) -> bool:
        if self.provider == ProviderType.LOCAL_HF:
            return self._model is not None and self._tokenizer is not None
        if self.provider == ProviderType.HF_INFERENCE:
            return bool(self._hf_api_token)
        if self.provider == ProviderType.OPENAI_COMPATIBLE:
            return bool(self._api_base_url)
        return False

    def configure(
        self,
        provider: ProviderType,
        model_id: str,
        load_now: bool = True,
        api_base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        hf_api_token: Optional[str] = None,
    ) -> None:
        with self._lock:
            changed_local_model = (provider == ProviderType.LOCAL_HF and model_id != self.model_id) or (
                provider != self.provider
            )
            if changed_local_model:
                self._unload_local_unlocked()

            self.provider = provider
            self.model_id = model_id.strip()
            self._load_error = None

            if api_base_url is not None:
                self._api_base_url = api_base_url.strip()
            if api_key is not None:
                self._api_key = api_key.strip()
            if hf_api_token is not None:
                self._hf_api_token = hf_api_token.strip()

        if load_now and self.provider == ProviderType.LOCAL_HF:
            self.load_local_model()

    def _unload_local_unlocked(self) -> None:
        self._model = None
        self._tokenizer = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def load_local_model(self) -> None:
        """Load the configured Hugging Face causal LM onto the best available PyTorch device."""
        with self._lock:
            if self._model is not None and self._tokenizer is not None:
                return

            hw = get_hardware_info()
            ram_gb = float(hw.get("total_ram_gb") or 8.0)
            candidates = {c.model_id: c for c in get_candidate_models(hw)}
            if self.model_id in candidates and not candidates[self.model_id].local_feasible:
                msg = (
                    f"Model '{self.model_id}' requires ~{candidates[self.model_id].recommended_min_ram_gb} GB RAM, "
                    f"but this system has {ram_gb} GB RAM. Choose a smaller model (e.g. Qwen/Qwen2.5-Coder-0.5B-Instruct) "
                    "or switch provider to 'hf_inference' / 'openai_compatible'."
                )
                self._load_error = msg
                raise ModelInferenceError(msg)

            try:
                logger.info(
                    "Loading local Transformer model '%s' on device '%s'...",
                    self.model_id,
                    self.device,
                )
                dtype = torch.float16 if self.device in {"cuda", "mps"} else torch.float32
                try:
                    tokenizer = AutoTokenizer.from_pretrained(
                        self.model_id, trust_remote_code=False, local_files_only=True
                    )
                    model = AutoModelForCausalLM.from_pretrained(
                        self.model_id,
                        dtype=dtype,
                        low_cpu_mem_usage=True,
                        trust_remote_code=False,
                        local_files_only=True,
                    )
                except Exception:
                    tokenizer = AutoTokenizer.from_pretrained(self.model_id, trust_remote_code=False)
                    model = AutoModelForCausalLM.from_pretrained(
                        self.model_id,
                        dtype=dtype,
                        low_cpu_mem_usage=True,
                        trust_remote_code=False,
                    )
                if tokenizer.pad_token is None and tokenizer.eos_token is not None:
                    tokenizer.pad_token = tokenizer.eos_token
                model.to(self.device)
                model.eval()

                self._tokenizer = tokenizer
                self._model = model
                self._load_error = None
                logger.info("Successfully loaded local model '%s'.", self.model_id)
            except Exception as exc:
                safe_err = redact_secret(str(exc), self._hf_api_token)
                self._load_error = f"Failed to load local model '{self.model_id}': {safe_err}"
                logger.exception("Model load error for '%s'", self.model_id)
                raise ModelInferenceError(self._load_error) from exc

    def _generate_local(self, prompt: str) -> str:
        if self._model is None or self._tokenizer is None:
            self.load_local_model()

        tokenizer = self._tokenizer
        model = self._model

        messages = [
            {
                "role": "system",
                "content": "You are CodeInsight AI, an accurate and grounded software engineering assistant.",
            },
            {"role": "user", "content": prompt},
        ]

        if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
            formatted_input = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            formatted_input = prompt

        inputs = tokenizer(formatted_input, return_tensors="pt", truncation=True, max_length=3072)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        input_len = inputs["input_ids"].shape[1]

        do_sample = self.temperature > 0.0
        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = self.temperature
            gen_kwargs["top_p"] = self.top_p

        with torch.no_grad():
            output_ids = model.generate(**inputs, **gen_kwargs)

        generated_ids = output_ids[0][input_len:]
        response_text = tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        return response_text

    def _generate_hf_inference(self, prompt: str) -> str:
        if not self._hf_api_token:
            raise ModelInferenceError(
                "Hugging Face Inference API selected, but HF_API_TOKEN is not configured. "
                "Set HF_API_TOKEN in .env or provide it in the Models & System view."
            )

        headers = {
            "Authorization": f"Bearer {self._hf_api_token}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model_id,
            "messages": [
                {
                    "role": "system",
                    "content": "You are CodeInsight AI, an accurate and grounded software engineering assistant.",
                },
                {"role": "user", "content": prompt},
            ],
            "max_tokens": self.max_new_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
        }

        url = "https://router.huggingface.co/v1/chat/completions"
        try:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                resp = client.post(url, headers=headers, json=payload)
                if resp.status_code == 404:
                    # Fallback to classic model inference endpoint
                    classic_url = f"https://api-inference.huggingface.co/models/{self.model_id}"
                    classic_payload = {
                        "inputs": prompt,
                        "parameters": {
                            "max_new_tokens": self.max_new_tokens,
                            "temperature": max(0.01, self.temperature),
                            "return_full_text": False,
                        },
                    }
                    resp = client.post(classic_url, headers=headers, json=classic_payload)

                resp.raise_for_status()
                data = resp.json()
        except httpx.TimeoutException as exc:
            raise ModelInferenceError(f"Hugging Face Inference API timed out after {self.timeout_seconds}s.") from exc
        except httpx.HTTPStatusError as exc:
            err_body = redact_secret(exc.response.text[:300], self._hf_api_token)
            raise ModelInferenceError(
                f"Hugging Face Inference API error ({exc.response.status_code}): {err_body}"
            ) from exc
        except Exception as exc:
            safe_err = redact_secret(str(exc), self._hf_api_token)
            raise ModelInferenceError(f"Hugging Face Inference API request failed: {safe_err}") from exc

        if isinstance(data, dict) and "choices" in data and data["choices"]:
            return data["choices"][0]["message"]["content"].strip()
        if isinstance(data, list) and data and "generated_text" in data[0]:
            return str(data[0]["generated_text"]).strip()
        raise ModelInferenceError("Unexpected response format from Hugging Face Inference API.")

    def _generate_openai_compatible(self, prompt: str) -> str:
        if not self._api_base_url:
            raise ModelInferenceError(
                "OpenAI-compatible API provider selected, but LLM_API_BASE_URL is not set."
            )

        base = self._api_base_url.rstrip("/")
        url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"

        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        payload = {
            "model": self.model_id,
            "messages": [
                {
                    "role": "system",
                    "content": "You are CodeInsight AI, an accurate and grounded software engineering assistant.",
                },
                {"role": "user", "content": prompt},
            ],
            "max_tokens": self.max_new_tokens,
            "temperature": self.temperature,
            "top_p": self.top_p,
        }

        try:
            with httpx.Client(timeout=self.timeout_seconds) as client:
                resp = client.post(url, headers=headers, json=payload)
                resp.raise_for_status()
                data = resp.json()
        except httpx.TimeoutException as exc:
            raise ModelInferenceError(f"External LLM API timed out after {self.timeout_seconds}s.") from exc
        except httpx.HTTPStatusError as exc:
            err_body = redact_secret(exc.response.text[:300], self._api_key)
            raise ModelInferenceError(f"External LLM API error ({exc.response.status_code}): {err_body}") from exc
        except Exception as exc:
            safe_err = redact_secret(str(exc), self._api_key)
            raise ModelInferenceError(f"External LLM API request failed: {safe_err}") from exc

        if isinstance(data, dict) and "choices" in data and data["choices"]:
            return data["choices"][0]["message"]["content"].strip()
        raise ModelInferenceError("Unexpected response format from external OpenAI-compatible API.")

    def generate(self, prompt: str) -> str:
        """Execute inference using the active provider (local_hf, hf_inference, or openai_compatible)."""
        if self.provider == ProviderType.LOCAL_HF:
            return self._generate_local(prompt)
        if self.provider == ProviderType.HF_INFERENCE:
            return self._generate_hf_inference(prompt)
        if self.provider == ProviderType.OPENAI_COMPATIBLE:
            return self._generate_openai_compatible(prompt)
        raise ModelInferenceError(f"Unsupported LLM provider: {self.provider}")

    def as_langchain_runnable(self) -> RunnableLambda:
        """Expose LLM generation as a LangChain Runnable for LCEL composition."""
        return RunnableLambda(lambda prompt_value: self.generate(str(prompt_value)))

    def status(self) -> Dict[str, Any]:
        return {
            "provider": self.provider.value,
            "model_id": self.model_id,
            "device": self.device if self.provider == ProviderType.LOCAL_HF else "remote",
            "model_loaded": self.is_ready(),
            "loading_error": self._load_error,
            "inference_mode": "local" if self.provider == ProviderType.LOCAL_HF else "external_api",
        }


_model_manager: Optional[ModelManager] = None


def get_model_manager() -> ModelManager:
    global _model_manager
    if _model_manager is None:
        _model_manager = ModelManager()
    return _model_manager
