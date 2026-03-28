"""LLM Providers - supports TinyLlama (local) and Gemini (API)"""
from abc import ABC, abstractmethod


class LLMProvider(ABC):
    @abstractmethod
    def generate(self, prompt: str) -> str:
        pass


class TinyLlamaProvider(LLMProvider):
    def __init__(self):
        print("Loading TinyLlama...")
        from transformers import AutoTokenizer, AutoModelForCausalLM
        import torch

        model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto",
        )
        print("TinyLlama ready!")

    def generate(self, prompt: str, max_new_tokens: int = 512) -> str:
        import torch
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=0.7,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        if prompt in response:
            response = response[len(prompt):].strip()
        return response


class GeminiProvider(LLMProvider):
    def __init__(self, api_key: str):
        if not api_key or not api_key.strip():
            raise ValueError("Gemini API key is required.")

        import google.generativeai as genai

        self.api_key = api_key.strip()
        genai.configure(api_key=self.api_key)

        # Try models from newest to oldest - picks first one that works
        candidates = [
            "gemini-2.5-pro",
            "gemini-2.5-flash",
            "gemini-2.0-flash",
            "gemini-2.0-flash-lite",
            "gemini-1.5-flash",
            "gemini-1.5-flash-latest",
            "gemini-1.5-pro",
            "gemini-pro",
        ]

        # Get models available to this key
        available = set()
        try:
            for m in genai.list_models():
                name = m.name.replace("models/", "")
                if hasattr(m, "supported_generation_methods"):
                    if "generateContent" in m.supported_generation_methods:
                        available.add(name)
                else:
                    available.add(name)
        except Exception as e:
            print("Could not list models: " + str(e) + " - will try candidates directly")

        self.model = None
        self.model_name = None

        for name in candidates:
            if available and name not in available:
                continue
            try:
                candidate = genai.GenerativeModel(name)
                candidate.generate_content("hi")
                self.model = candidate
                self.model_name = name
                print("Gemini ready! Model: " + name)
                break
            except Exception as e:
                print("Model " + name + " not available: " + str(e))
                continue

        if self.model is None:
            avail_str = ", ".join(sorted(available)) if available else "could not retrieve list"
            raise ValueError(
                "No supported Gemini model found for your API key.\n"
                "Models available to your key: " + avail_str + "\n"
                "Tried: " + ", ".join(candidates) + "\n"
                "Please check aistudio.google.com for your available models."
            )

    def generate(self, prompt: str) -> str:
        response = self.model.generate_content(prompt)
        return response.text


def get_llm_provider(provider_type: str = "gemini", api_key: str = None) -> LLMProvider:
    if provider_type == "tinyllama":
        return TinyLlamaProvider()
    elif provider_type == "gemini":
        return GeminiProvider(api_key=api_key)
    else:
        raise ValueError("Unknown provider: " + provider_type)
