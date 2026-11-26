"""
Hugging Face Inference API Client
Provides an OpenAI-compatible interface for HF models.
"""

from typing import Dict, Any, List, Optional
import os
import requests
import time

class HuggingFaceClient:
    def __init__(self, token: str = None, default_model: str = "meta-llama/Llama-3.1-70B-Instruct"):
        self.token = token or os.getenv("HF_TOKEN")
        if not self.token:
            raise ValueError("HF_TOKEN is not set in .env")
        
        self.default_model = default_model

    def _get_headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json"
        }

    def chat_completions_create(
        self,
        model: str = None,
        messages: List[Dict[str, str]] = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
        response_format: Dict[str, str] = None,
        stream: bool = False,
        **kwargs
    ):
        model = model or self.default_model
        # HF models are usually used as meta-llama/Llama-3.1-70B-Instruct
        # If the model passed is a Groq-style slug (like llama-3.1-8b-instant), we should map it.
        
        url = f"https://api-inference.huggingface.co/models/{model}/v1/chat/completions"

        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": stream
        }
        
        if response_format:
            payload["response_format"] = response_format

        MAX_RETRIES = 3
        for attempt in range(MAX_RETRIES):
            try:
                response = requests.post(
                    url,
                    headers=self._get_headers(),
                    json=payload,
                    timeout=60,
                    stream=stream
                )
                
                if response.status_code == 200:
                    if stream:
                        return self._generate_stream(response)
                    return response.json()
                
                # Handle model loading (503)
                if response.status_code == 503:
                    wait = 10
                    print(f"[HF] Model {model} is loading — waiting {wait}s...")
                    time.sleep(wait)
                    continue
                
                if response.status_code == 429:
                    wait = 2 ** attempt
                    print(f"[HF] Rate limit hit — waiting {wait}s...")
                    time.sleep(wait)
                    continue
                    
                raise Exception(f"HF API error {response.status_code}: {response.text}")
                
            except Exception as e:
                if attempt == MAX_RETRIES - 1:
                    raise e
                time.sleep(2)

    def _generate_stream(self, response):
        import json
        for line in response.iter_lines():
            if line:
                decoded = line.decode('utf-8')
                if decoded.startswith('data: '):
                    data_str = decoded[6:]
                    if data_str == '[DONE]':
                        break
                    try:
                        data = json.loads(data_str)
                        if data['choices'][0]['delta'].get('content'):
                            yield data['choices'][0]['delta']['content']
                    except:
                        pass

    def create(self, **kwargs):
        return self.chat_completions_create(**kwargs)

def get_hf_client() -> HuggingFaceClient:
    return HuggingFaceClient()

# Model mapping for HF
HF_MODELS = {
    "fast":     "meta-llama/Llama-3.1-8B-Instruct",
    "medium":   "meta-llama/Llama-3.1-70B-Instruct",
    "powerful": "meta-llama/Llama-3.3-70B-Instruct",
}
