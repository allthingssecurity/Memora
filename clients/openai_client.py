from __future__ import annotations

import json
import os
import ssl
import urllib.request
from typing import Optional


class OpenAIClient:
    def __init__(self, api_key: Optional[str] = None, base_url: str = "https://api.openai.com/v1") -> None:
        # Read from env if not provided to avoid hard-coding secrets
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.base_url = base_url.rstrip("/")

    def chat_complete(self, prompt: str, model: str = "gpt-4o-mini") -> str:
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY not set. Please export it in your environment.")

        url = f"{self.base_url}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        body = {
            "model": model,
            "messages": [
                {"role": "system", "content": "You are a helpful AI assistant."},
                {"role": "user", "content": prompt},
            ],
            "temperature": 0.2,
        }
        # Create SSL context; prefer certifi if available
        context = None
        try:
            import certifi  # type: ignore

            cafile = certifi.where()
            context = ssl.create_default_context(cafile=cafile)
        except Exception:
            context = ssl.create_default_context()

        req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=60, context=context) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        try:
            return data["choices"][0]["message"]["content"].strip()
        except Exception as e:
            raise RuntimeError(f"Unexpected OpenAI response: {data}")
