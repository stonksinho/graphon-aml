"""Minimal DeepSeek chat client (OpenAI-compatible). Reads the key from the DEEPSEEK_API_KEY environment
variable; where a network proxy injects the key instead, leave it unset and a placeholder is sent."""
import json
import os
import time

import requests

URL = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-chat"


def chat(messages, max_tokens=200, temperature=0.0, json_mode=False, retries=4):
    body = {"model": MODEL, "messages": messages, "max_tokens": max_tokens, "temperature": temperature}
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    for k in range(retries):
        try:
            r = requests.post(URL, json=body, timeout=120,
                              headers={"Authorization": f"Bearer {os.environ.get('DEEPSEEK_API_KEY', 'placeholder')}", "Content-Type": "application/json"})
            r.raise_for_status()
            d = r.json()
            return d["choices"][0]["message"]["content"], d["usage"], d.get("model")
        except Exception as e:  # noqa: BLE001
            if k == retries - 1:
                raise
            time.sleep(2 * (k + 1))
