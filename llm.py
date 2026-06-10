import os
import re
from dotenv import load_dotenv
load_dotenv()

MODEL_PATH = os.getenv('MODEL_PATH', r"C:\Models\llama-3.2-3b-it")
MODEL_SERVER_URL = os.getenv('MODEL_SERVER_URL', 'http://127.0.0.1:11400/generate')

import httpx

# Hardcoded remote config (copied from user-provided files)
# Replace these values if you want a different key or URL
HARDCODE_API_KEY = "sk-N993n_o7vSb6fEhsKN3bxw"
HARDCODE_BASE_URL = "https://genailab.tcs.in"


class LlamaWrapper:
    """LLM wrapper that sends the prompt to an external model server via HTTP POST.

    It will prefer a remote config directory (default: Z:\\Hackathon\\AI Friday\\Ilumina) if present.
    If that directory contains a `key.txt` and `test_openai.py`, the wrapper will pick up the API key
    and base URL and try them as the model server endpoint (with common endpoint suffixes).
    """

    def __init__(self, model_path=None, server_url=None, timeout=60):
        self.model_path = model_path or MODEL_PATH
        self.timeout = timeout

        # Build candidate server URLs and headers
        self.candidate_urls = []
        self.headers = {}

        # Prefer hardcoded values if present
        if HARDCODE_BASE_URL:
            if HARDCODE_API_KEY:
                self.headers['Authorization'] = f'Bearer {HARDCODE_API_KEY}'
                self.headers['x-api-key'] = HARDCODE_API_KEY
            self.candidate_urls.extend([
                HARDCODE_BASE_URL + '/api/generate',
                HARDCODE_BASE_URL + '/v1/chat/completions',
                HARDCODE_BASE_URL + '/v1/generate',
                HARDCODE_BASE_URL,
            ])
            # Hardcoded config takes precedence
            return

        # Priority: explicit server_url -> env MODEL_SERVER_URL
        if server_url:
            self.candidate_urls.append(server_url)
        elif os.getenv('MODEL_SERVER_URL'):
            self.candidate_urls.append(os.getenv('MODEL_SERVER_URL'))
        # lastly, fallback to default MODEL_SERVER_URL
        if MODEL_SERVER_URL and MODEL_SERVER_URL not in self.candidate_urls:
            self.candidate_urls.append(MODEL_SERVER_URL)

    def generate(self, prompt, max_tokens=256, temperature=0.0):
        payload = {
            'model_path': self.model_path,
            'prompt': prompt,
            'max_tokens': int(max_tokens),
            'temperature': float(temperature)
        }

        # Try candidate URLs in order
        last_exc = None
        for url in self.candidate_urls:
            try:
                with httpx.Client(timeout=self.timeout) as client:
                    r = client.post(url, json=payload, headers=self.headers or None)
                r.raise_for_status()
                try:
                    data = r.json()
                except Exception:
                    # if response is plain text
                    return r.text
                for key in ('text', 'result', 'sql'):
                    if key in data:
                        return data[key]
                # If any string value present, return it
                for v in data.values():
                    if isinstance(v, str):
                        return v
                # otherwise return raw json
                return data
            except Exception as e:
                last_exc = e
                continue

        # Fallback: stream from Ollama `/api/generate` and assemble fragments
        try:
            ollama_url = os.getenv('OLLAMA_URL', 'http://localhost:11434') + '/api/generate'
            ollama_payload = {
                'model': os.path.basename(self.model_path),
                'prompt': prompt,
                'max_tokens': int(max_tokens),
                'temperature': float(temperature)
            }
            assembled = []
            with httpx.Client(timeout=self.timeout) as client:
                with client.stream('POST', ollama_url, json=ollama_payload) as resp:
                    resp.raise_for_status()
                    for chunk in resp.iter_lines():
                        if not chunk:
                            continue
                        try:
                            line = chunk.decode('utf-8') if isinstance(chunk, (bytes, bytearray)) else str(chunk)
                        except Exception:
                            continue
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            import json as _json
                            j = _json.loads(line)
                        except Exception:
                            assembled.append(line)
                            continue
                        frag = None
                        if isinstance(j, dict):
                            if 'response' in j and isinstance(j['response'], str):
                                frag = j['response']
                            elif 'content' in j and isinstance(j['content'], str):
                                frag = j['content']
                            elif 'text' in j and isinstance(j['text'], str):
                                frag = j['text']
                        if frag:
                            assembled.append(frag)

            full = ''.join(assembled)
            return self._clean_response(full)
        except Exception as e:
            if last_exc:
                raise RuntimeError(f'All model server attempts failed. Last error: {last_exc}') from e
            raise RuntimeError(f'Model server and Ollama fallback failed: {e}')

    def _clean_response(self, text: str) -> str:
        if not text:
            return ''
        # Remove common streaming markers and CRs
        text = text.replace('\r', '')
        # Extract code block if present
        m = re.search(r'```(?:sql)?\s*([\s\S]*?)```', text, flags=re.IGNORECASE)
        if m:
            candidate = m.group(1).strip()
        else:
            candidate = text.strip()
        candidate = re.sub(r'^\*+|\*+$', '', candidate).strip()
        m2 = re.search(r'((SELECT|INSERT|UPDATE|DELETE|WITH|CREATE|DROP)\b[\s\S]*)', candidate, flags=re.IGNORECASE)
        if m2:
            sql = m2.group(1).strip()
        else:
            sql = candidate
        if sql and not sql.strip().endswith(';'):
            sql = sql.strip() + ';'
        return sql
