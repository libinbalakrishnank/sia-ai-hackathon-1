import os
import re
from dotenv import load_dotenv
load_dotenv()

MODEL_PATH = os.getenv('MODEL_PATH', r"C:\Models\llama-3.2-3b-it")
MODEL_SERVER_URL = os.getenv('MODEL_SERVER_URL', 'http://127.0.0.1:11400/generate')

import httpx


def _read_api_key_from_file(path: str) -> str | None:
    try:
        with open(path, 'r', encoding='utf-8') as f:
            txt = f.read()
    except Exception:
        return None
    # Look for common env var assignments or keys like sk-...
    m = re.search(r'GENAI_LAB_API_KEY\s*=\s*"([^"]+)"', txt)
    if m:
        return m.group(1)
    m = re.search(r'([A-Za-z0-9-_]{20,})', txt)
    if m:
        return m.group(1)
    return None


def _read_base_url_from_testfile(path: str) -> str | None:
    try:
        with open(path, 'r', encoding='utf-8') as f:
            txt = f.read()
    except Exception:
        return None
    m = re.search(r'base_url\s*=\s*"([^"]+)"', txt)
    if m:
        return m.group(1)
    m = re.search(r'base_url:\s*"([^"]+)"', txt)
    if m:
        return m.group(1)
    return None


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

        # Priority: explicit server_url -> env MODEL_SERVER_URL -> remote config dir
        if server_url:
            self.candidate_urls.append(server_url)
        elif os.getenv('MODEL_SERVER_URL'):
            self.candidate_urls.append(os.getenv('MODEL_SERVER_URL'))

        # Try remote config directory (user-provided path)
        cfg_dir = os.getenv('REMOTE_CONFIG_DIR', r'Z:\Hackathon\AI Friday\Ilumina')
        if os.path.exists(cfg_dir):
            # try key.txt
            key_path = os.path.join(cfg_dir, 'key.txt')
            api_key = _read_api_key_from_file(key_path) if os.path.exists(key_path) else None
            if api_key:
                # common header styles
                self.headers['Authorization'] = f'Bearer {api_key}'
                self.headers['x-api-key'] = api_key

            # try to infer base url from test file
            test_py = os.path.join(cfg_dir, 'test_openai.py')
            base = _read_base_url_from_testfile(test_py) if os.path.exists(test_py) else None
            if base:
                # common candidate endpoints
                self.candidate_urls.extend([
                    base + '/api/generate',
                    base + '/v1/chat/completions',
                    base + '/v1/generate',
                    base,
                ])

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
