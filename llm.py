import os
from dotenv import load_dotenv
load_dotenv()

MODEL_PATH = os.getenv('MODEL_PATH', r"C:\Models\llama-3.2-3b-it")
MODEL_SERVER_URL = os.getenv('MODEL_SERVER_URL', 'http://127.0.0.1:11400/generate')

import httpx


class LlamaWrapper:
    """LLM wrapper that sends the prompt to an external model server via HTTP POST.

    Expects the model server to accept JSON: {"model_path":..., "prompt":..., "max_tokens":..., "temperature":...}
    and respond with JSON {"text": "..."}.
    """

    def __init__(self, model_path=None, server_url=None, timeout=60):
        self.model_path = model_path or MODEL_PATH
        self.server_url = server_url or MODEL_SERVER_URL
        self.timeout = timeout

    def generate(self, prompt, max_tokens=256, temperature=0.0):
        if not self.server_url:
            raise RuntimeError('MODEL_SERVER_URL not configured')

        payload = {
            'model_path': self.model_path,
            'prompt': prompt,
            'max_tokens': int(max_tokens),
            'temperature': float(temperature)
        }

        # Try configured server (non-streaming) first
        try:
            with httpx.Client(timeout=self.timeout) as client:
                r = client.post(self.server_url, json=payload)
            r.raise_for_status()
            data = r.json()
            for key in ('text', 'result', 'sql'):
                if key in data:
                    return data[key]
            for v in data.values():
                if isinstance(v, str):
                    return v
        except Exception:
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
                            # chunk may be bytes; decode
                            try:
                                line = chunk.decode('utf-8') if isinstance(chunk, (bytes, bytearray)) else str(chunk)
                            except Exception:
                                continue
                            line = line.strip()
                            if not line:
                                continue
                            # try parse JSON fragments
                            try:
                                import json as _json
                                j = _json.loads(line)
                            except Exception:
                                assembled.append(line)
                                continue
                            # common keys containing text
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
                raise RuntimeError(f'Model server and Ollama fallback failed: {e}')

    def _clean_response(self, text: str) -> str:
        import re
        if not text:
            return ''
        # Remove common streaming markers like ** or incremental tokens
        text = text.replace('\r', '')
        # Extract code block if present
        m = re.search(r'```(?:sql)?\s*([\s\S]*?)```', text, flags=re.IGNORECASE)
        if m:
            candidate = m.group(1).strip()
        else:
            candidate = text.strip()
        # Remove leading/trailing markdown decorations
        candidate = re.sub(r'^\*+|\*+$', '', candidate).strip()
        # Find first SQL statement
        m2 = re.search(r'((SELECT|INSERT|UPDATE|DELETE|WITH|CREATE|DROP)\b[\s\S]*)', candidate, flags=re.IGNORECASE)
        if m2:
            sql = m2.group(1).strip()
        else:
            sql = candidate
        # Ensure semicolon termination
        if sql and not sql.strip().endswith(';'):
            sql = sql.strip() + ';'
        return sql
