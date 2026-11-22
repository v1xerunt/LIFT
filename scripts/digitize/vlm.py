"""Client for the local Qwen3.5-9B vLLM server (OpenAI API) used to read figure text."""
import base64, json, re, io, os
import urllib.request
import numpy as np
from PIL import Image

URL = os.environ.get("VLM_URL", "http://127.0.0.1:18931/v1/chat/completions")


def _b64(img, max_side=1600):
    if isinstance(img, np.ndarray):
        img = Image.fromarray(img)
    elif not isinstance(img, Image.Image):
        img = Image.open(img).convert("RGB")
    s = max(img.size)
    if s > max_side:
        f = max_side / s
        img = img.resize((int(img.size[0] * f), int(img.size[1] * f)), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def ask(images, prompt, max_tokens=2048, temperature=0.0, think=False):
    content = [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + _b64(im)}} for im in images]
    content.append({"type": "text", "text": prompt})
    body = {"model": "qwen", "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
            "temperature": temperature, "chat_template_kwargs": {"enable_thinking": think}}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        out = json.loads(r.read())
    return out["choices"][0]["message"]["content"]


def parse_json(txt):
    txt = re.sub(r"<think>.*?</think>", "", txt, flags=re.S)
    m = re.search(r"```(?:json)?\s*(.*?)```", txt, re.S)
    s = m.group(1) if m else txt
    i = min([k for k in (s.find("{"), s.find("[")) if k >= 0], default=0)
    s = s[i:]
    for end in range(len(s), 0, -1):
        if s[end - 1] in "}]":
            try:
                return json.loads(s[:end])
            except Exception:
                continue
    raise ValueError("no json in: " + txt[:500])
