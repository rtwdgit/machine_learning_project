"""首词元注意力测量与证据段落检索。"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODELS = ("baseline", "gate_headwise", "gate_elementwise")
REVISION = "aad415c45ec6b4fa727ef3ff3f4e9f62f958d49b"
MODEL_URL = f"https://huggingface.co/QwQZh/gated_attention/resolve/{REVISION}"
