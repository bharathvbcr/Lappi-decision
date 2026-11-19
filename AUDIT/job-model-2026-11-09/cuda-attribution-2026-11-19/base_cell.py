from huggingface_hub import snapshot_download
from pathlib import Path
import os
os.environ.pop("HF_TOKEN", None)
p = snapshot_download("Qwen/Qwen3.5-2B-Base", revision="b1485b2fa6dfa1287294f269f5fb618e03d52d7c", token=False)
Path("/content/base_path.txt").write_text(p)
print("BASE", p)
