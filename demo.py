"""Launch the local workbench with the verified USTC chat model."""
import os
os.environ.setdefault("USTC_MODEL", "qwen3.8-flash-next")
from app import launch

if __name__ == "__main__":
    launch(7861)
