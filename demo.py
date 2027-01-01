"""Launch the measured classroom configuration without editing .env."""
import os
os.environ.setdefault("USTC_MODEL", "qwen3.8-chat")
from app import launch

if __name__ == "__main__":
    launch(7861)
