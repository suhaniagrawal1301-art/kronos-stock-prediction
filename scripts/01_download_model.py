import os
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
KRONOS_DIR = PROJECT_DIR / "Kronos"
PRETRAINED_DIR = PROJECT_DIR / "pretrained"

sys.path.insert(0, str(KRONOS_DIR))
from model import Kronos, KronosTokenizer


def main():
    tok_dir = PRETRAINED_DIR / "Kronos-Tokenizer-base"
    model_dir = PRETRAINED_DIR / "Kronos-small"
    tok_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)

    print("Downloading NeoQuasar/Kronos-Tokenizer-base ...")
    tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")
    tokenizer.save_pretrained(str(tok_dir))
    tok_params = sum(p.numel() for p in tokenizer.parameters())
    print(f"Saved Kronos-Tokenizer-base ({tok_params:,} params) -> {tok_dir}")

    print("Downloading NeoQuasar/Kronos-small ...")
    model = Kronos.from_pretrained("NeoQuasar/Kronos-small")
    model.save_pretrained(str(model_dir))
    model_params = sum(p.numel() for p in model.parameters())
    print(f"Saved Kronos-small ({model_params:,} params) -> {model_dir}")


if __name__ == "__main__":
    main()
