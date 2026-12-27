"""Smoke-test the installed distribution in an isolated interpreter."""
import argparse
from importlib.metadata import version
from pathlib import Path
import sys

import cld


def check(checkpoint):
    if Path(cld.__file__).resolve().is_relative_to(Path(__file__).resolve().parents[1]/"src"):
        raise RuntimeError("Use a clean environment with the installed wheel")
    print("Installed cld-privacy", version("cld-privacy"), cld.__file__)
    for mode in ("rules", "model", "hybrid"):
        detector = cld.load_filter(checkpoint if mode != "rules" else None, mode=mode)
        result = detector.protect("मेरा email mira@example.org है। OTP: 412653")
        if "mira@example.org" in result.text or "412653" in result.text:
            raise AssertionError(f"{mode} left a fixture visible")
        print(mode, result.text)
        del detector


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    check(parser.parse_args().checkpoint)
