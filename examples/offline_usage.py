"""Run with a local model folder or ZIP, or use the previously downloaded cache."""
from argparse import ArgumentParser

from cld import load_filter


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", nargs="?", help="Local CLD directory or trusted ZIP")
    args = parser.parse_args()
    detector = load_filter(args.checkpoint, local_files_only=True)
    print(detector.protect("Email mira@example.org for a copy.").text)


if __name__ == "__main__":
    main()
