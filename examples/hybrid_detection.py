"""Combine local MiniLM predictions with the shared rules."""
from cld import load_filter


def main():
    detector = load_filter(mode="hybrid")
    result = detector.protect("मेरा email mira@example.org है। OTP: 412653")
    print(result.text)
    print([finding.label for finding in result.findings])


if __name__ == "__main__":
    main()
