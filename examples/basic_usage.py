"""Run without a model download. Use invented values for experimentation."""
from cld import load_filter


def main():
    detector = load_filter(mode="rules")
    message = "Send a copy to mira@example.org. OTP: 412653"
    result = detector.protect(message)
    print(result.text)
    for item in result.findings:
        print(item.label, item.start, item.end)


if __name__ == "__main__":
    main()
