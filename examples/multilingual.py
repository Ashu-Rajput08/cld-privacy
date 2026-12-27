"""Download the checkpoint on first use and reuse one detector."""
from cld import load_filter


def main():
    detector = load_filter()
    for message in (
        "Email mira@example.org for a copy.",
        "मेरा ईमेल mira@example.org है।",
        "Mera email mira@example.org hai.",
        "मेरा email mira@example.org है। OTP: 412653",
    ):
        print(detector.protect(message).text)


if __name__ == "__main__":
    main()
