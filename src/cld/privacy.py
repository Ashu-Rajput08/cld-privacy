"""Return character offsets without retaining detected values in findings."""

import re
from dataclasses import dataclass, field

_EMAIL = re.compile(
    r"(?<![\w.+%-])[a-z0-9._%+-]+@"
    r"(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}(?![\w-])",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Finding:
    start: int
    end: int
    label: str


@dataclass(frozen=True)
class Result:
    text: str = field(repr=False)
    findings: tuple[Finding, ...]


class PrivacyFilter:
    """Detect and replace email addresses with request-local placeholders."""

    def detect(self, text: str) -> tuple[Finding, ...]:
        if not isinstance(text, str):
            raise TypeError("Expected a string")
        return tuple(Finding(*match.span(), "EMAIL") for match in _EMAIL.finditer(text))

    def protect(self, text: str) -> Result:
        findings = self.detect(text)
        placeholders = {}
        parts = []
        cursor = 0
        counters = {}
        for finding in findings:
            value = text[finding.start:finding.end]
            label = finding.label
            key = (label, value)
            if key not in placeholders:
                next_id = counters.get(label, 1)
                while f"[{label}_{next_id}]" in text:
                    next_id += 1
                placeholders[key] = f"[{label}_{next_id}]"
                counters[label] = next_id + 1
            parts.extend((text[cursor:finding.start], placeholders[key]))
            cursor = finding.end
        parts.append(text[cursor:])
        return Result("".join(parts), findings)
