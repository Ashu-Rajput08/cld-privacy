# Security policy

## Report privately

Use **Security → Report a vulnerability** on the GitHub repository when available. If private reporting is unavailable, request a private contact channel from the maintainer without describing the issue publicly. Do not publish sensitive samples or exploit details in issues, discussions or pull requests.

Include the package version, Python and operating system versions, affected mode, impact and minimal reproduction using fictional inputs. Remove secrets and personal data from logs. The maintainer will assess impact, coordinate a fix and agree on disclosure timing with the reporter. This experimental project has no guaranteed response time. Reports should target the latest release or default branch.

## Scope and safe operation

- Report unexpected transmission of text, unsafe model loading, failures of release-file verification and unintended disclosure in diagnostics privately.
- Ordinary missed detections can be reported as model-quality issues using fictional examples. If a failure exposes someone else's information, use the private channel.
- The Hub loader verifies the six inference files. Load direct folders or ZIP files only from trusted sources. Local paths bypass those manifest checks.
- CLD cannot guarantee complete anonymization or control outgoing traffic. Review outputs, keep raw input out of logs, restrict outbound access and avoid sending unfiltered text if the detector fails.
- Keep GitHub, Hugging Face and PyPI credentials outside the repository. If a credential leaks, revoke it immediately and review usage before replacing it.
