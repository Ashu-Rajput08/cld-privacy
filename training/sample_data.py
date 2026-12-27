"""Fetch public train rows and cards only. No tokens or ML dependencies."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

RAW = Path(__file__).resolve().parents[1] / "data/raw"
SOURCES = {
    "maskara": "somukandula/maskara-indian-pii-200k",
    "nemotron": "nvidia/Nemotron-PII",
    "gretel": "gretelai/synthetic_pii_finance_multilingual",
    "openpii": "ai4privacy/pii-masking-openpii-1m",
}


def fetch(item):
    name, repo = item
    folder = RAW / name
    folder.mkdir(parents=True, exist_ok=True)
    with urlopen(f"https://huggingface.co/api/datasets/{repo}", timeout=30) as response:
        revision = json.load(response)["sha"]
    with urlopen(f"https://huggingface.co/datasets/{repo}/raw/{revision}/README.md", timeout=30) as response:
        (folder / "card.md").write_bytes(response.read())
    offset = 250000 if name == "openpii" else 0
    query = urlencode(dict(dataset=repo, config="default", split="train", offset=offset, length=100))
    endpoint = "rows"
    if name == "gretel":
        endpoint = "filter"
        query += "&" + urlencode({"where": '"language"=\'English\''})
    url = f"https://datasets-server.huggingface.co/{endpoint}?" + query
    with urlopen(url, timeout=60) as response:
        rows = json.load(response)["rows"]
        meta = dict(url=url, card_revision=revision, rows_revision=response.headers.get("X-Revision"))
    if len(rows) != 100 or any(r.get("truncated_cells") for r in rows):
        raise ValueError(f"{name}: incomplete sample")
    if name == "openpii" and any(r["row"]["language"] != "en" for r in rows):
        raise ValueError("OpenPII row order changed. Locate English rows again.")
    (folder / "source.json").write_text(json.dumps(meta, indent=2), encoding="utf8")
    (folder / "sample.jsonl").write_text("".join(json.dumps(r["row"], ensure_ascii=False) + "\n"
        for r in rows if not r.get("truncated_cells")), encoding="utf8")
    print(name, len(rows), list(rows[0]["row"]))


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, SOURCES.items()))
