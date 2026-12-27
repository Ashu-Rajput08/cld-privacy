"""Cache pinned upstream training data locally. Never use benchmark splits."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import time
from urllib.error import HTTPError
from urllib.request import urlopen
from urllib.parse import urlencode
from sample_data import RAW, SOURCES

REVS = {
    "maskara": "0146bc560e657a52a17113b9fb227498b751901a",
    "nemotron": "b70ffaf5ff39e079776134c5bf4381f00a9fd1ed",
    "gretel": "7b844d16738527a04264f50214cb426a4cea0897",
    "openpii": "ecfdc547f4a0955600cfe6ab98ba2a162207fcc0",
}


def fetch(name, offset=None):
    folder = RAW / name / "phase5"
    folder.mkdir(parents=True, exist_ok=True)
    if offset is not None:
        url = "https://datasets-server.huggingface.co/rows?" + urlencode(dict(
            dataset=SOURCES[name], config="default", split="train", offset=offset, length=100))
        path = folder / f"{offset}.jsonl"
    else:
        file = ("English_" if name == "gretel" else "") + "train-00000-of-00001.parquet"
        url = f"https://huggingface.co/datasets/{SOURCES[name]}/resolve/{REVS[name]}/data/{file}"
        path = folder / file
    if path.exists():
        return
    for delay in (1, 3, 10, None):
        try:
            with urlopen(url, timeout=120) as response:
                data = response.read()
                if offset is not None:
                    if response.headers.get("X-Revision") != REVS[name]:
                        raise ValueError("OpenPII revision changed")
                    rows = json.loads(data)["rows"]
                    if len(rows) != 100 or any(r.get("truncated_cells") for r in rows):
                        raise ValueError("Incomplete viewer rows")
                    data = "".join(json.dumps(r["row"], ensure_ascii=False)+"\n" for r in rows).encode()
                elif not (data.startswith(b"PAR1") and data.endswith(b"PAR1")):
                    raise ValueError("Invalid parquet")
            temp = path.with_suffix(".part")
            temp.write_bytes(data)
            temp.replace(path)
            print(name, path.name, len(data), flush=True)
            return
        except (OSError, ValueError) as exc:
            if isinstance(exc, HTTPError) and exc.code == 429:
                raise RuntimeError("Viewer rate limit. Resume later with the same command.") from exc
            if delay is None:
                raise
            print(name, offset, str(exc)[:100], flush=True)
            time.sleep(delay)


if __name__ == "__main__":
    with ThreadPoolExecutor(5) as pool:
        tasks = [pool.submit(fetch, n) for n in ("maskara", "nemotron", "gretel")]
        for task in as_completed(tasks):
            task.result()
    for i in range(250000, 256000, 100):
        fetch("openpii", i)
