"""Stage only the audited inference files for a future separate model release."""
import argparse
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from cld.release import FILES, verify_checkpoint


def stage(archive, destination):
    if destination.exists():
        verify_checkpoint(destination)
        if {p.name for p in destination.iterdir()} != set(FILES):
            raise ValueError("Unexpected files in model staging directory")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp, ZipFile(archive) as z:
        folder = Path(tmp)/"model"
        folder.mkdir()
        for name in FILES:
            with z.open(name) as source, (folder/name).open("wb") as target:
                copyfileobj(source, target)
        verify_checkpoint(folder)
        folder.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    stage(args.checkpoint, Path("models/phase71"))
    print("Verified models/phase71")
