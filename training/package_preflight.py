"""Run from the project root after audit_dataset.py."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import json
import hashlib

nb = json.loads(Path("notebooks/environment.ipynb").read_text(encoding="utf8"))
out = Path("data/processed/cld_preflight.zip")
with ZipFile(out,"w",ZIP_DEFLATED) as z:
    for p in ("audits/phase5_audit.json","processed/phase5/train.jsonl","processed/phase5/validation.jsonl"):
        z.write(Path("data")/p,Path(p).name)
with ZipFile(out) as z:
    assert z.testzip() is None
checksum = hashlib.sha256(out.read_bytes()).hexdigest()
title = """# CLD · MiniLM GPU preflight
Select a fresh T4 runtime and run all cells. Upload cld_preflight.zip when asked. This checks the real checkpoint and gradients without updating weights. The time estimate excludes the optimizer and evaluation. Keep the data private."""
setup = "".join(nb["cells"][1]["source"])
upload = '''from google.colab import files
import hashlib, io, zipfile
from pathlib import Path
work = tempfile.TemporaryDirectory(prefix="cld-check-")
received = files.upload()
assert len(received)==1
archive = next(iter(received.values()))
assert hashlib.sha256(archive).hexdigest() == "CHECKSUM", "Upload the matching cld_preflight.zip"
with zipfile.ZipFile(io.BytesIO(archive)) as z:
    for name in ("train.jsonl","validation.jsonl","phase5_audit.json"):
        (Path(work.name)/name).write_bytes(z.read(name))
print("Verified dataset archive")
'''.replace("CHECKSUM",checksum)
run = ""
for module in ("balance.py", "preflight.py"):
    code = (Path("training")/module).read_text(encoding="utf8")
    run += f'(Path(work.name)/"{module}").write_text({code!r},encoding="utf8")\n'
run += '''env["USE_TF"] = "0"
run_visible([sys.executable, "-u", "-c", "import os,runpy,sys; os.chdir(sys.argv[1]); sys.path.insert(0, os.getcwd()); runpy.run_path('preflight.py',run_name='__main__')",work.name], env)'''
nb["cells"] = []
for i,source in enumerate((title,setup,upload,run)):
    cell = dict(cell_type="markdown" if not i else "code",source=source.splitlines(True),
                metadata={},id=f"preflight-{i}")
    if i:
        compile(source,"cell","exec")
        cell.update(execution_count=None,outputs=[])
    nb["cells"].append(cell)
Path("notebooks/preflight.ipynb").write_text(json.dumps(nb,indent=1),encoding="utf8")
print(out, out.stat().st_size, checksum)
