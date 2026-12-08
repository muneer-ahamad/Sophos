
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]

folders = [
    "src",
    "scripts",
    "configs",
    "data/v2/tokenized",
    "artifacts/tokenizers/v2"
]

output = ROOT / "sophos_colab.zip"

with ZipFile(output, "w", ZIP_DEFLATED) as archive:

    for folder in folders:

        directory = ROOT / folder

        if not directory.exists():
            raise FileNotFoundError(directory)

        for path in directory.rglob("*"):

            if not path.is_file():
                continue

            if "__pycache__" in path.parts:
                continue

            if path.suffix == ".pyc":
                continue

            archive_name = path.relative_to(ROOT).as_posix()

            archive.write(path, archive_name)

            print("Added:", archive_name)

# Verify archive compatibility
with ZipFile(output, "r") as archive:

    for name in archive.namelist():

        assert "\\" not in name, (
            f"Invalid path: {name}"
        )

    assert archive.testzip() is None

print("\n" + "=" * 60)
print("KAGGLE-COMPATIBLE ZIP CREATED")
print("=" * 60)
print("File:", output)
print(f"Size: {output.stat().st_size / 1024**2:.2f} MiB")
print("Archive validation: PASSED")
