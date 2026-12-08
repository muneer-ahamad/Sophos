
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]

OUTPUT = ROOT / "sophos_instruction_training.zip"

paths = [
    "src",
    "scripts/train_instruction.py",
    "configs/instruction_training.json",
    "artifacts/models/sophos-v2-base",
    "data/instruction/tokenized"
]

with ZipFile(
    OUTPUT, "w", ZIP_DEFLATED
) as archive:

    for name in paths:

        path = ROOT / name

        assert path.exists(), f"Missing: {name}"

        files = (
            path.rglob("*")
            if path.is_dir()
            else [path]
        )

        for file in files:

            if (
                file.is_file()
                and "__pycache__" not in file.parts
                and file.suffix != ".pyc"
            ):

                archive.write(
                    file,
                    file.relative_to(ROOT).as_posix()
                )

with ZipFile(OUTPUT) as archive:

    assert archive.testzip() is None

    assert all(
        "\\" not in name
        for name in archive.namelist()
    )

print("PACKAGE CREATED")
print("File:", OUTPUT)
print(f"Size: {OUTPUT.stat().st_size / 1024**2:.2f} MiB")
