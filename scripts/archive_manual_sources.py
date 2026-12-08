
import json
import shutil

from pathlib import Path

config = json.loads(
    Path("configs/corpus_v2.json").read_text(
        encoding="utf-8"
    )
)

archive = Path("data/v2/archive/manual_sources")

for book in config["books"]:

    if book.get("acquisition_method") != "manual":
        continue

    for stage in ("raw", "cleaned"):

        source = (
            Path("data/v2")
            / stage
            / book["filename"]
        )

        destination = archive / stage / book["filename"]

        destination.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        if destination.exists():

            if source.read_bytes() != destination.read_bytes():
                raise ValueError(
                    f"Backup conflict: {destination}"
                )

        else:
            shutil.copy2(source, destination)

        print(f"Archived: {stage}/{book['filename']}")

print("\nBACKUP COMPLETED")
