
from pathlib import Path
import random
import shutil

SOURCE = Path(r"C:\Users\lokes\Downloads\Wildlife\animals\animals")
DEST = Path("data/wildlife_classification")

# Start with these wildlife categories.
# "monkey" and "jackal" are not available as exact folders.
CLASSES = [
    "boar",
    "deer",
    "fox",
    "wolf",
    "coyote",
    "bear",
    "hyena",
    "leopard",
    "lion",
    "tiger",
    "antelope",
    "badger",
    "raccoon",
    "reindeer",
    "rhinoceros",
    "otter",
    "panda",
    "porcupine",
    "possum",
    "elephant",
    "chimpanzee",
    "gorilla",
    "orangutan",
]

random.seed(42)
valid_extensions = {".jpg", ".jpeg", ".png", ".webp"}

for animal in CLASSES:
    source_folder = SOURCE / animal

    if not source_folder.is_dir():
        print(f"Skipping missing class: {animal}")
        continue

    images = [
        p for p in source_folder.iterdir()
        if p.is_file() and p.suffix.lower() in valid_extensions
    ]

    random.shuffle(images)

    if len(images) < 10:
        print(f"Skipping {animal}: only {len(images)} images")
        continue

    # 70% training, 15% validation, 15% testing.
    n = len(images)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)

    splits = {
        "train": images[:train_end],
        "val": images[train_end:val_end],
        "test": images[val_end:],
    }

    for split, files in splits.items():
        output_folder = DEST / split / animal
        output_folder.mkdir(parents=True, exist_ok=True)

        for image_path in files:
            shutil.copy2(image_path, output_folder / image_path.name)

    print(
        f"{animal:15} total={n:3} "
        f"train={len(splits['train']):2} "
        f"val={len(splits['val']):2} "
        f"test={len(splits['test']):2}"
    )

print(f"\nDataset created at: {DEST.resolve()}")
