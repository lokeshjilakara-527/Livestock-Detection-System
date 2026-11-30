
from pathlib import Path
import cv2
import math

import matplotlib.pyplot as plt

ROOT = Path("data/registered")
OUTPUT = Path("outputs/combined_identity_test/reports")

OUTPUT.mkdir(parents=True, exist_ok=True)

animal_folders = ["COW002", "COW369", "SHEEP001"]

for animal_id in animal_folders:
    folder = ROOT / animal_id
    images = sorted(
        list(folder.glob("*.jpg")) +
        list(folder.glob("*.jpeg")) +
        list(folder.glob("*.png"))
    )

    if not images:
        print(f"No images found for {animal_id}")
        continue

    columns = 4
    rows = math.ceil(len(images) / columns)

    fig, axes = plt.subplots(
        rows, columns,
        figsize=(16, 4 * rows)
    )

    axes = axes.flatten() if hasattr(axes, "flatten") else [axes]

    print(f"\n{animal_id}: {len(images)} images")

    for index, image_path in enumerate(images):
        image = cv2.imread(str(image_path))

        if image is None:
            print("Could not read:", image_path.name)
            axes[index].axis("off")
            continue

        height, width = image.shape[:2]
        print(
            f"{image_path.name}: "
            f"{width} x {height}"
        )

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        axes[index].imshow(image)
        axes[index].set_title(image_path.name)
        axes[index].axis("off")

    for index in range(len(images), len(axes)):
        axes[index].axis("off")

    fig.suptitle(
        f"Registered Animal: {animal_id}",
        fontsize=16
    )
    fig.tight_layout()

    output_path = OUTPUT / f"{animal_id}_contact_sheet.jpg"
    fig.savefig(output_path, dpi=120)
    plt.close(fig)

    print("Saved:", output_path)

print("\nInspection completed.")

