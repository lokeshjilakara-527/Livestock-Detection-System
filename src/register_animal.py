
"""Register a new animal or list registered animals.

Register:
python -m src.register_animal --id NEWCOW001 --name Meena --species cow --images "outputs/crops/track_348/*.jpg"

List:
python -m src.register_animal --list
"""

import argparse
import glob
import sys

from src.database.db import session_scope
from src.database.models import RegisteredAnimal
from src.identification.animal_registry import AnimalRegistry
from src.identification.embedding_extractor import (
    EmbeddingExtractor,
    resolve_device,
)
from src.utils.config_loader import load_yaml


def main() -> int:
    parser = argparse.ArgumentParser(
        description="LiveStock animal registration utility"
    )

    parser.add_argument("--id")
    parser.add_argument("--name")
    parser.add_argument("--species")
    parser.add_argument("--breed")
    parser.add_argument("--gender")
    parser.add_argument("--age", type=float)
    parser.add_argument("--images", nargs="+")
    parser.add_argument("--list", action="store_true")

    args = parser.parse_args()

    registry = AnimalRegistry()

    # List registered animals
    if args.list:
        with session_scope(registry.engine) as session:
            animals = session.query(RegisteredAnimal).all()

            if not animals:
                print("No registered animals found.")
                return 0

            for animal in animals:
                print(
                    f"{animal.animal_id:<12} "
                    f"{animal.name or '-':<15} "
                    f"{animal.species:<10} "
                    f"{animal.breed or '-':<15} "
                    f"{animal.profile_status}"
                )

        return 0

    # Validate required fields
    if not all([args.id, args.name, args.species, args.images]):
        parser.error(
            "Registration requires --id, --name, "
            "--species and --images."
        )

    species = args.species.strip().lower()
    animal_id = args.id.strip().upper()

    # Validate species
    classes = load_yaml("classes.yaml")
    allowed = classes["livestock"]

    if species not in allowed:
        print(f"Invalid species. Allowed: {allowed}")
        return 1

    # Check whether ID already exists
    with session_scope(registry.engine) as session:
        existing = session.query(RegisteredAnimal).filter_by(
            animal_id=animal_id
        ).first()

        if existing:
            print(
                f"Animal ID {animal_id} already exists. "
                "Use the approved reference-addition workflow instead."
            )
            return 1

    # Resolve image paths
    files = []

    for pattern in args.images:
        files.extend(glob.glob(pattern))

    files = sorted(set(files))

    if len(files) < 2:
        print("At least two reference images are required.")
        return 1

    print("\nAnimal registration details")
    print("---------------------------")
    print(f"ID:      {animal_id}")
    print(f"Name:    {args.name}")
    print(f"Species: {species}")
    print(f"Breed:   {args.breed or 'Unknown'}")
    print(f"Images:  {len(files)}")

    confirm = input(
        "\nConfirm registration? (yes/no): "
    ).strip().lower()

    if confirm != "yes":
        print("Registration cancelled.")
        return 0

    # Generate embeddings and register
    try:
        config = load_yaml("detection.yaml")
        device = resolve_device(config["device"])

        extractor = EmbeddingExtractor(device)

        registry.register(
            animal_id=animal_id,
            name=args.name.strip(),
            species=species,
            images=files,
            extractor=extractor,
            breed=args.breed,
            gender=args.gender,
            age_years=args.age,
        )

        print(
            f"\nSuccessfully registered "
            f"{args.name} ({animal_id})."
        )

    except (ValueError, OSError) as exc:
        print(f"Registration failed: {exc}")
        return 1

    except Exception as exc:
        print(f"Unexpected registration error: {exc}")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
