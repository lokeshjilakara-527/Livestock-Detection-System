"""Register animals and manage reference images, embeddings and identity matching."""

import re
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from pymongo.errors import DuplicateKeyError

from src.database.mongodb import get_database
from src.utils.config_loader import PROJECT_ROOT
from src.utils.logging_config import get_logger


logger = get_logger(__name__)

REGISTERED_DIR = PROJECT_ROOT / "data" / "registered"


@dataclass
class Profile:
    """Represents a registered animal and its reference embeddings."""

    animal_id: str
    name: Optional[str]
    species: str
    breed: Optional[str]
    embeddings: np.ndarray


class AnimalRegistry:
    """Manage animal registration and identity reference profiles."""

    def __init__(self, engine=None):
        self.db = get_database()
        self.animals = self.db["registered_animals"]

    # ======================================================
    # REGISTER AN ANIMAL
    # ======================================================

    def register(
        self,
        animal_id: str,
        name: str,
        species: str,
        breed: str,
        images: list,
        extractor,
    ) -> str:

        animal_id = (animal_id or "").strip().upper()
        name = (name or "").strip()
        species = (species or "").strip().lower()
        breed = (breed or "").strip()

        if not re.fullmatch(r"[A-Z0-9_-]{2,50}", animal_id):
            raise ValueError("Invalid Animal ID.")

        if not name:
            raise ValueError("Animal name is required.")

        if not species:
            raise ValueError("Species is required.")

        if not isinstance(images, (list, tuple)) or len(images) < 2:
            raise ValueError("At least 2 reference images are required.")

        existing = self.animals.find_one({"animal_id": animal_id})

        if existing:
            raise ValueError(
                f"Animal ID {animal_id} is already registered."
            )

        REGISTERED_DIR.mkdir(parents=True, exist_ok=True)

        destination = REGISTERED_DIR / animal_id

        temp_destination = (
            REGISTERED_DIR / f".{animal_id}_registration_temp"
        )

        if destination.exists():
            raise ValueError(
                f"Registration folder already exists for {animal_id}. "
                "Please inspect it before registering again."
            )

        if temp_destination.exists():
            shutil.rmtree(temp_destination)

        temp_destination.mkdir(parents=True)

        embeddings = []
        saved_paths = []
        destination_created = False

        try:
            for index, image_path in enumerate(images):

                image_path = Path(image_path)
                image = cv2.imread(str(image_path))

                if image is None:
                    logger.warning("Cannot read image: %s", image_path)
                    continue

                height, width = image.shape[:2]

                if width < 48 or height < 48:
                    logger.warning("Image too small: %s", image_path)
                    continue

                embedding = extractor.embed_bgr(image)

                if embedding is None:
                    continue

                embedding = np.asarray(
                    embedding,
                    dtype=np.float32
                ).reshape(-1)

                if not np.all(np.isfinite(embedding)):
                    logger.warning("Invalid embedding: %s", image_path)
                    continue

                output_name = f"ref_{index:02d}.jpg"
                output_path = temp_destination / output_name

                if not cv2.imwrite(str(output_path), image):
                    continue

                embeddings.append(embedding)

                saved_paths.append(
                    f"data/registered/{animal_id}/{output_name}"
                )

            if len(embeddings) < 2:
                raise ValueError(
                    "At least 2 valid reference images are required."
                )

            dimensions = {
                embedding.shape for embedding in embeddings
            }

            if len(dimensions) != 1:
                raise ValueError(
                    "Reference embeddings have inconsistent dimensions."
                )

            embedding_array = np.stack(
                embeddings
            ).astype(np.float32)

            np.save(
                temp_destination / "embeddings.npy",
                embedding_array
            )

            # Move prepared images and embeddings into permanent folder.
            temp_destination.rename(destination)
            destination_created = True

            # Save animal record in MongoDB.
            document = {
                "animal_id": animal_id,
                "name": name,
                "species": species,
                "breed": breed or None,
                "gender": None,
                "age_years": None,
                "date_of_birth": None,
                "farm_location": None,
                "registered_at": datetime.now(timezone.utc),
                "reference_image_paths": "\n".join(saved_paths),
                "profile_status": "active",
            }

            result = self.animals.insert_one(document)

            logger.info(
                "Registered animal: %s (%s), with %d images",
                name,
                animal_id,
                len(saved_paths)
            )

            return str(result.inserted_id)

        except DuplicateKeyError as exc:
            raise ValueError(
                f"Animal ID {animal_id} is already registered."
            ) from exc

        except Exception:
            # Clean only files created by this failed registration.
            if destination_created and destination.exists():
                shutil.rmtree(destination)

            if temp_destination.exists():
                shutil.rmtree(temp_destination)

            raise

    # ======================================================
    # LOAD REGISTERED ANIMAL PROFILES
    # ======================================================

    def load_profiles(self) -> list[Profile]:

        profiles = []

        animals = self.animals.find({
            "profile_status": "active"
        })

        for animal in animals:

            animal_id = animal["animal_id"]

            embedding_path = (
                REGISTERED_DIR
                / animal_id
                / "embeddings.npy"
            )

            if not embedding_path.is_file():
                logger.warning(
                    "Missing embeddings for %s",
                    animal_id
                )
                continue

            try:
                embeddings = np.load(
                    embedding_path,
                    allow_pickle=False
                )

                if (
                    embeddings.ndim != 2
                    or len(embeddings) == 0
                    or not np.all(np.isfinite(embeddings))
                ):
                    logger.warning(
                        "Invalid embeddings for %s",
                        animal_id
                    )
                    continue

                profiles.append(
                    Profile(
                        animal_id=animal_id,
                        name=animal.get("name"),
                        species=animal.get("species", ""),
                        breed=animal.get("breed"),
                        embeddings=embeddings,
                    )
                )

            except (OSError, ValueError) as exc:
                logger.warning(
                    "Could not load embeddings for %s: %s",
                    animal_id,
                    exc
                )

        logger.info(
            "Loaded %d animal profiles",
            len(profiles)
        )

        return profiles

    # ======================================================
    # FIND POSSIBLE DUPLICATE PHYSICAL ANIMALS
    # ======================================================

    def find_similar_animals(
        self,
        images: list,
        extractor,
        species: str,
        exclude_animal_id: str = None,
    ) -> list:

        species = (species or "").strip().lower()

        if not isinstance(images, (list, tuple)) or not images:
            raise ValueError("At least one image is required.")

        query_embeddings = []

        for image_path in images:

            image = cv2.imread(str(image_path))

            if image is None:
                logger.warning(
                    "Cannot read comparison image: %s",
                    image_path
                )
                continue

            embedding = extractor.embed_bgr(image)

            if embedding is None:
                continue

            embedding = np.asarray(
                embedding,
                dtype=np.float32
            ).reshape(-1)

            if not np.all(np.isfinite(embedding)):
                continue

            norm = float(np.linalg.norm(embedding))

            if norm <= 1e-12:
                continue

            query_embeddings.append(embedding / norm)

        if not query_embeddings:
            raise ValueError(
                "Could not generate valid embeddings from uploaded images."
            )

        query_embeddings = np.stack(query_embeddings)

        candidates = []

        excluded_id = (
            exclude_animal_id.strip().upper()
            if exclude_animal_id
            else None
        )

        for profile in self.load_profiles():

            if profile.species.lower() != species:
                continue

            if excluded_id and profile.animal_id == excluded_id:
                continue

            stored = np.asarray(
                profile.embeddings,
                dtype=np.float32
            )

            if (
                stored.ndim != 2
                or stored.shape[1] != query_embeddings.shape[1]
                or not np.all(np.isfinite(stored))
            ):
                continue

            stored_norms = np.linalg.norm(
                stored,
                axis=1,
                keepdims=True
            )

            valid = stored_norms[:, 0] > 1e-12

            if not np.any(valid):
                continue

            stored = stored[valid] / stored_norms[valid]

            similarities = query_embeddings @ stored.T

            best_per_image = similarities.max(axis=1)

            strongest = np.sort(best_per_image)[::-1]
            top_count = min(3, len(strongest))

            score = float(
                np.mean(strongest[:top_count])
            )

            candidates.append({
                "animal_id": profile.animal_id,
                "name": profile.name,
                "species": profile.species,
                "similarity_score": round(score, 4),
                "matched_images": int(len(best_per_image)),
            })

        candidates.sort(
            key=lambda item: item["similarity_score"],
            reverse=True
        )

        return candidates

    # ======================================================
    # UPDATE AN ANIMAL
    # ======================================================

    def update_animal(
        self,
        animal_id: str,
        name: Optional[str] = None,
        breed: Optional[str] = None,
    ):

        animal_id = (animal_id or "").strip().upper()

        if not re.fullmatch(r"[A-Z0-9_-]{2,50}", animal_id):
            raise ValueError("Invalid Animal ID.")

        if name is not None and not name.strip():
            raise ValueError("Animal name cannot be empty.")

        updates = {}

        if name is not None:
            updates["name"] = name.strip()

        if breed is not None:
            updates["breed"] = breed.strip() or None

        result = self.animals.update_one(
            {"animal_id": animal_id},
            {"$set": updates}
        )

        if result.matched_count == 0:
            raise ValueError(
                f"Animal {animal_id} was not found."
            )

        animal = self.animals.find_one({
            "animal_id": animal_id
        })

        logger.info(
            "Updated animal profile: %s",
            animal_id
        )

        return {
            "success": True,
            "animal_id": animal["animal_id"],
            "name": animal.get("name"),
            "species": animal.get("species"),
            "breed": animal.get("breed"),
            "message": "Animal details updated successfully.",
        }

    # ======================================================
    # DELETE AN ANIMAL
    # ======================================================

    def delete_animal(self, animal_id: str):

        animal_id = (animal_id or "").strip().upper()

        if not re.fullmatch(r"[A-Z0-9_-]{2,50}", animal_id):
            raise ValueError("Invalid Animal ID.")

        animal = self.animals.find_one({
            "animal_id": animal_id
        })

        if animal is None:
            raise ValueError(
                f"Animal {animal_id} was not found."
            )

        # Preserve historical records and remove animal association.
        self.db["detection_records"].update_many(
            {"animal_id": animal_id},
            {"$set": {"animal_id": None}}
        )

        self.db["intrusion_events"].update_many(
            {"animal_id": animal_id},
            {"$set": {"animal_id": None}}
        )

        self.db["temperature_records"].update_many(
            {"animal_id": animal_id},
            {"$set": {"animal_id": None}}
        )

        self.animals.delete_one({
            "animal_id": animal_id
        })

        # Remove only this animal's embedding folder.
        animal_folder = REGISTERED_DIR / animal_id

        files_removed = True

        try:
            if animal_folder.exists():
                shutil.rmtree(animal_folder)

        except OSError:
            files_removed = False

            logger.exception(
                "Database profile deleted, but folder cleanup failed: %s",
                animal_folder
            )

        logger.info(
            "Deleted animal profile: %s",
            animal_id
        )

        return {
            "success": True,
            "message": f"Animal {animal_id} deleted successfully.",
            "animal_id": animal_id,
            "name": animal.get("name"),
            "files_removed": files_removed,
        }