import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from datetime import datetime
from sqlalchemy.orm import Session

from src.database.db import make_engine
from src.database.models import RegisteredAnimal
from src.database.mongodb import get_database

def migrate_animals():
    engine = make_engine()
    mongo_db = get_database()

    sqlite_session = Session(engine)

    try:
        animals = sqlite_session.query(RegisteredAnimal).all()

        collection = mongo_db["registered_animals"]

        migrated = 0

        for animal in animals:
            document = {
                "sqlite_id": animal.id,
                "animal_id": animal.animal_id,
                "name": animal.name,
                "species": animal.species,
                "breed": animal.breed,
                "gender": animal.gender,
                "age_years": animal.age_years,
                "date_of_birth": animal.date_of_birth,
                "farm_location": animal.farm_location,
                "registered_at": animal.registered_at,
                "reference_image_paths": animal.reference_image_paths,
                "profile_status": animal.profile_status,
                "migrated_at": datetime.utcnow(),
            }

            result = collection.update_one(
                {"animal_id": animal.animal_id},
                {"$setOnInsert": document},
                upsert=True,
            )

            if result.upserted_id:
                migrated += 1
                print(f"Migrated: {animal.animal_id} - {animal.name}")
            else:
                print(f"Already exists: {animal.animal_id} - skipped")

        print("\nMigration completed.")
        print("New records migrated:", migrated)
        print("MongoDB total animals:", collection.count_documents({}))

    finally:
        sqlite_session.close()
        engine.dispose()


if __name__ == "__main__":
    migrate_animals()