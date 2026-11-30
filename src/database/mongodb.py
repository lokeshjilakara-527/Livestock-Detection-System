
import os
from functools import lru_cache

import certifi
from dotenv import load_dotenv
from pymongo import MongoClient, ASCENDING, DESCENDING
from pymongo.database import Database

from src.utils.config_loader import PROJECT_ROOT


# Load environment variables from the project .env file
load_dotenv(PROJECT_ROOT / ".env", override=True)


@lru_cache(maxsize=1)
def get_mongo_client() -> MongoClient:
    """
    Create and return a cached MongoDB Atlas client.
    """

    uri = os.getenv("MONGODB_URI")

    if not uri:
        raise RuntimeError("MONGODB_URI is missing from .env")

    client = MongoClient(
        uri,
        tls=True,
        tlsCAFile=certifi.where(),
        serverSelectionTimeoutMS=15000,
        connectTimeoutMS=15000,
        socketTimeoutMS=30000,
        retryWrites=True,
    )

    return client


def get_database() -> Database:
    """
    Return the LiveStock database.
    """

    database_name = os.getenv("MONGODB_DATABASE", "livestock")

    return get_mongo_client()[database_name]


def initialize_collections() -> None:
    """
    Create required collections and indexes if they do not exist.
    """

    db = get_database()

    collections = {
        "registered_animals": [],
        "detection_records": [("timestamp", DESCENDING)],
        "intrusion_events": [("timestamp", DESCENDING)],
        "temperature_records": [("timestamp", DESCENDING)],
    }

    existing = set(db.list_collection_names())

    for name, indexes in collections.items():

        if name not in existing:
            db.create_collection(name)

        for field, direction in indexes:
            db[name].create_index([(field, direction)])

    # Ensure animal_id has a unique index
    animal_collection = db["registered_animals"]

    indexes = list(animal_collection.list_indexes())

    existing_index = next(
        (idx for idx in indexes if idx["name"] == "animal_id_1"),
        None,
    )

    if existing_index and not existing_index.get("unique", False):
        animal_collection.drop_index("animal_id_1")

    animal_collection.create_index(
        [("animal_id", ASCENDING)],
        unique=True,
    )


def close_mongo_connection() -> None:
    """
    Close the MongoDB connection and clear the cached client.
    """

    if get_mongo_client.cache_info().currsize:
        get_mongo_client().close()
        get_mongo_client.cache_clear()
