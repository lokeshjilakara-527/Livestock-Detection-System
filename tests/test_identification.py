import numpy as np

from src.identification.animal_registry import Profile
from src.identification.identity_matcher import IdentityMatcher


def unit(v):
    v = np.array(v, dtype=float)
    return v / np.linalg.norm(v)


def make_matcher():
    p1 = Profile("COW001", "Lakshmi", "cow", "Nellore",
                 np.stack([unit([1, 0, 0]), unit([0.9, 0.1, 0])]))
    p2 = Profile("COW002", "Gowri", "cow", None, np.stack([unit([0, 1, 0])]))
    return IdentityMatcher([p1, p2], threshold=0.8, margin=0.05)


def test_known_animal_is_matched():
    res = make_matcher().match(unit([1, 0.05, 0]), "cow")
    assert res.status == "registered" and res.animal_id == "COW001"


def test_unrelated_animal_is_unknown():
    assert make_matcher().match(unit([0, 0, 1]), "cow").status == "unknown"


def test_other_species_is_never_matched():
    assert make_matcher().match(unit([1, 0, 0]), "goat").status == "unknown"