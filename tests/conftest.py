import functools
from pathlib import Path

import crimm_core as cc
import pytest

DATA = Path(__file__).parent / "data"


@functools.lru_cache
def _topology(name):
    return cc.read(DATA / f"{name}.cif.gz").conformer().topology()


@functools.lru_cache
def _ready(name):
    return cc.prepare(_topology(name)).apply()


@functools.lru_cache
def _system(name):
    return cc.ForceField.charmm36().assign(_ready(name))


@pytest.fixture
def topology():
    """The topology of a deposited entry, by its id."""
    return _topology


@pytest.fixture
def ready():
    """The same after preparation with the default choices."""
    return _ready


@pytest.fixture
def system():
    """The same with CHARMM36 applied."""
    return _system
