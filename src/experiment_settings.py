import json
from functools import lru_cache
from pathlib import Path


SEED_PLACEHOLDER = "<YOUR_SEED>"
HASH_PLACEHOLDER = "<YOUR_HASH>"


@lru_cache(maxsize=1)
def _settings():
    path = Path(__file__).resolve().parents[1] / "configs" / "seeds.json"
    return json.loads(path.read_bytes())


def experiment_seed(name, value=SEED_PLACEHOLDER):
    if value == SEED_PLACEHOLDER:
        settings = _settings()
        value = settings.get(name, settings["default"])
    if type(value) is not int or not 0 <= value < 2**32:
        raise ValueError(f"Set '{name}' or 'default' in configs/seeds.json to an integer in [0, 2**32).")
    return value
