import csv
import hashlib
import math
from collections import Counter
from importlib.resources import files

from synthonor import example_space_path


def test_versioned_demo(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    path = example_space_path()
    assert path.name == "uspto_demo_1m_v1.tsv"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == (
        "279a0a8ded3cb6370b17c314e6f516a9d5a4f23d2dc6f498bc7cee0333cb5a5b"
    )
    schema = files("synthonor.data").joinpath("uspto_demo_1m_v1.reactions.tsv")
    assert hashlib.sha256(schema.read_bytes()).hexdigest() == (
        "64b8a099d316d66f3057bf639fea5a36e4cd5a7802042322081aea6997d291db"
    )
    with schema.open("r", encoding="utf-8") as f:
        groups = {r["reaction_id"]: int(r["components"]) for r in csv.DictReader(f, delimiter="\t")}
    with path.open(encoding="utf-8") as f:
        slots = Counter((r["reaction_id"], int(r["position"])) for r in csv.DictReader(f, delimiter="\t"))
    assert Counter(groups.values()) == {2: 30, 3: 2}
    assert sum(slots.values()) == 11570
    assert sum(math.prod(slots[g, i + 1] for i in range(k)) for g, k in groups.items()) == 1000000
