"""Check the public aggregates and figure files without reading any individual records."""
import csv
from pathlib import Path
import re
import struct

ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT / name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


split, = read("credit_split.csv")
size = {k: int(v) for k, v in split.items()}
assert size["old_train"] == size["both"] + size["only_old"] == 21847
assert size["current_train"] == size["both"] + size["only_current"] == 24066
assert sum(size[k] for k in ["only_old", "only_current", "both", "neither"]) == size["total"] == 30000
assert 0 <= size["current_above_cutoff"] <= size["only_current"]

panels = {p["dataset"]: p for p in read("../2026-12-27-main-umap/results/panels.csv")
          if p["main"] == "True"}
selected = {s["dataset"]: s for s in read("../2026-12-27-low-density/results/selection.csv")
            if s["arm"] == "sparse"}
records = read("coordinates.csv")
assert len(records) == 3 and set(panels) == set(selected) == {r["dataset"] for r in records}
for r in records:
    name = r["dataset"]
    assert r["real_unchanged"] == panels[name]["train"]
    assert r["type1_unchanged"] == panels[name]["type1"] == "3000"
    assert float(r["max_coordinate_change"]) == 0
    assert r["type1_added"] == "7000" and r["type2_shown"] == selected[name]["added"] == "10000"
    assert r["type2_low"] == selected[name]["low_count"]
    assert r["scenarios"] == ("2" if name == "Credit" else "1")

maps = read("credit_density.csv")
assert [m["map"] for m in maps] == ["fixed", "joint_history", "joint_attributes"]
assert maps[0]["type2_low"] == selected["Credit"]["low_count"]
for row in maps:
    common = int(row["low_on_both"])
    first, new = int(maps[0]["type2_low"]), int(row["type2_low"])
    assert 0 <= common <= min(first, new) <= max(first, new) <= int(row["type2"]) == 10000
    assert 0 <= first + new - common <= 10000
    assert first + new - 2 * common == int(row["changed"])
for title, count in [("Shared_UMAP", 3), ("Joint_UMAP", 3), ("Credit_comparison", 1)]:
    data = (ROOT / (title + ".pdf")).read_bytes()
    assert data.startswith(b"%PDF") and data.rstrip().endswith(b"%%EOF")
    assert len(re.findall(rb"/Type /Page\b", data)) == count
files = [name + suffix for name in panels for suffix in ["", "_joint"]]
for stem in files + ["Credit_attributes", "Credit_comparison"]:
    with (ROOT / "figures" / (stem + ".png")).open("rb") as f:
        header = f.read(24)
    assert header.startswith(b"\x89PNG")
    width, height = struct.unpack(">II", header[16:24])
    assert width >= 3300 and height >= 1300
print("Verified three frozen and three joint maps, the Credit diagnostic, split and density counts.")
