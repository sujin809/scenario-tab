"""Check the public aggregates and figure files without reading any individual records."""
import csv
from pathlib import Path
import re
import struct

import fitz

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

for name in panels:
    maps = read(f"{name.lower()}_density.csv")
    core = "joint_history" if name == "Credit" else "joint_core"
    assert [m["map"] for m in maps] == ["fixed", core, "joint_attributes"]
    assert maps[0]["type2_low"] == selected[name]["low_count"]
    assert abs(float(maps[0]["radius"]) - float(selected[name]["radius"])) < 1e-12
    for row in maps:
        common = int(row["low_on_both"])
        first, new = int(maps[0]["type2_low"]), int(row["type2_low"])
        assert 0 <= common <= min(first, new) <= max(first, new) <= int(row["type2"]) == 10000
        assert 0 <= first + new - common <= 10000
        assert first + new - 2 * common == int(row["changed"])

pdfs = [("Shared_UMAP", 3), ("Joint_UMAP", 3)]
for title, count in pdfs + [(f"{name}_comparison", 1) for name in panels]:
    data = (ROOT / (title + ".pdf")).read_bytes()
    assert data.startswith(b"%PDF") and data.rstrip().endswith(b"%%EOF")
    assert len(re.findall(rb"/Type /Page\b", data)) == count

with fitz.open(ROOT / "Same_rows_different_UMAPs.pdf") as bundle:
    assert len(bundle) == 3
    for page, name in zip(bundle, ("Credit", "Adult", "Shoppers"), strict=True):
        text = page.get_text()
        assert name in text and f"{int(panels[name]['train']):,} real rows" in text
        assert text.count("Joint map") == 2 and text.count("Fixed Type 1 map") == 1
        assert "10,000 Type 1 rows" in text and "10,000 Type 2 rows" in text
        with fitz.open(ROOT / f"{name}_comparison.pdf") as part:
            assert page.get_pixmap().samples == part[0].get_pixmap().samples

files = [name + suffix for name in panels for suffix in ["", "_joint", "_comparison"]]
for stem in files + ["Credit_attributes"]:
    with (ROOT / "figures" / (stem + ".png")).open("rb") as f:
        header = f.read(24)
    assert header.startswith(b"\x89PNG")
    width, height = struct.unpack(">II", header[16:24])
    assert width >= 3300 and height >= 1300
print("Verified three frozen maps, three joint maps, three comparison pages, split and density counts.")
