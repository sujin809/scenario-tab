"""Public artifact checks. Regeneration and array equality checks use private inputs."""
from pathlib import Path
from base64 import b64decode
from io import BytesIO
import re

import fitz
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent
source = pd.read_csv(ROOT.parent / "2026-12-27-low-density/results/coverage.csv")
audit = pd.read_csv(ROOT / "coverage.csv")
expected = {"Credit": (24066, 15, 20, 23), "Adult": (42344, 6, 12, 12), "Shoppers": (10347, 7, 16, 16)}
assert len(audit) == 12
for name, (n, core, expanded, all_columns) in expected.items():
    part = audit[audit.dataset == name].set_index(["features", "added"], verify_integrity=True)
    prior = source[source.dataset == name].set_index("arm")
    for key, size in (("clustering", core), ("expanded", expanded)):
        assert part.loc[key].base_hits.nunique() == 1
        for added, old_method in (("Type 1", "extra"), ("Type 2", "sparse")):
            row = part.loc[key, added]
            assert row.dimensions == size and row.held == prior.loc[old_method, "held"]
            assert row.base_hits + row.additional_hits == row.covered <= row.held
            assert abs(row.covered / row.held - row.coverage) < 1e-12
            if key == "clustering":
                assert row.covered == prior.loc[old_method, "total_hits"]
with fitz.open(ROOT / "Joint_UMAP.pdf") as summary, fitz.open(ROOT / "Joint_UMAP_by_dataset.pdf") as pages:
    assert len(summary) == 1 and len(pages) == 3
    for page, (name, (n, core, _, total)) in zip(pages, expected.items(), strict=True):
        for panel in [page, summary[0]]:
            text = " ".join(panel.get_text().split())
            if name == "Credit":
                assert "incl. September" in text
            for label in [name, f"{n:,} real training rows", f"Clustering features ({core})",
                          f"All shared attributes ({total})", "Type 1 (10,000)", "Type 2 (10,000)"]:
                assert label in text, label
for name in [*expected, "Joint_UMAP"]:
    with Image.open(ROOT / "figures" / (name + ".png")) as im:
        assert im.width >= 2800
        im.verify()
html = (ROOT / "Joint_UMAP.html").read_text()
assert "<script" not in html and "https://" not in html
imgs = re.findall(r'src="data:image/png;base64,([^"]+)"', html)
assert len(imgs) == 18 and html.count('type="checkbox"') == 3
for img in imgs:
    with Image.open(BytesIO(b64decode(img))) as layer:
        assert layer.size == (1270, 852) and layer.mode == "RGBA"
        assert 0 < np.count_nonzero(np.asarray(layer)[:, :, 3]) < 1270 * 852
print("Verified coverage, two PDFs, four PNGs and 18 independent display layers.")
