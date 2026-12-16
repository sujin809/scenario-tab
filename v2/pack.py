from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import pandas as pd

root = Path("v2")
with ZipFile(root / "SJDS_v2.zip", "w", ZIP_DEFLATED, compresslevel=6) as z:
    for pattern in [
        "sjds/*.py",
        "sjds/meta/*.json",
        "v2/*.py",
        "v2/README.md",
        "v2/requirements.txt",
        "v2/*.csv",
        "v2/SJDS_v2_Type1.png",
        "v2/out/*/*.csv",
        "v2/out/*/*.json",
        "v2/out/*/pilot/*.csv",
        "v2/out/*/*UMAP.png",
        "v2/out/*/tables/T[123]_*.csv",
    ]:
        for f in Path(".").glob(pattern):
            if f.name.startswith("T") and f.parent.name == "tables":
                assert len(pd.read_csv(f)) == 10000
            z.write(f)
with ZipFile(root / "SJDS_v2.zip") as z:
    assert (
        z.testzip() is None and len([n for n in z.namelist() if "/tables/" in n]) == 30
    )
    print(len(z.namelist()))
