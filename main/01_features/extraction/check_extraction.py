"""Check of the indicator extraction: footprints -> tessellation cells -> 25 indicators -> values as analysed.

Manuscript items: SI Section S1 (reproducibility of the tessellation) and the
Data and Code availability statements.

For every site the tessellation cells and the 25 indicators are computed with the
released functions (favela_xai.features.tessellate, compute_indicators) and
compared, building by building, with the per-building table of the analysis
(products.features_gpkg). Two ways to obtain the cells (--cells):
  regenerate   tessellate the footprints again (default). Run it in the extraction
               environment of requirements-extraction.txt; other library versions draw
               slightly different cells.
  archived     use the distributed cells (<site>_tessellation.gpkg). This works in the
               extraction environment and in the analysis environment (environment.yml).

A value agrees when it differs by at most 1e-6, absolutely or relative to the
analysed value; values missing in both tables agree. ALLOWED gives, per indicator,
the number of the 188,292 buildings that may differ: none for seven of the eight
indicators that use the cells. The exceptions are near-ties that floating-point
rounding resolves differently from one machine to another: the minimum-area rectangle
of a few footprints (cell alignment, equivalent rectangular index, elongation) and the
triangulation of the building centroids (average weighted distance, which does not use
the cells). Every analysis reads the values as analysed from the table.

Inputs (outputs/main/01_features/, distributed with the per-building data)
  <site>_footprints_clean.gpkg      pre-processed footprints that enter the tessellation (188,735)
  <site>_tessellation.gpkg          tessellation cells: uID, geometry (188,292)
  <site>_buildings_features.gpkg    values as analysed
Output
  outputs/main/01_features/extraction_check_<regenerate|archived>.csv   per site and indicator:
                                    buildings, buildings that agree, largest difference
Exit code 1 if an indicator differs for more buildings than allowed or the building sets differ.

Run from the repository root (no installation of the package needed):
  python main/01_features/extraction/check_extraction.py [--cells archived] [--sites palmeras barao]
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))

from favela_xai.config import load_config                                             # noqa: E402
from favela_xai.features import MODEL_FEATURE_ORDER, compute_indicators, tessellate    # noqa: E402

TOL = 1e-6
CELL_BASED = ["adjacency", "mean_interbuilding_distance", "neighbour_dist", "num_neighbors",
              "tes_area", "CAR", "cwa", "cell_alignment"]
# buildings (of 188,292) that may differ; 0 for every indicator not listed. Observed on macOS (arm64):
# cell_alignment 14, rect_idx 2, elongation 2, avg_weighted_dist 1,001.
ALLOWED = {"cell_alignment": 40, "rect_idx": 10, "elongation": 10, "avg_weighted_dist": 2000}


def compare(new: np.ndarray, ref: np.ndarray) -> tuple[int, float]:
    """Number of agreeing values and the largest absolute difference."""
    both_missing = np.isnan(new) & np.isnan(ref)
    diff = np.where(both_missing, 0.0, np.abs(new - ref))
    ok = (diff <= TOL) | (diff <= TOL * np.abs(ref))
    return int(ok.sum()), float(np.nanmax(diff)) if len(diff) else 0.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cells", choices=["regenerate", "archived"], default="regenerate")
    ap.add_argument("--sites", nargs="+")
    args = ap.parse_args()
    cfg = load_config()
    sites = args.sites or cfg.sites
    folder = Path(cfg.product("features_gpkg", site=sites[0])).parent
    import libpysal
    import momepy
    print(f"momepy {momepy.__version__}, libpysal {libpysal.__version__}, shapely {shapely.__version__}, "
          f"GEOS {'.'.join(map(str, shapely.geos_version))}; cells: {args.cells}")

    rows, failed = [], []
    for site in sites:
        ref = gpd.read_file(cfg.require_product("features_gpkg", site=site)).sort_values("uID").reset_index(drop=True)
        cell_path = folder / f"{site}_tessellation.gpkg"
        stored = gpd.read_file(cell_path).set_index("uID") if cell_path.exists() else None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if args.cells == "regenerate":
                kept, cells, _, report = tessellate(gpd.read_file(cfg.require_product("footprints_clean", site=site)), cfg)
                note = f"{report['tessellation_input']:,} footprints, {report['tessellation_kept']:,} cells"
                if set(kept["uID"]) != set(ref["uID"]):
                    failed.append(f"{site}: {len(kept):,} buildings kept, not the {len(ref):,} analysed ({report})")
                    continue
                if stored is not None and set(stored.index) == set(cells.index):
                    same = shapely.equals_exact(np.asarray(cells.geometry.values, dtype=object),
                                                np.asarray(stored.loc[cells.index].geometry.values, dtype=object), 0.0)
                    note += f"; identical to the distributed cells: {int(same.sum()):,}"
            else:
                if stored is None:
                    raise SystemExit(f"{cell_path} not found")
                kept = ref[["uID", ref.geometry.name]].copy()
                kept.index = pd.Index(kept["uID"].astype(int).to_numpy())
                cells = gpd.GeoDataFrame(geometry=stored.loc[kept.index].geometry.values, index=kept.index, crs=ref.crs)
                note = f"{len(cells):,} distributed cells"
            values = compute_indicators(kept, cells, cfg)
        values = values.set_axis(kept["uID"].astype(int).to_numpy(), axis=0).sort_index()
        if not np.array_equal(values.index.to_numpy(), ref["uID"].to_numpy()):
            failed.append(f"{site}: the buildings differ from those analysed")
            continue
        print(f"{site:24s} {note}", flush=True)
        for f in MODEL_FEATURE_ORDER:
            agree, largest = compare(values[f].to_numpy(float), ref[f].to_numpy(float))
            rows.append(dict(site=site, indicator=f, cell_based=f in CELL_BASED, buildings=len(ref), agree=agree,
                             differ=len(ref) - agree, largest_difference=largest))

    R = pd.DataFrame(rows)
    R.to_csv(folder / f"extraction_check_{args.cells}.csv", index=False)
    T = R.groupby("indicator", sort=False).agg(cell_based=("cell_based", "first"), buildings=("buildings", "sum"),
                                               differ=("differ", "sum"), largest_difference=("largest_difference", "max"))
    T["allowed"] = [ALLOWED.get(f, 0) for f in T.index]
    print(T.sort_values(["cell_based", "differ"], ascending=[False, False]).to_string())
    failed += [f"{f}: {r.differ} buildings differ (allowed {r.allowed})" for f, r in T.iterrows() if r.differ > r.allowed]
    if failed:
        raise SystemExit("CHECK FAILED\n  " + "\n  ".join(failed))
    print("CHECK PASSED: the extraction reproduces the values as analysed")


if __name__ == "__main__":
    main()
