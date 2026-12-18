# main/01_features/extraction: environment and check of the indicator extraction

The 25 indicators of the analysis were computed from the footprints with momepy 0.8.1,
libpysal 4.12.1 and shapely 2.0.6 (Python 3.12). Newer versions of these libraries draw
slightly different tessellation cells (later momepy releases simplify them by default):
with the versions of `environment.yml` the cell
area is within 1% of the analysed value for 98.0-99.8% of the buildings of a site, not
equal to it. This folder fixes the extraction environment and checks the result
(Supplementary Section S1).

| File | Content |
|---|---|
| `requirements-extraction.txt` | exact versions of the extraction environment |
| `check_extraction.py` | footprints → cells → 25 indicators, compared building by building with the values as analysed |

## Data

The archive of per-building data (see the paper's Data availability statement) holds, for
every site, the files read here. Unpacked at the root of the repository they sit in
`outputs/main/01_features/`:

- `<site>_footprints_clean.gpkg`: the 188,735 pre-processed footprints that enter the
  tessellation, with `label`, the 443 discarded at this stage included;
- `<site>_tessellation.gpkg`: the 188,292 tessellation cells (`uID`, geometry), generated
  in the extraction environment;
- `<site>_buildings_tessellated.gpkg`: the 188,292 buildings that have a cell, with their
  footprints (read by `appendix/S15_adjacency_sensitivity`);
- `<site>_buildings_features.gpkg`: the 25 indicators as analysed.

## Run

```bash
# regenerate the cells and the indicators from the footprints (about 25 minutes for the ten sites)
python3.12 -m venv extraction-env
extraction-env/bin/pip install -r main/01_features/extraction/requirements-extraction.txt
extraction-env/bin/python main/01_features/extraction/check_extraction.py

# recompute the indicators from the distributed cells (also in the analysis environment)
python main/01_features/extraction/check_extraction.py --cells archived
```

The analyses that use the cells read the same files: `appendix/S06_attribution_analyses/08`
(components of the adjacency ratio, SI S3 item 19 and S6) and `appendix/S15_adjacency_sensitivity`.

## Expected result

For the 188,292 buildings, in both modes:

| Indicators | Buildings that differ by more than 1e-6 |
|---|---|
| adjacency ratio, mean interbuilding distance, mean distance to neighbouring buildings, tessellation number of neighbours, tessellation cell area, compactness-weighted axis of tessellation, covered area ratio | 0 |
| cell alignment | 14 (at most 0.69 degrees) |
| equivalent rectangular index, elongation | 2 each |
| average weighted distance | 1,001 |
| the other 14 indicators | 0 |

The exceptions are near-ties that floating-point rounding can resolve differently from one
machine to another. Cell alignment, rectangular index and elongation: the footprint has two
bounding rectangles of the same least area. Average weighted distance: the Delaunay
triangulation of the building centroids, which does not use the cells; moving the centroids
by one unit in the last place (about 1e-9 m) changes it for 626 buildings. The counts were
obtained on macOS (arm64); the script allows somewhat larger numbers for these four
indicators and none for the others. Every analysis from `main/02_classification` onward
reads the values as analysed from the table, not the recomputed ones.
