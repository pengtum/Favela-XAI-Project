"""Step 9 of SI Section S13: distance to the dissolved outline of the 2013 polygons.

Manuscript items (SI Section S13 'Shared edges of adjacent favela polygons';
Methods 4.8): the analyses measure the distance to the edges of the individual
2013 polygons (config.yaml ``signed_distance.dissolve_polygons: false``), so an
edge shared by two adjacent favela polygons counts as boundary. This script
measures it to the outline of the dissolved polygons instead, the interface
between favela and non-favela ground, with the out-of-fold predictions and the
attributions of the main per-site models held fixed, and reports
* the buildings whose distance changes, by site and side;
* the misclassification rate within 6 m of the line and at 90 m or more
  (Methods 4.7; the bands of SI Table S4) and the sites in which the near rate
  exceeds the far rate;
* |dS|, x0 and w of the 25 indicators (Methods 4.8; SI Table S5).

Inputs
  outputs/main/01_features/<site>_buildings_features.gpkg (products.features_gpkg)
  outputs/main/02_classification/<site>_buildings_shap.gpkg (products.shap_gpkg)
  outputs/main/02_classification/oof_predictions.parquet (products.oof_predictions)
  data/raw/Limite_Favelas_2013/ (paths.raw.favelas_2013)

Outputs (outputs/appendix/S13_boundary_robustness/)
  dissolved_boundary_changed_buildings.csv   site, uID, side, both distances
  dissolved_boundary_error_rates.csv         near and far rates under both distances
  dissolved_boundary_transition_metrics.csv  25 indicators: |dS|, x0 and w under both distances
  dissolved_boundary_numbers.txt             the values quoted in SI S13

Run from the repository root:
    python appendix/S13_boundary_robustness/09_dissolved_boundary.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import shapely

from favela_xai.boundary import (band_index, binned_mean, boundary_lines, cross_site_profile, nearby_polygons,
                                 profile_edges, transition_metrics)
from favela_xai.config import load_config
from favela_xai.features import MODEL_FEATURE_ORDER, SHAP_COLUMNS, label_of
from favela_xai.io import read_favela_polygons, read_site_features, read_site_shap, write_table, write_text
from favela_xai.labels import label_to_int

VARIANTS = {"edges": False, "outline": True}     # edges of the individual polygons | dissolved outline
TOL_M = 1e-9                                     # distances that differ by more than this are counted as changed


def site_distances(cfg, site: str, polygons, pad: float) -> pd.DataFrame:
    """uID, side and the signed centroid distance to the polygon edges and to the dissolved outline."""
    g = read_site_features(cfg, site, columns=["uID", "label"])
    fav = label_to_int(g["label"]).astype(bool)
    near = nearby_polygons(polygons.to_crs(g.crs), g.total_bounds, pad)
    centroids = shapely.centroid(np.asarray(g.geometry.values, dtype=object))
    out = pd.DataFrame({"site": site, "uID": g["uID"].to_numpy(), "is_favela": fav})
    for name, dissolve in VARIANTS.items():
        d = shapely.distance(centroids, boundary_lines(near, dissolve))
        out[f"dist_{name}"] = np.where(fav, -d, d)
    return out


def main() -> None:
    cfg = load_config()
    out = cfg.output_dir(__file__)
    pad = float(cfg.get("signed_distance.polygon_search_pad_m"))
    bands = [float(v) for v in cfg.get("boundary_errors.band_edges_m")]
    near_band, far_band = cfg.get("boundary_errors.near_far_bands")
    edges, centres = profile_edges(cfg)
    min_n = int(cfg.get("boundary_profiles.min_buildings_per_site_bin"))

    polygons = read_favela_polygons(cfg, 2013)
    D = pd.concat([site_distances(cfg, s, polygons, pad) for s in cfg.sites], ignore_index=True)
    oof = pd.read_parquet(cfg.require_product("oof_predictions"))
    D = D.merge(oof[["site", "uID", "error"]], on=["site", "uID"], how="left", validate="one_to_one")
    if D["error"].isna().any():
        raise SystemExit("out-of-fold predictions missing for some buildings; run main/02_classification/03")
    D["error"] = D["error"].astype(bool)

    changed = D[(D["dist_outline"] - D["dist_edges"]).abs() > TOL_M]
    write_table(changed.assign(side=np.where(changed["is_favela"], "favela", "formal"))
                .drop(columns=["is_favela", "error"]), out / "dissolved_boundary_changed_buildings.csv")
    by_site = changed["site"].value_counts().to_dict()
    lines = [f"buildings whose distance changes: {len(changed)} of {len(D):,} ({by_site}); "
             f"on the favela side: {int(changed['is_favela'].sum())}"]

    # misclassification rates (fixed out-of-fold predictions)
    rows = []
    for name in VARIANTS:
        b = band_index(D[f"dist_{name}"].abs().to_numpy(), bands)
        n, k = {}, {}
        for lab, i in (("near", near_band), ("far", far_band)):
            n[lab], k[lab] = int((b == i).sum()), int(D["error"].to_numpy()[b == i].sum())
        site_rate = D.assign(band=b).groupby(["site", "band"])["error"].mean().unstack()
        rows.append(dict(distance=name, n_near=n["near"], errors_near=k["near"], rate_near=k["near"] / n["near"],
                         n_far=n["far"], errors_far=k["far"], rate_far=k["far"] / n["far"],
                         sites_near_above_far=int((site_rate[near_band] > site_rate[far_band]).sum())))
        r = rows[-1]
        lines.append(f"{name:8s} within {bands[1]:g} m {100 * r['rate_near']:.2f}% ({k['near']:,} of {n['near']:,}), "
                     f"at {bands[-1]:g} m or more {100 * r['rate_far']:.2f}% ({k['far']:,} of {n['far']:,}); "
                     f"near above far in {r['sites_near_above_far']} of {D['site'].nunique()} sites")
    write_table(pd.DataFrame(rows), out / "dissolved_boundary_error_rates.csv")

    # boundary profiles of the 25 attributions (fixed Tree SHAP)
    per_site = {name: {f: [] for f in MODEL_FEATURE_ORDER} for name in VARIANTS}
    for site in cfg.sites:
        shap = read_site_shap(cfg, site, columns=["uID"] + SHAP_COLUMNS).drop(columns="geometry")
        t = D[D["site"] == site].merge(shap, on="uID", validate="one_to_one")
        for name in VARIANTS:
            for f, c in zip(MODEL_FEATURE_ORDER, SHAP_COLUMNS):
                per_site[name][f].append(binned_mean(t[f"dist_{name}"].to_numpy(), t[c].to_numpy(float), edges, min_n))
    rec = []
    for f in MODEL_FEATURE_ORDER:
        r = {"indicator": f, "label": label_of(f)}
        for name in VARIANTS:
            mu, _ = cross_site_profile(np.array(per_site[name][f]))
            m = transition_metrics(mu, centres, cfg)
            r.update({f"{k}_{name}": v for k, v in m.items()})
        rec.append(r)
    T = pd.DataFrame(rec).sort_values("abs_delta_s_edges", ascending=False)
    T["x0_shift"] = T["x0_outline"] - T["x0_edges"]
    write_table(T, out / "dissolved_boundary_transition_metrics.csv")
    res = T[T["resolved_edges"].astype(bool) & T["resolved_outline"].astype(bool)]
    lines.append("five leading indicators, x0 (m) edges -> outline: "
                 + "; ".join(f"{r.label} {r.x0_edges:+.2f} -> {r.x0_outline:+.2f}" for r in T.head(5).itertuples()))
    lines.append(f"largest shift of x0: five leading indicators {T.head(5)['x0_shift'].abs().max():.3f} m, "
                 f"{len(res)} resolved indicators {res['x0_shift'].abs().max():.3f} m; indicators that change between "
                 f"resolved and unresolved: {int((T['resolved_edges'] != T['resolved_outline']).sum())}")
    lines.append("(manuscript: 325 buildings, 306 and 19; 26.8% -> 26.9% within 6 m, 3.7% at 90 m or more; "
                 "at most 0.02 m for the five leading and 0.10 m for the fourteen resolved indicators)")
    write_text("\n".join(lines) + "\n", out / "dissolved_boundary_numbers.txt")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
