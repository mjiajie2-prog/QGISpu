# -*- coding: utf-8 -*-
"""Provenance: make every output self-describing and reproducible.

Two artefacts are written for each result:

1. **Layer metadata / custom properties** — so that opening the layer in QGIS
   and looking at *Properties ▸ Metadata* shows the full parameter set. This is
   the "写进图层元数据" requirement: no more guessing which ``k`` produced a map.
2. **A ``*.geo3law.json`` sidecar** — machine-readable, survives export, and is
   what the parameter "载入" (load) button of the Dock panel reads back.

Both carry a SHA-1 fingerprint of the parameter block so two runs can be
compared without diffing the whole JSON. The digest is only a reproducible
identifier, not a security or integrity check.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os

from ..compat import log_warning

PROP_KEY = "geo3law/params"
PROP_VERSION = "geo3law/version"


def _jsonable(value):
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    return str(value)


def fingerprint(payload):
    blob = json.dumps(_jsonable(payload), sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(blob.encode("utf-8"), usedforsecurity=False).hexdigest()[:16]


def build_record(algorithm, model_info=None, extra=None, version="0.1.4"):
    """Assemble the provenance record written next to / into every output."""
    rec = {
        "plugin": "Geo3Law",
        "version": version,
        "algorithm": algorithm,
        "created_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "crs_note": "所有坐标使用输入栅格的坐标系 (all coordinates in the covariate CRS)",
    }
    if model_info:
        rec["model"] = _jsonable(model_info)
    if extra:
        rec["run"] = _jsonable(extra)
    rec["fingerprint"] = fingerprint({k: rec.get(k) for k in ("algorithm", "model", "run")})
    return rec


def write_sidecar(path, record, tag="geo3law"):
    """``…/out.tif`` → ``…/out.geo3law.json``. Returns the sidecar path."""
    if not path:
        return None
    root, ext = os.path.splitext(str(path))
    if ext.lower() not in (".tif", ".tiff", ".gpkg", ".shp", ".csv", ".img"):
        root = str(path)
    out = "%s.%s.json" % (root, tag)
    try:
        with open(out, "w", encoding="utf-8") as fh:
            json.dump(record, fh, ensure_ascii=False, indent=2, sort_keys=True)
    except OSError:
        return None
    return out


def read_sidecar(path, tag="geo3law"):
    root, ext = os.path.splitext(str(path))
    cand = "%s.%s.json" % (root if ext.lower() in (".tif", ".tiff", ".gpkg", ".shp", ".csv", ".img") else str(path), tag)
    if not os.path.exists(cand):
        return None
    try:
        with open(cand, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def metadata_items(record):
    """The provenance block as GDAL metadata items (short, ASCII-safe keys)."""
    if not record:
        return {}
    model = record.get("model") or {}
    return {
        "GEO3LAW_VERSION": str(record.get("version", "")),
        "GEO3LAW_ALGORITHM": str(record.get("algorithm", "")),
        "GEO3LAW_CREATED": str(record.get("created_utc", "")),
        "GEO3LAW_FINGERPRINT": str(record.get("fingerprint", "")),
        "GEO3LAW_FAMILY": str(model.get("family", "")),
        "GEO3LAW_METRIC": str(model.get("metric", "")),
        "GEO3LAW_KERNEL": str(model.get("kernel", "")),
        "GEO3LAW_K": str(model.get("k", "")),
        "GEO3LAW_BANDWIDTH": str(model.get("bandwidth_effective", "")),
        "GEO3LAW_SHARPNESS": str(model.get("sharpness", "")),
        "GEO3LAW_JSON": json.dumps(record, ensure_ascii=False, sort_keys=True),
    }


def embed_file_metadata(path, record):
    """Write the provenance *into* the output file (GDAL metadata domain).

    Why bother, when a sidecar already exists? Because sidecars get separated
    from data the moment a colleague copies one file out of a folder. GDAL
    metadata travels with the GeoTIFF / GeoPackage and is visible from
    ``gdalinfo`` and from QGIS's raster information panel.
    """
    if not path or record is None or not os.path.exists(str(path)):
        return False
    items = metadata_items(record)
    try:
        from osgeo import gdal
    except Exception:
        return False
    ok = False
    for flags in (gdal.OF_RASTER | gdal.OF_UPDATE, gdal.OF_VECTOR | gdal.OF_UPDATE):
        try:
            ds = gdal.OpenEx(str(path), flags)
        except Exception:
            ds = None
        if ds is None:
            continue
        try:
            if flags & gdal.OF_RASTER:
                ds.SetMetadata(items)
            else:
                for i in range(ds.GetLayerCount()):
                    ds.GetLayer(i).SetMetadata(items)
            ds.FlushCache()
            ok = True
        except Exception:
            ok = False
        finally:
            ds = None
        break
    return ok


def annotate_layer(layer, record, title=None, abstract=None):
    """Attach the record to a ``QgsMapLayer`` (custom property + metadata).

    Kept defensive: metadata APIs differ slightly across 3.34 → 4.x, and a
    failure here must never destroy an otherwise valid output.
    """
    if layer is None or record is None:
        return False
    annotated = False
    try:
        layer.setCustomProperty(PROP_KEY, json.dumps(record, ensure_ascii=False, sort_keys=True))
        layer.setCustomProperty(PROP_VERSION, str(record.get("version", "")))
        annotated = True
    except Exception as exc:
        log_warning("Could not attach Geo3Law custom properties: %s" % exc)
    try:
        from qgis.core import QgsLayerMetadata

        md = layer.metadata() or QgsLayerMetadata()
        if title:
            md.setTitle(title)
        if abstract:
            md.setAbstract(abstract)
        kw = md.keywords()
        kw.setKeywords(kw.keywords() + ["geo3law", "geographical similarity", "地理相似性"])
        md.setKeywords(kw)
        md.addConstraint(QgsLayerMetadata.Constraint(
            "源数据与参数记录见同名 .geo3law.json 文件 (see sidecar for provenance)"))
        layer.setMetadata(md)
        annotated = True
    except Exception as exc:
        log_warning("Could not attach Geo3Law layer metadata: %s" % exc)
    return annotated


_RUN_LABELS = [
    ("n_valid_pixels", "有效像元 (valid pixels)", None),
    ("extrap_share", "外推占比 (extrapolated)", "pct"),
    ("sim_max_quantiles", "sim_max 分位数 (p05/p50/p95)", "quant"),
    ("pixels", "栅格尺寸 (width×height)", "xy"),
    ("never_used", "从未被使用的样点 (never used)", None),
    ("sum_rep_score", "Σrep_score", "num2"),
    ("score", "排序指标 (score)", None),
    ("combinations", "组合数 (combinations)", None),
    ("coverage_selected", "选中集覆盖距离中位数", "num4"),
    ("gain_vs_random_pct", "较随机子集改善 (%)", "num1"),
]


def describe_for_log(record):
    """Compact human-readable provenance block for the Processing log.

    Deliberately whitelisted: dumping the whole record makes the log unreadable
    and buries the numbers a user actually checks (extrapolation share, sim_max
    quantiles, accuracy).
    """
    lines = []
    model = (record or {}).get("model") or {}
    run = (record or {}).get("run") or {}
    if model:
        lines.append("模型 (model): family=%s metric=%s kernel=%s aggregate=%s"
                     % (model.get("family"), model.get("metric"),
                        model.get("kernel"), model.get("aggregate")))
        lines.append("邻域 (neighbourhood): k=%s sharpness=%s bandwidth=%s"
                     % (model.get("k"), model.get("sharpness"), model.get("bandwidth_effective")))
        lines.append("样本/协变量 (n samples / p covariates): %s / %s"
                     % (model.get("n_samples"), model.get("n_covariates")))
    for key, label, fmt in _RUN_LABELS:
        if key not in run:
            continue
        value = run[key]
        if fmt == "pct":
            text = "%.2f%%" % (100.0 * float(value))
        elif fmt == "quant":
            try:
                text = "p05=%.3f p50=%.3f p95=%.3f" % (value["p05"], value["p50"], value["p95"])
            except Exception:
                text = str(value)
        elif fmt == "xy":
            try:
                text = "%d × %d" % (value[0], value[1])
            except Exception:
                text = str(value)
        elif fmt == "num2":
            text = "%.2f" % float(value)
        elif fmt == "num4":
            text = "%.4f" % float(value)
        elif fmt == "num1":
            text = "%.1f" % float(value)
        else:
            text = str(value)
        lines.append("%s: %s" % (label, text))
    metrics = run.get("metrics") or {}
    for key in ("rmse", "mae", "r2", "oa", "kappa", "k_used"):
        if key in metrics and metrics[key] is not None:
            lines.append("  %s = %s" % (key, metrics[key]))
    lines.append("指纹 (fingerprint): %s" % (record or {}).get("fingerprint", "-"))
    return lines


__all__ = [
    "build_record", "write_sidecar", "read_sidecar", "annotate_layer",
    "describe_for_log", "fingerprint", "metadata_items", "embed_file_metadata",
    "PROP_KEY",
]
