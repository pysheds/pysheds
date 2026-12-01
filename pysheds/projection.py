from functools import lru_cache
from typing import Any, Optional

import pyproj

# Building a Transformer is expensive (PROJ database lookups); applying it
# is cheap. Cache by (crs_from, crs_to, always_xy), as GeoPandas does.
# Transformer keeps its PROJ object in a threading.local, so sharing a
# cached instance across threads is safe. Cached transformers keep the
# operation chosen at creation; call TransformerFromCRS.cache_clear() after
# changing global PROJ settings (e.g. pyproj.network.set_network_enabled).
TransformerFromCRS = lru_cache(pyproj.Transformer.from_crs)


def _as_crs(source: Any) -> pyproj.CRS:
    # Proj is unhashable, so normalize to CRS before the cache lookup
    if isinstance(source, pyproj.Proj):
        return source.crs
    return pyproj.CRS.from_user_input(source)


def transform(
        p1: Any,
        p2: Any,
        x: Any,
        y: Any,
        z: Optional[Any] = None,
        tt: Optional[Any] = None,
        radians: bool = False,
        errcheck: bool = False,
        always_xy: bool = True,
):
    # Replaces deprecated pyproj.transform(); based on pyproj's Transformer API
    # see: https://github.com/pyproj4/pyproj/blob/4faef1724b044ee145832591fcd7ed2639477670/pyproj/transformer.py#L1332-L1334
    transformer = TransformerFromCRS(
        _as_crs(p1), _as_crs(p2), always_xy=always_xy
    )
    return transformer.transform(
        xx=x, yy=y, zz=z, tt=tt, radians=radians, errcheck=errcheck
    )


def init():
    return pyproj.Proj('epsg:4326').crs


def to_proj(source: pyproj.Proj):
    if isinstance(source, pyproj.Proj):
        source = source.crs
    return pyproj.Proj(source, preserve_units=True).crs


def is_geographic(crs: pyproj.CRS):
    return crs.is_geographic
