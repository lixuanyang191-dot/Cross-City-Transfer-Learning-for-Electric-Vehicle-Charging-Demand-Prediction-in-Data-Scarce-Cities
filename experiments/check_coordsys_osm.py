# -*- coding: utf-8 -*-
"""判定 CHARGED 的 sites 坐标是 WGS84 还是 GCJ-02。

原理：仓库自带的 OSM 路网（data/road_sz.geojson）在 WGS84 下。
若站点是 WGS84，它们会紧贴路网节点；若是 GCJ-02，会整体偏移约 500 m。
把站点按两种假设分别计算"到最近路网节点的距离"，距离更小的那个假设成立。

不消耗任何 API 配额。
"""
from __future__ import annotations

import json
import math
import os

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

DATA_ROOT = r"E:\SRTP参与-重做\用户模型神经网络"
ROAD = os.path.join(DATA_ROOT, "data", "road_sz.geojson")
SITES = os.path.join(DATA_ROOT, "CHARGED-main", "data", "SZH_remove_zero", "sites.csv")

# --- GCJ-02 -> WGS84（标准迭代反解）-----------------------------------------------
_A = 6378245.0
_EE = 0.00669342162296594323


def _out_of_china(lon, lat):
    return not (73.66 < lon < 135.05 and 3.86 < lat < 53.55)


def _trans_lat(x, y):
    r = (-100.0 + 2.0 * x + 3.0 * y + 0.2 * y * y + 0.1 * x * y
         + 0.2 * np.sqrt(np.abs(x)))
    r += ((20.0 * np.sin(6.0 * x * np.pi) + 20.0 * np.sin(2.0 * x * np.pi)) * 2.0 / 3.0)
    r += ((20.0 * np.sin(y * np.pi) + 40.0 * np.sin(y / 3.0 * np.pi)) * 2.0 / 3.0)
    r += ((160.0 * np.sin(y / 12.0 * np.pi) + 320 * np.sin(y * np.pi / 30.0)) * 2.0 / 3.0)
    return r


def _trans_lon(x, y):
    r = (300.0 + x + 2.0 * y + 0.1 * x * x + 0.1 * x * y
         + 0.1 * np.sqrt(np.abs(x)))
    r += ((20.0 * np.sin(6.0 * x * np.pi) + 20.0 * np.sin(2.0 * x * np.pi)) * 2.0 / 3.0)
    r += ((20.0 * np.sin(x * np.pi) + 40.0 * np.sin(x / 3.0 * np.pi)) * 2.0 / 3.0)
    r += ((150.0 * np.sin(x / 12.0 * np.pi) + 300.0 * np.sin(x / 30.0 * np.pi)) * 2.0 / 3.0)
    return r


def wgs2gcj(lon, lat):
    lon = np.asarray(lon, float); lat = np.asarray(lat, float)
    dlat = _trans_lat(lon - 105.0, lat - 35.0)
    dlon = _trans_lon(lon - 105.0, lat - 35.0)
    radlat = lat / 180.0 * np.pi
    magic = 1 - _EE * np.sin(radlat) ** 2
    sqrtmagic = np.sqrt(magic)
    dlat = (dlat * 180.0) / ((_A * (1 - _EE)) / (magic * sqrtmagic) * np.pi)
    dlon = (dlon * 180.0) / (_A / sqrtmagic * np.cos(radlat) * np.pi)
    return lon + dlon, lat + dlat


def gcj2wgs(lon, lat):
    lon = np.asarray(lon, float); lat = np.asarray(lat, float)
    wlon, wlat = lon.copy(), lat.copy()
    for _ in range(6):
        glon, glat = wgs2gcj(wlon, wlat)
        wlon -= (glon - lon)
        wlat -= (glat - lat)
    return wlon, wlat


def road_points(path, limit=400000):
    """把 geojson 里所有 LineString 坐标摊平成点云。"""
    obj = json.load(open(path, encoding="utf-8"))
    pts = []

    def walk(node):
        if len(pts) >= limit:
            return
        if isinstance(node, dict):
            t = node.get("type")
            if t == "FeatureCollection":
                for f in node.get("features", []):
                    walk(f)
            elif t == "Feature":
                walk(node.get("geometry"))
            elif t == "GeometryCollection":
                for g in node.get("geometries", []):
                    walk(g)
            elif t == "LineString":
                pts.extend(node["coordinates"])
            elif t == "MultiLineString":
                for ln in node["coordinates"]:
                    pts.extend(ln)
            elif t == "Polygon":
                for ring in node["coordinates"]:
                    pts.extend(ring)
        elif isinstance(node, list):
            for x in node:
                walk(x)

    walk(obj)
    a = np.asarray(pts, float)
    return a[:, 0], a[:, 1]


def main():
    print("加载 OSM 路网（WGS84）…")
    rlon, rlat = road_points(ROAD)
    print(f"  路网节点 {len(rlon):,} 个，经纬度范围 "
          f"{rlon.min():.4f}~{rlon.max():.4f}, {rlat.min():.4f}~{rlat.max():.4f}")

    s = pd.read_csv(SITES)
    slon = pd.to_numeric(s["longitude"], errors="coerce").to_numpy(float)
    slat = pd.to_numeric(s["latitude"], errors="coerce").to_numpy(float)
    ok = np.isfinite(slon) & np.isfinite(slat)
    slon, slat = slon[ok], slat[ok]
    print(f"站点 {len(slon)} 个，范围 {slon.min():.4f}~{slon.max():.4f}, "
          f"{slat.min():.4f}~{slat.max():.4f}")

    # 路网点云用"米"为单位的局部等距投影，便于解释距离
    lat0 = float(np.mean(rlat))
    kx = 111_320.0 * math.cos(math.radians(lat0))
    ky = 110_574.0
    tree = cKDTree(np.column_stack([(rlon - rlon.mean()) * kx,
                                    (rlat - rlat.mean()) * ky]))

    def dists(lo, la):
        q = np.column_stack([(lo - rlon.mean()) * kx, (la - rlat.mean()) * ky])
        d, _ = tree.query(q, k=1, workers=-1)
        return d

    d_raw = dists(slon, slat)                    # 假设数据是 WGS84
    glon, glat = gcj2wgs(slon, slat)
    d_conv = dists(glon, glat)                   # 假设数据是 GCJ-02，转回 WGS84

    print()
    print("=" * 74)
    print("站点到最近 OSM 路网节点的距离（米）")
    print("=" * 74)
    print(f"  {'假设':<28}{'中位数':>10}{'均值':>10}{'p90':>10}{'<50m 占比':>12}")
    for name, d in (("数据即 WGS84（不转换）", d_raw),
                    ("数据为 GCJ-02（转回 WGS84）", d_conv)):
        print(f"  {name:<28}{np.median(d):>10.1f}{d.mean():>10.1f}"
              f"{np.percentile(d, 90):>10.1f}{(d < 50).mean()*100:>11.1f}%")
    print()
    ratio = np.median(d_conv) / np.median(d_raw)
    print(f"  中位数之比（GCJ假设 / WGS假设）= {ratio:.2f}")
    if ratio > 1.5:
        print("  ⇒ 数据更可能是 WGS84（不做转换时离路网近得多）")
    elif ratio < 0.67:
        print("  ⇒ 数据更可能是 GCJ-02（转回 WGS84 后离路网更近）")
    else:
        print("  ⇒ 两种假设差异不大，无法据此判定")


if __name__ == "__main__":
    main()
