"""WGS84 lon/lat <-> UTM (northern hemisphere) without pyproj."""
import math

import numpy as np

_A = 6378137.0
_F = 1 / 298.257223563
_E2 = _F * (2 - _F)
_EP2 = _E2 / (1 - _E2)
_K0 = 0.9996


def _lon0(zone):
    return math.radians((zone - 1) * 6 - 180 + 3)


def utm_zone(lon):
    return int((lon + 180) // 6) + 1


def epsg_for(lon, lat):
    return (32600 if lat >= 0 else 32700) + utm_zone(lon)


def lonlat_to_utm(lon, lat, zone=None):
    lon = np.asarray(lon, float)
    lat = np.asarray(lat, float)
    zone = zone or utm_zone(float(lon.ravel()[0]))
    phi, lam = np.radians(lat), np.radians(lon)
    sinp, cosp, tanp = np.sin(phi), np.cos(phi), np.tan(phi)
    N = _A / np.sqrt(1 - _E2 * sinp ** 2)
    T, C = tanp ** 2, _EP2 * cosp ** 2
    A = (lam - _lon0(zone)) * cosp
    e4, e6 = _E2 ** 2, _E2 ** 3
    M = _A * ((1 - _E2 / 4 - 3 * e4 / 64 - 5 * e6 / 256) * phi
              - (3 * _E2 / 8 + 3 * e4 / 32 + 45 * e6 / 1024) * np.sin(2 * phi)
              + (15 * e4 / 256 + 45 * e6 / 1024) * np.sin(4 * phi)
              - (35 * e6 / 3072) * np.sin(6 * phi))
    E = _K0 * N * (A + (1 - T + C) * A ** 3 / 6
                   + (5 - 18 * T + T ** 2 + 72 * C - 58 * _EP2) * A ** 5 / 120) + 500000.0
    Nn = _K0 * (M + N * tanp * (A ** 2 / 2 + (5 - T + 9 * C + 4 * C ** 2) * A ** 4 / 24
                               + (61 - 58 * T + T ** 2 + 600 * C - 330 * _EP2) * A ** 6 / 720))
    return E, Nn


def utm_to_lonlat(E, N, zone):
    E = np.asarray(E, float)
    N = np.asarray(N, float)
    x, y = (E - 500000.0) / _K0, N / _K0
    e4, e6 = _E2 ** 2, _E2 ** 3
    mu = y / (_A * (1 - _E2 / 4 - 3 * e4 / 64 - 5 * e6 / 256))
    e1 = (1 - np.sqrt(1 - _E2)) / (1 + np.sqrt(1 - _E2))
    phi1 = (mu + (3 * e1 / 2 - 27 * e1 ** 3 / 32) * np.sin(2 * mu)
            + (21 * e1 ** 2 / 16 - 55 * e1 ** 4 / 32) * np.sin(4 * mu)
            + (151 * e1 ** 3 / 96) * np.sin(6 * mu)
            + (1097 * e1 ** 4 / 512) * np.sin(8 * mu))
    C1, T1 = _EP2 * np.cos(phi1) ** 2, np.tan(phi1) ** 2
    N1 = _A / np.sqrt(1 - _E2 * np.sin(phi1) ** 2)
    R1 = _A * (1 - _E2) / (1 - _E2 * np.sin(phi1) ** 2) ** 1.5
    D = x / N1
    phi = phi1 - (N1 * np.tan(phi1) / R1) * (
        D ** 2 / 2 - (5 + 3 * T1 + 10 * C1 - 4 * C1 ** 2 - 9 * _EP2) * D ** 4 / 24
        + (61 + 90 * T1 + 298 * C1 + 45 * T1 ** 2 - 252 * _EP2 - 3 * C1 ** 2) * D ** 6 / 720)
    lam = (_lon0(zone) + (D - (1 + 2 * T1 + C1) * D ** 3 / 6
                         + (5 - 2 * C1 + 28 * T1 - 3 * C1 ** 2 + 8 * _EP2 + 24 * T1 ** 2)
                         * D ** 5 / 120) / np.cos(phi1))
    return np.degrees(lam), np.degrees(phi)
