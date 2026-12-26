#!/usr/bin/env python3
"""Recompute the numbers in "A cloud after the 11 March 2023 Antarctic fireball in Himawari-9 limb images".

python3 verify.py             check the paper against the files in data/
python3 verify.py --figures   also redraw the figures
"""

import argparse
import csv
import json
import sys
import textwrap
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.polynomial.chebyshev import chebvander
from scipy import fft, ndimage

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

EQUATOR, POLE, RADIUS = 6378.137, 6356.7523, 6371.0  # radii of the Earth, km
ORBIT, LONGITUDE = 42164.0, 140.7  # Himawari: distance from the Earth's centre, km, and longitude, deg E
LINES = {1: 11000, 2: 11000, 3: 22000, 4: 11000, 5: 5500, 6: 5500}  # lines of a full image in each band
WAVELENGTH = {1: 0.471, 2: 0.510, 3: 0.640, 4: 0.857, 5: 1.607, 6: 2.257}  # um
REFLECTANCE = 0.000588  # reflectance of one count in these bands, from the file headers

BOTTOM, TOP = 14, 70  # tangent heights covered by the 1 km grid, km
LIFT = 1.9  # height of a cloud at the listed position less its tangent height, km
THRESHOLD = 8
SEAM = 10  # lines after the start of the last swath in which the sky can jump

INK, WARM, GREY = "#173757", "#c8501e", "#6b6b6b"

results = []


def check(label, passed):
    results.append(bool(passed))
    text = f"[{'PASS' if passed else 'FAIL'}] {label}"
    print(textwrap.fill(text, 110, initial_indent="  ", subsequent_indent=" " * 9, break_on_hyphens=False))


def rows(name):
    with open(DATA / name, newline="") as f:
        return list(csv.DictReader(f))


def spread(values):
    """Standard deviation estimated from the median deviation, which single outliers do not change."""
    return 1.4826 * np.nanmedian(np.abs(values - np.nanmedian(values)))


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


# ------------------------------------------------------------------ Section 2


def fireballs():
    """Entries of the fireball list since Himawari-8 went into service, 15 of them with the images used."""
    table = json.loads((DATA / "cneos_2026-12-24.json").read_text())
    images = {r["date_ut"]: r for r in rows("fireballs.csv")}
    entries = []
    for row in reversed(table["data"]):  # the list begins with the newest entry
        e = dict(zip(table["fields"], row))
        if e["date"] < "2015-07-07" or e["lat"] is None or e["alt"] is None:
            continue
        sign = 1 if e["lat-dir"] == "N" else -1, 1 if e["lon-dir"] == "E" else -1
        f = {"date": e["date"], "flash": datetime.fromisoformat(e["date"]), **images.get(e["date"], {})}
        f["place"] = float(e["lat"]) * sign[0], float(e["lon"]) * sign[1], float(e["alt"])
        f["light"], f["energy"] = float(e["energy"]), float(e["impact-e"])  # in 1e10 J and kt
        f["decimals"] = max(len(e[k].partition(".")[2]) for k in ("lat", "lon"))
        if e["date"] in images:
            f["seen"] = [
                datetime.fromisoformat(f"{e['date'][:10]} {t}") for t in f["limb_recorded_ut"].split()
            ]
            f["minutes"] = [(t - f["flash"]).total_seconds() / 60 for t in f["seen"]]
        entries.append(f)
    return entries


def position(lat, lon, height):
    """Coordinates in km of a point above the ellipsoid; the first axis points to the satellite."""
    a, b = np.radians(lat), np.radians(lon - LONGITUDE)
    flat = (POLE / EQUATOR) ** 2
    n = EQUATOR / np.sqrt(1 - (1 - flat) * np.sin(a) ** 2)
    level = (n + height) * np.cos(a)
    return level * np.cos(b), level * np.sin(b), (n * flat + height) * np.sin(a)


def direction(lat, lon, height):
    """Direction from the satellite, in radians east and south of the Earth's centre, and distance in km."""
    x, y, z = position(lat, lon, height)
    distance = np.sqrt((ORBIT - x) ** 2 + y**2 + z**2)
    return np.arctan(y / (ORBIT - x)), np.arcsin(-z / distance), distance


def limb(east, south):
    """Tangent height of a line of sight, and place of its tangent point along the limb, counted from the
    southernmost point of the limb, in km."""
    a, b = np.cos(east) * np.cos(south), np.sin(east) * np.cos(south)
    c = np.sin(south) * EQUATOR / POLE  # in stretched coordinates the Earth is a sphere
    height = ORBIT * np.sqrt((b * b + c * c) / (a * a + b * b + c * c)) - EQUATOR
    return height, np.arctan2(b, c) * RADIUS


def lowest(east, south):
    """Distance from the satellite to the lowest point of a line of sight, in km."""
    a, b = np.cos(east) * np.cos(south), np.sin(east) * np.cos(south)
    c = np.sin(south) * EQUATOR / POLE
    return ORBIT * a / (a * a + b * b + c * c)


def seen_from(satellite, place):
    """Direction of a point, as in direction(), from a satellite at any longitude, latitude and distance."""
    lon, lat = np.radians(satellite[0] - LONGITUDE), np.radians(satellite[1])
    out = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    right = np.array([-np.sin(lon), np.cos(lon), 0])
    ray = np.array(position(*place)) - satellite[2] * out
    ray /= np.linalg.norm(ray)
    return np.arctan2(np.dot(ray, right), -np.dot(ray, out)), np.arcsin(-np.dot(ray, np.cross(out, right)))


def element_angle(band):
    """Angle covered by one picture element, in radians."""
    return np.radians(65536 / (20466275 * LINES[band] / 5500))


def elements(shape, first, origin, band=1):
    """Tangent height and place along the limb, counted from `origin`, of every element of a cut-out."""
    column, line = np.meshgrid(np.arange(shape[1]) + first[1], np.arange(shape[0]) + first[0])
    centre = (LINES[band] + 1) / 2
    height, place = limb((column - centre) * element_angle(band), (line - centre) * element_angle(band))
    half = np.pi * RADIUS
    return height, (place - origin + half) % (2 * half) - half


def image_line(height, place, origin):
    """Line of the full image on which a line of sight lies."""
    r, a = EQUATOR + np.asarray(height, float), (np.asarray(place, float) + origin) / RADIUS
    x = r * r / ORBIT
    side = np.sqrt(r * r - x * x)
    y, z = side * np.sin(a), side * np.cos(a) * POLE / EQUATOR
    south = np.arcsin(z / np.sqrt((ORBIT - x) ** 2 + y * y + z * z))
    return south / element_angle(1) + (LINES[1] + 1) / 2


def sunlight(time, place):
    """Elevation of the Sun and angle by which a cloud turns its light towards the satellite, in degrees."""
    days = (time - datetime(2000, 1, 1, 12)).total_seconds() / 86400
    a = np.radians(357.528 + 0.9856003 * days)
    a = np.radians(280.460 + 0.9856474 * days + 1.915 * np.sin(a) + 0.020 * np.sin(2 * a))
    tilt, turn = np.radians(23.439), np.radians(280.4606 + 360.9856473 * days + LONGITUDE)
    x, y, z = np.cos(a), np.cos(tilt) * np.sin(a), np.sin(tilt) * np.sin(a)
    sun = np.array([x * np.cos(turn) + y * np.sin(turn), y * np.cos(turn) - x * np.sin(turn), z])
    here = np.array(position(*place))
    view = np.array([ORBIT, 0, 0]) - here
    up, view = (v / np.linalg.norm(v) for v in (here, view))
    return float(np.degrees(np.arcsin(np.dot(up, sun)))), float(np.degrees(np.arccos(-np.dot(view, sun))))


def section_images(event, table):
    print("Section 2. Images and geometry")
    lat, lon, height = event["place"]
    total = 8.2508 * (event["light"] / 418.4) ** 0.885  # Brown et al. (2002), light and total energy in kt
    check(
        f"{event['date']} UT, {-lat} S {lon} E, {height:.0f} km; {event['light']}e10 J of light give"
        f" {total:.1f} kt",
        (event["date"], lat, lon, height, event["light"]) == ("2023-03-11 08:21:28", -74.7, 79.5, 32.0, 44.5)
        and round(total, 1) == event["energy"] == 1.1,
    )
    east, south, distance = direction(lat, lon, height)
    tangent, origin = (float(v) for v in limb(east, south))
    check(
        f"tangent height of this point {tangent:.1f} km, {height - tangent:.1f} km less than its height",
        (round(tangent, 1), round(height - tangent, 1)) == (30.1, LIFT),
    )
    depth = [distance - lowest(east, south), np.sqrt((RADIUS + 40) ** 2 - (RADIUS + 31) ** 2)]
    check(
        f"the point is {depth[0]:.0f} km behind the tangent point, a cloud at 40 km seen at 31 km would be"
        f" {depth[1]:.0f} km from it",
        [round(d) for d in depth] == [158, 340],
    )
    size, here = element_angle(1) * distance, np.array(position(*event["place"]))
    east, north = (along_limb(height, *wind, event["place"]) for wind in ((1, 0), (0, 1)))
    bearing = np.degrees(np.arctan2(east, north))
    check(
        f"an element covers {size:.2f} km at {distance:,.0f} km; the limb runs towards {bearing:.0f} degrees"
        " there",
        (round(size, 2), round(distance), round(bearing)) == (1.17, 41830, 152),
    )
    step = 10.0 ** -max(f["decimals"] for f in table)  # of all places in the list
    corners = [(lat + a, lon + b, height) for a in (-step / 2, step / 2) for b in (-step / 2, step / 2)]
    along = max(abs(limb(*direction(*c)[:2])[1] - origin) for c in corners)
    ray = (np.array([ORBIT, 0, 0]) - here) / distance
    nearer = max(abs(np.dot(np.array(position(*c)) - here, ray)) for c in corners)
    check(
        f"rounding to {step:g} degrees leaves up to {along:.0f} km along the limb and {nearer:.0f} km along"
        " the line of sight",
        (step, round(along), round(nearer)) == (0.1, 6, 4),
    )
    moved = []
    for r in rows("swaths.csv")[:2]:
        true = [float(r[k]) for k in ("satellite_lon_deg", "satellite_lat_deg", "satellite_distance_km")]
        h, s = limb(*seen_from(true, event["place"]))
        moved.append((abs(s - origin), abs(h - tangent)))
    aside, higher = np.max(moved, 0)
    check(
        f"from its true position the satellite sees the point {aside:.1f} km away along the limb and"
        f" {higher:.1f} km in height",
        (round(aside, 1), round(higher, 1)) == (1.1, 0.4),
    )
    swath = [r["last_swath_ut"] for r in rows("swaths.csv")[:2]]
    minutes = event["minutes"][2:]
    check(
        f"limb recorded at {swath[0]} and {swath[1]} UT, {minutes[0]:.1f} and {minutes[1]:.1f} minutes after"
        " the flash",
        swath == ["08:29:39.98", "08:39:39.97"] and [round(m, 1) for m in minutes] == [8.2, 18.2],
    )
    elevation, turned = sunlight(event["seen"][2], event["place"])
    check(
        f"Sun {elevation:.0f} degrees above the horizon, its light turned by {turned:.0f} degrees towards the"
        " satellite",
        (round(elevation), round(turned)) == (18, 92),
    )
    return origin


# ------------------------------------------------------------------ Section 3


@lru_cache(maxsize=2)
def sky_functions(shape, first, origin, reach):
    """Elements of a cut-out inside the grid, their cells, smooth functions of tangent height and place."""
    h, s = elements(shape, first, origin)
    inside = (h > BOTTOM - 1) & (h < TOP + 1) & (np.abs(s) < reach + 1)
    h, s = h[inside], s[inside]
    x, y = (h - (BOTTOM + TOP) / 2) / ((TOP - BOTTOM) / 2 + 1), s / (reach + 1)
    smooth = (chebvander(x, 9)[:, :, None] * chebvander(y, 6)[:, None]).reshape(len(h), -1)
    cell = np.floor(h - BOTTOM + 1.5).astype(int) * (2 * reach + 3) + np.floor(s + reach + 1.5).astype(int)
    return inside, cell, smooth


def above_sky(counts, empty, first, origin, reach):
    """Brightness of every element relative to a smooth sky fitted to all of them, less one, and the sky."""
    inside, cell, smooth = sky_functions(counts.shape, tuple(int(v) for v in first), origin, reach)
    raw = counts[inside].astype(float)
    known = (raw > 0) & (raw < 60000)
    light = np.maximum(raw - empty, 0.5)
    keep = bright = known & (raw - empty > 1)
    for _ in range(3):
        weight = np.where(keep, light, 0)
        matrix = np.dot(smooth.T, smooth * weight[:, None])
        c = np.linalg.solve(matrix, np.dot(smooth.T, weight * np.log(light)))
        sky = np.exp(np.dot(smooth, c))
        above = (raw - empty) / sky - 1
        keep = bright & (np.abs(above) < 4 * 1.4826 * np.median(np.abs(above[keep])) + 0.03)
    return cell[known], above[known], sky[known]


def patches(counts, empty, first, origin, reach=1400):
    """Brightness above the smooth sky on a 1 km grid of tangent height and place, averaged over 5 km in
    height and 3 km along the limb, in units of its usual spread at the same height and in counts."""
    cell, above, sky = above_sky(counts, empty, first, origin, reach)
    shape = TOP - BOTTOM + 3, 2 * reach + 3

    def grid(values):
        sums = np.bincount(cell, values, shape[0] * shape[1]).reshape(shape)[1:-1, 1:-1]
        return ndimage.uniform_filter(sums, 3, mode="constant")

    number = grid(np.ones(len(cell)))
    number[number < 0.2] = np.nan
    above, sky = grid(above) / number, grid(sky) / number
    # running median over 61 km along the limb; cells without data are sorted to the end
    around = np.pad(above, ((0, 0), (30, 30)), constant_values=np.nan)
    around = np.sort(sliding_window_view(around, 61, axis=1), axis=-1)
    n = np.isfinite(around).sum(-1)
    pair = [np.take_along_axis(around, k[..., None], -1)[..., 0] for k in (np.maximum(n - 1, 0) // 2, n // 2)]
    excess = np.where(n > 45, (above - sum(pair) / 2) * sky, np.nan)
    known = np.isfinite(excess)
    full = ndimage.uniform_filter(known.astype(float), (3, 1)) > 0.99
    excess = np.where(full, ndimage.uniform_filter(np.where(known, excess, 0), (3, 1)), np.nan)
    usual = np.array([spread(r) if np.isfinite(r).sum() > 100 else np.nan for r in excess])
    return excess / np.maximum(ndimage.median_filter(usual, 5), 0.05)[:, None], excess


def scores(first, second, centres=(0,), half=15, heights=(20, 38), shift=8):
    """Score of boxes along the limb: the weaker of the patches seen in two successive images, at most `shift`
    km along the limb and 3 km in height apart. Rows of score, centre of the box, tangent height and place."""
    known = np.isfinite(first) & np.isfinite(second)
    near = ndimage.maximum_filter(np.nan_to_num(second, nan=-9), (7, 2 * shift + 1))
    weaker = np.minimum(np.nan_to_num(first, nan=-9), near)
    low, middle, found = heights[0] - BOTTOM, first.shape[1] // 2, []
    for centre in centres:
        box = slice(low, heights[1] - BOTTOM + 1), slice(middle + centre - half, middle + centre + half + 1)
        if known[box].mean() >= 0.95:
            i, j = np.unravel_index(weaker[box].argmax(), weaker[box].shape)
            found.append(
                (round(float(weaker[box][i, j]), 2), centre, heights[0] + int(i), centre - half + int(j))
            )
    return found


def section_detection(event, images, origin):
    print("\nSection 3.1. The patch above the listed position")
    maps = [patches(b, e, images["blue_first"], origin) for b, e in zip(images["blue"], images["empty"])]
    ((score, _, tangent, place),) = scores(maps[2][0], maps[3][0])
    before = scores(maps[0][0], maps[1][0])[0][0]
    check(
        f"score {score:.1f} after the fireball, {before:.1f} before it, threshold {THRESHOLD}",
        (round(score, 1), round(before, 1)) == (97.2, 2.6),
    )
    check(
        f"brightest at a tangent height of {tangent} km, {tangent + LIFT:.1f} km above the listed position,"
        f" {place} km along the limb",
        (tangent, round(tangent + LIFT, 1), place) == (31, 32.9, 1),
    )
    higher = tangent + LIFT - event["place"][2]
    size = element_angle(1) * direction(*event["place"])[2]
    check(
        f"{higher:.1f} km above the listed altitude, less than one element of {size:.2f} km",
        round(higher, 1) == 0.9 and higher < size,
    )
    h, s = elements(images["blue"].shape[1:], images["blue_first"], origin)
    old, new = (images["blue"][k].astype(int) for k in (1, 2))
    box = (old > 0) & (h > 20) & (h < 38) & (np.abs(s) < 15.5)
    i, j = np.unravel_index(np.where(box, new - old, 0).argmax(), box.shape)
    same = (old > 0) & (np.abs(h - h[i, j]) < 1) & (np.abs(s) > 20) & (np.abs(s) < 600)
    change = np.abs(new - old)[same].max()
    check(
        f"brightest element {old[i, j]} counts before, {new[i, j]} after; {same.sum()} others at its height"
        f" change by {change} at most",
        (old[i, j], new[i, j], same.sum(), change) == (106, 181, 1715, 5),
    )
    return maps, (score, tangent, place)


def jump(counts, empty, first, origin, line):
    """Light of the sky 20 to 38 km high near the seam in the four lines from `line` on, relative to the four
    lines before them and to a smooth sky, less one."""
    inside = sky_functions(counts.shape, tuple(int(v) for v in first), origin, 1400)[0]
    known = inside & (counts > 0) & (counts < 60000)
    _, above, sky = above_sky(counts, empty, first, origin, 1400)
    h, s = elements(counts.shape, first, origin)
    near = ((h > 20) & (h < 38) & (np.abs(s + 735) < 200))[known]
    later = np.nonzero(known)[0] + first[0] - line
    parts = [near & (later >= k) & (later < k + 4) for k in (0, -4)]
    light = [np.dot(above[p] + 1, sky[p]) / sky[p].sum() for p in parts]
    return light[0] / light[1] - 1


def section_other_places(maps, found, images, origin):
    print("\nSection 3.2. The same measure at other places and on other days")
    centres = range(-1355, 1357, 31)
    days = np.load(DATA / "himawari9_other_days.npz")
    here = [(*b[:3], "2023-03-11") for b in scores(maps[2][0], maps[3][0], centres) if abs(b[1]) > 45]
    known = [b[0] for b in scores(maps[0][0], maps[1][0], centres)]
    for day, empty in zip(days["days"], days["empty"]):
        pair = [patches(c, e, days["first"], origin)[0] for c, e in zip(days[str(day)], empty)]
        here += [(*b[:3], str(day)) for b in scores(*pair, centres)]
    known += [b[0] for b in here if b[-1] in ("2023-03-09", "2023-03-10")]
    check(
        f"{len(known)} places in the three pairs of images known when the threshold was set score"
        f" {max(known):.1f} at most",
        (len(known), round(max(known), 1)) == (197, 5.1),
    )
    columns = ("score", float), ("place_km", int), ("tangent_height_km", int), ("day", str)
    table = [tuple(kind(r[name]) for name, kind in columns) for r in rows("scores_other_days.csv")]
    for text, part in (("measured in the images", here), ("from the table", table)):
        print(f"    {len(part)} places on {len({b[-1] for b in part})} days {text}")
    value, place, tangent, day = (np.array(v) for v in zip(*here, *table))
    top, dates = value.argmax(), sorted(set(day))
    check(
        f"{len(value):,} places on {len(dates)} days, highest score {value[top]:.1f} ({day[top]},"
        f" {place[top]} km)",
        (len(value), len(dates), round(value[top], 1), place[top]) == (14594, 225, 12.3, -704),
    )
    later = next(d for d in dates if d > "2023-03-11")
    years, months = ({int(d[part]) for d in dates} for part in (slice(4), slice(5, 7)))
    check(
        f"these days lie in months {min(months)} and {max(months)} of {min(years)} to {max(years)}, the first"
        f" after the fireball is {later}",
        (months, years, later) == ({2, 3}, {2023, 2024, 2025, 2026}, "2023-03-22"),
    )
    over = value >= THRESHOLD
    on = image_line(tangent[over][:, None], place[over][:, None] + np.arange(-15, 16), origin)
    check(
        f"{over.sum()} reach the threshold, all at {place[over].max()} km on lines {on.min():.0f} to"
        f" {on.max():.0f}",
        (over.sum(), set(place[over])) == (8, {-704})
        and (round(on.min()), round(on.max())) == (10604, 10614),
    )
    begins = {day: [] for day in ("event", "other")}
    for r in rows("swaths.csv"):
        begins["event" if r["day"] == "2023-03-11" else "other"].append(int(r["last_swath_first_line"]))
    low, high = min(begins["other"]), max(begins["other"])
    height = np.arange(20, 39)[:, None]
    lines = {int(c): image_line(height, np.arange(c - 15, c + 16), origin) for c in sorted(set(place))}
    seam = [c for c, l in lines.items() if l.min() <= high + SEAM and l.max() >= low]
    check(
        f"on other days the last swath begins on line {low} to {high}, its first ten lines cross the places"
        f" at {', '.join(map(str, seam))} km",
        (low, high, seam) == (10601, 10603, [-766, -735, -704]),
    )
    jumps, names = [], [str(day) for day in days["days"]]
    for r in rows("swaths.csv"):
        start = int(r["last_swath_first_line"])
        if r["day"] == "2023-03-11":
            k = list(images["start"]).index(r["image"])
            view = images["blue"][k], images["empty"][k], images["blue_first"]
        elif r["day"] in names:
            k = ("0820", "0830").index(r["image"])
            view = days[r["day"]][k], days["empty"][names.index(r["day"]), k], days["first"]
        else:
            continue
        jumps.append(-jump(*view, origin, start + 8))
    check(
        f"in {len(jumps)} images the sky is darker by {min(jumps):.2f} to {max(jumps):.2f} of its light eight"
        " lines after the start of the swath",
        (len(jumps), round(min(jumps), 2), round(max(jumps), 2)) == (6, 0.02, 0.03),
    )
    line = float(image_line(found[1], found[2], origin))
    check(
        f"on 11 March 2023 it begins on lines {begins['event'][0]} and {begins['event'][1]}, the patch lies"
        f" on line {line:.0f}",
        (begins["event"], round(line)) == ([10601, 10599], 10791),
    )
    away = ~np.isin(place, seam)
    one_in = int(away.sum() / -np.log(0.05) // 100 * 100)  # Poisson statistics, no case seen
    check(
        f"without the {(~away).sum()} places there {away.sum():,} places, highest score"
        f" {value[away].max():.1f}; if 1 in {one_in} reached the threshold, 19 of 20 such tests would"
        " show one",
        ((~away).sum(), away.sum(), round(value[away].max(), 1), one_in) == (128, 14466, 5.8, 4800),
    )
    near = np.abs(place) <= 62
    check(
        f"{near.sum()} places within 62 km of the listed one, highest score {value[near].max():.1f}",
        (near.sum(), round(value[near].max(), 1)) == (897, 4.7),
    )
    # the places end where the part of the files ended that was read; the complete images reach farther
    wide = [patches(c, e, images["wide_first"], origin)[0] for c, e in zip(images["wide"], images["empty"])]
    before, after = ({b[1]: b[0] for b in scores(*pair, centres)} for pair in (wide[:2], wide[2:]))
    far = [c for c in after if c < place.min() and min(before[c], after[c]) >= THRESHOLD]
    edge = []
    for view in wide:
        left = view.shape[1] // 2 + far[0] - 15
        box = view[20 - BOTTOM : 39 - BOTTOM, left : left + 31]
        i, j = np.unravel_index(np.nanargmax(box), box.shape)
        edge.append((20 + int(i), far[0] - 15 + int(j)))
    heights, along = zip(*edge)
    check(
        f"the places lie between {place.min()} and {place.max()} km; in the complete images of 11 March that"
        f" at {far[0]} km has {before[far[0]]:.1f} before the fireball and {after[far[0]]:.1f} after it, its"
        f" strongest points lie {min(heights)} to {max(heights)} km high within {max(along) - min(along)} km",
        (place.min(), place.max(), far, round(before[far[0]], 1), round(after[far[0]], 1))
        == (-859, 1342, [-1169], 8.4, 8.1)
        and (min(heights), max(heights), max(along) - min(along)) == (20, 22, 5),
    )
    return value, ~away


def outline(units, excess, limit=5):
    """The patch near the listed position, all cells above a limit in units of the usual spread: peak, number
    of cells, light in counts, mean height, lowest and highest cell, both ends and width, in km."""
    middle, x, h = units.shape[1] // 2, np.arange(-60, 61), np.arange(BOTTOM, TOP + 1) + LIFT
    units, excess = (v[:, middle - 60 : middle + 61] for v in (units, excess))
    cells = (units > limit) & ((h > 17.8) & (h < 44))[:, None]
    if cells.sum() < 6:
        nothing = {"light": 0, "height": 0, "heights": (0, 0), "ends": (0, 0), "width": 0}
        return {"peak": np.nanmax(units[4:27, 30:91]), "cells": cells.sum(), **nothing}
    light = np.where(cells, excess, 0)
    i, j = np.nonzero(cells)
    return {
        "peak": units[cells].max(),
        "cells": cells.sum(),
        "light": light.sum(),
        "height": np.dot(light.sum(1), h) / light.sum(),
        "heights": (h[i.min()], h[i.max()]),
        "ends": (x[j.min()], x[j.max()]),
        "width": x[j.max()] - x[j.min()],
    }


TABLE_1 = """
08:29:40   8 130.3 889 32.4 24 to 40  -1 to  +6  7
08:39:40  18  97.2 904 32.5 25 to 39  -4 to +10 14
08:49:40  28  61.4 935 31.9 24 to 38  -6 to +16 22
08:59:40  38  45.1 845 32.0 26 to 38  -8 to +22 30
09:09:40  48  38.1 680 32.4 26 to 38  -9 to +26 35
09:19:40  58  35.5 642 32.5 27 to 38 -13 to +30 43
09:29:40  68  26.6 538 32.7 27 to 38 -11 to +38 49
"""


def section_growth(event, images, maps, brightest, origin):
    print(
        "\nSection 3.3. Growth and motion (minutes after the flash, peak, light; heights, ends and width"
        " in km)"
    )
    table, lines = [outline(*m) for m in maps], []
    minutes = event["minutes"][2] + 10 * np.arange(-2, 7)
    for start, late, c in zip(images["start"], minutes, table):
        text = f"{start[:2]}:{int(start[2:]) + 9:02d}:40 {late:3.0f} {c['peak']:5.1f}"
        if c["light"]:
            text += " %3.0f %.1f %.0f to %.0f" % (c["light"], c["height"], *c["heights"])
            text += " %+3d to %+3d %2d" % (*c["ends"], c["width"])
        lines.append(text)
        print("    " + text)
    check("all entries of Table 1", lines[2:] == TABLE_1.strip().splitlines())
    after = table[2:]
    number = [c["cells"] for c in after]
    check(
        f"no cell above five times the usual spread before the fireball, {min(number)} to {max(number)} in"
        " each image after it",
        [c["cells"] for c in table[:2]] == [0, 0] and (min(number), max(number)) == (99, 191),
    )
    strict = [int(outline(*maps[-1], limit)["width"]) for limit in (8, 12)]
    check(f"with limits of 8 and 12 the last width is {strict[0]} and {strict[1]} km", strict == [44, 39])
    middle = maps[0][1].shape[1] // 2
    fixed = [np.nansum(excess[23 - BOTTOM : 40 - BOTTOM, middle - 15 : middle + 41]) for _, excess in maps]
    left = [round(after[-1]["light"] / max(after[0]["light"], 1), 2), round(fixed[-1] / fixed[2], 2)]
    check(
        f"light after an hour {left[0]:.2f} of its first value, in a fixed area without a limit"
        f" {left[1]:.2f}",
        left == [0.60, 0.68],
    )
    h, s = elements(images["blue"].shape[1:], images["blue_first"], origin)
    old, point = images["blue"][1].astype(float), []
    for blur in (0.45, 1.0):  # km; from a sharp point to one blurred over the neighbouring elements
        shape = np.exp(-((h - brightest[1]) ** 2 + (s - brightest[2]) ** 2) / (2 * blur**2))
        painted = np.where(old > 0, old + np.round(after[0]["light"] * shape / shape.sum()), 0)
        c = outline(*patches(painted, images["empty"][1], images["blue_first"], origin))
        point.append((int(c["width"]), round(c["heights"][1] - c["heights"][0])))
    (wide, high), (wider, higher) = point
    check(
        f"a point of the same light comes out {wide} to {wider} km wide and {high} to {higher} km high",
        point == [(3, 5), (6, 8)],
    )


def along_limb(height, east, north, place):
    """Speed along the limb of a point that moves with a given wind over the listed position, in m/s."""
    r, (lat, lon, _) = RADIUS + height, place
    up, right = np.degrees(north / r), np.degrees(east / (r * np.cos(np.radians(lat))))  # in 1000 s
    a, b = (limb(*direction(*p, height)[:2])[1] for p in ((lat, lon), (lat + up, lon + right)))
    return float(b - a)


def layers(maps, minutes):
    """Height, speed along the limb in m/s, and place at the time of the flash in km, of each layer."""
    x, middle, table = np.arange(-25, 61), maps[0][0].shape[1] // 2, []
    for i, height in enumerate(np.arange(BOTTOM, 39) + LIFT):
        places, light = [], []
        for units, excess in maps:
            weight = np.where(units[i] > 3, excess[i], 0)[middle - 25 : middle + 61]
            if (weight > 0).sum() >= 3 and weight.sum() > 6:
                places.append(np.dot(weight, x) / weight.sum())
                light.append(weight.sum())
        if len(places) == len(maps):
            speed, start = np.polyfit(0.06 * np.array(minutes), places, 1, w=np.sqrt(light))  # km per 1000 s
            table.append((height, speed, start))
    return np.array(table).reshape(-1, 3)


def profile(model, hour, *quantities):
    """Heights and values of quantities of a weather model above the listed position."""
    table = [r for r in rows("wind_2023-03-11.csv") if (r["source"], r["hour_ut"]) == (model, hour)]
    return np.array(sorted([float(r[q]) for q in ("height_km", *quantities)] for r in table)).T


def section_motion(event, maps):
    minutes = event["minutes"][2] + 10 * np.arange(7)
    drift = layers(maps[2:], minutes)
    height, speed, start = drift.T
    wind = {}
    for model in ("ERA5", "GFS"):
        both = []
        for hour in ("8", "9"):
            h, east, north = profile(model, hour, "wind_east_m_s", "wind_north_m_s")
            both.append(np.interp(height, h, [along_limb(*w, event["place"]) for w in zip(h, east, north)]))
        wind[model] = np.mean(both, 0)
    print("    height   layer   ERA5    GFS   (speed along the limb, m/s)")
    for h, v, a, b in zip(height, speed, wind["ERA5"], wind["GFS"]):
        print(f"    {h:.1f} km {v:+6.1f} {a:+6.1f} {b:+6.1f}")
    drawn = [-2.3, -1.9, -2.0, -1.0, 0.1, 0.6, 1.0, 1.5, 3.1, 6.0, 8.6, 7.6]
    check(
        f"heights and speeds of the {len(height)} layers in Figure 2",
        [round(float(v), 1) for v in speed] == drawn and np.allclose(height, np.arange(26.9, 38)),
    )
    then, last = (np.std(start + 0.06 * speed * m) for m in (0, minutes[-1]))
    check(
        f"standard deviation of their places {then:.1f} km at the time of the flash, {last:.0f} km in the"
        " last image",
        (round(then, 1), round(last, 0)) == (1.8, 13),
    )
    best = -np.cov(start, speed, bias=True)[0, 1] / (0.06 * np.var(speed))  # minutes
    least = np.std(start + 0.06 * speed * best)
    check(
        f"they agree best {best:.0f} minutes after the flash, within {least:.1f} km",
        (round(best), round(least, 1)) == (8, 0.7),
    )
    off = [rms(wind[m] - speed) for m in wind] + [rms(speed), rms(wind["ERA5"] - wind["GFS"])]
    check(
        "difference from the wind %.1f (ERA5) and %.1f m/s (GFS), from still air %.1f, between the models"
        " %.1f"
        % tuple(off),
        [round(v, 1) for v in off] == [2.4, 3.0, 4.0, 3.0],
    )
    low = height < 33
    against = [round(np.corrcoef(speed[low], wind[m][low])[0, 1], 2) for m in wind]
    check(f"correlation with the wind below 33 km {against[0]} and {against[1]}", against == [-0.38, -0.58])
    return drift, wind


def beside(counts, empty, h, s):
    """Elements within 75 km of place 0, their counts above a smooth sky fitted outside a box around it."""
    region = (counts > 0) & (np.abs(s - 2) < 75) & (h > 17) & (h < 58)
    h, s, raw = h[region], s[region], counts[region].astype(float) - empty
    outside = ~((s > -11) & (s < 15) & (h > 18.5) & (h < 41.5))
    if outside.sum() < 300:
        return region, np.full(len(raw), np.nan)
    level = np.floor(h - 16.5).astype(int)
    steps = np.unique(level[outside])
    medians = [np.median(raw[outside & (level == k)]) for k in steps]
    sky = np.maximum(np.interp(h, steps + 17.0, medians), 0.3)
    smooth = chebvander((h - 37.5) / 20.5, 7)[:, :, None] * chebvander((s - 2) / 75, 2)[:, None]
    smooth = smooth.reshape(len(h), -1) * sky[:, None]
    keep = outside
    for _ in range(4):
        w = np.sqrt(1 / sky[keep])
        c = np.linalg.lstsq(smooth[keep] * w[:, None], raw[keep] * w, rcond=None)[0]
        excess = raw - np.dot(smooth, c)
        usual = 1.4826 * np.median(np.abs(excess[keep]))
        keep = outside & (np.abs(excess) < 5 * np.maximum(usual, 0.03 * sky))
    return region, excess


def white_area(counts, empty, h, s, area):
    """Light above the smooth sky in a box of 16 by 17 km around place 0, as km2 of a white surface."""
    region, excess = beside(counts, empty, h, s)
    box = ((s > -6) & (s < 10) & (h > 21.5) & (h < 38.5))[region]
    return excess[box].sum() * REFLECTANCE * area if box.sum() > 0.8 * 16 * 17 / area else np.nan


def section_colour(event, images, origin):
    print("\nSection 3.3. Colour at 08:29:40 UT, light as km2 of a white surface")
    distance = direction(*event["place"])[2]
    found = {}
    for band, wavelength in WAVELENGTH.items():
        counts, first = images[f"band{band}"], images[f"band{band}_first"]
        h, s = elements(counts.shape, first, origin, band)
        area = (element_angle(band) * distance) ** 2
        empty = np.array(
            [white_area(counts, 20, h, s - x, area) for x in range(-300, 1501, 30) if abs(x) > 60]
        )
        empty = empty[np.isfinite(empty)]
        found[band] = white_area(counts, 20, h, s, area), spread(empty)
        text = f"{len(empty)} empty places, highest {empty.max():.3f}"
        print(f"    {wavelength:.2f} um: {found[band][0]:.3f} +- {found[band][1]:.3f} ({text})")
    value, error = np.array(list(found.values())).T
    check(
        "0.47, 0.51, 0.64 and 0.86 um: %.2f, %.2f, %.2f and %.2f km2" % tuple(value[:4])
        + ", uncertainties %.2f, %.2f, %.2f and %.2f km2" % tuple(error[:4]),
        [round(v, 2) for v in value[:4]] == [0.57, 0.43, 0.24, 0.19]
        and [round(v, 2) for v in error[:4]] == [0.02, 0.01, 0.02, 0.02],
    )
    faint = [round(v, 1) for v in value[4:] / error[4:]]
    check(f"1.6 and 2.3 um: {faint[0]} and {faint[1]} times the uncertainty", faint == [1.3, 1.2])
    weight = np.minimum(value / error, 30)[:4]
    slope = np.polyfit(np.log(list(WAVELENGTH.values())[:4]), np.log(value[:4]), 1, w=weight)[0]
    check(
        f"{value[0] / value[3]:.1f} times brighter at 0.47 than at 0.86 um, wavelength to the power"
        f" {slope:.1f}",
        (round(value[0] / value[3], 1), round(slope, 1)) == (3.0, -2.0),
    )


# ------------------------------------------------------------------ Section 4


def shifted(a, b, size):
    """Sum over the products of two maps for every shift of the second one, from Fourier transforms."""
    return fft.irfft2(fft.rfft2(a, (size, size)) * np.conj(fft.rfft2(b, (size, size))), (size, size))


def shadow_match(lost, clear, shadows, first):
    """Correlation of the light lost on the ice with each computed shadow, over the shadow and 8 km around it,
    when the cloud is moved by up to 300 km east and north."""
    n, steps = len(lost), np.arange(-300, 301)
    size = fft.next_fast_len(2 * n)
    ground = np.where(clear, lost - lost[clear].mean(), 0)
    match = np.full((len(shadows), len(steps), len(steps)), np.nan)
    for shadow, out in zip(shadows, match):
        i, j = np.nonzero(shadow > 0.02 * shadow.max())
        part = np.pad(shadow, 9)[i.min() + 1 : i.max() + 18, j.min() + 1 : j.max() + 18]
        height, width = n - part.shape[0] + 1, n - part.shape[1] + 1
        pairs = ((clear, 1), (ground, 1), (ground**2, 1), (clear, part), (clear, part**2), (ground, part))
        sums = [shifted(a, b * np.ones_like(part), size)[:height, :width] for a, b in pairs]
        number, g, gg, p, pp, gp = sums
        number[number < 0.5 * part.size - 0.01] = np.nan  # at least half of the ground must be clear
        r = (gp - g * p / number) / np.sqrt((gg - g**2 / number) * (pp - p**2 / number))
        y, x = first[0] + i.min() - 8 + steps, first[1] + j.min() - 8 + steps
        a, b = (y >= 0) & (y < height), (x >= 0) & (x < width)
        out[np.ix_(a, b)] = r[np.ix_(y[a], x[b])]
    return match


def separate_places(match):
    """Number of places that differ, from the autocorrelation; neighbours share most of their ground."""
    known = np.isfinite(match)
    size = fft.next_fast_len(2 * len(match))
    around = np.where(known, match - np.nanmean(match), 0)
    alike = shifted(around, around, size) / np.maximum(shifted(known, known, size), 1)
    alike /= np.mean(around[known] ** 2)
    step = np.minimum(np.arange(size), size - np.arange(size))
    return known.sum() / alike[(np.hypot(*np.meshgrid(step, step)) <= 60) & (alike >= 0.1)].sum()


def section_shadow():
    print("\nSection 4. Shadow on the ice, correlation with the light lost in the image of NOAA-21")
    ice = np.load(DATA / "noaa21_ice_2023-03-11.npz")
    lost, shadows, first = ice["light_lost"].astype(float), ice["shadow"].astype(float), ice["shadow_first"]
    n, steps = len(lost), np.arange(-300, 301)
    away = np.hypot(*np.meshgrid(steps, steps))
    found, tested = [], []
    for margin in (4, 1):
        match = shadow_match(lost, ice[f"clear_{margin}km"], shadows, first)
        here = match[:, 300, 300]
        best = int(np.nanargmax(here))
        others = np.where(np.isfinite(match).sum(0) > 15, np.fmax.reduce(match), np.nan)
        # leave out places within 45 km and those whose shadow comes within 15 km of the one found
        own = np.zeros((n, n), bool)
        i, j = np.nonzero(shadows[best] > 0.02 * shadows[best].max())
        own[first[0] + i, first[1] + j] = True
        wide = ndimage.distance_transform_cdt(~own, "taxicab") <= 15
        overlap = shifted(wide, own, fft.next_fast_len(2 * n))[np.ix_(steps, steps)]
        others[(away < 45) | (overlap > 0.5)] = np.nan
        total, good = np.isfinite(others).sum(), int((others >= here[best]).sum())
        found.append((best - 15, here[best], good, total, separate_places(others), here[15]))
        tested.append(np.nonzero(np.isfinite(here))[0] - 15)
    (d, r, k, total, separate, _), (d1, r1, k1, total1, _, listed) = found
    ends = [int(v) for t in tested for v in (t.min(), t.max())]
    check(
        f"enough clear ice with 4 km left out for clouds {ends[0]} to {ends[1]} km nearer, with 1 km left out"
        f" for {ends[2]} to {ends[3]} km nearer",
        ends == [1, 15, -4, 15] and [len(t) for t in tested] == [15, 20],
    )
    check(
        f"4 km left out around clouds: {r:.2f} for a cloud {d} km nearer, {k} of {total:,} places within 300"
        f" km (about {round(separate, -1):.0f} separate ones) as good",
        (d, round(r, 2), k, total, round(separate, -1)) == (11, 0.58, 1, 142627, 160),
    )
    check(
        f"1 km left out: {r1:.2f} at {d1} km, {k1} of {total1:,} places as good; {listed:.2f} at the listed"
        " position",
        (d1, round(r1, 2), k1, total1, round(listed, 2)) == (11, 0.28, 3865, 170340, -0.08),
    )


# ------------------------------------------------------------------ Section 5


TABLE_2 = """
2017-07-13 09:30 23.1 N  60.7 E 35.0 0.23  2.5 12.5  70  8 22.0
2018-09-25 14:10 23.5 S  56.8 E 33.0 1.90  6.8 16.8   6  8  3.3
2021-03-05 13:50 81.1 S 141.1 E 32.5 0.13  9.6 19.6  12  8  9.9
2022-01-01 20:23 66.1 N 152.6 W 35.5 0.42  7.6 17.6  88  8  2.6
2023-12-30 21:04 63.4 S  79.9 E 37.0 0.65  5.0 14.9  97  8  3.1
2024-11-29 17:57 79.4 S  74.6 E 62.0 0.19  2.4 12.4  54  8  2.9
2026-03-23 19:23 54.6 N 144.1 W 35.0 0.17  7.2 17.2  67  8  9.4
2016-02-23 03:59 32.3 N  67.2 E 44.0 0.12  2.9 12.9 154 33  3.5
2018-01-15 02:18 52.0 S  57.2 E 43.6 0.55 10.5 20.5 152 33  3.2
2020-10-22 17:39 22.0 N 133.5 W 40.0 0.14  3.6 13.6  45 33  1.8
2022-02-17 03:53  5.4 N  56.4 E 32.4 0.20 11.2 21.2 151 33 15.6
2023-02-02 20:49 26.2 S 143.1 W 33.0 0.10  8.2 18.2  83 33 49.1
2024-02-26 11:21 22.9 N  57.1 E 33.1 0.13  2.1 12.1  45 33  3.1
"""


def above_horizon(time, place):
    """Elevation of the Sun above the horizon that is seen from the listed altitude, in degrees."""
    return sunlight(time, place)[0] + float(np.degrees(np.arccos(RADIUS / (RADIUS + place[2]))))


def strongest(view, heights, places):
    """Strongest patch in a box of tangent heights and places: units, counts, tangent height, place."""
    low, middle = heights[0] - BOTTOM, view[0].shape[1] // 2
    box = slice(low, heights[1] - BOTTOM + 1), slice(middle + places[0], middle + places[1] + 1)
    i, j = np.unravel_index(np.nan_to_num(view[0][box], nan=-9).argmax(), view[0][box].shape)
    values = (round(float(v[box][i, j]), 1) for v in view)
    return (*values, heights[0] + int(i), places[0] + int(j))


def look(f, images):
    """Everything about one of the other fireballs: patches in all its images, the last one before it, the
    first two that show the position two minutes or more after it, their score, and the strongest patches."""
    day, minutes = f["date"][:10], f["minutes"]
    listed, origin = (float(v) for v in limb(*direction(*f["place"])[:2]))
    views = [
        patches(counts, empty, images[day + "_first"], origin, 700)
        for counts, empty in zip(images[day], images[day + "_empty"])
    ]
    box = int(f["tangent_height_from_km"]), int(f["tangent_height_to_km"])
    earlier = [view for view, m in zip(views, minutes) if m < 0]
    pair = [k for k, m in enumerate(minutes) if m >= 2][:2]
    ((score, _, *where),) = scores(views[pair[0]][0], views[pair[1]][0], (0,), 30, box, 15)
    return {
        "fireball": f,
        "views": views,
        "box": box,
        "before": earlier[-1] if earlier else None,
        "pair": pair,
        "listed": round(listed),
        "score": round(score, 1),
        "where": tuple(where),
        "patch": [strongest(views[k], box, (-30, 30)) for k in pair],
    }


def around(p, tangent, place):
    """Strongest patch in the last image before the fireball, no farther than two appearances may be."""
    heights = max(tangent - 3, p["box"][0]), tangent + 3
    return strongest(p["before"], heights, (place - 15, place + 15))[0]


def section_rules(event, table):
    """The fireballs, boxes, images and other days of the comparison."""
    others, left_out = [], []
    for f in table:
        time = f["flash"] + timedelta(minutes=10)
        if f is event or limb(*direction(*f["place"])[:2])[0] <= 15:
            continue
        if sunlight(time, f["place"])[0] > -4:
            others.append(f)
        elif above_horizon(time, f["place"]) > 0:
            left_out.append((f["date"][:10], f["place"][2]))
    later = sum(f["date"] > "2020" for f in others)
    check(
        f"{len(others)} other fireballs above the limb with the Sun at most 4 degrees below the horizon,"
        f" {later} of them since 2020; left out although the Sun stood above the horizon of its altitude: "
        + ", ".join(f"{day} at {height:.0f} km" for day, height in left_out),
        (len(others), later, left_out) == (13, 9, [("2025-01-11", 61.0)]),
    )
    boxes, late = [], []
    for f in (f for f in table if "images" in f):
        lat, lon, height = f["place"]
        low, high = (round(float(limb(*direction(lat, lon, height + d)[:2])[0])) for d in (-10, 8))
        table_box = int(f["tangent_height_from_km"]), int(f["tangent_height_to_km"])
        boxes.append(table_box == (max(low, 16), high))
        for seen, name in zip(f["seen"], f["images"].split()):
            nominal = datetime.strptime(f["date"][:10] + name, "%Y-%m-%d%H%M")
            late.append((seen - nominal).total_seconds() / 60)
    check(
        f"{sum(boxes)} of {len(boxes)} boxes reach from 10 km below the listed altitude to 8 km above it, but"
        " not below a tangent height of 16 km",
        sum(boxes) == len(boxes) == 15,
    )
    check(
        f"limb recorded {min(late):.1f} to {max(late):.1f} minutes after the nominal times of these images",
        (round(min(late), 1), round(max(late), 1)) == (0.6, 9.7),
    )
    ordinary = {f["date"][:10]: [] for f in others}
    for r in rows("scores_near_other_fireballs.csv"):
        ordinary[r["fireball_ut"][:10]].append(float(r["score"]))
    for when, part, expected in (
        ("near the nine later fireballs", others[-later:], [(288, 5.1), (180, 16.6)]),
        ("near the four earlier ones", others[:-later], [(126, 6.7), (126, 7.3)]),
    ):
        values = [
            [v for f in part if f["sky"] == sky for v in ordinary[f["date"][:10]]]
            for sky in ("dark", "bright")
        ]
        number = [(len(v), round(max(v), 1)) for v in values]
        check(
            f"other days {when}: {number[0][0]} places against a dark sky score {number[0][1]} at most,"
            f" {number[1][0]} against a bright sky {number[1][1]}",
            number == expected,
        )
    first, second = (
        {f["date"][:10]: max(float(v) for v in f[column].split()) for f in others}
        for column in ("spread_other_days_counts", "spread_other_days_second_image_counts")
    )
    nearest = min(first, key=lambda day: abs(first[day] - 0.6))
    bright = [day for day, value in first.items() if value > 0.6]
    check(
        f"usual spread on other days above 0.6 counts near the {len(bright)} fireballs with a bright sky;"
        f" nearest to this limit {nearest} with {first[nearest]} counts, {second[nearest]} in the second"
        " image",
        bright == [f["date"][:10] for f in others if f["sky"] == "bright"]
        and (len(bright), nearest, first[nearest], second[nearest]) == (6, "2021-03-05", 0.59, 0.63),
    )
    return others, ordinary


def section_others(event, table, maps):
    print("\nSection 5. Thirteen other fireballs")
    others, ordinary = section_rules(event, table)
    images, found, lines = np.load(DATA / "himawari_other_fireballs.npz"), {}, []
    print(
        "    fireball, position, altitude in km, energy in kt, minutes after it, angle of the sunlight,"
        " threshold, score"
    )
    for f in sorted(others, key=lambda f: (int(f["threshold"]), f["date"])):
        p = found[f["date"][:10]] = look(f, images)
        lat, lon, height = f["place"]
        text = (
            f"{f['date'][:16]} {abs(lat):4.1f} {'NS'[lat < 0]} {abs(lon):5.1f} {'EW'[lon < 0]} {height:.1f}"
            f" {f['energy']:.2f}"
        )
        used = [f["minutes"][k] for k in p["pair"]]
        angle = sunlight(f["seen"][p["pair"][0]], f["place"])[1]
        text += " %4.1f %4.1f %3.0f %2s %4.1f" % (*used, angle, f["threshold"], p["score"])
        lines.append(text)
        print("    " + text)
    check("all entries of Table 2", lines == TABLE_2.strip().splitlines())
    over = {day: p["score"] for day, p in found.items() if p["score"] >= int(p["fireball"]["threshold"])}
    check(
        "reach the threshold: " + ", ".join(f"{day} ({score})" for day, score in over.items()),
        over == {"2017-07-13": 22.0, "2021-03-05": 9.9, "2023-02-02": 49.1, "2026-03-23": 9.4},
    )
    for day, (where, listed, before) in {
        "2017-07-13": ((36, -5), 35, 1.5),
        "2021-03-05": ((33, 6), 33, 2.5),
        "2026-03-23": ((33, 14), 35, 2.6),
        "2023-02-02": ((16, -26), 20, 64.7),
    }.items():
        p = found[day]
        (tangent, place), earlier = p["where"], around(p, *p["where"])
        check(
            f"{day}: tangent height {tangent} km (listed point {p['listed']} km), {place} km along the limb,"
            f" {earlier} there before the fireball",
            (p["where"], p["listed"], earlier) == (where, listed, before),
        )
    section_afterwards(table, images, found)
    clouds = []
    for day, p in found.items():
        (units, _, *where) = max(p["patch"])
        new = p["before"] and around(p, *where) < units / 2  # not there before the fireball
        if units > THRESHOLD and new:
            clouds.append(day)
    near = [v for day in clouds if day in over for v in ordinary[day]]
    check(
        f"other days near {', '.join(day for day in clouds if day in over)}: {len(near)} places score"
        f" {max(near):.1f} at most",
        (len(near), round(max(near), 1)) == (162, 6.7),
    )
    rest = [day for day in found if day not in clouds]
    dark = [
        [day for day in days if found[day]["fireball"]["sky"] == "dark"] for days in (found, clouds, rest)
    ]
    check(
        f"new patches above {THRESHOLD} units near {len(clouds)} of {len(found)} fireballs, {len(dark[1])} of"
        f" {len(dark[0])} against a dark sky (without {' and '.join(dark[2])}); not by the rules:"
        f" {', '.join(day for day in clouds if day not in over)}",
        (len(clouds), len(found), len(dark[1]), len(dark[0])) == (6, 13, 5, 7)
        and dark[2] == ["2023-12-30", "2024-11-29"]
        and [day for day in clouds if day not in over] == ["2018-09-25", "2022-01-01", "2022-02-17"],
    )
    quiet = [q[0] for day in rest if day not in over for q in found[day]["patch"]]
    check(
        f"the strongest patch in the two images after {len(quiet) // 2} others has {max(quiet)} units",
        (len(quiet), max(quiet)) == (12, 4.6),
    )
    section_brightness(event, maps, found, clouds, rest, ordinary)


def section_afterwards(table, images, found):
    """Patches that do not reach the threshold in both images, or lie outside the rules."""
    used = {f["date"][:10]: f for f in table if "images" in f}
    found = {**found, "2025-01-11": look(used["2025-01-11"], images)}
    for day, expected in {
        "2018-09-25": (178, 760, 28, 23, 11, 1.6, 3.2, -4.9, 0.9),
        "2025-01-11": (5, 23, 43, 44, 13, 2.4, 3.4, -8.4, -0.5),
    }.items():
        f, p = used[day], found[day]
        (units, counts, tangent, place), after = p["patch"][0], p["patch"][1][0]
        last, earlier = f["seen"][p["pair"][1]], around(p, tangent, place)
        sun, higher = sunlight(last, f["place"])[0], above_horizon(last, f["place"])
        check(
            f"{day}: {counts:.0f} counts in the first image, {units:.0f} units at {tangent} km (listed point"
            f" {p['listed']} km) and {place} km along the limb, {earlier} before the fireball; {after} in the"
            f" second, the Sun at {sun:.1f} deg, {abs(higher):.1f} {'above' if higher > 0 else 'below'} the"
            " horizon of the listed altitude",
            (round(counts), round(units), tangent, p["listed"], place, earlier, after)
            + (round(sun, 1), round(higher, 1))
            == expected,
        )
    f, p = used["2022-01-01"], found["2022-01-01"]
    after = [(m, *strongest(v, p["box"], (-200, 200))) for m, v in zip(f["minutes"], p["views"]) if m > 0]
    minutes, units, _, tangent, place = zip(*after)
    speed, start = np.polyfit(minutes, place, 1)
    earlier = around(p, tangent[0], place[0])
    check(
        f"2022-01-01: the strongest patches within 200 km have {', '.join(map(str, units))} units at"
        f" {min(tangent)} to {max(tangent)} km (listed point {p['listed']} km) and"
        f" {', '.join(map(str, place))} km along the limb, {earlier} before the fireball",
        (units, min(tangent), max(tangent), p["listed"], place, earlier)
        == ((12.1, 8.1, 7.0, 8.0), 33, 34, 35, (-28, -59, -96, -129), 2.9),
    )
    check(
        f"a steady drift of {speed / 0.06:.0f} m/s leads back to {start:.0f} km at the time of the fireball",
        (round(speed / 0.06), round(start)) == (-57, -1),
    )
    f, p = used["2022-02-17"], found["2022-02-17"]
    after = [(m, *strongest(v, p["box"], (-30, 30))) for m, v in zip(f["minutes"], p["views"]) if m > 0]
    minutes, units, _, tangent, place = zip(*after)
    earlier = around(p, tangent[0], place[0])
    check(
        f"2022-02-17: {min(units)} to {max(units)} units in {len(after)} images from {minutes[0]:.0f} to"
        f" {minutes[-1]:.0f} minutes after the fireball, at {min(tangent)} to {max(tangent)} km (listed point"
        f" {p['listed']} km) and {min(place)} to {max(place)} km along the limb, {earlier} before it",
        (min(units), max(units), len(after), round(minutes[0]), round(minutes[-1])) == (9.8, 20.4, 8, 1, 71)
        and (min(tangent), max(tangent), p["listed"]) == (28, 30, 23)
        and (min(place), max(place), earlier) == (-8, -3, 3.3),
    )


def section_brightness(event, maps, found, clouds, rest, ordinary):
    """Counts of the patches for the energy of the fireball, and what this would give near the others."""
    rate = strongest(maps[2], (20, 38), (-15, 15))[1] / event["energy"]
    energy = {day: p["fireball"]["energy"] for day, p in found.items()}
    each = {day: round(found[day]["patch"][0][1] / energy[day]) for day in sorted(clouds)}
    check(
        "counts per kt in the first image: "
        + ", ".join(f"{day} {value}" for day, value in each.items())
        + f"; 2023-03-11 {rate:.0f}",
        (list(each.values()), round(rate)) == ([30, 94, 35, 7, 40, 26], 36),
    )
    angle = {
        day: sunlight(p["fireball"]["seen"][p["pair"][0]], p["fireball"]["place"])[1]
        for day, p in found.items()
    }
    own = sunlight(event["seen"][2], event["place"])[1]
    small = [day for day in each if angle[day] < 30]
    larger = [value for day, value in each.items() if day not in small]
    check(
        f"the cloud of 2023-03-11 is seen at an angle of {own:.0f} degrees; without the small angles of"
        f" {' and '.join(small)} the others have {min(larger)} to {max(larger)}",
        (round(own), small, min(larger), max(larger)) == (92, ["2018-09-25", "2021-03-05"], 7, 40),
    )
    seen = {}
    for day in sorted(rest):
        p = found[day]
        units, excess = (np.nanmedian(np.abs(v[p["listed"] - BOTTOM])) for v in p["views"][p["pair"][0]])
        due = rate * energy[day]
        strength = due / (excess / units)  # in units of the usual spread at the listed altitude
        print(
            f"    {day}: at this rate {due:.0f} counts, {strength:.0f} units; other days"
            f" {max(ordinary[day]):.1f} at most; strongest patch {p['patch'][0][1]} counts"
        )
        if strength > max(ordinary[day]):
            seen[day] = round(due), p["patch"][0][1]
    check(
        "a patch of this rate would have stood out near " + ", ".join(seen),
        seen == {"2018-01-15": (20, 2.8), "2023-12-30": (23, 1.1), "2024-11-29": (7, 0.8)},
    )


# ------------------------------------------------------------------ Section 6


def great_circle(a, b):
    (p, x), (q, y) = np.radians(a), np.radians(b)
    return RADIUS * np.arccos(np.sin(p) * np.sin(q) + np.cos(p) * np.cos(q) * np.cos(x - y))


def section_alternatives(event):
    print("\nSection 6. Other explanations")
    lat, lon, _ = event["place"]
    _, south, distance = direction(*event["place"])
    turn = 360.9856 / 1440 * 10 * np.cos(south)
    shift = np.radians(turn) * distance
    check(
        f"the stars move by {turn:.1f} degrees between two images, {shift:.0f} km at the distance of the"
        " cloud",
        (round(turn, 1), round(shift)) == (2.5, 1810),
    )
    fastest = 0
    for model, hour in (("ERA5", "8"), ("ERA5", "9"), ("GFS", "8"), ("GFS", "9")):
        h, east, north = profile(model, hour, "wind_east_m_s", "wind_north_m_s")
        fastest = max(fastest, np.interp(np.arange(24, 41), h, np.hypot(east, north)).max())
    needed = 60000 / 600  # from outside the 60 km searched, within the 10 minutes between two images
    check(
        f"wind between 24 and 40 km {fastest:.0f} m/s at most; a cloud drifting in between two images needs"
        f" {needed:.0f} m/s",
        (round(fastest), round(needed)) == (15, 100),
    )
    warm = [float(np.interp(31, *profile(m, "8", "temperature_K"))) for m in ("ERA5", "GFS")]
    check(
        f"air at 31 km {warm[0]:.0f} (ERA5) and {warm[1]:.0f} K (GFS), {min(warm) - 195:.0f} K too warm for"
        " polar stratospheric clouds",
        [round(v) for v in warm] == [224, 224] and round(min(warm) - 195) == 29,
    )
    far = np.sqrt((RADIUS + 82) ** 2 - (RADIUS + 31) ** 2)
    late = (event["flash"] - datetime(2022, 12, 21, 21, 48)).days  # after the summer solstice
    check(
        f"a cloud at 82 km seen at 31 km would be {far:.0f} km from the tangent point; the day is {late} days"
        " after the solstice",
        (round(far), late) == (810, 79),
    )
    fell = rows("reentries_2023-03-11.csv")
    reach = [r for r in fell if float(r["highest_latitude_deg"]) >= -lat]
    heaviest = max(float(r["mass_kg"].rstrip("?")) for r in reach)
    timed = sum(r["date_ut"] != "2023 Mar 11" for r in reach)
    check(
        f"{len(fell)} objects re-entered on that day, {len(reach)} from orbits reaching {-lat} S, listed with"
        f" {heaviest:.0f} kg at most, {timed} with an hour",
        (len(fell), len(reach), heaviest, timed) == (23, 15, 1, 0),
    )
    need = event["energy"] * 4.184e12 / (0.5 * 7800**2) / 1000
    check(f"{event['energy']} kt at 7.8 km/s are the energy of {need:.0f} t", round(need) == 151)
    volcano = [int(round(great_circle((lat, lon), p), -1)) for p in ((-77.53, 167.17), (-53.1, 73.5))]
    check(f"Mount Erebus is {volcano[0]} km and Heard Island {volcano[1]} km away", volcano == [2140, 2420])


# ------------------------------------------------------------------ Section 7


def section_limits(event):
    print("\nSection 7. Limits")
    lat, lon, _ = event["place"]
    tangent = limb(*direction(lat, lon - 45.5 + LONGITUDE, 31 + LIFT)[:2])[0]
    check(
        f"seen from Meteosat-9 at 45.5 E the brightest part has a tangent height of {tangent:.0f} km",
        round(tangent) == 18,
    )


# ------------------------------------------------------------------ Figures


def style():
    import logging
    import matplotlib

    matplotlib.use("Agg")
    logging.getLogger("fontTools").setLevel(logging.ERROR)
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "cmr10",
            "mathtext.fontset": "cm",
            "axes.formatter.use_mathtext": True,
            "font.size": 9.5,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "pdf.fonttype": 42,
        }
    )
    return plt


def save(fig, name):
    (HERE / "figures").mkdir(exist_ok=True)
    metadata = {"CreationDate": None, "Creator": None, "Producer": None}
    fig.savefig(HERE / "figures" / name, dpi=600, metadata=metadata)
    print(f"figures/{name} written")


def figure_images(images, event, origin):
    """The surroundings of the listed position in four images, element by element."""
    plt = style()
    first, shape = images["blue_first"], images["blue"].shape[1:]
    h, s = elements(shape, first, origin)
    corner_h, corner_s = elements((shape[0] + 1, shape[1] + 1), first - 0.5, origin)
    fig, axes = plt.subplots(2, 2, figsize=(6.26, 2.55), sharex=True, sharey=True)
    fig.subplots_adjust(0.075, 0.16, 0.885, 0.92, wspace=0.07, hspace=0.36)
    for letter, a, k in zip("abcd", axes.flat, (1, 2, 4, 8)):
        region, excess = beside(images["blue"][k], images["empty"][k], h, s)
        shown = np.full(shape, np.nan)
        shown[region] = excess
        shown[(h + LIFT < 19) | (h + LIFT > 45) | (s < -18) | (s > 48)] = np.nan
        i, j = (slice(q.min(), q.max() + 1) for q in np.nonzero(np.isfinite(shown)))
        edge = slice(i.start, i.stop + 1), slice(j.start, j.stop + 1)
        mesh = a.pcolormesh(corner_s[edge], corner_h[edge] + LIFT, shown[i, j], cmap="gray", vmin=0, vmax=30)
        mesh.set_rasterized(True)
        minutes = event["minutes"][2] + 10 * (k - 2)
        when = f"{abs(minutes):.0f} min {'before' if minutes < 0 else 'after'}"
        start = images["start"][k]
        a.set_title(
            f"({letter}) {start[:2]}:{int(start[2:]) + 9:02d}:40 UT, {when}", loc="left", fontsize=9.5, pad=4
        )
        a.set(
            xlim=(-16, 46),
            ylim=(21.5, 42),
            aspect="equal",
            xticks=range(-10, 41, 10),
            yticks=(25, 30, 35, 40),
        )
    axes[0, 0].plot(0, event["place"][2], "o", ms=9, mfc="none", mec=WARM, mew=1.2)
    for a in axes[:, 0]:
        a.set_ylabel("height (km)")
    for a in axes[-1]:
        a.set_xlabel("distance along the limb (km)")
    bar = fig.add_axes([0.91, 0.2, 0.016, 0.67])
    fig.colorbar(mesh, cax=bar, ticks=range(0, 31, 10), extend="max", label="counts above the sky")
    save(fig, "images.pdf")


def figure_comparison(ordinary, found, drift, wind):
    """Scores of the other places, and the speed of each layer with the wind of the two models."""
    plt = style()
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.26, 2.05))
    fig.subplots_adjust(0.095, 0.205, 0.985, 0.895, wspace=0.25)
    value, seam = ordinary
    edges = THRESHOLD * 2 ** (np.arange(-30, 40) / 8)
    a.hist(value, edges, color="#b9b9b9", lw=0)
    a.hist(value[seam], edges, color=GREY, lw=0)
    a.axvline(THRESHOLD, color=INK, lw=0.8, ls=(0, (4, 3)))
    a.plot(found[0], 1, "o", ms=6, color=WARM, clip_on=False)
    a.text(
        found[0], 1.8, "11 March\n2023", ha="center", va="bottom", color=WARM, fontsize=8.5, linespacing=1.1
    )
    a.text(THRESHOLD * 1.12, 2600, "threshold", ha="left", va="center", color=INK, fontsize=8.5)
    a.set(
        xscale="log", yscale="log", xlim=(1, 200), ylim=(0.7, 4000), xlabel="score", ylabel="number of places"
    )
    a.set_xticks([1, 3, 10, 30, 100], ["1", "3", "10", "30", "100"])
    a.set_yticks([1, 10, 100, 1000], ["1", "10", "100", "1000"])
    a.minorticks_off()
    a.set_title("(a) Scores of the other places", loc="left", fontsize=9.5)

    height, speed, _ = drift.T
    b.axvline(0, color="#d0d0d0", lw=0.6)
    b.plot(wind["ERA5"], height, color=INK, lw=1)
    b.plot(wind["GFS"], height, color=INK, lw=1, ls=(0, (4, 2)))
    b.plot(speed, height, "o", ms=4.5, color=WARM)
    b.text(10.5, 35.9, "ERA5", ha="left", va="center", color=INK, fontsize=8.5)
    b.text(-7.8, 29.5, "GFS", ha="left", va="center", color=INK, fontsize=8.5)
    b.text(9.4, 37.4, "cloud", ha="left", va="center", color=WARM, fontsize=8.5)
    b.set(xlim=(-8.5, 14), ylim=(26, 39), xticks=range(-5, 11, 5), yticks=range(26, 39, 2))
    b.set(xlabel="speed along the limb (m/s)", ylabel="height (km)")
    b.set_title("(b) Motion of the layers", loc="left", fontsize=9.5)
    for axes in (a, b):
        axes.spines[["top", "right"]].set_visible(False)
    save(fig, "comparison.pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--figures", action="store_true", help="redraw the figures")
    arguments = parser.parse_args()
    table = fireballs()
    event = next(f for f in table if f["date"] == "2023-03-11 08:21:28")
    images = dict(np.load(DATA / "himawari9_2023-03-11.npz"))
    images["band1"], images["band1_first"] = images["blue"][2], images["blue_first"]
    origin = section_images(event, table)
    maps, found = section_detection(event, images, origin)
    ordinary = section_other_places(maps, found, images, origin)
    section_growth(event, images, maps, found, origin)
    drift, wind = section_motion(event, maps)
    section_colour(event, images, origin)
    section_shadow()
    section_others(event, table, maps)
    section_alternatives(event)
    section_limits(event)
    if arguments.figures:
        print()
        figure_images(images, event, origin)
        figure_comparison(ordinary, found, drift, wind)
    failed = results.count(False)
    print(f"\n{len(results) - failed} of {len(results)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
