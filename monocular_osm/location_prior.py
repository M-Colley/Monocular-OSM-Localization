"""Video-derived COARSE location prior — a GPS-free seed from the names the
uploader wrote in the title / description.

The deployable wall is coarse self-localization: seeding the search from a
city centroid misses peripheral / suburban drives, so the fine matcher then
searches the wrong ~1 km. But most dashcam uploads NAME the route — e.g.
"Berlin 4K … Alexanderplatz, Potsdamer Platz, Brandenburg Gate". Geocoding
those named places yields a disc that actually covers the drive, far tighter
than the city centroid, at zero visual cost.

:func:`resolve_coarse_prior` extracts candidate place phrases from the
title + description, geocodes each with the city as context, keeps those that
land near the city, and returns the robust disc (centre + radius) covering
them — a drop-in ``osm_around`` derived from the video instead of GPS truth.
"""

from __future__ import annotations

import re

from .geo import geodesic_distance_m

__all__ = [
    "resolve_coarse_prior",
    "resolve_retrieval_regions",
    "extract_place_candidates",
    "fetch_metro_bbox",
]

_CASED_PLACE = r"[A-ZÀ-ÖØ-ÞĀ-ŽͰ-ϿЀ-Я][A-Za-zÀ-ÖØ-öø-ÿĀ-žͰ-ϿЀ-я'’.-]*"
# Exclude Japanese Hiragana grammatical particles (\u3040-\u309f: の, を, に, で, ます)
# so Kanji/Katakana place nouns ('黒崎駅') are not glued into full sentences.
_CJK_PLACE = r"(?:[\u30a0-\u30ff\u3400-\u9fff]{2,12}|[\uac00-\ud7af]{2,12})"
# Non-Latin unicameral scripts: Thai, Arabic, and Devanagari (Indic).
_UNICAMERAL_PLACE = r"(?:[\u0e00-\u0e7f]{2,24}|[\u0600-\u06ff]{2,20}|[\u0900-\u097f]{2,20})"
_PLACE = rf"(?:{_CASED_PLACE}|{_CJK_PLACE}|{_UNICAMERAL_PLACE})"
_PHRASE = rf"{_PLACE}(?:[ \-]{_PLACE}){{0,3}}"
# split the text into route segments before scanning for place phrases
_SEP = re.compile(
    r"[,\|/·—–>\n\t;:。、！？「」『』【】（）\(\)\[\]\u3000]+|"
    r"(?<!\bSt)(?<!\bMt)(?<!\bDr)(?<!\bFt)(?<!\bMr)\.\s+|"
    r"→|➜|»|\bto\b|\bvia\b|\bthen\b",
    re.IGNORECASE,
)

# Generic words that are NOT place names on their own; a phrase made only of
# these is dropped. Real names survive because they carry a proper token.
_GENERIC = {
    "best", "dashcam", "dashcams", "dash", "cam", "camera", "cameras", "lens",
    "viofo", "garmin", "nextbase", "blackvue", "vantrue", "70mai", "ddpai",
    "thinkware", "gopro", "insta360", "sony", "starvis", "rove", "nexdigitron",
    "redtiger", "drive", "driving", "driver", "drivers", "ride", "virtual",
    "street", "streets", "road", "roads", "avenue", "boulevard", "walk", "walking",
    "trip", "travel", "tour", "touring", "night", "day", "morning", "evening",
    "afternoon", "sunset", "sunrise", "rain", "rainy", "cloudy", "sunny", "snow",
    "winter", "summer", "autumn", "spring", "traffic", "commute", "highway",
    "motorway", "autobahn", "freeway", "city", "downtown", "center", "centre",
    "central", "old", "town", "area", "greater", "pov", "hd", "hdr", "uhd", "4k",
    "8k", "60fps", "1080p", "1440p", "2160p", "4k60", "fps", "gps", "asmr",
    "relaxing", "beautiful", "compilation", "bad", "test", "testing", "preview",
    "minute", "minutes", "one", "time", "fast", "sped", "updated", "filmed",
    "recorded", "resolution", "claimed", "trayecto", "calles", "no", "music",
    "talking", "silent", "ambient", "sound", "sounds", "scenic", "route", "part",
    "episode", "vol", "full", "video", "footage", "germany", "france", "spain",
    "italy", "usa", "canada", "uk", "england", "scotland", "japan", "china",
    "korea", "india", "australia", "brazil", "the", "and", "a", "an", "of", "in",
    "on", "at", "from", "with", "west", "east", "north", "south", "gmbh",
    "official", "channel", "subscribe", "like", "https", "http", "www",
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december",
}

# Non-geographic camera/metadata words stripped from the outer edges of a
# candidate phrase ("#Rove Monza" -> "Monza", "Evening Drive Hyderabad Airport"
# -> "Hyderabad Airport"), while preserving geographic modifiers/suffixes like
# "West End", "Airport Road", "Old Town", or "Bloomsbury London".
_EDGE_NOISE = {
    "best", "dashcam", "dashcams", "dash", "cam", "camera", "cameras", "lens",
    "viofo", "garmin", "nextbase", "blackvue", "vantrue", "70mai", "ddpai",
    "thinkware", "gopro", "insta360", "sony", "starvis", "rove", "nexdigitron",
    "redtiger", "drive", "driving", "driver", "drivers", "ride", "virtual",
    "walk", "walking", "trip", "travel", "tour", "touring", "night", "day",
    "morning", "evening", "afternoon", "sunset", "sunrise", "rain", "rainy",
    "cloudy", "sunny", "snow", "winter", "summer", "autumn", "spring", "traffic",
    "commute", "pov", "hd", "hdr", "uhd", "4k", "8k", "60fps", "1080p", "1440p",
    "2160p", "4k60", "fps", "gps", "asmr", "relaxing", "beautiful", "scenic",
    "compilation", "bad", "test", "testing", "preview", "fast", "sped", "updated",
    "filmed", "recorded", "video", "footage", "from", "with", "past", "near",
    "through", "around", "towards", "toward", "january", "february", "march",
    "april", "may", "june", "july", "august", "september", "october", "november",
    "december",
}


def extract_place_candidates(title: str | None, description: str | None,
                             *, max_candidates: int = 14) -> list[str]:
    """Ordered, de-duplicated place-name phrases from the title + description."""
    text = " | ".join(t for t in (title, description) if t)
    if not text.strip():
        return []
    text = re.sub(r"https?://\S+", " ", text)      # drop URLs
    out: list[str] = []
    seen: set[str] = set()

    def _emit(cand: str) -> bool:
        key = cand.lower()
        if key not in seen:
            seen.add(key)
            out.append(cand)
        return len(out) >= max_candidates

    for part in _SEP.split(text):
        if not part or not part.strip():
            continue
        for m in re.finditer(_PHRASE, part):
            phrase = m.group().strip(" -–—.'’")
            toks = [t for t in phrase.split() if t]
            while toks and (
                toks[0].lower().strip(".'’-") in _EDGE_NOISE
                or (len(toks[0].strip(".'’-")) == 1 and toks[0].isascii())
            ):
                toks.pop(0)
            while toks and (
                toks[-1].lower().strip(".'’-") in _EDGE_NOISE
                or (len(toks[-1].strip(".'’-")) == 1 and toks[-1].isascii())
            ):
                toks.pop()
            phrase = " ".join(toks).strip(" -–—.'’")
            if not toks or not phrase:
                continue
            has_cjk = any("\u3040" <= ch <= "\u9fff" or "\uac00" <= ch <= "\ud7af" for ch in phrase)
            has_unicameral = any(
                "\u0e00" <= ch <= "\u0e7f"
                or "\u0600" <= ch <= "\u06ff"
                or "\u0900" <= ch <= "\u097f"
                for ch in phrase
            )
            min_ch = 2 if (has_cjk or has_unicameral) else 3
            if len(phrase) < min_ch:
                continue
            # keep only phrases with a SUBSTANTIVE token (non-generic, >=3
            # chars, or >=2 CJK/Hangul/Thai/Arabic/Devanagari chars).
            if not any(t.lower().strip(".'’-") not in _GENERIC
                       and (len(t) >= min_ch)
                       for t in toks):
                continue
            if _emit(phrase):
                return out
            # Japanese station-front / interchange compounds ('黒崎駅前' -> '黒崎駅')
            if has_cjk and phrase.endswith("駅前") and len(phrase) >= 3:
                if _emit(phrase[:-1]):
                    return out
    return out


def _geodesic_m(a: tuple[float, float], b: tuple[float, float]) -> float:
    """WGS84 geodesic distance between two ``(lat, lon)`` points (metres)."""
    return geodesic_distance_m(a[0], a[1], b[0], b[1])


def _median(xs: list[float]) -> float:
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


_GEOCODE_MEMO: dict[str, dict | None] = {}
_NOMINATIM_SESS = None
_NOMINATIM_LAST_TS: float = 0.0


def _nominatim_jsonv2(query: str) -> list[dict] | None:
    """Direct lightweight Nominatim jsonv2 query over a persistent keep-alive session."""
    global _NOMINATIM_SESS, _NOMINATIM_LAST_TS
    import time
    import requests

    if _NOMINATIM_SESS is None:
        s = requests.Session()
        s.headers["User-Agent"] = "MonocularOSMLocalization/1.0 (monocular-osm-localization)"
        _NOMINATIM_SESS = s
    for attempt in range(2):
        wait_s = 1.0 - (time.monotonic() - _NOMINATIM_LAST_TS)
        if wait_s > 0:
            time.sleep(wait_s)
        _NOMINATIM_LAST_TS = time.monotonic()
        try:
            r = _NOMINATIM_SESS.get(
                "https://nominatim.openstreetmap.org/search",
                params={"q": query, "format": "jsonv2", "limit": 5},
                timeout=12,
            )
            if r.status_code == 200:
                data = r.json()
                return data if isinstance(data, list) else []
            if attempt == 0 and r.status_code in (429, 502, 503, 504):
                time.sleep(1.5)
                continue
            return None
        except Exception:
            if attempt == 0:
                time.sleep(1.5)
                continue
            return None
    return None


def _nominatim_geocode(query: str):
    """Nominatim's first matching result with metadata, or ``None``.

    Uses an in-process memoization cache (including negative misses) and a
    lightweight persistent-session ``jsonv2`` search (avoiding osmnx's heavy
    ``polygon_geojson=1`` payloads and redundant fixed 1 s sleeps).
    """
    key = query.strip().casefold()
    if key in _GEOCODE_MEMO:
        return _GEOCODE_MEMO[key]
    items = _nominatim_jsonv2(query)
    if items is None:
        return None
    for item in items:
        cls = str(item.get("category") or item.get("class") or "")
        typ = str(item.get("type") or "")
        rank = int(item.get("place_rank") or 30)
        if cls in _BUSINESS_CLASSES or (cls == "amenity" and typ in _BUSINESS_AMENITIES):
            continue
        if rank < _MIN_PLACE_RANK:
            continue
        hit = {
            "lat": float(item["lat"]),
            "lon": float(item["lon"]),
            "name": str(item.get("name") or str(item.get("display_name", "")).split(",")[0]),
            "class": cls,
            "type": typ,
            "place_rank": rank,
        }
        _GEOCODE_MEMO[key] = hit
        return hit
    _GEOCODE_MEMO[key] = None
    return None


_METRO_BBOX_MEMO: dict[str, dict | None] = {}


def fetch_metro_bbox(
    city: str,
    *,
    cache_path: str | None = None,
    max_radius_m: float = 45_000.0,
) -> dict | None:
    """Fetch and cache the administrative bounding box and radius (m) for ``city``.

    Used by Pass-1b outer-ring expansion when Pass-1 abstains on sprawling
    metropolitan areas whose road network extends beyond a fixed 20 km circle.
    Returns ``{"south", "north", "west", "east", "center", "radius_m"}`` or ``None``.
    """
    import json
    from pathlib import Path

    key = str(city or "").strip().casefold()
    if not key:
        return None
    if key in _METRO_BBOX_MEMO:
        return _METRO_BBOX_MEMO[key]
    cpath = Path(cache_path) if cache_path else None
    if cpath is not None and cpath.is_file():
        try:
            blob = json.loads(cpath.read_text(encoding="utf-8"))
            if isinstance(blob, dict) and key in blob:
                _METRO_BBOX_MEMO[key] = blob[key]
                return blob[key]
        except Exception:
            pass

    from . import components as _comp
    if _comp.get_active_component("geocoder", "nominatim") == "offline":
        return None

    items = _nominatim_jsonv2(city)
    result = None
    for item in items or ():
        bb = item.get("boundingbox")
        if not isinstance(bb, (list, tuple)) or len(bb) != 4:
            continue
        try:
            south, north, west, east = (float(x) for x in bb)
            clat = float(item.get("lat", 0.5 * (south + north)))
            clon = float(item.get("lon", 0.5 * (west + east)))
            corners = [(south, west), (south, east), (north, west), (north, east)]
            rad = max(geodesic_distance_m(clat, clon, la, lo) for la, lo in corners)
            result = {
                "south": south,
                "north": north,
                "west": west,
                "east": east,
                "center": [clat, clon],
                "radius_m": round(min(float(max_radius_m), max(10_000.0, float(rad))), 1),
            }
            break
        except Exception:
            continue
    _METRO_BBOX_MEMO[key] = result
    if cpath is not None and result is not None:
        try:
            existing = json.loads(cpath.read_text(encoding="utf-8")) if cpath.is_file() else {}
            if not isinstance(existing, dict):
                existing = {}
            existing[key] = result
            cpath.parent.mkdir(parents=True, exist_ok=True)
            cpath.write_text(json.dumps(existing, indent=2), encoding="utf-8")
        except Exception:
            pass
    return result


def _default_geocode(query: str):
    """Dispatch to the active ``geocoder`` component (default ``nominatim``)."""
    from . import components as _comp

    backend = _comp.get_active_component("geocoder", "nominatim")
    if backend == "nominatim":
        return _nominatim_geocode(query)
    if backend == "offline":
        return None
    spec = _comp.get_component("geocoder", backend)
    return _comp.call_with_compatible_kwargs(spec.factory, query)


def _latlon(hit) -> tuple[float, float] | None:
    if hit is None:
        return None
    if isinstance(hit, dict):
        return (float(hit["lat"]), float(hit["lon"]))
    return (float(hit[0]), float(hit[1]))


#: OSM classes / amenity types that are businesses: a title word matching one
#: ("China Tours and Travel" for "Tours") names no part of the route.
_BUSINESS_CLASSES = {"shop", "office", "craft"}
_BUSINESS_AMENITIES = {"cafe", "restaurant", "fast_food", "bar", "pub", "bank",
                       "pharmacy", "fuel", "car_rental", "car_wash", "atm"}
#: Nominatim place_rank below this is coarser than a metropolitan district (state=8, country=4).
_MIN_PLACE_RANK = 12
#: rapidfuzz ratio (0-100) the matched object's name must reach.
_MIN_NAME_RATIO = 90.0


#: Generic road/commercial suffixes allowed when a >=6-char proper token names a
#: corridor ("Westpark" -> "Westpark Tollway" / "Westpark Business Center").
_CORRIDOR_SUFFIXES = {
    "tollway", "freeway", "expressway", "parkway", "highway", "motorway",
    "boulevard", "avenue", "street", "road", "drive", "business center",
    "commercial center",
}


def _is_place_match(candidate: str, hit, city: str) -> bool:
    """Does the geocoder's hit actually NAME ``candidate``?

    A title word that is a common noun geocodes to whatever object contains
    it: on the overlay fleet "Tours" -> China Tours and Travel (a shop),
    "Support" -> Signature Flight Support Terminal, "Check" -> Sam's Grocery &
    Check Cashing, "Napoleon" (Ulm) -> Napoleonweg. Accept the hit only when
    the object's name is the candidate (city words removed, fuzzy ratio >= 90),
    it is not a business, and it is not coarser than a city. Rules fixed from
    what the geocoder returns, not from localization errors. Hits without
    details (tests' plain ``(lat, lon)``) are accepted unchanged.
    """
    if not isinstance(hit, dict):
        return True
    from rapidfuzz import fuzz

    city_words = {w.strip().casefold() for part in city.split(",") for w in part.split()}

    def strip_city(text: str) -> str:
        return " ".join(w for w in text.casefold().split() if w not in city_words)

    cand_clean = strip_city(candidate)
    if not cand_clean:
        return False
    if hit.get("class") in _BUSINESS_CLASSES or (
            hit.get("class") == "amenity" and hit.get("type") in _BUSINESS_AMENITIES):
        return False
    if int(hit.get("place_rank") or 30) < _MIN_PLACE_RANK:
        return False
    name = str(hit.get("name") or "")
    name_clean = strip_city(name)
    # "Bloomsbury London" names "Bloomsbury"; "Ulm Minster" names "Ulm Minster".
    score = max(fuzz.ratio(candidate.casefold(), name.casefold()),
                fuzz.ratio(cand_clean, name_clean),
                fuzz.ratio(cand_clean.replace(" ", ""), name_clean.replace(" ", "")))
    min_ratio = 88.0 if hit.get("class") == "highway" and len(cand_clean) >= 7 else _MIN_NAME_RATIO
    if score >= min_ratio:
        return True
    if (len(cand_clean) >= 6
            and hit.get("class") in {"highway", "landuse", "place", "boundary"}
            and name_clean.startswith(cand_clean + " ")):
        rem = name_clean[len(cand_clean):].strip()
        if rem in _CORRIDOR_SUFFIXES:
            return True
    return False


def resolve_coarse_prior(
    city: str,
    title: str | None,
    description: str | None,
    *,
    geocode_fn=None,
    max_km_from_city: float = 60.0,
    margin_m: float = 500.0,
    min_radius_m: float = 800.0,
    max_radius_m: float = 6000.0,
    min_places: int = 1,
    route_length_m: float | None = None,
    max_candidates: int = 14,
) -> tuple[float, float, float, list[str]] | None:
    """Coarse prior ``(lat, lon, radius_m, matched_places)`` from named places
    in the video's title + description, or ``None`` if none resolve usefully.

    Geocodes each candidate as ``"<place>, <city>"``, keeps those within
    ``max_km_from_city`` of the city centroid, and returns the robust
    (median-centred) disc covering them. The result is meant to be used as an
    ``osm_around`` seed — video-derived, not GPS-derived.

    ``route_length_m`` (the drive's estimated length) widens the disc to the
    places' spread PLUS that length: if the named places lie on the route, no
    point of the route is farther from them than the route is long. Without it
    the disc only covers the places themselves, and two landmarks 700 m apart
    gave Ulm 4K an 845 m gate holding 38 % of its 5-minute route.
    """
    geocode_fn = geocode_fn or _default_geocode
    city_ll = _latlon(geocode_fn(city))
    if city_ll is None:
        return None
    # Any part of the city string ("Detroit", "Michigan", "USA") is the city
    # itself or coarser: never a refinement ("Michigan" geocoded to a station
    # and became an 800 m gate on a Detroit clip).
    city_parts = {p.strip().casefold() for p in city.split(",") if p.strip()}
    cands = extract_place_candidates(title, description, max_candidates=max_candidates)
    hits: list[tuple[str, tuple[float, float]]] = []
    for c in cands:
        if c.strip().casefold() in city_parts:
            continue
        hit = geocode_fn(f"{c}, {city}")
        ll = _latlon(hit)
        if ll is None or not _is_place_match(c, hit, city):
            continue
        if _geodesic_m(city_ll, ll) / 1000.0 <= max_km_from_city:
            hits.append((c, ll))
    if len(hits) < min_places:
        return None
    # When corroboration is required (min_places >= 2, e.g. noisy scene-text OCR or
    # multi-place title seeds), select the largest spatially coherent cluster rather
    # than averaging two distant hits (e.g. 20-40 km apart) into an empty midpoint.
    if min_places >= 2:
        cluster_r_m = max(11_000.0, 1.6 * float(route_length_m or 0.0))
        best_cluster: list[tuple[str, tuple[float, float]]] = []
        best_spread = float("inf")
        for _, anc_ll in hits:
            members = [h for h in hits if _geodesic_m(anc_ll, h[1]) <= cluster_r_m]
            distinct_names = {m[0].casefold() for m in members}
            if len(distinct_names) < min_places:
                continue
            c_med = (_median([m[1][0] for m in members]), _median([m[1][1] for m in members]))
            spread = max((_geodesic_m(c_med, m[1]) for m in members), default=0.0)
            if (len(distinct_names) > len({b[0].casefold() for b in best_cluster})
                    or (len(distinct_names) == len({b[0].casefold() for b in best_cluster})
                        and spread < best_spread)):
                best_cluster = members
                best_spread = spread
        if not best_cluster:
            return None
        hits = best_cluster
    lats = [h[1][0] for h in hits]
    lons = [h[1][1] for h in hits]
    centre = (_median(lats), _median(lons))
    radius = (max((_geodesic_m(centre, h[1]) for h in hits), default=0.0)
              + max(margin_m, float(route_length_m or 0.0)))
    radius = min(max(radius, min_radius_m), max_radius_m)
    return (centre[0], centre[1], radius, [h[0] for h in hits])


def resolve_retrieval_regions(
    city: str,
    title: str | None,
    description: str | None,
    *,
    center: tuple[float, float] | None = None,
    radius_m: float = 3000.0,
    max_regions: int = 6,
    geocode_fn=None,
    max_km_from_city: float = 100.0,
) -> list[dict]:
    """Independent dense retrieval discs from video-named places.

    Unlike the single coarse prior, this does not average several municipalities
    into a centre between them. Keep the existing seed and the named city, then
    distinct verified places in title/description order. Each disc keeps its own
    reference budget. The opt-in caller compares visual evidence across them;
    one uncorroborated title word never becomes a hard geographic gate.

    Country/state-scoped fallbacks let neighbouring municipalities resolve even
    when appending the primary city's name makes Nominatim miss them. The same
    name/type checks as the coarse prior and a 100 km city-distance bound reject
    businesses and far-away namesakes. No labels or ground truth are accepted.
    """
    if max_regions < 1:
        raise ValueError("max_regions must be at least one")
    if radius_m <= 0:
        raise ValueError("radius_m must be positive")
    geocode_fn = geocode_fn or _default_geocode

    def lookup(query):
        try:
            return geocode_fn(query)
        except Exception:
            return None

    city_ll = _latlon(lookup(city))
    seed = center if center is not None else city_ll
    if seed is None:
        return []
    city_ll = city_ll or seed
    regions: list[dict] = []
    separation_m = max(250.0, 0.5 * radius_m)

    def add(name, ll, origin):
        if len(regions) >= max_regions or any(
                _geodesic_m(tuple(r["center"]), ll) < separation_m for r in regions):
            return
        regions.append({"name": name, "center": [float(ll[0]), float(ll[1])],
                        "radius_m": float(radius_m), "origin": origin})

    add("search seed", seed, "seed")
    add(city, city_ll, "city")
    city_parts = {p.strip().casefold() for p in city.split(",") if p.strip()}
    suffix = ", ".join(p.strip() for p in city.split(",")[1:] if p.strip())

    def route_text(text):
        # Route words can otherwise join capitalised city names to generic
        # words ("Driving From Oakville"). Preserve the old parser unchanged.
        return re.sub(r"\b(?:from|through|around|towards?)\b", " | ", text or "",
                      flags=re.IGNORECASE)

    candidates = extract_place_candidates(route_text(title), route_text(description),
                                           max_candidates=24)
    for candidate in candidates:
        if len(regions) >= max_regions:
            break
        if candidate.casefold() in city_parts:
            continue
        queries = [f"{candidate}, {city}"]
        if suffix:
            queries.append(f"{candidate}, {suffix}")
        queries.append(candidate)
        for query in dict.fromkeys(queries):
            hit = lookup(query)
            ll = _latlon(hit)
            if (ll is not None and _is_place_match(candidate, hit, city)
                    and _geodesic_m(city_ll, ll) <= max_km_from_city * 1000.0):
                add(candidate, ll, "video_named")
                break
    return regions
