"""The GPS-overlay clip fleet — dashcam uploads that carry their own ground truth.

Every clip here burns a live lat/lon into the frame, so
:mod:`monocular_osm.gps_overlay` can OCR a GPS track off it and
``scripts/build_overlay_fleet.py`` turns that into a ``ground_truth/*.json``
with no manual labelling at all. Adding a clip is one entry in :data:`CLIPS`.

The two fields that actually need a human eye are ``region`` (which band of
the frame the stamp sits in) and ``window`` (the seconds to analyse). Both
are cheap to check: ``scripts/build_overlay_fleet.py --probe <id>`` writes a
single annotated frame.

Formats present in this fleet, and why that matters — each one broke the
parser in a different way, and together they are the regression corpus in
``tests/test_gps_overlay.py::test_parse_latlon_real_ocr_output``:

    VIOFO A229 Pro   "000MPH  N:41.8933 W:87.6216"   4 dp  (~11 m)
    WolfBox i07      "0 mPh  N:33.773609 W:84.371269" 6 dp (~0.1 m)
    ROVE R2-4K       "28MPH  N33.49497 W111.91312"   5 dp  (~1 m)
    DOD LS460W       "N42° 20' 18.07\"  W83° 3' 23.70\""  0.01" (~0.3 m)
    YouTube Capture  "42 22'59\"N  83 10'35\"W"       1"    (~31 m)
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class OverlayClip:
    """One overlay dashcam clip and how to read its stamp."""

    video_id: str
    #: Where the burned-in coordinates sit: "bottom", "top" or "full".
    region: str
    #: (start_sec, end_sec) analysed — downloaded, OCR'd and covered by GT.
    window: tuple[float, float]
    #: What the overlay looks like, for the reader. Not used by the code.
    overlay: str
    #: Human note: route, camera, why the clip is interesting.
    note: str
    #: Only when reverse geocoding picks a name the OSM graph fetch dislikes.
    city_override: str | None = None
    #: Benchmark split. Every clip that existed when the method was tuned is
    #: "dev". A clip added AFTER the method is frozen is "test": add it with
    #: split="test" BEFORE running anything on it, and never tune on its result.
    #: "test2" is the second held-out set, for methods built after "test" was
    #: scored (added 2026-11-05); "test3" the third, for methods built after
    #: "test2" was scored (added 2026-11-07); "test4" is the fresh batch
    #: registered after test3 was scored (added 2026-11-10); "test5" the batch for
    #: the dense pass-1 held-out test (added 2026-11-17).
    split: str = "dev"

    @property
    def url(self) -> str:
        return f"https://www.youtube.com/watch?v={self.video_id}"


# A 10-minute window is the default: it spans the ~400-500 s monocular-VO
# sweet spot with margin, and keeps eight clips at a few hundred MB rather
# than several GB (these uploads run 10-38 minutes).
_W = (0.0, 600.0)

CLIPS: tuple[OverlayClip, ...] = (
    OverlayClip(
        video_id="vCSEG6KaFng", region="bottom", window=_W,
        overlay="000MPH  N:41.8933 W:87.6216   (VIOFO A229 Pro, 4K)",
        note="Chicago Loop / River North, daylight. Dense high-rise canyon — "
             "the hardest case for sky/skyline channels, the easiest for OCR.",
    ),
    OverlayClip(
        video_id="LmIHvLMLqFk", region="bottom", window=_W,
        overlay="000MPH  N:41.8856 W:87.6250   (VIOFO, 1080p)",
        note="Chicago at NIGHT, wet road. Same city and camera as vCSEG6KaFng "
             "one week earlier — a day/night A/B on near-identical geometry.",
    ),
    OverlayClip(
        video_id="wJsEQTCAg1c", region="bottom", window=_W,
        overlay="28MPH  N33.49497 W111.91312   (ROVE R2-4K)",
        note="Phoenix / Tempe / Scottsdale, Arizona. Wide arterial grid — the "
             "US-suburb failure mode that Boreas probes in Canada.",
    ),
    OverlayClip(
        video_id="ZhGb8q1kliY", region="bottom", window=_W,
        overlay="N42d 20' 18.07\"  W83d 3' 23.70\"   (DOD LS460W)",
        note="Detroit, downtown to northwest, 2016. Hemisphere-PREFIX DMS; the "
             "degree sign OCRs as an 8.",
    ),
    OverlayClip(
        video_id="1nF_7l07i-E", region="bottom", window=_W,
        overlay="N42d 19' 53.68\"  W83d 3' 11.80\"   (DOD LS460W)",
        note="Detroit, driving INTO downtown, 2016. Same camera as ZhGb8q1kliY, "
             "opposite direction — a heading-disambiguation pair.",
    ),
    OverlayClip(
        video_id="g5lnpYCk1Ec", region="top", window=_W,
        overlay="42 22'59\"N  83 10'35\"W   (YouTube Capture, TOP band)",
        note="Detroit to Roseville, Michigan. The only TOP-band overlay, and the "
             "only 1-arcsecond one (~31 m quantisation) — treat its GT as coarse.",
    ),
    OverlayClip(
        video_id="y66ZkRpUh4k", region="bottom", window=_W,
        overlay="0 mPh  N:33.773609 W:84.371269   (WolfBox i07)",
        note="Atlanta at dusk, surface streets. From the 'ASMR Driving Videos' "
             "playlist (PL6v9miqhGL1OjKF_jSdVGlipisb48FVNQ), most of which is "
             "unrelated short-form video — only this and kxEDNj5L_yQ are dashcam.",
    ),
    OverlayClip(
        video_id="kxEDNj5L_yQ", region="bottom", window=_W,
        overlay="65 mPh  N:33.853474 W:84.431641   (WolfBox i07)",
        note="Atlanta — Vinings / Midtown / Buckhead, partly freeway. Freeway "
             "stretches are a deliberate hard case: no turns for the shape matcher.",
    ),
    OverlayClip(
        video_id="Wrn4_uCxRCQ", region="bottom", window=_W,
        overlay="2MPH  N54d 58' 55.29\"  W1d 36' 24.77\"   (Nextbase NBDVR402G)",
        note="Newcastle upon Tyne, UK — Tyne Bridge, Central Motorway, Jesmond, "
             "Coast Road. The first non-US clip in this fleet and the first with a "
             "SINGLE-DIGIT degree longitude (W1d), which no US clip exercises — "
             "every other stamp here sits at 83-111 degrees west. Also a fifth "
             "camera family (Nextbase), and its clock reads 14/01/2000, a reminder "
             "that the stamp's DATE is not to be trusted even where its position is.",
    ),
    # ---- HELD-OUT TEST CLIPS (added 2026-10-24, split="test") ----------------
    # Chosen from YouTube by a web search for burned-in lat/lon stamps (read off
    # YouTube's own frame thumbnails), in cities not used before, BEFORE any
    # pipeline run on them and while the 200 m-goal method was still being
    # developed on the clips above. Never tune on their results. city_override
    # is the city each TITLE names (the benchmark's fairness rule), not a
    # reverse geocode of the ground truth.
    # (Den Haag nsy7qRN_oaw was selected too, but YouTube reported it
    # unavailable when its window was downloaded on 2026-10-24; dropped.)
    OverlayClip(
        video_id="nsONSyk9wtc", region="bottom", window=_W, split="test",
        city_override="NYC, New York, USA",
        overlay="N40.70906 W73.99691   (ROVE R2-4K)",
        note="Midtown Manhattan, FDR Drive, Manhattan and Brooklyn Bridges. "
             "Dense high-rise canyon; the same uploader as the Scottsdale clip.",
    ),
    OverlayClip(
        video_id="bF5IfC2ZHjQ", region="bottom", window=_W, split="test",
        city_override="Ottawa, Canada",
        overlay="N:45.35308 W:75.78294 94km/h   (bottom left)",
        note="Ottawa: Draper Av to Queen St, partly on the Queensway highway.",
    ),
    OverlayClip(
        video_id="5b-tgjtwb2U", region="bottom", window=(0.0, 420.0), split="test",
        city_override="Manchester, UK",
        overlay="Nextbase DMS",
        note="Old Trafford to Manchester city centre (7:01 upload).",
    ),
    OverlayClip(
        video_id="zt8rHvHKBUU", region="bottom", window=_W, split="test",
        city_override="Bern, Switzerland",
        overlay="N 46 57'20.1\" E 7 26'51.3\"   (MiVue 798D, bottom right)",
        note="Bern city centre round trip, October 2019. First east-longitude "
             "DMS stamp from a MiVue camera.",
    ),
    OverlayClip(
        video_id="4LvkBo69jZo", region="bottom", window=_W, split="test",
        city_override="Strasbourg, France",
        overlay="N 48 34'25.5\" E 7 45'19.1\"   (MiVue 588)",
        note="Strasbourg city tour, December 2017.",
    ),
    OverlayClip(
        video_id="iJ2JvNk4Rmk", region="bottom", window=_W, split="test",
        city_override="Frankfurt am Main, Germany",
        overlay="MiVue 798D DMS",
        note="Frankfurt am Main city centre, December 2019.",
    ),
    OverlayClip(
        video_id="SjnUeNH-Kno", region="top", window=_W, split="test",
        city_override="Dublin, Ireland",
        overlay="N53.35xxxx W6.32xxxx   (DOD GS600, top left)",
        note="Dublin, September 2013: old, soft footage; Mapillary imagery is "
             "years newer, an appearance-gap case like KITTI.",
    ),
    OverlayClip(
        video_id="-1xwoetuoOg", region="bottom", window=_W, split="test",
        city_override="Sydney, Australia",
        overlay="S 33 54'43.7\" E 151 00'37.2\"   (Navman)",
        note="Sydney western suburbs: the only southern/eastern-hemisphere "
             "clip, and a route far from the city centre.",
    ),
    # ---- SECOND HELD-OUT SET (added 2026-11-05, split="test2") --------------
    # For methods built after "test" was scored (the assisted policy). Found by
    # a fixed YouTube screen (city named in the title, not used before, >= 7
    # min, real-time forward-facing footage) whose stamps were read off three
    # full-resolution frames before anything else was looked at; first two
    # passing clips per city in search order. Never tune on their results.
    OverlayClip(
        video_id="2sS6glBBm8g", region="bottom", window=_W, split="test2",
        city_override="Amsterdam, Netherlands",
        overlay="14KM/H N52.365137 E4.891943   (VIOFO A119 Mini 2, bottom left)",
        note="Amsterdam canal ring, November 2025; titled as a traffic-moments "
             "video, so it may be cut (the GT window is the longest continuous run).",
    ),
    OverlayClip(
        video_id="GnXsgpVPvww", region="bottom", window=_W, split="test2",
        city_override="Warsaw, Poland",
        overlay="decimal lat/lon (bottom)",
        note="Warsaw city centre, skyscraper district.",
    ),
    OverlayClip(
        video_id="lCm2a3kOEmE", region="bottom", window=_W, split="test2",
        city_override="Warsaw, Poland",
        overlay="decimal lat/lon (bottom)",
        note="Warsaw, south to north along the skyline.",
    ),
    OverlayClip(
        video_id="y2om3vbdcKc", region="bottom", window=_W, split="test2",
        city_override="Montreal, Canada",
        overlay="decimal lat/lon (bottom)",
        note="Montreal north, a 'daily dashcam observations' episode. Ground truth "
             "FAILED (too few readable fixes) before any run; replaced by the next "
             "passing Montreal candidate in search order, jur2mWIr9IY.",
    ),
    OverlayClip(
        video_id="jur2mWIr9IY", region="bottom", window=_W, split="test2",
        city_override="Montreal, Canada",
        overlay="decimal lat/lon (bottom)",
        note="Montreal north, another 'daily dashcam observations' episode "
             "(replaces y2om3vbdcKc). Ground truth FAILED too (too few readable "
             "fixes); no passing Montreal candidate remains.",
    ),
    OverlayClip(
        video_id="0jJbdTcDseI", region="bottom", window=_W, split="test2",
        city_override="Montreal, Canada",
        overlay="decimal lat/lon (bottom)",
        note="Titled Montreal; the stamps put the drive on the A440 in Laval, "
             "a separate municipality north of the island (like Phoenix).",
    ),
    OverlayClip(
        video_id="HpBfjRA60ws", region="bottom", window=_W, split="test2",
        city_override="Paris, France",
        overlay="decimal lat/lon (bottom)",
        note="Rush-hour crossing of Paris on the A1, A3 and the Peripherique.",
    ),
    OverlayClip(
        video_id="1bGf8OD9Fqo", region="bottom", window=_W, split="test2",
        city_override="Budapest, Hungary",
        overlay="decimal lat/lon (bottom)",
        note="Budapest 2020, north along the Danube (screen round 3).",
    ),
    OverlayClip(
        video_id="XO6H3mGMKYg", region="bottom", window=_W, split="test2",
        city_override="Munich, Germany",
        overlay="VIOFO A329s decimal lat/lon (bottom)",
        note="Titled Munich; the drive leaves the city for Germering on the "
             "Autobahn, so part of it lies outside the named city.",
    ),
    # ---- THIRD HELD-OUT SET (added 2026-11-07, split="test3") ---------------
    # For the metro-ring search (rule test3_2026_11). Found by the fixed screen
    # benchmarks/test3_screen/screen5.py; first two passing clips per city in
    # search order, the first ten whose ground truth builds with >= 500 m of
    # route. Never tune on their results.
    OverlayClip(
        video_id="8BUtb7TKUFA", region="bottom", window=_W, split="test3",
        city_override="Düsseldorf, Germany",
        overlay="decimal lat/lon (bottom)",
        note="Düsseldorf, a slow car convoy through the city (3 h upload).",
    ),
    OverlayClip(
        video_id="HfK2LuXQtfA", region="bottom", window=_W, split="test3",
        city_override="Düsseldorf, Germany",
        overlay="decimal lat/lon (bottom)",
        note="Düsseldorf, a slow car convoy through the city (1 h 45 min upload).",
    ),
    OverlayClip(
        video_id="6GciDYJ1FUc", region="bottom", window=_W, split="test3",
        city_override="Eindhoven, Netherlands",
        overlay="decimal lat/lon (bottom)",
        note="Titled 'From Eindhoven to Maasbree' (2016): leaves Eindhoven for Limburg.",
    ),
    OverlayClip(
        video_id="G6bUX4GvSbE", region="bottom", window=_W, split="test3",
        city_override="Bristol, UK",
        overlay="decimal lat/lon (bottom)",
        note="Bristol, a dealership mechanic's drive in a customer's car (442 s upload).",
    ),
    OverlayClip(
        video_id="dsQZSk-dWGo", region="bottom", window=_W, split="test3",
        city_override="Belfast, UK",
        overlay="decimal lat/lon (bottom)",
        note="Belfast, a 'driving and daily observations' upload. Ground truth FAILED (edited: 10 fixes in the longest cut-free run) before any run; replaced under the rule by the next passing clip in city order.",
    ),
    OverlayClip(
        video_id="BrM-LdwP2vA", region="bottom", window=_W, split="test3",
        city_override="Belfast, UK",
        overlay="decimal lat/lon (bottom)",
        note="Belfast, a 'stupid drivers and daily observations' upload. Ground truth FAILED (edited: 8 fixes in the longest cut-free run) before any run; replaced under the rule by the next passing clip in city order.",
    ),
    OverlayClip(
        video_id="vp_D8mxgEkA", region="bottom", window=_W, split="test3",
        city_override="Cork, Ireland",
        overlay="decimal lat/lon (bottom)",
        note="Cork city at dusk, a VIOFO A129 test drive (2019).",
    ),
    OverlayClip(
        video_id="Gw-mFsRIHEA", region="bottom", window=_W, split="test3",
        city_override="Aarhus, Denmark",
        overlay="decimal lat/lon (bottom)",
        note="Titled 'Grenaa to Billund via Aarhus' at sunset. Ground truth FAILED (edited: 8 fixes in the longest cut-free run) before any run; replaced under the rule by the next passing clip in city order (Aarhus had no second).",
    ),
    OverlayClip(
        video_id="K_54XHyzRn8", region="bottom", window=_W, split="test3",
        city_override="Riga, Latvia",
        overlay="decimal lat/lon (bottom)",
        note="Riga, a Garmin nuvicam test drive.",
    ),
    OverlayClip(
        video_id="5koGsNdaVvE", region="bottom", window=_W, split="test3",
        city_override="Bratislava, Slovakia",
        overlay="decimal lat/lon (bottom)",
        note="Bratislava, a 4K drive (screen round 3: downloaded sections).",
    ),
    OverlayClip(
        video_id="MMKAehhi-tA", region="bottom", window=_W, split="test3",
        city_override="Katowice, Poland",
        overlay="decimal lat/lon (bottom)",
        note="Titled 'Podzamcze - Katowice' (screen round 3); replaces a failed Belfast clip.",
    ),
    OverlayClip(
        video_id="5ewPAw_gIeI", region="bottom", window=_W, split="test3",
        city_override="Katowice, Poland",
        overlay="decimal lat/lon (bottom)",
        note="Titled 'Katowice - Balice [DK79]' (screen round 3); replaces a failed Belfast clip.",
    ),
    OverlayClip(
        video_id="7n4XQUBEH5Y", region="bottom", window=_W, split="test3",
        city_override="Zagreb, Croatia",
        overlay="decimal lat/lon (bottom)",
        note="Titled 'Zagreb at night ~ 4K Dashcam' (screen round 3); replaces the failed Aarhus clip.",
    ),
    # Test4 selection is registered in benchmarks/test4_screen/ before any
    # download, GT build or localization; method binding is separate/pending.
    OverlayClip(
        video_id="tK7bHJXAJX8", region="bottom", window=_W, split="test4",
        city_override="Bucharest, Romania", overlay="decimal lat/lon (bottom)",
        note="Unused fixed-screen pass; titled Garmin DriveAssist at night (Bucharest - Buzau).",
    ),
    OverlayClip(
        video_id="yd5g7jsWiEM", region="bottom", window=_W, split="test4",
        city_override="Bucharest, Romania", overlay="decimal lat/lon (bottom)",
        note="Unused fixed-screen pass; titled Garmin DriveAssist 51 LMT-S (Buzau - Bucuresti).",
    ),
    OverlayClip(
        video_id="jkkl1QgsPSo", region="bottom", window=_W, split="test4",
        city_override="Sofia, Bulgaria", overlay="decimal lat/lon (bottom)",
        note="Unused fixed-screen pass; titled Viofo A119S / (03) Driving in Sofia, BG.",
    ),
    OverlayClip(
        video_id="oPbnvEIRm3A", region="bottom", window=_W, split="test4",
        city_override="Kansas City, Missouri, USA", overlay="decimal lat/lon (bottom)",
        note="Unused fixed-screen pass; road dashcam upload is 420 seconds long.",
    ),
    OverlayClip(
        video_id="ZLmQWroXthY", region="bottom", window=_W, split="test4",
        city_override="Kansas City, Missouri, USA", overlay="decimal lat/lon (bottom)",
        note="Unused fixed-screen pass; titled Missouri: I-435 S to I-70 E in Kansas City (detour), 7/1/20.",
    ),
    OverlayClip(
        video_id="jz6o-_Y6r2E", region="bottom", window=_W, split="test4",
        city_override="Albuquerque, New Mexico, USA", overlay="decimal lat/lon (bottom)",
        note="Unused fixed-screen pass; titled Dashcam #albuquerque #dashcam #ROVE #viofo.",
    ),
    OverlayClip(
        video_id="pFbUvfr8k-Q", region="bottom", window=_W, split="test4",
        city_override="Trondheim, Norway", overlay="GPS coordinate stamp (bottom)",
        note="First passing candidate of the preregistered replacement search: Trondheim query 1, rank 4; GT QC pending at selection. No localization used.",
    ),
    # Test5, selected under benchmarks/test5_screen before any localization (2026-11-17).
    OverlayClip(
        video_id="YJmgh_0SoGs", region="bottom", window=_W, split="test5",
        city_override="Melbourne, Australia", overlay="GPS coordinate stamp (bottom)",
        note="test5 screen pass: Melbourne, Australia query 'Melbourne dashcam VIOFO' rank 9; GT QC passed before any localization.",
    ),
    OverlayClip(
        video_id="FPQyfJsbjWM", region="bottom", window=_W, split="test5",
        city_override="Rotterdam, Netherlands", overlay="GPS coordinate stamp (bottom)",
        note="test5 screen pass: Rotterdam, Netherlands query 'Rotterdam dashcam drive' rank 5; GT QC passed before any localization.",
    ),
    OverlayClip(
        video_id="ml4PPnpc-Kw", region="bottom", window=_W, split="test5",
        city_override="Glasgow, UK", overlay="GPS coordinate stamp (bottom)",
        note="test5 screen pass: Glasgow, UK query 'Glasgow dashcam GPS' rank 4; GT QC passed before any localization.",
    ),
    OverlayClip(
        video_id="kMQOOXaUBh0", region="bottom", window=_W, split="test5",
        city_override="Houston, Texas, USA", overlay="GPS coordinate stamp (bottom)",
        note="test5 screen pass: Houston, Texas, USA query 'Houston dashcam VIOFO' rank 0; GT QC passed before any localization.",
    ),
    OverlayClip(
        video_id="VaPcyHM-Wtc", region="bottom", window=_W, split="test5",
        city_override="Calgary, Canada", overlay="GPS coordinate stamp (bottom)",
        note="test5 screen pass: Calgary, Canada query 'Calgary dashcam drive' rank 2; GT QC passed before any localization.",
    ),
    OverlayClip(
        video_id="qgaSRWY8Aio", region="bottom", window=_W, split="test5",
        city_override="Belgrade, Serbia", overlay="GPS coordinate stamp (bottom)",
        note="test5 screen pass: Belgrade, Serbia query 'Belgrade dashcam drive' rank 7; GT QC passed before any localization.",
    ),
    OverlayClip(
        video_id="3cT07o9aXyQ", region="bottom", window=_W, split="test5",
        city_override="Portland, Oregon, USA", overlay="GPS coordinate stamp (bottom)",
        note="test5 screen pass: Portland, Oregon, USA query 'Portland dashcam GPS' rank 10; GT QC passed before any localization.",
    ),
    OverlayClip(
        video_id="zsqxTSNLw5A", region="bottom", window=_W, split="test5",
        city_override="Portland, Oregon, USA", overlay="GPS coordinate stamp (bottom)",
        note="test5 screen pass: Portland, Oregon, USA query 'Portland dashcam GPS' rank 11; GT QC passed before any localization.",
    ),
    # Test6, globally stratified held-out set selected under benchmarks/test6_screen before any localization (2026-11-20).
    OverlayClip(
        video_id="URC3D7Xzpq0", region="bottom", window=_W, split="test6",
        city_override="Kuala Lumpur, Malaysia", overlay="GPS coordinate stamp (bottom)",
        note="test6 worldwide screen pass (asia): Kuala Lumpur, Malaysia query 'Kuala Lumpur dashcam GPS' rank 1; GT QC passed before any localization.",
    ),
    OverlayClip(
        video_id="lc2YfKXCUv8", region="bottom", window=_W, split="test6",
        city_override="Bangkok, Thailand", overlay="GPS coordinate stamp (bottom)",
        note="test6 worldwide screen pass (asia): Bangkok, Thailand query 'Bangkok 70mai dashcam' rank 3; GT QC passed before any localization.",
    ),
    OverlayClip(
        video_id="h1wnOrVzgKg", region="bottom", window=_W, split="test6",
        city_override="Santiago, Chile", overlay="GPS coordinate stamp (bottom)",
        note="test6 worldwide screen pass (latin_america): Santiago, Chile query 'Santiago 70mai dashcam' rank 5; GT QC passed before any localization.",
    ),
    OverlayClip(
        video_id="XZrRUsdupM8", region="bottom", window=_W, split="test6",
        city_override="Toronto, Ontario, Canada", overlay="GPS coordinate stamp (bottom)",
        note="test6 worldwide screen pass (north_america): Toronto, Ontario, Canada query 'Toronto Rove dashcam' rank 4; GT QC passed before any localization.",
    ),
    OverlayClip(
        video_id="bQI9M_lpBEM", region="bottom", window=_W, split="test6",
        city_override="Athens, Greece", overlay="GPS coordinate stamp (bottom)",
        note="test6 worldwide screen pass (europe): Athens, Greece query 'Athens 70mai dashcam' rank 10; GT QC passed before any localization.",
    ),
    OverlayClip(
        video_id="hjkt-LEF4UU", region="bottom", window=_W, split="test6",
        city_override="Santiago, Chile", overlay="GPS coordinate stamp (bottom)",
        note="test6 worldwide screen pass (latin_america): Santiago, Chile query '\"Santiago\" 70mai' rank 11; GT QC passed before any localization.",
    ),
    OverlayClip(
        video_id="nlQdg-FiNns", region="bottom", window=_W, split="test6",
        city_override="Mexico City, Mexico", overlay="GPS coordinate stamp (bottom)",
        note="test6 worldwide screen pass (north_america): Mexico City, Mexico query '\"Mexico City\" 70mai' rank 3; GT QC passed before any localization.",
    ),
    OverlayClip(
        video_id="MR4dqJcW4Ao", region="bottom", window=_W, split="test6",
        city_override="Bengaluru, India", overlay="GPS coordinate stamp (bottom)",
        note="test6 worldwide screen pass (asia): Bengaluru, India query '\"Bengaluru\" dashcam' rank 6; GT QC passed before any localization.",
    ),
    # Test7, 20-city blind unseen-city holdout selected under benchmarks/test7_screen before any localization (2026-12-03).
    OverlayClip(
        video_id="wSqv89xOGoM", region="bottom", window=_W, split="test7",
        city_override="Auckland, New Zealand", overlay="GPS coordinate stamp (bottom)",
        note="test7 blind unseen-city screen pass (oceania): Auckland, New Zealand query '\"Auckland\" VIOFO' rank 1; GT QC passed before any localization.",
    ),
    OverlayClip(
        video_id="4jV1vZLJpNM", region="bottom", window=_W, split="test7",
        city_override="São Paulo, Brazil", overlay="GPS coordinate stamp (bottom)",
        note="test7 blind unseen-city screen pass (latin_america): São Paulo, Brazil query '\"São Paulo\" dashcam GPS' rank 10; GT QC passed before any localization.",
    ),
    OverlayClip(
        video_id="UCsjtfM6v6o", region="bottom", window=_W, split="test7",
        city_override="Christchurch, New Zealand", overlay="GPS coordinate stamp (bottom)",
        note="test7 blind unseen-city screen pass (oceania): Christchurch, New Zealand query '\"Christchurch\" VIOFO' rank 0; GT QC passed before any localization.",
    ),
    OverlayClip(
        video_id="EzwZet8HPbk", region="bottom", window=_W, split="test7",
        city_override="Madrid, Spain", overlay="GPS coordinate stamp (bottom)",
        note="test7 blind unseen-city screen pass (europe): Madrid, Spain query '\"Madrid\" Rove dashcam' rank 7; GT QC passed before any localization.",
    ),
    OverlayClip(
        video_id="m5v6wZ3AXQ4", region="bottom", window=_W, split="test7",
        city_override="Austin, Texas, USA", overlay="GPS coordinate stamp (bottom)",
        note="test7 blind unseen-city screen pass (north_america): Austin, Texas, USA query '\"Austin\" VIOFO' rank 5; GT QC passed before any localization.",
    ),
    OverlayClip(
        video_id="i982teof6Ws", region="bottom", window=_W, split="test7",
        city_override="Milan, Italy", overlay="GPS coordinate stamp (bottom)",
        note="test7 blind unseen-city screen pass (europe): Milan, Italy query '\"Milan\" Rove dashcam' rank 1; GT QC passed before any localization.",
    ),
    OverlayClip(
        video_id="PrqZ8jHm3gM", region="bottom", window=_W, split="test7",
        city_override="Abu Dhabi, UAE", overlay="GPS coordinate stamp (bottom)",
        note="test7 blind unseen-city screen pass (middle_east_africa): Abu Dhabi, UAE query '\"Abu Dhabi\" 70mai' rank 7; GT QC passed before any localization.",
    ),
    OverlayClip(
        video_id="4u-39w0TdYo", region="bottom", window=_W, split="test7",
        city_override="Dallas, Texas, USA", overlay="GPS coordinate stamp (bottom)",
        note="test7 blind unseen-city screen pass (north_america): Dallas, Texas, USA query '\"Dallas\" 70mai' rank 4; GT QC passed before any localization.",
    ),
    OverlayClip(
        video_id="5G9E68RTHw4", region="bottom", window=_W, split="test7",
        city_override="Curitiba, Brazil", overlay="GPS coordinate stamp (bottom)",
        note="test7 blind unseen-city screen pass (latin_america): Curitiba, Brazil query '\"Curitiba\" dashcam GPS' rank 0; GT QC passed before any localization.",
    ),
    OverlayClip(
        video_id="q5nDXvi9E3M", region="bottom", window=_W, split="test7",
        city_override="Istanbul, Turkey", overlay="GPS coordinate stamp (bottom)",
        note="test7 blind unseen-city screen pass (middle_east_africa): Istanbul, Turkey query '\"Istanbul\" 70mai' rank 3; GT QC passed before any localization.",
    ),
    OverlayClip(
        video_id="8ZxgAunKE2g", region="bottom", window=_W, split="test7",
        city_override="Nagoya, Japan", overlay="GPS coordinate stamp (bottom)",
        note="test7 blind unseen-city screen pass (asia): Nagoya, Japan query '\"名古屋\" ドラレコ GPS' rank 5; GT QC passed before any localization.",
    ),
    OverlayClip(
        video_id="LZ1bvuAaXPM", region="bottom", window=_W, split="test7",
        city_override="Boston, Massachusetts, USA", overlay="GPS coordinate stamp (bottom)",
        note="test7 blind unseen-city screen pass (north_america): Boston, Massachusetts, USA query '\"Boston\" VIOFO' rank 2; GT QC passed before any localization.",
    ),
    OverlayClip(
        video_id="Ou9a-lQwEBE", region="bottom", window=_W, split="test7",
        city_override="Fukuoka, Japan", overlay="GPS coordinate stamp (bottom)",
        note="test7 blind unseen-city screen pass (asia): Fukuoka, Japan query '\"Fukuoka\" VIOFO' rank 5; GT QC passed before any localization.",
    ),
    OverlayClip(
        video_id="vcaeVXQILcc", region="bottom", window=_W, split="test7",
        city_override="Helsinki, Finland", overlay="GPS coordinate stamp (bottom)",
        note="test7 blind unseen-city screen pass (europe): Helsinki, Finland query '\"Helsinki\" 70mai' rank 7; GT QC passed before any localization.",
    ),
    OverlayClip(
        video_id="lcC7lRt9ARM", region="bottom", window=_W, split="test7",
        city_override="Las Vegas, Nevada, USA", overlay="GPS coordinate stamp (bottom)",
        note="test7 blind unseen-city screen pass (north_america): Las Vegas, Nevada, USA query '\"Las Vegas\" VIOFO' rank 2; GT QC passed before any localization.",
    ),
    OverlayClip(
        video_id="uJKYDWyc5MI", region="bottom", window=_W, split="test7",
        city_override="Johor Bahru, Malaysia", overlay="GPS coordinate stamp (bottom)",
        note="test7 blind unseen-city screen pass (asia): Johor Bahru, Malaysia query '\"Johor Bahru\" dashcam GPS' rank 1; GT QC passed before any localization.",
    ),
    OverlayClip(
        video_id="dvmaqXHH8QI", region="bottom", window=_W, split="test7",
        city_override="Barcelona, Spain", overlay="GPS coordinate stamp (bottom)",
        note="test7 blind unseen-city screen pass (europe): Barcelona, Spain query '\"Barcelona\" dashcam GPS' rank 9; GT QC passed before any localization.",
    ),
    OverlayClip(
        video_id="keY8mFKQiXU", region="bottom", window=_W, split="test7",
        city_override="Hyderabad, India", overlay="GPS coordinate stamp (bottom)",
        note="test7 blind unseen-city screen pass (asia): Hyderabad, India query '\"Hyderabad\" VIOFO' rank 8; GT QC passed before any localization.",
    ),
    OverlayClip(
        video_id="-Adst03RLKA", region="bottom", window=_W, split="test7",
        city_override="Rome, Italy", overlay="GPS coordinate stamp (bottom)",
        note="test7 blind unseen-city screen pass (europe): Rome, Italy query '\"Rome\" VIOFO' rank 0; GT QC passed before any localization.",
    ),
    OverlayClip(
        video_id="4Kgamfy_ugg", region="bottom", window=_W, split="test7",
        city_override="San Antonio, Texas, USA", overlay="GPS coordinate stamp (bottom)",
        note="test7 blind unseen-city screen pass (north_america): San Antonio, Texas, USA query '\"San Antonio\" dashcam GPS' rank 0; GT QC passed before any localization.",
    ),
    # Test8, 20-city blind unseen-city holdout selected under benchmarks/test8_screen before any localization (2026-12-16).
    OverlayClip(
        video_id="1wjZTkT-Esc", region="bottom", window=_W, split="test8",
        city_override="Brisbane, Australia", overlay="GPS coordinate stamp (bottom)",
        note="test8 blind unseen-city screen pass (oceania): Brisbane, Australia; GT QC passed before any localization.",
    ),
    OverlayClip(
        video_id="duiar44g2Sk", region="bottom", window=_W, split="test8",
        city_override="Lisbon, Portugal", overlay="GPS coordinate stamp (bottom)",
        note="test8 blind unseen-city screen pass (europe): Lisbon, Portugal; GT QC passed before any localization.",
    ),
    OverlayClip(
        video_id="MdO9WCvtEWg", region="bottom", window=_W, split="test8",
        city_override="Lima, Peru", overlay="GPS coordinate stamp (bottom)",
        note="test8 blind unseen-city screen pass (latin_america): Lima, Peru; GT QC passed before any localization.",
    ),
    OverlayClip(
        video_id="RNiWQVxRHU8", region="bottom", window=_W, split="test8",
        city_override="Wellington, New Zealand", overlay="GPS coordinate stamp (bottom)",
        note="test8 blind unseen-city screen pass (oceania): Wellington, New Zealand; GT QC passed before any localization.",
    ),
    OverlayClip(
        video_id="qjZT4JKaIaM", region="bottom", window=_W, split="test8",
        city_override="Los Angeles, California, USA", overlay="GPS coordinate stamp (bottom)",
        note="test8 blind unseen-city screen pass (north_america): Los Angeles, California, USA; GT QC passed before any localization.",
    ),
    OverlayClip(
        video_id="73cGTjIXEVM", region="bottom", window=_W, split="test8",
        city_override="Osaka, Japan", overlay="GPS coordinate stamp (bottom)",
        note="test8 blind unseen-city screen pass (asia): Osaka, Japan; GT QC passed before any localization.",
    ),
    OverlayClip(
        video_id="0-2FddJzvCw", region="bottom", window=_W, split="test8",
        city_override="Ankara, Turkey", overlay="GPS coordinate stamp (bottom)",
        note="test8 blind unseen-city screen pass (middle_east_africa): Ankara, Turkey; GT QC passed before any localization.",
    ),
    OverlayClip(
        video_id="YIm8G1LVtFs", region="bottom", window=_W, split="test8",
        city_override="Minneapolis, Minnesota, USA", overlay="GPS coordinate stamp (bottom)",
        note="test8 blind unseen-city screen pass (north_america): Minneapolis, Minnesota, USA; GT QC passed before any localization.",
    ),
    OverlayClip(
        video_id="mlsbG3OFUNY", region="bottom", window=_W, split="test8",
        city_override="Jakarta, Indonesia", overlay="GPS coordinate stamp (bottom)",
        note="test8 blind unseen-city screen pass (asia): Jakarta, Indonesia; GT QC passed before any localization.",
    ),
    OverlayClip(
        video_id="JAlCmdL3u0U", region="bottom", window=_W, split="test8",
        city_override="Riyadh, Saudi Arabia", overlay="GPS coordinate stamp (bottom)",
        note="test8 blind unseen-city screen pass (middle_east_africa): Riyadh, Saudi Arabia; GT QC passed before any localization.",
    ),
    OverlayClip(
        video_id="4HIs4fWT3ZI", region="bottom", window=_W, split="test8",
        city_override="Mumbai, India", overlay="GPS coordinate stamp (bottom)",
        note="test8 blind unseen-city screen pass (asia): Mumbai, India; GT QC passed before any localization.",
    ),
    OverlayClip(
        video_id="7fA_vyT_c60", region="bottom", window=_W, split="test8",
        city_override="Hamilton, New Zealand", overlay="GPS coordinate stamp (bottom)",
        note="test8 blind unseen-city screen pass (oceania): Hamilton, New Zealand; GT QC passed before any localization.",
    ),
    OverlayClip(
        video_id="jMOo_JieVEs", region="bottom", window=_W, split="test8",
        city_override="Izmir, Turkey", overlay="GPS coordinate stamp (bottom)",
        note="test8 blind unseen-city screen pass (middle_east_africa): Izmir, Turkey; GT QC passed before any localization.",
    ),
    OverlayClip(
        video_id="UvPiqbkDTbE", region="bottom", window=_W, split="test8",
        city_override="Washington, D.C., USA", overlay="GPS coordinate stamp (bottom)",
        note="test8 blind unseen-city screen pass (north_america): Washington, D.C., USA; GT QC passed before any localization.",
    ),
    OverlayClip(
        video_id="5GcDRjrOiZ4", region="bottom", window=_W, split="test8",
        city_override="Dunedin, New Zealand", overlay="GPS coordinate stamp (bottom)",
        note="test8 blind unseen-city screen pass (oceania): Dunedin, New Zealand; GT QC passed before any localization.",
    ),
    OverlayClip(
        video_id="kaQg4b_VtTo", region="bottom", window=_W, split="test8",
        city_override="Durban, South Africa", overlay="GPS coordinate stamp (bottom)",
        note="test8 blind unseen-city screen pass (middle_east_africa): Durban, South Africa; GT QC passed before any localization.",
    ),
    OverlayClip(
        video_id="uPgvsv75cyw", region="bottom", window=_W, split="test8",
        city_override="Sapporo, Japan", overlay="GPS coordinate stamp (bottom)",
        note="test8 blind unseen-city screen pass (asia): Sapporo, Japan; GT QC passed before any localization.",
    ),
    OverlayClip(
        video_id="se4I9stEis0", region="bottom", window=_W, split="test8",
        city_override="Tauranga, New Zealand", overlay="GPS coordinate stamp (bottom)",
        note="test8 blind unseen-city screen pass (oceania): Tauranga, New Zealand; GT QC passed before any localization.",
    ),
    OverlayClip(
        video_id="uz2eh33l0XU", region="bottom", window=_W, split="test8",
        city_override="Townsville, Australia", overlay="GPS coordinate stamp (bottom)",
        note="test8 blind unseen-city screen pass (oceania): Townsville, Australia; GT QC passed before any localization.",
    ),
    OverlayClip(
        video_id="RJUz8uQvBLo", region="bottom", window=_W, split="test8",
        city_override="Antalya, Turkey", overlay="GPS coordinate stamp (bottom)",
        note="test8 blind unseen-city screen pass (middle_east_africa): Antalya, Turkey; GT QC passed before any localization.",
    ),
)

BY_ID = {c.video_id: c for c in CLIPS}
