# Test7 Blind Unseen-City 20-Video Holdout Protocol

Pre-registered blind holdout evaluation split (`test7`, target **20 clips across 20 distinct unseen cities** spanning 6 global regions: Europe, North America, Asia, Latin America, Oceania, and Middle East & Africa).

## Scientific Purpose & Non-Peeking Guarantees

Because `test1`–`test6` (`46` clips across `37` cities) informed post-hoc failure diagnosis during the development of `Metro-Dense v3`, `test7` provides a **strictly untouched, single-shot blind unseen-city holdout** for peer-reviewed publication:

1. **Zero City or Video Overlap:** None of the 90 pre-registered candidate cities in `selection_preregistration.json` appear anywhere in `benchmarks/manifest.json` (`dev` + `test1`–`test6`) or `OVERLAY_TITLE_CITY`, and `max_per_city = 1` guarantees 20 statistically independent cities.
2. **Cryptographic Method Freeze Before Search:** `Metro-Dense v3` (`monocular_osm` Git tree `18303e0cfe84f15ef89f8ffb195c98143e07eb88`, identical to commit `35fb6a3f6d`) and `preregistration_receipt.json` (`selection_sha256`) are recorded in `benchmarks/preregistered_rules.json` (`test7_blind_holdout_2026_12`) *before* executing any YouTube search, frame read, download, or ground-truth extraction.
3. **Zero Localization During Selection:** `screen.py`, `build_one.py`, and `drive.py` inspect only video titles, durations (`300–5400 s`), 1080p GPS-stamp crops (`25/50/75 %` within `45 km` of the city geocode), and `check_overlay_gt.py` track continuity/speed plausibility (`>= 12` fixes, `>= 0.5 km` continuous drive).
4. **Anti-Bot Compliance:** Throttled requests via `.venv`'s `yt-dlp`; any YouTube anti-bot or sign-in challenge halts immediately (`exit 75`) without retrying or bypassing.
