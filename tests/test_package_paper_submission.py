"""Tests for manuscript submission packaging and Zenodo/CITATION metadata."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path

from scripts.package_paper_submission import anonymize_tex, pack_deterministic_tar_gz

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_zenodo_metadata_matches_citation_cff() -> None:
    zenodo = json.loads((REPO_ROOT / ".zenodo.json").read_text(encoding="utf-8"))
    cff = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")

    assert zenodo["license"] == "MIT"
    assert zenodo["upload_type"] == "software"
    assert zenodo["creators"][0]["name"] == "Colley, Mark"
    assert zenodo["title"] in cff
    assert "https://github.com/M-Colley/Monocular-OSM-Localization" in cff


def test_anonymize_tex_redacts_author_and_repo_url() -> None:
    tex = (REPO_ROOT / "paper" / "main.tex").read_text(encoding="utf-8")
    anon = anonymize_tex(tex)

    assert "Mark Colley" not in anon
    assert "M-Colley/Monocular-OSM-Localization" not in anon
    assert "\\author{Anonymous Author(s)%" in anon
    assert "\\begin{abstract}" in anon


def test_deterministic_tar_gz_is_byte_identical_across_runs(tmp_path: Path) -> None:
    src = tmp_path / "src"
    (src / "figures").mkdir(parents=True)
    (src / "main.tex").write_text("\\documentclass{article}\n", encoding="utf-8")
    (src / "main.bbl").write_text("% bbl\n", encoding="utf-8")
    (src / "figures" / "fig.pdf").write_bytes(b"%PDF-1.4\n")

    rels = ["figures/fig.pdf", "main.bbl", "main.tex"]
    t1 = pack_deterministic_tar_gz(src, tmp_path / "a.tar.gz", rels)
    t2 = pack_deterministic_tar_gz(src, tmp_path / "b.tar.gz", list(reversed(rels)))
    assert t1.read_bytes() == t2.read_bytes()

    with tarfile.open(t1, "r:gz") as tf:
        assert tf.getnames() == ["figures/fig.pdf", "main.bbl", "main.tex"]
