"""Build verified arXiv and double-blind LaTeX submission bundles from paper/.

Compiles ``paper/main.tex`` in an isolated temporary directory so build logs and
auxiliary files never pollute the repository, packages a deterministic
``tar.gz`` source archive (including the compiled ``main.bbl`` required by
arXiv), and verifies that the unpacked archive compiles standalone with
``pdflatex`` alone.
"""

from __future__ import annotations

import argparse
import io
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

from monocular_osm import __version__

REPO_ROOT = Path(__file__).resolve().parent.parent
PAPER_DIR = REPO_ROOT / "paper"

_AUTHOR_BLOCK_RE = re.compile(
    r"\\author\{Mark Colley%\s*\\thanks\{[^}]*\\url\{https://github\.com/M-Colley/Monocular-OSM-Localization\}\.\}\}",
    re.DOTALL,
)
_REPO_URL_RE = re.compile(r"https://github\.com/M-Colley/Monocular-OSM-Localization")

_LATEX_WARNING_PATTERNS = (
    "LaTeX Warning: Reference ",
    "LaTeX Warning: Citation ",
    "LaTeX Warning: There were undefined references",
    "LaTeX Warning: Label(s) may have changed",
)


def anonymize_tex(tex: str) -> str:
    """Return a double-blind copy of ``main.tex`` with author and repo URL redacted."""
    replacement = (
        "\\author{Anonymous Author(s)%\n"
        "\\thanks{Code, benchmark manifests, ground-truth polylines, pre-registration receipts, "
        "and figure scripts will be released under the MIT License upon publication.}}"
    )
    out, n = _AUTHOR_BLOCK_RE.subn(lambda _m: replacement, tex, count=1)
    if n == 0:
        out = re.sub(
            r"\\author\{[^}]*\}",
            lambda _m: "\\author{Anonymous Author(s)}",
            out,
            count=1,
        )
    out = _REPO_URL_RE.sub("https://anonymous.4open.science/r/monocular-osm-localization", out)
    return out


def find_tex_tool(name: str, tex_bin: Path | None = None) -> Path:
    """Locate ``pdflatex`` or ``bibtex`` on PATH or standard TeX Live / MiKTeX dirs."""
    search_dirs: list[Path] = []
    if tex_bin is not None:
        search_dirs.append(tex_bin)
    candidates = [
        Path("C:/texlive/2026/bin/windows"),
        Path("C:/texlive/2025/bin/windows"),
        Path("C:/texlive/2024/bin/windows"),
        Path.home() / "AppData/Local/Programs/MiKTeX/miktex/bin/x64",
        Path("C:/Program Files/MiKTeX/miktex/bin/x64"),
        Path("/usr/local/texlive/2026/bin/x86_64-linux"),
        Path("/usr/local/texlive/2025/bin/x86_64-linux"),
        Path("/Library/TeX/texbin"),
    ]
    exe = f"{name}.exe" if os.name == "nt" else name
    for d in search_dirs:
        p = d / exe
        if p.is_file():
            return p
    found = shutil.which(name)
    if found:
        return Path(found)
    for d in candidates:
        p = d / exe
        if p.is_file():
            return p
    raise FileNotFoundError(f"Could not find TeX tool {name!r}; pass --tex-bin")


def _run_tex(cmd: list[str], cwd: Path) -> str:
    env = os.environ.copy()
    tool_dir = str(Path(cmd[0]).parent)
    env["PATH"] = tool_dir + os.pathsep + env.get("PATH", "")
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    output = (proc.stdout or "") + "\n" + (proc.stderr or "")
    if proc.returncode != 0:
        tail = "\n".join(output.splitlines()[-40:])
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}\n{tail}")
    return output


def _stage_sources(paper_dir: Path, dst: Path, *, anonymous: bool) -> None:
    tex = (paper_dir / "main.tex").read_text(encoding="utf-8")
    if anonymous:
        tex = anonymize_tex(tex)
    (dst / "main.tex").write_text(tex, encoding="utf-8", newline="\n")
    shutil.copy2(paper_dir / "refs.bib", dst / "refs.bib")
    fig_dst = dst / "figures"
    fig_dst.mkdir(parents=True, exist_ok=True)
    for pdf in sorted((paper_dir / "figures").glob("*.pdf")):
        shutil.copy2(pdf, fig_dst / pdf.name)


def pack_deterministic_tar_gz(src_dir: Path, out_path: Path, rel_paths: list[str]) -> Path:
    """Write a deterministic gzip tarball containing ``rel_paths`` under ``src_dir``."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as raw_fh:
        # Fixed mtime on the gzip header guarantees reproducible bytes across runs.
        import gzip

        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_fh, mtime=0) as gz_fh:
            with tarfile.open(fileobj=gz_fh, mode="w") as tf:
                for rel in sorted(rel_paths):
                    src = src_dir / rel
                    data = src.read_bytes()
                    info = tarfile.TarInfo(name=rel.replace("\\", "/"))
                    info.size = len(data)
                    info.mtime = 0
                    info.mode = 0o644
                    info.uid = 0
                    info.gid = 0
                    info.uname = ""
                    info.gname = ""
                    tf.addfile(info, io.BytesIO(data))
    return out_path


def _check_clean_log(log_text: str, label: str) -> None:
    bad = [
        line.strip()
        for line in log_text.splitlines()
        if any(pat in line for pat in _LATEX_WARNING_PATTERNS)
    ]
    if bad:
        raise RuntimeError(f"Unresolved LaTeX warnings in {label}:\n" + "\n".join(bad))


def build_bundle(
    paper_dir: Path,
    out_dir: Path,
    *,
    version: str = __version__,
    anonymous: bool = False,
    tex_bin: Path | None = None,
    verify_standalone: bool = True,
) -> tuple[Path, Path]:
    """Compile ``paper_dir`` and emit ``(pdf_path, tar_gz_path)`` into ``out_dir``."""
    pdflatex = str(find_tex_tool("pdflatex", tex_bin))
    bibtex = str(find_tex_tool("bibtex", tex_bin))
    suffix = "anonymous" if anonymous else "arxiv"
    pdf_name = f"Metro-Dense-{version}-{'anonymous' if anonymous else 'manuscript'}.pdf"
    tar_name = f"Metro-Dense-{version}-{suffix}-source.tar.gz"

    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="metro_dense_paper_") as td:
        build_dir = Path(td) / "build"
        build_dir.mkdir()
        _stage_sources(paper_dir, build_dir, anonymous=anonymous)

        tex_flags = ["-interaction=nonstopmode", "-halt-on-error", "main.tex"]
        _run_tex([pdflatex, *tex_flags], build_dir)
        _run_tex([bibtex, "main"], build_dir)
        _run_tex([pdflatex, *tex_flags], build_dir)
        final_log = _run_tex([pdflatex, *tex_flags], build_dir)
        _check_clean_log(final_log, f"{suffix} build")

        bbl_path = build_dir / "main.bbl"
        pdf_built = build_dir / "main.pdf"
        if not bbl_path.is_file() or not pdf_built.is_file():
            raise RuntimeError("Compilation did not produce main.bbl and main.pdf")

        rel_files = ["main.tex", "main.bbl", "refs.bib"] + [
            f"figures/{p.name}" for p in sorted((build_dir / "figures").glob("*.pdf"))
        ]
        tar_path = pack_deterministic_tar_gz(build_dir, out_dir / tar_name, rel_files)
        pdf_path = out_dir / pdf_name
        shutil.copy2(pdf_built, pdf_path)

        if verify_standalone:
            verify_dir = Path(td) / "verify"
            verify_dir.mkdir()
            with tarfile.open(tar_path, "r:gz") as tf:
                tf.extractall(verify_dir, filter="data")
            # Mirror arXiv: compile strictly from the archived main.tex + main.bbl without bibtex.
            _run_tex([pdflatex, *tex_flags], verify_dir)
            v_log = _run_tex([pdflatex, *tex_flags], verify_dir)
            _check_clean_log(v_log, f"{suffix} standalone archive verification")

    return pdf_path, tar_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper-dir", type=Path, default=PAPER_DIR)
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "dist" / "paper")
    parser.add_argument("--version", default=__version__)
    parser.add_argument("--tex-bin", type=Path, default=None)
    parser.add_argument(
        "--anonymous",
        action="store_true",
        help="Also emit an anonymized double-blind review PDF and source tarball.",
    )
    parser.add_argument("--no-verify", action="store_true")
    args = parser.parse_args(argv)

    pdf, tar = build_bundle(
        args.paper_dir,
        args.out_dir,
        version=args.version,
        anonymous=False,
        tex_bin=args.tex_bin,
        verify_standalone=not args.no_verify,
    )
    print(f"Camera-ready PDF:     {pdf} ({pdf.stat().st_size:,} bytes)")
    print(f"arXiv source tarball: {tar} ({tar.stat().st_size:,} bytes)")

    if args.anonymous:
        apdf, atar = build_bundle(
            args.paper_dir,
            args.out_dir,
            version=args.version,
            anonymous=True,
            tex_bin=args.tex_bin,
            verify_standalone=not args.no_verify,
        )
        print(f"Anonymous PDF:        {apdf} ({apdf.stat().st_size:,} bytes)")
        print(f"Anonymous tarball:    {atar} ({atar.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
