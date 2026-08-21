#main code for this repo
"""
Run the whole thing: download the public source data, then every stage
from raw federal files through to the figures and the HTML report.

    python3 main.py                  everything, start to finish (~4 h)
    python3 main.py --list           show the stages and what is already done
    python3 main.py --dry-run        print what would run, run nothing
    python3 main.py --headline       only the 6 stages behind the headline
                                     numbers, skipping the side analyses
    python3 main.py --from 03        resume at a stage
    python3 main.py --only 04 figures    run just these
    python3 main.py --force          rerun stages whose output already exists
    python3 main.py --skip-download  assume data_raw/ is already populated

Completed stages are detected by their output files and skipped, so an
interrupted run picks up where it stopped.  Every stage's output is echoed
live and also written to outputs/logs/.

One source -- the BTS county disaggregation factors -- cannot be
downloaded by script, and the download stage prints instructions for it.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE / "scripts"))

from lib import config as C


# The pipeline.
#
# done_when is the file that proves the stage finished.  It is checked
# before running, which is what makes an interrupted run resumable.

def _sources_present() -> bool:
    """True only when every required source data file is on disk."""
    import download_data as DL
    return all(have() for _, have, _, required in DL.SOURCES if required)


class Stage:
    def __init__(self, key, script, blurb, done_when, minutes,
                 optional=False, always=False, args=()):
        self.key = key
        self.script = script
        self.blurb = blurb
        self.done_when = done_when
        self.minutes = minutes
        self.optional = optional
        # Kept for stages whose output might ever be version controlled:
        # "does the file exist" is then true the moment you clone, and the
        # stage would be skipped, leaving you looking at someone else's
        # results.  Nothing in outputs/ is published now, so no stage sets
        # it.
        self.always = always
        self.args = list(args)

    def done(self) -> bool:
        if self.always:
            return False
        p = self.done_when
        if p is None:
            return False
        if callable(p):                 # a stage with several outputs
            return p()
        if "*" in p.name:
            return any(p.parent.glob(p.name))
        return p.exists()


D = C.DATA_PROCESSED
B = C.BASELINE_DIR
H = C.HAZARD_OUT
X = C.DISRUPTION_OUT
R = C.REPORTS
F = C.OUTPUTS / "figures"

STAGES = [
    # The download stage has five outputs, not one.  Testing a single
    # folder would call it finished while another source was still
    # missing -- and the missing one is usually the BTS factors, the only
    # source that needs a human.  Ask the downloader itself.
    Stage("download", "scripts/download_data.py",
          "fetch Census, NOAA, FAF5 and USGS source data",
          _sources_present, 25),
    Stage("00", "scripts/00_extract_hazard.py",
          "NOAA yearly file -> this flood's events",
          C.HAZARD_DIR / "helene_va_flood_events.csv", 1),
    Stage("01", "scripts/01_build_demand.py",
          "FAF5 + BTS factors -> county OD demand",
          D / "od_commodities.csv", 12),
    Stage("02", "scripts/02_assign_baseline.py",
          "Guelat assignment on the intact network",
          B / "baseline_od_skim.csv", 22),
    Stage("03", "scripts/03_flood_scenario.py",
          "flood -> damage state -> restoration time",
          H / "helene_arc_recovery.csv", 2),
    Stage("04", "scripts/04_disruption_losses.py",
          "reassign on the damaged network, then cost it",
          X / "disruption_daily.csv", 150),
    Stage("05", "scripts/05_criticality.py",
          "which structures set the cost",
          X / "criticality.csv", 20, optional=True),
    Stage("06", "scripts/06_severity_sweep.py",
          "milder / observed / severe flood",
          X / "severity_comparison.csv", 60, optional=True),
    Stage("07", "scripts/07_modeshift_contrast.py",
          "is trucking a safety net?",
          X / "modeshift_contrast.csv", 45, optional=True),
    Stage("08", "scripts/08_network_connectivity.py",
          "why 14.6% of demand has no route",
          R / "network_connectivity.txt", 5, optional=True),
    Stage("10", "scripts/10_diversion_flows.py",
          "per-day flows for the diversion maps",
          X / "arc_flows_day*.csv", 40, optional=True),
    Stage("09", "scripts/09_validation.py",
          "hazard / network / freight / impact checks",
          R / "validation_report.txt", 3, optional=True),
    Stage("figures", "scripts/figures.py",
          "every figure",
          F / "fig6_loss_decomposition.png", 3),
    Stage("report", "scripts/make_report.py",
          "bundle it all into report.html",
          R / "report.html", 1),
]

BY_KEY = {s.key: s for s in STAGES}


REQUIREMENTS = BASE / "requirements.yaml"


def read_requirements() -> list:
    """
    The dependency list out of requirements.yaml.

    requirements.yaml is a conda environment file, so conda can build the
    environment from it directly.  pip cannot read YAML and PyYAML is
    itself a dependency we would have to install first, so the few lines
    we need are read here instead: the entries under `dependencies:`, which
    are a flat list of scalars.  Python itself is dropped, since pip cannot
    install an interpreter.
    """
    if not REQUIREMENTS.exists():
        return []
    pkgs, inside = [], False
    for raw in REQUIREMENTS.read_text().splitlines():
        line = raw.split("#", 1)[0].rstrip()
        if not line.strip():
            continue
        if not line.startswith((" ", "\t")):
            inside = line.strip() == "dependencies:"
            continue
        if inside and line.strip().startswith("- "):
            spec = line.strip()[2:].strip()
            if spec and not spec.startswith("python"):
                pkgs.append(spec)
    return pkgs


def install_dependencies() -> int:
    pkgs = read_requirements()
    if not pkgs:
        print(f"  no dependencies found in {REQUIREMENTS.name}")
        return 1
    print("  installing with pip:")
    for p_ in pkgs:
        print(f"    {p_}")
    print()
    return subprocess.run(
        [sys.executable, "-m", "pip", "install", *pkgs]).returncode


def check_dependencies() -> bool:
    missing = []
    for mod, why in [("numpy", "arrays"), ("pandas", "tables"),
                     ("scipy", "shortest paths"), ("geopandas", "GIS"),
                     ("shapely", "geometry"), ("matplotlib", "figures"),
                     ("pyogrio", "reading shapefiles")]:
        try:
            __import__(mod)
        except ImportError:
            missing.append((mod, why))
    if missing:
        print("\n" + "=" * 70)
        print("  MISSING PYTHON PACKAGES")
        print("=" * 70)
        for mod, why in missing:
            print(f"    {mod:<14} {why}")
        print("\n    conda env create -f requirements.yaml")
        print("  or")
        print("    python3 main.py --install\n")
        return False
    return True


def run_stage(stage: Stage, log) -> tuple[bool, float]:
    """Run one stage, echoing its output live and to the log."""
    cmd = [sys.executable, str(BASE / stage.script), *stage.args]
    start = time.time()
    proc = subprocess.Popen(
        cmd, cwd=BASE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1,
    )
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        log.write(line)
    proc.wait()
    return proc.returncode == 0, time.time() - start


def hms(sec: float) -> str:
    sec = int(sec)
    if sec < 60:
        return f"{sec}s"
    if sec < 3600:
        return f"{sec // 60}m {sec % 60:02d}s"
    return f"{sec // 3600}h {(sec % 3600) // 60:02d}m"


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--install", action="store_true",
                    help="pip install the packages in requirements.yaml")
    ap.add_argument("--list", action="store_true",
                    help="show the stages and exit")
    ap.add_argument("--dry-run", action="store_true",
                    help="show what would run, run nothing")
    ap.add_argument("--headline", action="store_true",
                    help="skip the optional side analyses (05-10)")
    ap.add_argument("--from", dest="start", metavar="STAGE",
                    help="resume at this stage")
    ap.add_argument("--only", nargs="+", metavar="STAGE",
                    help="run only these stages")
    ap.add_argument("--force", action="store_true",
                    help="rerun stages even if their output exists")
    ap.add_argument("--skip-download", action="store_true",
                    help="assume data_raw/ is already populated")
    a = ap.parse_args()

    if a.install:
        return install_dependencies()

    plan = list(STAGES)
    if a.only:
        unknown = [k for k in a.only if k not in BY_KEY]
        if unknown:
            print(f"unknown stage(s): {unknown}")
            print(f"available: {', '.join(BY_KEY)}")
            return 2
        plan = [BY_KEY[k] for k in a.only]
    else:
        if a.skip_download:
            plan = [s for s in plan if s.key != "download"]
        if a.headline:
            plan = [s for s in plan if not s.optional]
        if a.start:
            if a.start not in BY_KEY:
                print(f"unknown stage: {a.start}")
                print(f"available: {', '.join(BY_KEY)}")
                return 2
            keys = [s.key for s in plan]
            if a.start in keys:
                plan = plan[keys.index(a.start):]

    if a.list or a.dry_run:
        print("=" * 70)
        print("  PIPELINE")
        print("=" * 70)
        total = 0
        for s in STAGES:
            state = "done" if s.done() else "todo"
            mark = ">" if s in plan else " "
            tag = "optional" if s.optional else ""
            print(f"  {mark} {s.key:<9} {state:<5} {s.minutes:>4} min  "
                  f"{s.blurb:<46} {tag}")
            if s in plan and (not s.done() or a.force):
                total += s.minutes
        print("=" * 70)
        print(f"  '>' marks what would run.  Estimated {total} min "
              f"({total/60:.1f} h) of work still to do.")
        return 0

    if not check_dependencies():
        return 1

    C.LOGS.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = C.LOGS / f"main_{stamp}.log"

    print("=" * 70)
    print("  FLOOD DISRUPTION OF VIRGINIA RAIL FREIGHT")
    print(f"  {C.SCENARIO_LABEL}")
    print("=" * 70)
    print(f"  log: {log_path.relative_to(BASE)}")
    todo = [s for s in plan if a.force or not s.done()]
    print(f"  {len(todo)} of {len(plan)} stages to run, "
          f"about {sum(s.minutes for s in todo)} min")
    print("=" * 70)

    results = []
    t0 = time.time()
    with open(log_path, "w") as log:
        for s in plan:
            if s.done() and not a.force:
                print(f"\n[{s.key}] already done "
                      f"({s.done_when.name}) -- skipping")
                results.append((s.key, "skipped", 0.0))
                continue

            print(f"\n{'=' * 70}")
            print(f"[{s.key}]  {s.blurb}")
            print(f"         {s.script}   ~{s.minutes} min")
            print("=" * 70)
            log.write(f"\n===== {s.key}  {s.script} =====\n")

            try:
                ok, secs = run_stage(s, log)
            except KeyboardInterrupt:
                print(f"\n\n  interrupted during [{s.key}].  Rerun "
                      f"main.py to resume from here.")
                return 130

            if ok:
                print(f"\n  [{s.key}] done in {hms(secs)}")
                results.append((s.key, "ok", secs))
            else:
                results.append((s.key, "FAILED", secs))
                print(f"\n{'=' * 70}")
                print(f"  [{s.key}] FAILED after {hms(secs)}")
                print("=" * 70)
                if s.optional:
                    print("  This stage is optional; continuing.")
                    continue
                print(f"  The message above says what it needs.")
                print(f"  Full log: {log_path}")
                print(f"  Fix it, then: python3 main.py --from {s.key}")
                return 1

    # ---- summary -----------------------------------------------------
    print(f"\n{'=' * 70}")
    print("  SUMMARY")
    print("=" * 70)
    for key, state, secs in results:
        print(f"  {key:<10} {state:<8} {hms(secs) if secs else ''}")
    print("-" * 70)
    print(f"  total {hms(time.time() - t0)}")
    print("=" * 70)

    failed = [k for k, st, _ in results if st == "FAILED"]
    if failed:
        print(f"\n  Optional stages that failed: {', '.join(failed)}")
        print(f"  Everything else completed.")

    rep = C.REPORTS / "report.html"
    if rep.exists():
        print(f"\n  Open {rep.relative_to(BASE)} "
              f"({rep.stat().st_size/1e6:.1f} MB) to see everything.")
    print(f"  Figures in {(C.OUTPUTS / 'figures').relative_to(BASE)}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
