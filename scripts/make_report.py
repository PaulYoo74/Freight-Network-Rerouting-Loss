"""
Build a single self-contained HTML report from whatever the pipeline has
produced.  Figures are embedded as data URIs so the file stands alone.

    python3 scripts/make_report.py

Writes outputs/report.html
"""

from __future__ import annotations

import base64
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib import config as C
from lib import preflight

FIG_DIR = C.OUTPUTS / "figures"
OUT = C.REPORTS / "report.html"
TITLE = "Flood disruption of Virginia rail freight"


# The report embeds every figure as a data URI so the file stands alone.
# At full resolution that is a 17 MB HTML page, which is slow to open and
# pointless -- nothing here is read at more than screen width.  Figures are
# downscaled to EMBED_MAX_PX on their long edge for the report only; the
# PNGs in outputs/figures/ stay at full print resolution.
EMBED_MAX_PX = 1800


def img(name, caption):
    p = FIG_DIR / name
    if not p.exists():
        return ""
    data = p.read_bytes()
    try:
        from PIL import Image
        import io
        im = Image.open(io.BytesIO(data))
        if max(im.size) > EMBED_MAX_PX:
            scale = EMBED_MAX_PX / max(im.size)
            im = im.resize((round(im.width * scale), round(im.height * scale)),
                           Image.LANCZOS)
        buf = io.BytesIO()
        im.convert("P", palette=Image.ADAPTIVE, colors=256).save(
            buf, format="PNG", optimize=True)
        if buf.tell() < len(data):
            data = buf.getvalue()
    except ImportError:
        pass          # Pillow is optional; fall back to the full-size PNG
    b64 = base64.b64encode(data).decode()
    return (
        f'<figure><img src="data:image/png;base64,{b64}" alt="{caption}">'
        f"<figcaption>{caption}</figcaption></figure>"
    )


def pre(path, title):
    p = Path(path)
    if not p.exists():
        return ""
    txt = (
        p.read_text(encoding="utf-8")
        .replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    )
    return f"<details><summary>{title}</summary><pre>{txt}</pre></details>"


def stat(value, label, note=""):
    n = f'<span class="note">{note}</span>' if note else ""
    return (
        f'<div class="stat"><div class="v">{value}</div>'
        f'<div class="l">{label}</div>{n}</div>'
    )


def main():
    preflight.require(
        C.BASELINE_DIR / "baseline_od_skim.csv",
    )
    # ---- numbers -----------------------------------------------------
    sk = pd.read_csv(C.BASELINE_DIR / "baseline_od_skim.csv")
    served = sk[sk["itinerary"] != "unserved"]
    w = served["tons_daily"]
    tk_rail = float((served["rail_km"] * w).sum())
    tk_road = float((served["road_km"] * w).sum())
    rail_share = tk_rail / (tk_rail + tk_road)

    haz = C.HAZARD_OUT / "helene_arc_recovery.csv"
    arc_rec = pd.read_csv(haz) if haz.exists() else pd.DataFrame()

    tot_file = C.DISRUPTION_OUT / "disruption_totals_by_commodity.csv"
    daily_file = C.DISRUPTION_OUT / "disruption_daily.csv"
    have_loss = tot_file.exists()
    if have_loss:
        tot = pd.read_csv(tot_file)
        daily = pd.read_csv(daily_file)
        transport = float(tot["L_transport_usd"].sum())
        peak = daily.groupby("day")["L_transport"].sum()
        peak_day, peak_val = int(peak.idxmax()), float(peak.max())
        shifted = float(
            daily[daily["day"] == peak_day]["mode_shifted_tons"].sum()
        )
    else:
        transport = peak_val = shifted = 0.0
        peak_day = 0

    stats = [
        stat(f"{rail_share:.1%}", "rail share of ton-km",
             "0.010 under the earlier travel-time-only loading"),
        stat(f"{len(arc_rec):,}", "freight arcs damaged",
             "38 Virginia counties, one coherent footprint"),
        stat(f"{arc_rec['arc_recovery_days'].max():,.0f} d"
             if len(arc_rec) else "-", "longest arc restoration",
             "extensive rail-bridge scour"),
    ]
    if have_loss:
        stats += [
            stat(f"${transport / 1e6:,.2f}M",
                 f"added transport cost, {C.ANALYSIS_HORIZON_DAYS} days"),
            stat(f"${peak_val:,.0f}", f"peak day cost (day {peak_day})"),
            stat(f"{shifted:,.0f} t/d", "rail freight pushed onto trucks"),
        ]

    body = f"""
<h1>Flood disruption of Virginia rail freight</h1>
<p class="sub">{C.SCENARIO_LABEL} &middot; multimode multiproduct
assignment after Gu&eacute;lat, Florian &amp; Crainic (1990)</p>

<div class="stats">{''.join(stats)}</div>

<h2>Pipeline</h2>
<pre class="mermaid">
flowchart TD
  A["FAF5 rail flows<br/>132 zones"] --> B["BTS county<br/>disaggregation factors"]
  B --> C["county x county x commodity<br/>demand"]
  C --> D["USDOT NMFN network<br/>road - terminal - rail"]
  D --> E["Stage 4<br/>GUELAT baseline assignment"]
  F["NOAA Storm Events"] --> H["Stage 5<br/>flood footprint"]
  G["FEMA NFHL<br/>USGS high-water marks"] --> H
  H --> I["damage state<br/>restoration time<br/>A(t)"]
  E --> J["Stage 6<br/>GUELAT reassignment<br/>on the damaged network"]
  I --> J
  J --> K["L = linehaul + transfer<br/>+ delay + mode shift<br/>+ unserved"]
</pre>

<h2>What changed in the assignment</h2>
<p>An earlier version of this model priced arcs by travel time alone
and assumed rail was slower than truck, so it routed FAF
<em>rail-mode</em> freight almost entirely by road: a ton-weighted rail
distance share of <strong>0.010</strong>. Gu&eacute;lat's cost is money
plus time, and rail line-haul is 3.4&times; cheaper per ton-kilometre than
truck. The modal split becomes <strong>{rail_share:.1%}</strong> rail, and
every assigned shipment uses exactly one loading and one unloading.</p>

{img("fig12_network_by_mode.png",
     "The multimodal network: 182,480 road, 49,927 rail and 1,533 waterway "
     "edges")}
{img("fig13_network_nodes_terminals.png",
     "Nodes and the 218 intermodal terminals where freight may change mode")}
{img("fig3_modal_split.png", "Cost structure drives the modal split")}
{img("fig1_convergence.png", "Gauss-Seidel-Linear Approximation convergence")}
{img("fig2_baseline_flows.png",
     "Baseline commodity flows. The assignment reproduces the real Class I "
     "corridor geography without being told about it.")}
{img("fig11_commodity_tonnage.png",
     "Daily tonnage by commodity, demanded against served")}

<h2>Why Hurricane Helene</h2>
<p>The scenario had to be a flood, a real Virginia event, a geographically
coherent footprint rather than random edge removal, and something with
evidence available for validation. Helene is the only Virginia flood in the
record that meets all four: the USGS Flood Event Viewer holds
<strong>94 surveyed high-water marks in Virginia</strong> for it, against
0 for Matthew 2016, 1 for Florence 2018, 0 for Michael 2018 and 0 for
Ida 2021.</p>

{img("fig4_flood_footprint.png",
     "Footprint, exposure and the independent high-water-mark evidence")}

<h2>Disruption and recovery</h2>
{img("fig5_recovery_timeline.png",
     "The network reopens in stages; the freight cost follows it down")}
{img("fig6_loss_decomposition.png", "Where the money goes, by commodity")}
{img("fig7_diversion.png", "Which corridors absorbed the diverted freight")}
{img("fig8_severity.png", "Sensitivity to modelled flood depth")}
{img("fig10_critical_infrastructure.png",
     "The 97 slow-restoring structures that set the tail of the cost")}

<h2>How the diversion evolves</h2>
<p>The same map at successive points in the recovery. Day 3 is the worst,
not day 0: by then the fast road repairs have reopened, so freight that was
stranded on day 0 is moving again &mdash; over longer detours that it
actually pays for.</p>
{img("fig9_diversion_by_day.png", "Diverted flow at each analysis day")}
{img("diversion_day0.png", "Day 0")}
{img("diversion_day3.png", "Day 3 &mdash; peak transport cost")}
{img("diversion_day7.png", "Day 7")}
{img("diversion_day14.png", "Day 14")}
{img("diversion_day90.png", "Day 90 &mdash; only the long rail repairs remain")}

<h2>Reports</h2>
{pre(C.REPORTS / "validation_report.txt", "Validation report")}
{pre(C.REPORTS / "baseline_summary.txt", "Baseline assignment summary")}
{pre(C.REPORTS / "helene_exposure_summary.txt", "Flood exposure summary")}
{pre(C.REPORTS / "disruption_summary.txt", "Economic loss summary")}
{pre(C.REPORTS / "criticality.txt", "Critical structures")}
{pre(C.REPORTS / "modeshift_contrast.txt", "Mode-shift contrast")}
{pre(C.REPORTS / "severity_summary.txt", "Flood-severity sensitivity")}
{pre(C.REPORTS / "network_connectivity.txt", "Road network connectivity")}

<h2>What to treat with care</h2>
<ul>
<li><strong>Road recovery times are placeholders.</strong> RITIS is
roadway-oriented and has no rail operational history, so it can only
supply the road half. Drop a RITIS export into
<code>data_raw/recovery/</code> and re-run; nothing else changes and every
run states which source it used. Rail and terminal restoration already
come from published distributions.</li>
<li><strong>14.6% of demand has no itinerary</strong>, and the cause is
known exactly: the NMFN highway layer fragments into 51,230 components,
stranding 231 county access nodes away from every intermodal terminal.
100% of the shortfall traces to that. A repair is included and lifts
reachability to 99.3%.</li>
<li><strong>No terminal closed in this scenario.</strong> Both Virginia
terminals inside the footprint sit outside the mapped floodplain, so
Helene is a line-haul disruption rather than a terminal disruption. That
is a result, not an omission.</li>
<li><strong>Damage is deterministic.</strong> Each asset takes the mean
restoration time for its damage state; the literature reports
distributions, so a Monte Carlo over restoration times is the natural
next step.</li>
<li><strong>Arc capacities are strategic-planning proxies</strong>, and
background network load is a single scalar.</li>
</ul>
"""

    css = """
:root{color-scheme:light dark;--bg:#fcfcfb;--fg:#0b0b0b;--fg2:#52514e;
--line:#e6e5e1;--card:#f4f3ef;--accent:#2a78d6}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme=light])){
--bg:#1a1a19;--fg:#fff;--fg2:#c3c2b7;--line:#33322f;--card:#232321;
--accent:#3987e5}}
:root[data-theme=dark]{--bg:#1a1a19;--fg:#fff;--fg2:#c3c2b7;--line:#33322f;
--card:#232321;--accent:#3987e5}
:root[data-theme=light]{--bg:#fcfcfb;--fg:#0b0b0b;--fg2:#52514e;
--line:#e6e5e1;--card:#f4f3ef;--accent:#2a78d6}
body{background:var(--bg);color:var(--fg);max-width:1000px;margin:0 auto;
padding:2.5rem 1.25rem 5rem;
font:16px/1.65 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
h1{font-size:2rem;line-height:1.2;margin:0 0 .4rem}
h2{font-size:1.3rem;margin:3rem 0 .8rem;padding-bottom:.4rem;
border-bottom:1px solid var(--line)}
p,li{color:var(--fg2)} strong{color:var(--fg)}
.sub{font-size:1.05rem;margin:0 0 2rem}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));
gap:.9rem;margin:2rem 0}
.stat{background:var(--card);border:1px solid var(--line);border-radius:10px;
padding:1rem 1.1rem}
.stat .v{font-size:1.7rem;font-weight:650;color:var(--accent);
letter-spacing:-.02em}
.stat .l{font-size:.9rem;color:var(--fg2);margin-top:.15rem}
.stat .note{display:block;font-size:.78rem;color:var(--fg2);opacity:.75;
margin-top:.4rem}
figure{margin:1.8rem 0}
figure img{width:100%;height:auto;border:1px solid var(--line);
border-radius:8px;background:#fcfcfb}
figcaption{font-size:.87rem;color:var(--fg2);margin-top:.5rem}
details{border:1px solid var(--line);border-radius:8px;margin:.6rem 0;
background:var(--card)}
summary{cursor:pointer;padding:.7rem 1rem;font-weight:550;color:var(--fg)}
details[open] summary{border-bottom:1px solid var(--line)}
pre{overflow-x:auto;padding:1rem;margin:0;font-size:12.5px;line-height:1.5;
color:var(--fg2)}
pre.mermaid{background:var(--card);border:1px solid var(--line);
border-radius:8px;text-align:center}
code{background:var(--card);padding:.1rem .35rem;border-radius:4px;
font-size:.9em}
ul{padding-left:1.2rem}
"""

    # A real document, not a fragment: without the doctype browsers fall
    # back to quirks mode and lay the CSS out with the old box model.
    OUT.write_text(
        "<!doctype html>\n"
        '<html lang="en">\n<head>\n'
        '<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width,initial-scale=1">\n'
        f"<title>{TITLE}</title>\n"
        f"<style>{css}</style>\n"
        "</head>\n<body>\n"
        f"{body}\n"
        "</body>\n</html>\n",
        encoding="utf-8",
    )
    size = OUT.stat().st_size / 1e6
    print(f"Written {OUT}  ({size:,.1f} MB)")


if __name__ == "__main__":
    main()
