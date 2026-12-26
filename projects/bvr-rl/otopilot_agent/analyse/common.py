"""Ortak veri okuyucular (rapor.txt, degerlendirme.csv, events.jsonl, objects/*.csv, TensorBoard)
ve sade, açık/koyu temalı SVG grafik bileşenleri."""

import csv
import html
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import yaml

try:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    HAS_TB = True
except ImportError:
    HAS_TB = False

SERIES_COLORS = [
    "var(--series-1)", "var(--series-2)", "var(--series-3)", "var(--series-4)",
    "var(--series-5)", "var(--series-6)", "var(--series-7)", "var(--series-8)",
]

STYLE = """
:root {
  color-scheme: light dark;
  --bg: #ffffff; --surface: #f6f7f9; --border: #e3e6eb; --text: #181a1f; --muted: #646a73;
  --grid: #e8eaef; --axis: #aeb4be;
  --series-1: #257de0; --series-2: #e76624; --series-3: #00a888; --series-4: #d99400;
  --series-5: #d64b8a; --series-6: #0e8a2c; --series-7: #6a4ce2; --series-8: #df3f40;
  --ok-bg: #e7f6ec; --ok-fg: #0b6e26; --warn-bg: #fff5df; --warn-fg: #8c5a00; --bad-bg: #fdeaea; --bad-fg: #a61c1c;
}
@media (prefers-color-scheme: dark) {
  :root {
    --bg: #14161a; --surface: #1d2026; --border: #2c313a; --text: #eceff4; --muted: #9aa2b0;
    --grid: #282c34; --axis: #525965;
    --series-1: #4da3ff; --series-2: #ff8547; --series-3: #22c7a8; --series-4: #f2b42c;
    --series-5: #f06ba6; --series-6: #2ec253; --series-7: #9d8bf0; --series-8: #f26364;
    --ok-bg: #122b1b; --ok-fg: #5ce082; --warn-bg: #2e240d; --warn-fg: #f5c352; --bad-bg: #321618; --bad-fg: #f77879;
  }
}
* { box-sizing: border-box; }
body { margin: 0; padding: 24px 32px 64px; background: var(--bg); color: var(--text);
  font: 14px/1.55 system-ui, -apple-system, "Segoe UI", sans-serif; max-width: 1380px; margin-inline: auto; }
h1 { font-size: 24px; margin: 0 0 6px; letter-spacing: -0.01em; }
h2 { font-size: 18px; margin: 36px 0 12px; padding-bottom: 6px; border-bottom: 1px solid var(--border); }
h3 { font-size: 14.5px; margin: 0 0 6px; font-weight: 600; }
.meta { color: var(--muted); font-size: 13px; margin: 2px 0; }
.nav { display: flex; flex-wrap: wrap; gap: 8px; margin: 14px 0 20px; }
.nav a { text-decoration: none; font-size: 12.5px; padding: 5px 12px; border-radius: 999px;
  background: var(--surface); border: 1px solid var(--border); color: var(--text); }
.nav a:hover { border-color: var(--series-1); color: var(--series-1); }
.cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 12px; margin: 14px 0 22px; }
.card { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 13px 16px; }
.card .label { font-size: 11.5px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
.card .val { font-size: 22px; font-weight: 700; margin-top: 3px; }
.card .sub { font-size: 12px; color: var(--muted); margin-top: 2px; }
.diag-list { display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 10px; margin: 10px 0 18px; }
.diag { border-radius: 8px; padding: 10px 14px; font-size: 13.5px; }
.diag.ok { background: var(--ok-bg); color: var(--ok-fg); }
.diag.warn { background: var(--warn-bg); color: var(--warn-fg); }
.diag.bad { background: var(--bad-bg); color: var(--bad-fg); }
.diag strong { display: block; margin-bottom: 2px; }
.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(520px, 1fr)); gap: 18px 24px; margin: 14px 0; }
.grid-3 { display: grid; grid-template-columns: repeat(auto-fit, minmax(370px, 1fr)); gap: 16px 20px; margin: 12px 0; }
.box { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 15px 17px; }
.box svg { width: 100%; height: auto; display: block; }
.note { color: var(--muted); font-size: 12.5px; margin: 2px 0 8px; }
.legend { display: flex; flex-wrap: wrap; gap: 6px 14px; font-size: 12px; margin: 4px 0 6px; }
.legend i { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 5px; vertical-align: -1px; }
svg text { fill: var(--muted); font-size: 11px; font-family: system-ui, -apple-system, "Segoe UI", sans-serif; }
.scroll { overflow-x: auto; margin: 8px 0 14px; }
table { width: 100%; border-collapse: collapse; font-size: 13px; }
th, td { padding: 7px 10px; border-bottom: 1px solid var(--border); text-align: right; white-space: nowrap; }
th { color: var(--muted); font-weight: 600; background: var(--surface); }
td.left, th.left { text-align: left; white-space: normal; }
tr:hover td { background: rgba(128, 128, 128, 0.06); }
.pill { display: inline-block; padding: 1px 8px; border-radius: 999px; font-size: 11.5px; font-weight: 600; }
.pill.win { background: var(--ok-bg); color: var(--ok-fg); }
.pill.loss { background: var(--bad-bg); color: var(--bad-fg); }
.pill.draw { background: var(--warn-bg); color: var(--warn-fg); }
.delta-pos { color: var(--ok-fg); font-weight: 600; }
.delta-neg { color: var(--bad-fg); font-weight: 600; }
.hm-cell { text-align: center; font-weight: 600; border-radius: 4px; }
details { margin: 10px 0; background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 8px 14px; }
summary { cursor: pointer; font-weight: 600; padding: 4px 0; }
details[open] summary { margin-bottom: 10px; border-bottom: 1px solid var(--border); padding-bottom: 8px; }
"""


def fl(val, default=0.0):
    if val is None or val == "":
        return default
    if isinstance(val, (int, float)):
        return float(val)
    try:
        return float(str(val).strip().replace(",", "."))
    except ValueError:
        return default


def mean(vals):
    valid = [v for v in vals if v is not None]
    return sum(valid) / len(valid) if valid else None


def fmt(val, digits=1, suffix=""):
    if val is None:
        return "—"
    return f"{val:.{digits}f}{suffix}"


def fmt_pct(val, digits=0):
    if val is None:
        return "—"
    return f"%{val * 100:.{digits}f}"


def workspace_root():
    # .../Workspace-moduler/projects/bvr-rl/otopilot_agent/analyse/common.py -> Workspace-moduler
    return Path(__file__).resolve().parents[4]


def resolve_experiment_dir(arg_str):
    p = Path(arg_str)
    if p.exists() and p.is_dir():
        return p.resolve()
    root = workspace_root()
    candidates = [
        Path.cwd() / "recordings" / "agent" / arg_str,
        Path.cwd() / "recordings" / arg_str,
        root / "recordings" / "agent" / arg_str,
        root / "recordings" / arg_str,
        root.parent / "Workspace" / "recordings" / "agent" / arg_str,
    ]
    for c in candidates:
        if c.exists() and c.is_dir():
            return c.resolve()
    # Search one level deeper inside recordings/
    for base in (root / "recordings", root.parent / "Workspace" / "recordings"):
        if base.exists():
            for match in base.glob(f"*/{arg_str}"):
                if match.is_dir():
                    return match.resolve()
    raise SystemExit(f"Deney klasörü bulunamadı: {arg_str}")


def parse_rapor_txt(rapor_path):
    info = {
        "best_timestep": None, "test_success": None, "test_reward": None,
        "test_summary": "", "duration_line": "", "baseline_pct": None,
        "exam_rows": [], "importance": {},
    }
    if not rapor_path.exists():
        return info
    lines = rapor_path.read_text(encoding="utf-8", errors="replace").splitlines()
    for line in lines:
        m = re.search(r"Karşılaştırma pilotu hedef sınavında: başarı %(\d+)", line)
        if m:
            info["baseline_pct"] = int(m.group(1)) / 100.0
        m = re.search(r"En iyi model .*?:\s*(\d+)\.\s*karar", line)
        if m:
            info["best_timestep"] = int(m.group(1))
        if line.startswith("Bağımsız nihai test"):
            info["test_summary"] = line
            ms = re.search(r"başarı %(\d+)", line)
            mr = re.search(r"ödül ([+-]?\d+(?:\.\d+)?)", line)
            if ms:
                info["test_success"] = int(ms.group(1)) / 100.0
            if mr:
                info["test_reward"] = float(mr.group(1))
        if line.startswith("Aşama ") and "bitti:" in line:
            info["duration_line"] = line
        # Parse importance lines: "  manevra  : gruplar: kendim %15, ... | en etkili: ..."
        mi = re.match(r"^\s+(manevra|ateş|beklenti)\s*:\s*gruplar:\s*(.*?)\s*\|\s*en etkili:\s*(.*)$", line)
        if mi:
            head = mi.group(1)
            grps = {}
            for gname, gpct in re.findall(r"([^,]+?)\s+%(\d+)", mi.group(2)):
                grps[gname.strip()] = int(gpct) / 100.0
            tops = [(fname.strip(), int(fpct) / 100.0) for fname, fpct in re.findall(r"([^,]+?)\s+%(\d+)", mi.group(3))]
            info["importance"][head] = {"groups": grps, "top": tops}
        # Parse exam table row
        m = re.match(
            r"^\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+%(\d+)\s+([+-]?\d+\.\d+)\s*\|.*?\|\s*(\d+)\s+([0-9.\-]+)\s+%(\d+)\s+%(\d+)\s*\|.*?\|\s*(\d+)\s*s\s*\|\s*%(\d+)",
            line,
        )
        if m:
            info["exam_rows"].append({
                "step": int(m.group(1)), "escaped": int(m.group(2)),
                "shot_down": int(m.group(3)), "hit": int(m.group(4)), "no_fire": int(m.group(5)),
                "success": int(m.group(6)) / 100.0, "reward": float(m.group(7)),
                "shots": int(m.group(8)),
                "rmax": fl(m.group(9), None) if m.group(9) != "-" else None,
                "pitbull": int(m.group(10)) / 100.0, "hit_rate": int(m.group(11)) / 100.0,
                "dur_s": int(m.group(12)), "target_success": int(m.group(13)) / 100.0,
            })
    return info


def read_csv_rows(csv_path):
    if not csv_path.exists():
        return []
    with csv_path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f, delimiter=";"))


def read_flight_behavior(stage_dir, step_int, csv_rows):
    """Seçili karar adımındaki tüm sınav uçuşlarının taktik, füze ve enerji istatistiklerini çıkarır."""
    step_str = str(step_int)
    rows = [r for r in csv_rows if r.get("karar") == step_str and r.get("sınav") == "aşama"]
    if not rows:
        return None
    prefix = f"{step_int:07d}_"
    ucuslar_dir = stage_dir / "ucuslar"

    b_first_t, r_first_t, b_first_rng, r_first_rng, b_rmax_all = [], [], [], [], []
    b_shots_list, r_shots_list = [], []
    b_hits_total, r_hits_total, b_shots_total, r_shots_total = 0, 0, 0, 0
    b_first_count, r_first_count, no_fire_both = 0, 0, 0
    zero_shot_losses, total_losses, high_alt_losses, no_fire_outcomes = 0, 0, 0, 0
    man_switch_counts, b_speeds_avg, b_speeds_min, b_g_avg, min_ranges, durs = [], [], [], [], [], []
    flight_details = []

    for idx, r in enumerate(rows, 1):
        oc = r.get("sonuç", "")
        dur = fl(r.get("süre s"))
        durs.append(dur)
        mc_pen = fl(r.get("ödül: manevra değişimi"))
        man_switch_counts.append(abs(mc_pen) / 0.005 if mc_pen < 0 else 0.0)
        for tok in (r.get("atış menzili / Rmax") or "").split():
            v = fl(tok, None)
            if v is not None:
                b_rmax_all.append(v)

        fdir = ucuslar_dir / f"{prefix}{idx}"
        if not fdir.exists():
            matches = sorted(ucuslar_dir.glob(f"{prefix}{idx}_*"))
            if matches:
                fdir = matches[0]
        b_launches, r_launches, b_hit_t, r_hit_t = [], [], [], []
        evs_path = fdir / "events.jsonl"
        if evs_path.exists():
            for line in evs_path.read_text(encoding="utf-8", errors="replace").splitlines():
                if not line.strip():
                    continue
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                et, ag, t = ev.get("type", ""), ev.get("agent", ""), float(ev.get("sim_time_s", 0.0))
                if et == "launch_accepted":
                    (b_launches if ag == "blue" else r_launches).append(t)
                elif et == "missile_hit":
                    (b_hit_t if ag == "blue" else r_hit_t).append(t)

        b_shots_list.append(len(b_launches))
        r_shots_list.append(len(r_launches))
        b_shots_total += len(b_launches)
        r_shots_total += len(r_launches)
        b_hits_total += len(b_hit_t)
        r_hits_total += len(r_hit_t)

        if b_launches:
            b_first_t.append(b_launches[0])
        if r_launches:
            r_first_t.append(r_launches[0])
        if b_launches and r_launches:
            if b_launches[0] < r_launches[0]:
                b_first_count += 1
            else:
                r_first_count += 1
        elif b_launches:
            b_first_count += 1
        elif r_launches:
            r_first_count += 1
        else:
            no_fire_both += 1

        if oc == "vuruldu":
            total_losses += 1
            if not b_launches:
                zero_shot_losses += 1
        if oc == "atış yok":
            no_fire_outcomes += 1

        b_csv, r_csv = fdir / "objects" / "blue.csv", fdir / "objects" / "red.csv"
        f_min_rng, f_start_alt = None, None
        if b_csv.exists() and r_csv.exists():
            with b_csv.open(encoding="utf-8") as bf, r_csv.open(encoding="utf-8") as rf:
                b_snaps, r_snaps = list(csv.DictReader(bf)), list(csv.DictReader(rf))
            n = min(len(b_snaps), len(r_snaps))
            if n > 0:
                f_start_alt = fl(b_snaps[0].get("alt_ft"))
                if oc == "vuruldu" and f_start_alt >= 32000:
                    high_alt_losses += 1
                spds, gs, rngs, times_rng = [], [], [], []
                for i in range(0, n, 12):
                    bs, rs = b_snaps[i], r_snaps[i]
                    t = fl(bs.get("time_s"))
                    bx, by = fl(bs.get("lat_deg")), fl(bs.get("lon_deg"))
                    rx, ry = fl(rs.get("lat_deg")), fl(rs.get("lon_deg"))
                    rng = math.hypot((bx - rx) * 60.0, (by - ry) * 60.0 * math.cos(math.radians((bx + rx) / 2.0)))
                    rngs.append(rng)
                    times_rng.append((t, rng))
                    spds.append(fl(bs.get("tas_kt")))
                    gs.append(abs(fl(bs.get("load_factor_g"))))
                if rngs:
                    f_min_rng = min(rngs)
                    min_ranges.append(f_min_rng)
                if spds:
                    b_speeds_avg.append(mean(spds))
                    b_speeds_min.append(min(spds))
                if gs:
                    b_g_avg.append(mean(gs))
                if b_launches and times_rng:
                    b_first_rng.append(min(times_rng, key=lambda x: abs(x[0] - b_launches[0]))[1])
                if r_launches and times_rng:
                    r_first_rng.append(min(times_rng, key=lambda x: abs(x[0] - r_launches[0]))[1])

        flight_details.append({
            "idx": idx, "outcome": oc, "start_nm": fl(r.get("başlangıç NM")),
            "opponent": r.get("kırmızı", ""), "dur_s": dur, "reward": fl(r.get("ödül")),
            "b_launches": b_launches, "r_launches": r_launches,
            "rmax_str": r.get("atış menzili / Rmax", ""), "mans": r.get("en çok seçilen manevralar", ""),
            "min_rng": f_min_rng, "start_alt": f_start_alt, "fdir": fdir,
        })

    n_flights = len(rows)
    return {
        "step": step_int, "n_flights": n_flights,
        "b_first_t": mean(b_first_t), "r_first_t": mean(r_first_t),
        "b_first_rng": mean(b_first_rng), "r_first_rng": mean(r_first_rng),
        "b_rmax_avg": mean(b_rmax_all),
        "b_shots_avg": mean(b_shots_list), "r_shots_avg": mean(r_shots_list),
        "b_shots_total": b_shots_total, "r_shots_total": r_shots_total,
        "b_hits_total": b_hits_total, "r_hits_total": r_hits_total,
        "b_hit_pct": (b_hits_total / b_shots_total) if b_shots_total else None,
        "r_hit_pct": (r_hits_total / r_shots_total) if r_shots_total else None,
        "b_first_pct": b_first_count / n_flights, "r_first_pct": r_first_count / n_flights,
        "zero_shot_losses": zero_shot_losses, "total_losses": total_losses,
        "high_alt_losses": high_alt_losses, "no_fire_outcomes": no_fire_outcomes,
        "man_switches_avg": mean(man_switch_counts),
        "b_spd_avg": mean(b_speeds_avg), "b_spd_min": mean(b_speeds_min),
        "b_g_avg": mean(b_g_avg), "min_rng_avg": mean(min_ranges),
        "dur_avg": mean(durs), "flights": flight_details,
    }


def read_tensorboard(stage_dir):
    if not HAS_TB:
        return None
    tb_dir = stage_dir / "tensorboard"
    if not tb_dir.exists():
        return None
    ev_files = list(tb_dir.rglob("events.out.tfevents.*"))
    if not ev_files:
        return None
    ea = EventAccumulator(str(ev_files[0].parent))
    ea.Reload()
    tags = ea.Tags().get("scalars", [])
    series = {}
    for t in [
        "train/approx_kl", "train/clip_fraction", "train/entropy_loss",
        "train/explained_variance", "train/value_loss", "rollout/ep_rew_mean",
        "rollout/ep_len_mean", "ates/wez_at_orani",
    ]:
        if t in tags:
            series[t] = [(e.step, e.value) for e in ea.Scalars(t)]
    actions_end = []
    for t in tags:
        if t.startswith("secim/"):
            evs = ea.Scalars(t)
            if evs:
                actions_end.append((t.replace("secim/", ""), evs[-1].value))
    actions_end.sort(key=lambda x: -x[1])
    return {"series": series, "actions_end": actions_end}


def load_experiment(exp_dir):
    stage_dirs = sorted([p for p in exp_dir.iterdir() if p.is_dir() and (p / "rapor.txt").exists()])
    if not stage_dirs:
        raise SystemExit(f"Aşama klasörü bulunamadı: {exp_dir}")
    action_set = "maneuvers"
    reward_config = {}
    for sd in reversed(stage_dirs):
        cy = sd / "ayarlar" / "common.yaml"
        if cy.exists():
            try:
                cfg = yaml.safe_load(cy.read_text(encoding="utf-8", errors="replace")) or {}
            except Exception:
                cfg = {}
            if cfg.get("action_set"):
                action_set = str(cfg["action_set"])
            if isinstance(cfg.get("reward"), dict):
                reward_config = dict(cfg["reward"])
            if reward_config or cfg.get("action_set"):
                break
    total_dur = ""
    konsol = exp_dir / "konsol.txt"
    if konsol.exists():
        for ln in reversed(konsol.read_text(encoding="utf-8", errors="replace").splitlines()[-20:]):
            if "Deney " in ln and "bitti:" in ln:
                total_dur = ln.split("bitti:", 1)[-1].strip()
                break
    stages = {}
    for sd in stage_dirs:
        rapor = parse_rapor_txt(sd / "rapor.txt")
        csv_rows = read_csv_rows(sd / "degerlendirme.csv")
        tb = read_tensorboard(sd)
        best_step = rapor["best_timestep"]
        if best_step is None and rapor["exam_rows"]:
            best_step = rapor["exam_rows"][-1]["step"]
        behavior = read_flight_behavior(sd, best_step, csv_rows) if best_step is not None else None
        behavior_last = None
        if rapor["exam_rows"] and rapor["exam_rows"][-1]["step"] != best_step:
            behavior_last = read_flight_behavior(sd, rapor["exam_rows"][-1]["step"], csv_rows)
        stages[sd.name] = {
            "dir": sd, "rapor": rapor, "csv": csv_rows, "tb": tb,
            "behavior": behavior, "behavior_last": behavior_last,
        }
    return {
        "name": exp_dir.name, "dir": exp_dir, "action_set": action_set,
        "reward_config": reward_config, "total_dur": total_dur, "stages": stages,
    }


# ======================== SVG CHART HELPERS ========================

def svg_line_chart(title, series_list, y_min=None, y_max=None, y_fmt="num", note="", ref_lines=None, w=540, h=195):
    ml, mr, mt, mb = 48, 14, 12, 28
    pw, ph = w - ml - mr, h - mt - mb
    xs = [x for _, pts in series_list for x, y in pts if y is not None]
    ys = [y for _, pts in series_list for x, y in pts if y is not None]
    if not xs or not ys:
        return f"<div class='box'><h3>{html.escape(title)}</h3><p class='note'>Veri yok</p></div>"
    xmin, xmax = min(xs), max(xs)
    if xmin == xmax:
        xmax = xmin + 1
    ymin = min(ys) if y_min is None else y_min
    ymax = max(ys) if y_max is None else y_max
    if ref_lines:
        for rv, _ in ref_lines:
            ymin, ymax = min(ymin, rv), max(ymax, rv)
    if ymin == ymax:
        ymin -= 1
        ymax += 1
    pad = (ymax - ymin) * 0.06
    if y_min is None:
        ymin -= pad
    if y_max is None:
        ymax += pad

    def sx(x):
        return ml + (x - xmin) / (xmax - xmin) * pw

    def sy(y):
        return mt + ph - (y - ymin) / (ymax - ymin) * ph

    def fy(v):
        if y_fmt == "pct":
            return f"%{v*100:.0f}"
        if abs(v) >= 100:
            return f"{v:.0f}"
        if abs(v) >= 10:
            return f"{v:.1f}"
        return f"{v:.3f}" if abs(v) < 0.2 else f"{v:.2f}"

    parts = [f"<svg viewBox='0 0 {w} {h}' xmlns='http://www.w3.org/2000/svg'>"]
    for i in range(5):
        v = ymin + (ymax - ymin) * i / 4
        y = sy(v)
        parts.append(f"<line x1='{ml}' y1='{y:.1f}' x2='{w-mr}' y2='{y:.1f}' stroke='var(--grid)'/>")
        parts.append(f"<text x='{ml-6}' y='{y+3.5:.1f}' text-anchor='end'>{fy(v)}</text>")
    for i in range(5):
        xv = xmin + (xmax - xmin) * i / 4
        lbl = f"{xv/1000:.0f}k" if xmax >= 10000 else f"{xv:.0f}"
        parts.append(f"<text x='{sx(xv):.1f}' y='{h-8}' text-anchor='middle'>{lbl}</text>")
    if ref_lines:
        for rv, rlbl in ref_lines:
            y = sy(rv)
            parts.append(f"<line x1='{ml}' y1='{y:.1f}' x2='{w-mr}' y2='{y:.1f}' stroke='var(--axis)' stroke-dasharray='4 3' stroke-width='1.2'/>")
            parts.append(f"<text x='{w-mr-2}' y='{y-3:.1f}' text-anchor='end'>{html.escape(rlbl)}</text>")
    legend = []
    for idx, (label, pts) in enumerate(series_list):
        col = SERIES_COLORS[idx % len(SERIES_COLORS)]
        legend.append(f"<span><i style='background:{col}'></i>{html.escape(label)}</span>")
        valid = [(x, y) for x, y in pts if y is not None]
        if not valid:
            continue
        d = " ".join(f"{'M' if j == 0 else 'L'}{sx(x):.1f},{sy(y):.1f}" for j, (x, y) in enumerate(valid))
        parts.append(f"<path d='{d}' fill='none' stroke='{col}' stroke-width='2'/>")
        if len(valid) <= 30:
            for x, y in valid:
                parts.append(f"<circle cx='{sx(x):.1f}' cy='{sy(y):.1f}' r='2.8' fill='{col}'><title>{html.escape(label)} @ {x}: {fy(y)}</title></circle>")
    parts.append("</svg>")
    note_h = f"<div class='note'>{html.escape(note)}</div>" if note else ""
    leg_h = f"<div class='legend'>{''.join(legend)}</div>" if len(series_list) > 1 else ""
    return f"<div class='box'><h3>{html.escape(title)}</h3>{note_h}{leg_h}{''.join(parts)}</div>"


def svg_grouped_bar(title, categories, series_list, y_fmt="num", note="", w=540, h=215):
    ml, mr, mt, mb = 48, 14, 14, 40
    pw, ph = w - ml - mr, h - mt - mb
    vals = [v for _, vs in series_list for v in vs if v is not None]
    if not vals or not categories:
        return f"<div class='box'><h3>{html.escape(title)}</h3><p class='note'>Veri yok</p></div>"
    ymax = max(vals) * 1.15
    if ymax <= 0:
        ymax = 1.0

    def sy(v):
        return mt + ph - (v / ymax) * ph

    def fy(v):
        return f"%{v*100:.0f}" if y_fmt == "pct" else (f"{v:.0f}" if ymax >= 20 else f"{v:.1f}")

    parts = [f"<svg viewBox='0 0 {w} {h}' xmlns='http://www.w3.org/2000/svg'>"]
    for i in range(5):
        v = ymax * i / 4
        y = sy(v)
        parts.append(f"<line x1='{ml}' y1='{y:.1f}' x2='{w-mr}' y2='{y:.1f}' stroke='var(--grid)'/>")
        parts.append(f"<text x='{ml-6}' y='{y+3.5:.1f}' text-anchor='end'>{fy(v)}</text>")
    n_cat, n_ser = len(categories), len(series_list)
    grp_w = pw / n_cat
    bar_w = min(28, (grp_w * 0.72) / max(n_ser, 1))
    legend = [f"<span><i style='background:{SERIES_COLORS[si % len(SERIES_COLORS)]}'></i>{html.escape(lbl)}</span>"
              for si, (lbl, _) in enumerate(series_list)]
    for ci, cat in enumerate(categories):
        cx = ml + grp_w * (ci + 0.5)
        start_x = cx - (n_ser * bar_w) / 2
        for si, (lbl, vs) in enumerate(series_list):
            v = vs[ci]
            if v is None:
                continue
            col = SERIES_COLORS[si % len(SERIES_COLORS)]
            x, y = start_x + si * bar_w, sy(v)
            parts.append(f"<rect x='{x:.1f}' y='{y:.1f}' width='{bar_w-2:.1f}' height='{max(mt+ph-y,0):.1f}' fill='{col}' rx='2'><title>{html.escape(cat)} — {html.escape(lbl)}: {fy(v)}</title></rect>")
        short = cat.replace("_normal_dusman_genel", "_genel").replace("_normal_dusman", "_normal")
        parts.append(f"<text x='{cx:.1f}' y='{h-14}' text-anchor='middle'>{html.escape(short)}</text>")
    parts.append("</svg>")
    note_h = f"<div class='note'>{html.escape(note)}</div>" if note else ""
    return f"<div class='box'><h3>{html.escape(title)}</h3>{note_h}<div class='legend'>{''.join(legend)}</div>{''.join(parts)}</div>"


def svg_horiz_bars(title, items, note="", w=520):
    if not items:
        return f"<div class='box'><h3>{html.escape(title)}</h3><p class='note'>Veri yok</p></div>"
    row_h, ml, mr, mt, mb = 20, 148, 46, 8, 8
    h = mt + mb + len(items) * row_h
    pw = w - ml - mr
    vmax = max(v for _, v in items) or 1.0
    parts = [f"<svg viewBox='0 0 {w} {h}' xmlns='http://www.w3.org/2000/svg'>"]
    for i, (lbl, v) in enumerate(items):
        y = mt + i * row_h
        bw = (v / vmax) * pw
        col = "var(--series-8)" if v < 0.01 else ("var(--series-1)" if i < 3 else "var(--series-3)")
        parts.append(f"<text x='{ml-6}' y='{y+13}' text-anchor='end'>{html.escape(lbl)}</text>")
        parts.append(f"<rect x='{ml}' y='{y+3}' width='{max(bw,1.5):.1f}' height='13' fill='{col}' rx='2'><title>{html.escape(lbl)}: %{v*100:.2f}</title></rect>")
        parts.append(f"<text x='{ml+bw+5:.1f}' y='{y+13}'>%{v*100:.1f}</text>")
    parts.append("</svg>")
    note_h = f"<div class='note'>{html.escape(note)}</div>" if note else ""
    return f"<div class='box'><h3>{html.escape(title)}</h3>{note_h}{''.join(parts)}</div>"


def html_heatmap_table(title, col_labels, rows_data, note="", extra_col_title=None):
    """rows_data: [(row_label, count_str, [val_0_to_1, ...], extra_text), ...]"""
    if not rows_data:
        return f"<div class='box'><h3>{html.escape(title)}</h3><p class='note'>Veri yok</p></div>"
    vmax = max((v for _, _, vals, _ in rows_data for v in vals), default=0.01) or 0.01
    ths = "".join(f"<th style='text-align:center'>{html.escape(c)}</th>" for c in col_labels)
    extra_th = f"<th class='left'>{html.escape(extra_col_title)}</th>" if extra_col_title else ""
    trs = []
    for rlbl, cnt_str, vals, extra in rows_data:
        tds = []
        for v in vals:
            alpha = min(0.82, max(0.05, (v / vmax) * 0.78))
            bg = f"rgba(37, 125, 224, {alpha:.2f})"
            fg = "#ffffff" if alpha > 0.48 else "inherit"
            tds.append(f"<td class='hm-cell' style='background:{bg};color:{fg}'>%{v*100:.0f}</td>")
        extra_td = f"<td class='left' style='font-size:12px'>{html.escape(extra)}</td>" if extra_col_title else ""
        trs.append(f"<tr><td class='left'><strong>{html.escape(rlbl)}</strong> <span class='meta'>{html.escape(cnt_str)}</span></td>{''.join(tds)}{extra_td}</tr>")
    note_h = f"<div class='note'>{html.escape(note)}</div>" if note else ""
    return (
        f"<div class='box'><h3>{html.escape(title)}</h3>{note_h}"
        f"<div class='scroll'><table><thead><tr><th class='left'>Çıktı (Output)</th>{ths}{extra_th}</tr></thead>"
        f"<tbody>{''.join(trs)}</tbody></table></div></div>"
    )


def svg_flight_trajectory(flight, stage_label):
    fdir = flight["fdir"]
    b_csv, r_csv = fdir / "objects" / "blue.csv", fdir / "objects" / "red.csv"
    if not (b_csv.exists() and r_csv.exists()):
        return ""
    with b_csv.open(encoding="utf-8") as bf, r_csv.open(encoding="utf-8") as rf:
        b_snaps, r_snaps = list(csv.DictReader(bf)), list(csv.DictReader(rf))
    n = min(len(b_snaps), len(r_snaps))
    if n < 2:
        return ""
    lat0, lon0 = fl(b_snaps[0]["lat_deg"]), fl(b_snaps[0]["lon_deg"])
    cos0 = math.cos(math.radians(lat0))
    step = max(1, n // 150)
    b_xy, r_xy, rng_pts, bspd_pts, rspd_pts, t_to_b, t_to_r = [], [], [], [], [], [], []
    for i in range(0, n, step):
        bs, rs = b_snaps[i], r_snaps[i]
        t = fl(bs["time_s"])
        bx, by = (fl(bs["lon_deg"]) - lon0) * 60.0 * cos0, (fl(bs["lat_deg"]) - lat0) * 60.0
        rx, ry = (fl(rs["lon_deg"]) - lon0) * 60.0 * cos0, (fl(rs["lat_deg"]) - lat0) * 60.0
        b_xy.append((bx, by)); r_xy.append((rx, ry))
        t_to_b.append((t, bx, by)); t_to_r.append((t, rx, ry))
        rng_pts.append((t, math.hypot(bx - rx, by - ry)))
        bspd_pts.append((t, fl(bs["tas_kt"]) / 10.0))
        rspd_pts.append((t, fl(rs["tas_kt"]) / 10.0))

    w2, h2, pad = 270, 210, 22
    all_x, all_y = [p[0] for p in b_xy + r_xy], [p[1] for p in b_xy + r_xy]
    span = max(max(all_x) - min(all_x), max(all_y) - min(all_y), 5.0)
    cx_m, cy_m = (min(all_x) + max(all_x)) / 2, (min(all_y) + max(all_y)) / 2
    xmin, xmax, ymin, ymax = cx_m - span / 2, cx_m + span / 2, cy_m - span / 2, cy_m + span / 2

    def px(x): return pad + (x - xmin) / (xmax - xmin) * (w2 - 2 * pad)
    def py(y): return h2 - pad - (y - ymin) / (ymax - ymin) * (h2 - 2 * pad)

    p2 = [f"<svg viewBox='0 0 {w2} {h2}' xmlns='http://www.w3.org/2000/svg'>"]
    p2.append(f"<rect x='{pad}' y='{pad}' width='{w2-2*pad}' height='{h2-2*pad}' fill='none' stroke='var(--grid)'/>")
    p2.append(f"<path d='{' '.join(('M' if j==0 else 'L')+f'{px(x):.1f},{py(y):.1f}' for j,(x,y) in enumerate(b_xy))}' fill='none' stroke='var(--series-1)' stroke-width='2'/>")
    p2.append(f"<path d='{' '.join(('M' if j==0 else 'L')+f'{px(x):.1f},{py(y):.1f}' for j,(x,y) in enumerate(r_xy))}' fill='none' stroke='var(--series-8)' stroke-width='2'/>")
    p2.append(f"<rect x='{px(b_xy[0][0])-3:.1f}' y='{py(b_xy[0][1])-3:.1f}' width='6' height='6' fill='var(--series-1)'/>")
    p2.append(f"<rect x='{px(r_xy[0][0])-3:.1f}' y='{py(r_xy[0][1])-3:.1f}' width='6' height='6' fill='var(--series-8)'/>")
    for lt in flight["b_launches"]:
        _, bx, by = min(t_to_b, key=lambda z: abs(z[0] - lt))
        p2.append(f"<circle cx='{px(bx):.1f}' cy='{py(by):.1f}' r='3.5' fill='var(--series-4)' stroke='var(--series-1)' stroke-width='1.5'><title>Mavi atış @ {lt:.0f}s</title></circle>")
    for lt in flight["r_launches"]:
        _, rx, ry = min(t_to_r, key=lambda z: abs(z[0] - lt))
        p2.append(f"<circle cx='{px(rx):.1f}' cy='{py(ry):.1f}' r='3.5' fill='var(--series-4)' stroke='var(--series-8)' stroke-width='1.5'><title>Kırmızı atış @ {lt:.0f}s</title></circle>")
    p2.append(f"<text x='{pad+4}' y='{h2-6}'>Ölçek: {span:.0f}×{span:.0f} NM</text></svg>")

    rng_svg = svg_line_chart("Menzil (NM) & Hız (kt/10)",
                             [("Menzil (NM)", rng_pts), ("Mavi kt/10", bspd_pts), ("Kırmızı kt/10", rspd_pts)],
                             y_min=0, w=310, h=210)
    oc = flight["outcome"]
    pcls = "win" if oc == "düşürdü" else ("loss" if oc == "vuruldu" else "draw")
    bf_str = ", ".join(f"{t:.0f}s" for t in flight["b_launches"]) or "yok"
    rf_str = ", ".join(f"{t:.0f}s" for t in flight["r_launches"]) or "yok"
    alt_str = f"{flight['start_alt']:.0f} ft" if flight["start_alt"] else "—"
    return (
        f"<div class='box'>"
        f"<h3>{html.escape(stage_label)} #{flight['idx']:02d} <span class='pill {pcls}'>{html.escape(oc)}</span> "
        f"— {flight['start_nm']:.0f} NM, {alt_str}, {flight['dur_s']:.0f}s, ödül {flight['reward']:+.2f}</h3>"
        f"<div class='note'>Rakip: {html.escape(flight['opponent'])} | Mavi: [{bf_str}] (Rmax {html.escape(flight['rmax_str'] or '—')}) | Kırmızı: [{rf_str}]</div>"
        f"<div style='display:grid;grid-template-columns:1fr 1.15fr;gap:10px;align-items:center;'>"
        f"<div><div class='legend'><span><i style='background:var(--series-1)'></i>Mavi</span><span><i style='background:var(--series-8)'></i>Kırmızı</span><span><i style='background:var(--series-4)'></i>Atış</span></div>{''.join(p2)}</div>"
        f"<div>{rng_svg}</div></div></div>"
    )
