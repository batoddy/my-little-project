"""Tek bir eval.py değerlendirme koşusu için grafikli, internetsiz HTML rapor üreticisi.

Kullanım (Workspace-moduler içinden):
  .venv\\Scripts\\python.exe projects\\bvr-rl\\otopilot_agent\\analyse\\eval_report.py <degerlendirme_klasoru> [--no-open]"""

import argparse
import csv
import html
import json
import sys
import webbrowser
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analyse.common import (
    STYLE, fl, fmt, fmt_pct, mean, svg_flight_trajectory, svg_grouped_bar, svg_horiz_bars, workspace_root,
)
from otopilot_agent.env.reward import REWARD_GROUPS, REWARD_PARTS

DOCTRINE_ORDER = ("wez", "dor", "nez")
OUTCOME_ORDER = ("düşürdü", "vuruldu", "kaçtı", "atış yok")
REWARD_PREFIX = "ödül: "


def resolve_eval_dir(arg_str):
    p = Path(arg_str)
    if p.exists() and p.is_dir():
        return p.resolve()
    root = workspace_root()
    for base in (Path.cwd() / "recordings" / "evaluations", root / "recordings" / "evaluations"):
        cand = base / arg_str
        if cand.exists() and cand.is_dir():
            return cand.resolve()
    raise SystemExit(f"Değerlendirme klasörü bulunamadı: {arg_str}")


def _doctrine_of(enemy_desc):
    first = (enemy_desc or "").strip().split(" ")[0].lower()
    if first in DOCTRINE_ORDER:
        return first
    if first.startswith("model"):
        return "model"
    return first or "diğer"


def _read_flight_telemetry(fdir):
    info = {
        "b_launches": [], "r_launches": [], "b_hits_slots": set(),
        "b_pitbull_slots": set(), "r_hits": 0,
        "mach_avg": None, "mach_min": None, "mach_max": None,
        "alt_min": None, "alt_max": None, "start_alt": None,
        "maneuvers": Counter(), "throttles": Counter(),
    }
    if not fdir.exists():
        return info

    ev_path = fdir / "events.jsonl"
    if ev_path.exists():
        for line in ev_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            et = e.get("type", "")
            ag = e.get("agent", "")
            t = fl(e.get("sim_time_s"), 0.0)
            if et == "launch_accepted":
                if ag == "blue":
                    info["b_launches"].append(t)
                elif ag == "red":
                    info["r_launches"].append(t)
            elif et == "missile_pitbull" and ag == "blue":
                info["b_pitbull_slots"].add(e.get("slot"))
            elif et == "missile_hit":
                if ag == "blue":
                    info["b_hits_slots"].add(e.get("slot"))
                elif ag == "red":
                    info["r_hits"] += 1

    b_obj = fdir / "objects" / "blue.csv"
    if b_obj.exists():
        with b_obj.open(encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        if rows:
            machs = [fl(r.get("mach")) for r in rows if r.get("mach") not in (None, "")]
            alts = [fl(r.get("alt_ft")) for r in rows if r.get("alt_ft") not in (None, "")]
            if machs:
                info["mach_avg"] = sum(machs) / len(machs)
                info["mach_min"] = min(machs)
                info["mach_max"] = max(machs)
            if alts:
                info["start_alt"] = alts[0]
                info["alt_min"] = min(alts)
                info["alt_max"] = max(alts)

    b_ann = fdir / "annotations" / "blue.csv"
    if b_ann.exists():
        with b_ann.open(encoding="utf-8") as fh:
            first = fh.readline()
        delim = ";" if ";" in first else ","
        with b_ann.open(encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh, delimiter=delim))
        if rows:
            cols = list(rows[0].keys())
            prob_cols = [c for c in cols if c.startswith("agent_prob.")]
            throt_cols = [c for c in cols if c.startswith("agent_throttle_prob.")]
            # Sample every step where decision changes or take argmax of prob columns
            step = max(1, len(rows) // 400)
            for r in rows[::step]:
                dec = (r.get("decision") or "").strip()
                if dec:
                    # decision might look like "sol 3g | askeri" or "sol 3g"
                    parts = [p.strip() for p in dec.split("|")]
                    if parts[0]:
                        info["maneuvers"][parts[0]] += 1
                    if len(parts) > 1 and parts[1]:
                        info["throttles"][parts[1]] += 1
                elif prob_cols:
                    best_c = max(prob_cols, key=lambda c: fl(r.get(c), -1.0))
                    info["maneuvers"][best_c[len("agent_prob."):]] += 1
                if throt_cols and not info["throttles"]:
                    best_t = max(throt_cols, key=lambda c: fl(r.get(c), -1.0))
                    info["throttles"][best_t[len("agent_throttle_prob."):]] += 1

    return info


def load_evaluation(eval_dir):
    eval_dir = Path(eval_dir)
    csv_path = eval_dir / "degerlendirme.csv"
    if not csv_path.exists():
        raise SystemExit(f"degerlendirme.csv bulunamadı: {csv_path}")

    meta = {}
    meta_path = eval_dir / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    elif (eval_dir / "ozet.txt").exists():
        txt = (eval_dir / "ozet.txt").read_text(encoding="utf-8", errors="replace")
        for line in txt.splitlines():
            if line.startswith("Model :"):
                meta["model_path"] = line.split(":", 1)[1].strip()
            elif line.startswith("Mod   :"):
                meta["mode_line"] = line.split(":", 1)[1].strip()

    with csv_path.open(encoding="utf-8-sig") as fh:
        raw_rows = list(csv.DictReader(fh, delimiter=";"))

    flights = []
    tot_maneuvers = Counter()
    tot_throttles = Counter()
    shot_order_fired = Counter()
    shot_order_hits = Counter()
    has_reward_cols = bool(raw_rows and any(k and k.startswith(REWARD_PREFIX) for k in raw_rows[0]))
    all_launch_ratios = []
    all_launch_ranges_nm = []

    for r in raw_rows:
        idx = int(r["index"])
        folder = r.get("folder", "")
        fdir = eval_dir / "ucuslar" / folder
        tel = _read_flight_telemetry(fdir)
        tot_maneuvers.update(tel["maneuvers"])
        tot_throttles.update(tel["throttles"])

        shots = int(r["shots"])
        for s_idx in range(shots):
            shot_order_fired[s_idx + 1] += 1
            if s_idx in tel["b_hits_slots"]:
                shot_order_hits[s_idx + 1] += 1

        top_m = ", ".join(
            f"{m} %{c * 100 / sum(tel['maneuvers'].values()):.0f}"
            for m, c in tel["maneuvers"].most_common(3)
        ) if tel["maneuvers"] else "—"

        lr_str = (r.get("launch_ratios") or "").strip()
        lr_vals = [fl(x) for x in lr_str.split() if x] if lr_str else []
        lnm_str = (r.get("launch_ranges_nm") or "").strip()
        lnm_vals = [fl(x) for x in lnm_str.split() if x] if lnm_str else []
        all_launch_ratios.extend(lr_vals)
        all_launch_ranges_nm.extend(lnm_vals)

        r_parts = {}
        if has_reward_cols:
            for part in REWARD_PARTS:
                r_parts[part] = fl(r.get(REWARD_PREFIX + part), 0.0)
        rew_val = fl(r.get("reward"), sum(r_parts.values()) if has_reward_cols else None)

        flights.append({
            "idx": idx,
            "start_nm": fl(r["start_range_nm"]),
            "enemy": r["enemy"],
            "opponent": r["enemy"],
            "doctrine": _doctrine_of(r["enemy"]),
            "outcome": r["outcome"],
            "dur_s": fl(r["time_s"]),
            "shots": shots,
            "pitbull": int(r["pitbull"]),
            "hits": int(r["hits"]),
            "red_shots": int(r["red_shots"]),
            "red_hits": tel["r_hits"],
            "folder": folder,
            "fdir": fdir,
            "b_launches": tel["b_launches"],
            "r_launches": tel["r_launches"],
            "first_shot_s": tel["b_launches"][0] if tel["b_launches"] else None,
            "mach_avg": tel["mach_avg"],
            "mach_min": tel["mach_min"],
            "mach_max": tel["mach_max"],
            "start_alt": tel["start_alt"],
            "top_maneuvers": top_m,
            "reward": rew_val if rew_val is not None else 0.0,
            "has_reward": has_reward_cols,
            "reward_parts": r_parts,
            "launch_ratios": lr_vals,
            "launch_ranges_nm": lnm_vals,
            "rmax_str": lr_str,
        })

    n = len(flights)
    wins = sum(f["outcome"] == "düşürdü" for f in flights)
    losses = sum(f["outcome"] == "vuruldu" for f in flights)
    escaped = sum(f["outcome"] == "kaçtı" for f in flights)
    no_fire = sum(f["outcome"] == "atış yok" for f in flights)
    shots_tot = sum(f["shots"] for f in flights)
    pit_tot = sum(f["pitbull"] for f in flights)
    hits_tot = sum(f["hits"] for f in flights)
    winch = sum(f["shots"] >= 4 for f in flights)
    red_shots_tot = sum(f["red_shots"] for f in flights)
    red_hits_tot = sum(f["red_hits"] for f in flights)

    reward_means = {}
    reward_group_means = {}
    mean_reward = None
    if has_reward_cols and n:
        mean_reward = sum(f["reward"] for f in flights) / n
        for part in REWARD_PARTS:
            reward_means[part] = sum(f["reward_parts"].get(part, 0.0) for f in flights) / n
        for grp, parts in REWARD_GROUPS.items():
            reward_group_means[grp] = sum(reward_means.get(p, 0.0) for p in parts)

    by_doc = defaultdict(list)
    by_rng = defaultdict(list)
    for f in flights:
        by_doc[f["doctrine"]].append(f)
        by_rng[f"{f['start_nm']:.0f} NM"].append(f)

    m_tot = sum(tot_maneuvers.values()) or 1
    t_tot = sum(tot_throttles.values()) or 1

    return {
        "name": eval_dir.name,
        "dir": eval_dir,
        "meta": meta,
        "flights": flights,
        "n": n,
        "wins": wins,
        "losses": losses,
        "escaped": escaped,
        "no_fire": no_fire,
        "success_rate": wins / n if n else 0.0,
        "has_reward": has_reward_cols,
        "mean_reward": mean_reward,
        "reward_means": reward_means,
        "reward_group_means": reward_group_means,
        "launch_ratios": all_launch_ratios,
        "launch_ranges_nm": all_launch_ranges_nm,
        "mean_launch_ratio": mean(all_launch_ratios),
        "mean_launch_range_nm": mean(all_launch_ranges_nm),
        "shots_total": shots_tot,
        "shots_per_flight": shots_tot / n if n else 0.0,
        "pitbull_total": pit_tot,
        "pitbull_rate": pit_tot / shots_tot if shots_tot else 0.0,
        "hits_total": hits_tot,
        "hit_rate": hits_tot / shots_tot if shots_tot else 0.0,
        "winchester_rate": winch / n if n else 0.0,
        "red_shots_total": red_shots_tot,
        "red_shots_per_flight": red_shots_tot / n if n else 0.0,
        "red_hits_total": red_hits_tot,
        "red_hit_rate": red_hits_tot / red_shots_tot if red_shots_tot else 0.0,
        "avg_dur_s": mean([f["dur_s"] for f in flights]),
        "avg_mach": mean([f["mach_avg"] for f in flights]),
        "min_mach": min((f["mach_min"] for f in flights if f["mach_min"] is not None), default=None),
        "avg_first_shot_s": mean([f["first_shot_s"] for f in flights]),
        "by_doctrine": dict(by_doc),
        "by_range": dict(by_rng),
        "shot_order": {k: (shot_order_hits[k], shot_order_fired[k]) for k in sorted(shot_order_fired)},
        "maneuver_shares": [(m, c / m_tot) for m, c in tot_maneuvers.most_common()],
        "throttle_shares": [(t, c / t_tot) for t, c in tot_throttles.most_common()],
    }


def _outcome_pill(outcome):
    cls = "win" if outcome == "düşürdü" else ("loss" if outcome == "vuruldu" else "draw")
    return f"<span class='pill {cls}'>{html.escape(outcome)}</span>"


def svg_signed_bars(title, items, note="", w=540):
    """Pozitif (+) ve negatif (−) ödül kalemleri için sıfır eksenli yatay çubuk grafik."""
    if not items:
        return f"<div class='box'><h3>{html.escape(title)}</h3><p class='note'>Veri yok</p></div>"
    row_h, ml, mr, mt, mb = 22, 136, 56, 10, 10
    h = mt + mb + len(items) * row_h
    pw = w - ml - mr
    vmax = max((abs(v) for _, v in items), default=0.01) or 0.01
    zero_x = ml + pw / 2.0
    parts = [f"<svg viewBox='0 0 {w} {h}' xmlns='http://www.w3.org/2000/svg'>"]
    parts.append(f"<line x1='{zero_x:.1f}' y1='{mt}' x2='{zero_x:.1f}' y2='{h - mb}' stroke='var(--axis)'/>")
    for i, (lbl, v) in enumerate(items):
        y = mt + i * row_h
        bw = (abs(v) / vmax) * (pw / 2.0 - 4)
        col = "var(--series-3)" if v >= 0 else "var(--series-8)"
        bx = zero_x if v >= 0 else zero_x - bw
        parts.append(f"<text x='{ml - 6}' y='{y + 14}' text-anchor='end'>{html.escape(lbl)}</text>")
        parts.append(f"<rect x='{bx:.1f}' y='{y + 4}' width='{max(bw, 1.5):.1f}' height='13' fill='{col}' rx='2'>"
                     f"<title>{html.escape(lbl)}: {v:+.3f}</title></rect>")
        tx = (bx + bw + 5) if v >= 0 else (bx - 5)
        anch = "start" if v >= 0 else "end"
        parts.append(f"<text x='{tx:.1f}' y='{y + 14}' text-anchor='{anch}'>{v:+.3f}</text>")
    parts.append("</svg>")
    note_h = f"<div class='note'>{html.escape(note)}</div>" if note else ""
    return f"<div class='box'><h3>{html.escape(title)}</h3>{note_h}{''.join(parts)}</div>"


def _diagnostics(ev):
    diags = []
    sr = ev["success_rate"]
    if sr >= 0.65:
        diags.append(("ok", "Güçlü genel başarı", f"%{sr*100:.0f} ({ev['wins']}/{ev['n']}) başarı ile güçlü bir sınav sonucu."))
    elif sr >= 0.40:
        diags.append(("warn", "Orta seviye başarı", f"%{sr*100:.0f} ({ev['wins']}/{ev['n']}). Kayıpların yoğunlaştığı doktrin/menzillere odaklanılmalı."))
    else:
        diags.append(("bad", "Düşük genel başarı", f"%{sr*100:.0f} ({ev['wins']}/{ev['n']}). Model bu rakip profiline karşı zorlanıyor."))

    if ev["winchester_rate"] >= 0.50:
        diags.append(("warn", "Yüksek Winchester oranı", f"Uçuşların %{ev['winchester_rate']*100:.0f}'inde 4 füzenin tamamı harcandı (isabet %{ev['hit_rate']*100:.0f})."))
    elif ev["shots_per_flight"] < 0.5:
        diags.append(("bad", "Ateş çekingenliği", f"Uçuş başına sadece {ev['shots_per_flight']:.2f} füze atıldı; model tetiğe basmaktan kaçınıyor."))

    if ev["min_mach"] is not None and ev["min_mach"] < 0.65:
        diags.append(("warn", "Düşük enerji / Mach düşüşü", f"Uçuşlarda en düşük Mach {ev['min_mach']:.2f} (ort. {ev['avg_mach']:.2f}); savunma veya gaz yönetiminde enerji kaybı var."))
    elif ev["avg_mach"] is not None:
        diags.append(("ok", "Sağlıklı enerji profili", f"Mavi ortalama Mach {ev['avg_mach']:.2f}, en düşük Mach {ev['min_mach']:.2f}."))

    # Weakest doctrine
    doc_rates = [(d, sum(f["outcome"] == "düşürdü" for f in fs) / len(fs), len(fs))
                 for d, fs in ev["by_doctrine"].items() if len(fs) >= 2]
    if len(doc_rates) >= 2:
        worst = min(doc_rates, key=lambda x: x[1])
        best = max(doc_rates, key=lambda x: x[1])
        if best[1] - worst[1] >= 0.25:
            diags.append(("warn", f"En zayıf doktrin: {worst[0]}",
                          f"{worst[0]} karşısında %{worst[1]*100:.0f} ({int(round(worst[1]*worst[2]))}/{worst[2]}), "
                          f"{best[0]} karşısında %{best[1]*100:.0f}."))
    return diags


def write_eval_html(eval_dir, out_path=None):
    ev = load_evaluation(eval_dir)
    out = Path(out_path) if out_path else (ev["dir"] / "rapor.html")

    meta = ev["meta"]
    model_line = meta.get("model_path") or ev["name"]
    mode_bits = []
    if meta.get("mode"):
        mode_bits.append(f"Mod: {meta['mode']} ({ev['n']} uçuş)")
    if meta.get("red"):
        mode_bits.append(f"Kırmızı: {meta['red']}")
    elif meta.get("mode_line"):
        mode_bits.append(meta["mode_line"])
    if meta.get("elapsed_s"):
        mode_bits.append(f"Süre: {meta['elapsed_s']:.1f} s")
    if meta.get("created_at"):
        mode_bits.append(meta["created_at"])

    cards = [
        ("Başarı", fmt_pct(ev["success_rate"]), f"düşürdü {ev['wins']} · vuruldu {ev['losses']} · kaçtı {ev['escaped']} · atış yok {ev['no_fire']}"),
        ("Ortalama Ödül", f"{ev['mean_reward']:+.2f}" if ev["mean_reward"] is not None else "—",
         f"atış/Rmax ort. {fmt(ev['mean_launch_ratio'], 2)} ({fmt(ev['mean_launch_range_nm'], 1, ' NM')})"),
        ("Atış & İsabet", f"{ev['shots_per_flight']:.2f} / uçuş", f"toplam {ev['shots_total']} · pitbull {fmt_pct(ev['pitbull_rate'])} · vuruş {fmt_pct(ev['hit_rate'])}"),
        ("Winchester (4 füze)", fmt_pct(ev["winchester_rate"]), f"ilk atış ort. {fmt(ev['avg_first_shot_s'], 0, ' s')}"),
        ("Mavi Enerji (Mach)", fmt(ev["avg_mach"], 2), f"en düşük {fmt(ev['min_mach'], 2)} · ort. süre {fmt(ev['avg_dur_s'], 0, ' s')}"),
        ("Kırmızı Ateş", f"{ev['red_shots_per_flight']:.2f} / uçuş", f"toplam {ev['red_shots_total']} · kırmızı isabet {fmt_pct(ev['red_hit_rate'])}"),
    ]
    cards_html = "<div class='cards'>" + "".join(
        f"<div class='card'><div class='label'>{html.escape(l)}</div>"
        f"<div class='val'>{html.escape(v)}</div><div class='sub'>{html.escape(s)}</div></div>"
        for l, v, s in cards
    ) + "</div>"

    diag_html = "<div class='diag-list'>" + "".join(
        f"<div class='diag {cls}'><strong>{html.escape(title)}</strong>{html.escape(desc)}</div>"
        for cls, title, desc in _diagnostics(ev)
    ) + "</div>"

    # Charts
    outcome_vals = [sum(f["outcome"] == o for f in ev["flights"]) / max(ev["n"], 1) for o in OUTCOME_ORDER]
    c_outcome = svg_grouped_bar("Sonuç Dağılımı", list(OUTCOME_ORDER), [("oran", outcome_vals)], y_fmt="pct")

    docs = [d for d in DOCTRINE_ORDER if d in ev["by_doctrine"]] + [
        d for d in sorted(ev["by_doctrine"]) if d not in DOCTRINE_ORDER
    ]
    doc_sr = [sum(f["outcome"] == "düşürdü" for f in ev["by_doctrine"][d]) / len(ev["by_doctrine"][d]) for d in docs]
    doc_hr = [
        sum(f["hits"] for f in ev["by_doctrine"][d]) / max(sum(f["shots"] for f in ev["by_doctrine"][d]), 1)
        for d in docs
    ]
    c_doc = svg_grouped_bar("Doktrine Göre Başarı & İsabet", docs, [("başarı", doc_sr), ("füze isabeti", doc_hr)], y_fmt="pct")

    rng_keys = sorted(ev["by_range"].keys(), key=lambda s: fl(s.split()[0]))
    rng_sr = [sum(f["outcome"] == "düşürdü" for f in ev["by_range"][k]) / len(ev["by_range"][k]) for k in rng_keys]
    c_rng = svg_grouped_bar("Başlangıç Menziline Göre Başarı", rng_keys, [("başarı", rng_sr)], y_fmt="pct")

    so_keys = [f"{k}. füze" for k in sorted(ev["shot_order"])]
    so_hr = [ev["shot_order"][k][0] / max(ev["shot_order"][k][1], 1) for k in sorted(ev["shot_order"])]
    c_shot = svg_grouped_bar(
        "Atış Sırasına Göre İsabet Oranı", so_keys, [("isabet", so_hr)], y_fmt="pct",
        note="1., 2., 3., 4. füzelerin vuruş oranı (ilk füzeler boşa gidiyorsa salvo alışkanlığı vardır)."
    )

    c_rmax = ""
    if ev["launch_ratios"]:
        bins = [("≤0.40", 0.0, 0.40), ("0.40–0.60", 0.40, 0.60), ("0.60–0.80", 0.60, 0.80), (">0.80", 0.80, 99.0)]
        b_cnt = [sum(lo < r <= hi or (lo == 0.0 and r <= hi) for r in ev["launch_ratios"]) / len(ev["launch_ratios"])
                 for _, lo, hi in bins]
        c_rmax = svg_grouped_bar(
            "Atış Menzili / Rmax Dağılımı", [b[0] for b in bins], [("atış payı", b_cnt)], y_fmt="pct",
            note=f"1.0 = WEZ kenarı; küçüldükçe yakından atış (ort. {ev['mean_launch_ratio']:.2f} Rmax, {ev['mean_launch_range_nm']:.1f} NM)."
        )

    c_rew_grp = ""
    c_rew_parts = ""
    if ev["has_reward"]:
        grp_items = [(g, ev["reward_group_means"][g]) for g in REWARD_GROUPS]
        c_rew_grp = svg_signed_bars("Ödül Dökümü (Grup Bazlı)", grp_items, note="uçuş başına ortalama (common.yaml ödül ayarlarıyla)")
        part_items = [(p, ev["reward_means"][p]) for p in REWARD_PARTS if abs(ev["reward_means"].get(p, 0.0)) >= 1e-4]
        c_rew_parts = svg_signed_bars("Ödül Dökümü (Kalem Kalem)", part_items, note="uçuş başına ortalama, 0 olan kalemler gizlenir")

    c_man = svg_horiz_bars("Manevra Payları", ev["maneuver_shares"][:10], note="tüm uçuşlardaki karar dağılımı")
    c_throt = svg_horiz_bars("İtki (Gaz) Payları", ev["throttle_shares"][:6], note="itki kafası karar dağılımı") if ev["throttle_shares"] else ""

    charts_grid = f"<div class='grid'>{c_rew_grp}{c_rew_parts}{c_outcome}{c_doc}{c_rng}{c_shot}{c_rmax}{c_man}{c_throt}</div>"

    # Flight table
    rows_html = []
    for f in ev["flights"]:
        mach_s = f"{f['mach_avg']:.2f} / {f['mach_min']:.2f}" if f["mach_avg"] is not None else "—"
        fs_s = f"{f['first_shot_s']:.0f} s" if f["first_shot_s"] is not None else "—"
        rew_s = f"{f['reward']:+.2f}" if f["has_reward"] else "—"
        rmax_s = f["rmax_str"] or "—"
        rows_html.append(
            f"<tr>"
            f"<td>{f['idx']}</td>"
            f"<td>{f['start_nm']:.0f}</td>"
            f"<td class='left'>{html.escape(f['enemy'])}</td>"
            f"<td>{_outcome_pill(f['outcome'])}</td>"
            f"<td>{rew_s}</td>"
            f"<td>{f['dur_s']:.0f} s</td>"
            f"<td>{f['shots']} / {f['red_shots']}</td>"
            f"<td>{html.escape(rmax_s)}</td>"
            f"<td>{f['pitbull']}</td>"
            f"<td>{f['hits']}</td>"
            f"<td>{fs_s}</td>"
            f"<td>{mach_s}</td>"
            f"<td class='left' style='font-size:12px'>{html.escape(f['top_maneuvers'])}</td>"
            f"</tr>"
        )
    table_html = (
        "<div class='scroll'><table><thead><tr>"
        "<th>#</th><th>NM</th><th class='left'>Kırmızı</th><th>Sonuç</th><th>Ödül</th><th>Süre</th>"
        "<th>M / K Atış</th><th>Atış / Rmax</th><th>Pitbull</th><th>Vuruş</th><th>İlk Atış</th>"
        "<th>Ort / Min Mach</th><th class='left'>En Çok Seçilen Manevralar</th>"
        "</tr></thead><tbody>" + "".join(rows_html) + "</tbody></table></div>"
    )

    rew_detail_html = ""
    if ev["has_reward"]:
        active_parts = [p for p in REWARD_PARTS if any(abs(f["reward_parts"].get(p, 0.0)) >= 1e-4 for f in ev["flights"])]
        r_ths = "".join(f"<th>{html.escape(p)}</th>" for p in active_parts)
        r_trs = []
        for f in ev["flights"]:
            tds = "".join(f"<td>{f['reward_parts'].get(p, 0.0):+.2f}</td>" for p in active_parts)
            r_trs.append(f"<tr><td>{f['idx']}</td><td>{_outcome_pill(f['outcome'])}</td><td><strong>{f['reward']:+.2f}</strong></td>{tds}</tr>")
        mean_tds = "".join(f"<td><strong>{ev['reward_means'].get(p, 0.0):+.2f}</strong></td>" for p in active_parts)
        r_trs.append(f"<tr><td colspan='2' class='left'><strong>Ortalama</strong></td><td><strong>{ev['mean_reward']:+.2f}</strong></td>{mean_tds}</tr>")
        rew_detail_html = (
            f"<details><summary>Ödül Dökümü Tablosu (Uçuş Uçuş, Kalem Kalem)</summary>"
            f"<div class='scroll'><table><thead><tr><th>#</th><th>Sonuç</th><th>Toplam</th>{r_ths}</tr></thead>"
            f"<tbody>{''.join(r_trs)}</tbody></table></div></details>"
        )

    # Collapsible 2D trajectories
    traj_cards = [svg_flight_trajectory(f, "Uçuş") for f in ev["flights"]]
    traj_cards = [c for c in traj_cards if c]
    traj_html = ""
    if traj_cards:
        traj_html = (
            f"<details><summary>2D Uçuş Yörüngeleri ve Menzil/Hız Grafikleri ({len(traj_cards)} uçuş)</summary>"
            f"<div class='grid'>{''.join(traj_cards)}</div></details>"
        )

    doc_html = (
        f"<!doctype html><html lang='tr'><head><meta charset='utf-8'>"
        f"<title>Değerlendirme: {html.escape(ev['name'])}</title>"
        f"<style>{STYLE}</style></head><body>"
        f"<h1>Değerlendirme Raporu: {html.escape(ev['name'])}</h1>"
        f"<p class='meta'>Model: {html.escape(str(model_line))}</p>"
        f"<p class='meta'>{' · '.join(html.escape(b) for b in mode_bits)}</p>"
        f"{cards_html}{diag_html}"
        f"<h2>1. Grafikler</h2>{charts_grid}"
        f"<h2>2. Uçuş Uçuş Detay ({ev['n']} uçuş)</h2>{table_html}"
        f"{rew_detail_html}"
        f"{traj_html}"
        f"</body></html>"
    )
    out.write_text(doc_html, encoding="utf-8")
    return out


def main():
    parser = argparse.ArgumentParser(description="Değerlendirme klasörü için grafikli HTML rapor üretir.")
    parser.add_argument("eval_dir", help="Değerlendirme klasörü adı veya tam yolu")
    parser.add_argument("--out", help="Çıktı HTML yolu (varsayılan: <eval_dir>/rapor.html)")
    parser.add_argument("--no-open", action="store_true", help="Tarayıcıda otomatik açma")
    args = parser.parse_args()

    ev_dir = resolve_eval_dir(args.eval_dir)
    out = write_eval_html(ev_dir, args.out)
    print(f"HTML rapor yazıldı: {out}")
    if not args.no_open:
        webbrowser.open(out.as_uri())


if __name__ == "__main__":
    main()
