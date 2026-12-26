"""İki (veya daha fazla) eval.py değerlendirme koşusunu kafa kafaya kıyaslayan grafikli HTML rapor üreticisi.

Kullanım (Workspace-moduler içinden):
  .venv\\Scripts\\python.exe projects\\bvr-rl\\otopilot_agent\\analyse\\eval_compare.py <eval1> <eval2> [eval3 ...] [--out yol.html] [--no-open]"""

import argparse
import html
import sys
import webbrowser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analyse.common import STYLE, fl, fmt, fmt_pct, svg_grouped_bar, workspace_root
from analyse.eval_report import DOCTRINE_ORDER, _outcome_pill, load_evaluation, resolve_eval_dir
from otopilot_agent.env.reward import REWARD_PARTS


def _delta_td(v_new, v_old, is_pct=False, higher_better=True, digits=2, suffix=""):
    if v_new is None or v_old is None:
        return "<td>—</td>"
    diff = v_new - v_old
    if abs(diff) < 1e-6:
        return "<td>0</td>"
    good = (diff > 0) if higher_better else (diff < 0)
    cls = "delta-pos" if good else "delta-neg"
    txt = f"{diff * 100:+.0f} puan" if is_pct else f"{diff:+.{digits}f}{suffix}"
    return f"<td class='{cls}'>{txt}</td>"


def _summary_table(evals):
    pair = (len(evals) == 2)
    head = "<th class='left'>Metrik</th>" + "".join(f"<th>{html.escape(e['name'])}</th>" for e in evals)
    if pair:
        head += "<th>Δ (2. − 1.)</th>"

    specs = [
        ("Başarı oranı", lambda e: fmt_pct(e["success_rate"]), lambda e: e["success_rate"], True, True, 0, ""),
        ("Ortalama ödül", lambda e: f"{e['mean_reward']:+.2f}" if e["mean_reward"] is not None else "—", lambda e: e["mean_reward"], False, True, 2, ""),
        ("Düşürdü / Vuruldu / Kaçtı", lambda e: f"{e['wins']} / {e['losses']} / {e['escaped']}", None, False, True, 0, ""),
        ("Atış / uçuş", lambda e: fmt(e["shots_per_flight"], 2), lambda e: e["shots_per_flight"], False, False, 2, ""),
        ("Ort. atış / Rmax", lambda e: fmt(e["mean_launch_ratio"], 2), lambda e: e["mean_launch_ratio"], False, False, 2, ""),
        ("Ort. atış menzili", lambda e: fmt(e["mean_launch_range_nm"], 1, " NM"), lambda e: e["mean_launch_range_nm"], False, False, 1, " NM"),
        ("Pitbull oranı", lambda e: fmt_pct(e["pitbull_rate"]), lambda e: e["pitbull_rate"], True, True, 0, ""),
        ("Füze vuruş oranı", lambda e: fmt_pct(e["hit_rate"]), lambda e: e["hit_rate"], True, True, 0, ""),
        ("Winchester (4 füze)", lambda e: fmt_pct(e["winchester_rate"]), lambda e: e["winchester_rate"], True, False, 0, ""),
        ("Kırmızı atış / uçuş", lambda e: fmt(e["red_shots_per_flight"], 2), lambda e: e["red_shots_per_flight"], False, False, 2, ""),
        ("Kırmızı isabet oranı", lambda e: fmt_pct(e["red_hit_rate"]), lambda e: e["red_hit_rate"], True, False, 0, ""),
        ("İlk atış ort. süre", lambda e: fmt(e["avg_first_shot_s"], 0, " s"), lambda e: e["avg_first_shot_s"], False, False, 0, " s"),
        ("Mavi ort. Mach", lambda e: fmt(e["avg_mach"], 2), lambda e: e["avg_mach"], False, True, 2, ""),
        ("Mavi en düşük Mach", lambda e: fmt(e["min_mach"], 2), lambda e: e["min_mach"], False, True, 2, ""),
        ("Ortalama uçuş süresi", lambda e: fmt(e["avg_dur_s"], 0, " s"), lambda e: e["avg_dur_s"], False, False, 0, " s"),
    ]
    rows = []
    for label, text_fn, num_fn, is_pct, higher_better, digits, suffix in specs:
        tds = [f"<td class='left'><strong>{html.escape(label)}</strong></td>"]
        for e in evals:
            tds.append(f"<td>{html.escape(text_fn(e))}</td>")
        if pair:
            if num_fn is not None:
                tds.append(_delta_td(num_fn(evals[1]), num_fn(evals[0]), is_pct, higher_better, digits, suffix))
            else:
                tds.append("<td>—</td>")
        rows.append(f"<tr>{''.join(tds)}</tr>")

    return (
        f"<div class='scroll'><table><thead><tr>{head}</tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


def _reward_compare_table(evals):
    if not any(e["has_reward"] for e in evals):
        return ""
    pair = (len(evals) == 2)
    head = "<th class='left'>Ödül Kalemi (uçuş başı ort.)</th>" + "".join(
        f"<th>{html.escape(e['name'])}</th>" for e in evals
    )
    if pair:
        head += "<th>Δ (2. − 1.)</th>"
    rows = []
    for part in REWARD_PARTS:
        vals = [e["reward_means"].get(part) if e["has_reward"] else None for e in evals]
        if all(v is None or abs(v) < 1e-4 for v in vals):
            continue
        tds = [f"<td class='left'>{html.escape(part)}</td>"]
        for v in vals:
            tds.append(f"<td>{v:+.3f}</td>" if v is not None else "<td>—</td>")
        if pair:
            tds.append(_delta_td(vals[1], vals[0], is_pct=False, higher_better=True, digits=3))
        rows.append(f"<tr>{''.join(tds)}</tr>")
    # Total row
    tvals = [e["mean_reward"] if e["has_reward"] else None for e in evals]
    tds = ["<td class='left'><strong>Toplam ödül</strong></td>"]
    for v in tvals:
        tds.append(f"<td><strong>{v:+.3f}</strong></td>" if v is not None else "<td>—</td>")
    if pair:
        tds.append(_delta_td(tvals[1], tvals[0], is_pct=False, higher_better=True, digits=3))
    rows.append(f"<tr>{''.join(tds)}</tr>")
    return (
        "<h2>2. Ödül Dökümü Kıyası (Kalem Kalem)</h2>"
        f"<div class='scroll'><table><thead><tr>{head}</tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


def _head_to_head(evals):
    pair = (len(evals) == 2)
    by_idx = [{f["idx"]: f for f in e["flights"]} for e in evals]
    all_idx = sorted({idx for m in by_idx for idx in m})

    cards_html = ""
    if pair:
        both_win = only_a = only_b = both_loss = 0
        for idx in all_idx:
            fa, fb = by_idx[0].get(idx), by_idx[1].get(idx)
            if not (fa and fb):
                continue
            wa = (fa["outcome"] == "düşürdü")
            wb = (fb["outcome"] == "düşürdü")
            if wa and wb:
                both_win += 1
            elif wa and not wb:
                only_a += 1
            elif wb and not wa:
                only_b += 1
            else:
                both_loss += 1
        cards = [
            ("İkisi de kazandı", str(both_win), "ortak güçlü uçuşlar"),
            (f"Sadece 1. ({evals[0]['name'][:22]})", str(only_a), "1. modelin üstünlüğü"),
            (f"Sadece 2. ({evals[1]['name'][:22]})", str(only_b), "2. modelin üstünlüğü"),
            ("İkisi de kaybetti", str(both_loss), "ortak zor uçuşlar"),
        ]
        cards_html = "<div class='cards'>" + "".join(
            f"<div class='card'><div class='label'>{html.escape(l)}</div>"
            f"<div class='val'>{html.escape(v)}</div><div class='sub'>{html.escape(s)}</div></div>"
            for l, v, s in cards
        ) + "</div>"

    head = "<th>#</th><th>NM</th><th class='left'>Kırmızı</th>"
    for e in evals:
        head += f"<th>{html.escape(e['name'])} (Sonuç · Atış · Mach)</th>"
    if pair:
        head += "<th>Fark</th>"

    rows = []
    for idx in all_idx:
        ref = next((m[idx] for m in by_idx if idx in m), None)
        tds = [
            f"<td>{idx}</td>",
            f"<td>{ref['start_nm']:.0f}</td>",
            f"<td class='left'>{html.escape(ref['enemy'])}</td>",
        ]
        for m in by_idx:
            f = m.get(idx)
            if not f:
                tds.append("<td>—</td>")
            else:
                ms = f"M{f['mach_avg']:.2f}" if f["mach_avg"] is not None else "—"
                rs = f" · {f['reward']:+.2f}" if f["has_reward"] else ""
                tds.append(
                    f"<td>{_outcome_pill(f['outcome'])} "
                    f"<span class='meta'>{f['shots']}f · {f['dur_s']:.0f}s · {ms}{rs}</span></td>"
                )
        if pair:
            fa, fb = by_idx[0].get(idx), by_idx[1].get(idx)
            if fa and fb:
                wa = (fa["outcome"] == "düşürdü")
                wb = (fb["outcome"] == "düşürdü")
                if wb and not wa:
                    tds.append("<td class='delta-pos'>+2. kazandı</td>")
                elif wa and not wb:
                    tds.append("<td class='delta-neg'>−1. kazandı</td>")
                else:
                    tds.append("<td class='meta'>aynı</td>")
            else:
                tds.append("<td>—</td>")
        rows.append(f"<tr>{''.join(tds)}</tr>")

    return (
        cards_html
        + f"<div class='scroll'><table><thead><tr>{head}</tr></thead>"
        + f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


def write_eval_compare_html(eval_dirs, out_path=None):
    evals = [load_evaluation(d) for d in eval_dirs]
    names = [e["name"] for e in evals]

    if out_path:
        out = Path(out_path)
    else:
        slug = "_vs_".join(n[:32] for n in names)
        out = workspace_root() / "recordings" / "evaluations" / f"karsilastirma_{slug}.html"

    # Charts
    c_core = svg_grouped_bar(
        "Temel Metrikler Kıyası",
        ["Başarı", "Pitbull", "Vuruş", "Winchester"],
        [(e["name"], [e["success_rate"], e["pitbull_rate"], e["hit_rate"], e["winchester_rate"]]) for e in evals],
        y_fmt="pct",
    )

    all_docs = [d for d in DOCTRINE_ORDER if any(d in e["by_doctrine"] for e in evals)]
    all_docs += sorted({d for e in evals for d in e["by_doctrine"] if d not in DOCTRINE_ORDER})
    c_doc = svg_grouped_bar(
        "Doktrine Göre Başarı",
        all_docs,
        [(e["name"], [
            (sum(f["outcome"] == "düşürdü" for f in e["by_doctrine"][d]) / len(e["by_doctrine"][d]))
            if d in e["by_doctrine"] else None
            for d in all_docs
        ]) for e in evals],
        y_fmt="pct",
    )

    all_rngs = sorted({r for e in evals for r in e["by_range"]}, key=lambda s: fl(s.split()[0]))
    c_rng = svg_grouped_bar(
        "Başlangıç Menziline Göre Başarı",
        all_rngs,
        [(e["name"], [
            (sum(f["outcome"] == "düşürdü" for f in e["by_range"][r]) / len(e["by_range"][r]))
            if r in e["by_range"] else None
            for r in all_rngs
        ]) for e in evals],
        y_fmt="pct",
    )

    all_so = sorted({k for e in evals for k in e["shot_order"]})
    c_shot = svg_grouped_bar(
        "Atış Sırasına Göre İsabet",
        [f"{k}. füze" for k in all_so],
        [(e["name"], [
            (e["shot_order"][k][0] / max(e["shot_order"][k][1], 1)) if k in e["shot_order"] else None
            for k in all_so
        ]) for e in evals],
        y_fmt="pct",
    )

    # Top maneuvers across all evals
    top_m_names = []
    for e in evals:
        for m, _ in e["maneuver_shares"][:6]:
            if m not in top_m_names:
                top_m_names.append(m)
    top_m_names = top_m_names[:8]
    c_man = svg_grouped_bar(
        "Manevra Payları Kıyası",
        top_m_names,
        [(e["name"], [dict(e["maneuver_shares"]).get(m, 0.0) for m in top_m_names]) for e in evals],
        y_fmt="pct",
    )

    meta_lines = "".join(
        f"<p class='meta'><strong>{i + 1}. {html.escape(e['name'])}</strong>: "
        f"{html.escape(str(e['meta'].get('model_path', '—')))} "
        f"({e['n']} uçuş, başarı {fmt_pct(e['success_rate'])})</p>"
        for i, e in enumerate(evals)
    )

    doc_html = (
        f"<!doctype html><html lang='tr'><head><meta charset='utf-8'>"
        f"<title>Değerlendirme Karşılaştırması: {' vs '.join(html.escape(n) for n in names)}</title>"
        f"<style>{STYLE}</style></head><body>"
        f"<h1>Değerlendirme Karşılaştırması</h1>"
        f"{meta_lines}"
        f"<h2>1. Genel Özet Kıyas</h2>{_summary_table(evals)}"
        f"{_reward_compare_table(evals)}"
        f"<h2>3. Grafikler</h2><div class='grid'>{c_core}{c_doc}{c_rng}{c_shot}{c_man}</div>"
        f"<h2>4. Kafa Kafaya Uçuş Fark Matrisi</h2>{_head_to_head(evals)}"
        f"</body></html>"
    )
    out.write_text(doc_html, encoding="utf-8")
    return out


def main():
    parser = argparse.ArgumentParser(description="İki veya daha fazla değerlendirme klasörünü kıyaslar.")
    parser.add_argument("evals", nargs="+", help="Değerlendirme klasör adları veya yolları (en az 2)")
    parser.add_argument("--out", help="Çıktı HTML yolu")
    parser.add_argument("--no-open", action="store_true", help="Tarayıcıda otomatik açma")
    args = parser.parse_args()

    if len(args.evals) < 2:
        raise SystemExit("En az 2 değerlendirme klasörü verilmeli.")
    dirs = [resolve_eval_dir(a) for a in args.evals]
    out = write_eval_compare_html(dirs, args.out)
    print(f"Karşılaştırma HTML yazıldı: {out}")
    if not args.no_open:
        webbrowser.open(out.as_uri())


if __name__ == "__main__":
    main()
