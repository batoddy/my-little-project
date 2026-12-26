"""İki (veya daha fazla) BVR RL eğitimini aşama aşama kıyaslayan grafikli HTML rapor üreticisi.

Kullanım (Workspace-moduler içinden):
  .venv\\Scripts\\python.exe projects\\bvr-rl\\otopilot_agent\\analyse\\compare.py donus_itki_1 main_test_6_devam
  .venv\\Scripts\\python.exe projects\\bvr-rl\\otopilot_agent\\analyse\\compare.py <deney1> <deney2> [deney3 ...] [--out yol.html] [--no-open]"""

import argparse
import html
import sys
import webbrowser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analyse.common import (
    STYLE, fl, fmt, fmt_pct, load_experiment, resolve_experiment_dir, svg_grouped_bar, workspace_root,
)


def _stage_metric(exp, st_name, getter):
    st = exp["stages"].get(st_name)
    if not st:
        return None
    return getter(st)


def _best_row(st):
    rp = st["rapor"]
    if not rp["exam_rows"]:
        return None
    return next((r for r in rp["exam_rows"] if r["step"] == rp["best_timestep"]), rp["exam_rows"][-1])


def _delta_cell(v_new, v_old, is_pct=False, higher_better=True):
    if v_new is None or v_old is None:
        return "<td>—</td>"
    diff = v_new - v_old
    if abs(diff) < 1e-6:
        return "<td>0</td>"
    good = (diff > 0) if higher_better else (diff < 0)
    cls = "delta-pos" if good else "delta-neg"
    txt = f"{diff*100:+.0f} puan" if is_pct else f"{diff:+.2f}"
    return f"<td class='{cls}'>{txt}</td>"


GROUP_EDGE = " style='border-left:2px solid #9aa4b2'"


def _metric_table(stages, exps, metrics, extra=None):
    """Ölçü önce, deney sonra: her ölçünün deney sütunları yan yana durur.

    metrics: (başlık, hücre_fonksiyonu(aşama_verisi) -> html metni) listesi.
    extra: (başlık, satır_fonksiyonu(aşama_adı) -> <td>) — en sağa tek sütun."""
    names = [e["name"] for e in exps]
    head_1 = "<th class='left' rowspan='2'>Aşama</th>" + "".join(
        f"<th colspan='{len(exps)}'{GROUP_EDGE}>{html.escape(label)}</th>" for label, _ in metrics)
    head_2 = "".join(
        f"<th{GROUP_EDGE if i == 0 else ''}>{html.escape(n)}</th>"
        for _ in metrics for i, n in enumerate(names))
    if extra:
        head_1 += f"<th rowspan='2'{GROUP_EDGE}>{html.escape(extra[0])}</th>"
    rows = []
    for st in stages:
        tds = [f"<td class='left'><strong>{html.escape(st)}</strong></td>"]
        for _, cell in metrics:
            for i, e in enumerate(exps):
                d = e["stages"].get(st)
                tds.append(f"<td{GROUP_EDGE if i == 0 else ''}>{cell(d) if d else '—'}</td>")
        if extra:
            tds.append(extra[1](st))
        rows.append(f"<tr>{''.join(tds)}</tr>")
    return (f"<div class='scroll'><table><thead><tr>{head_1}</tr><tr>{head_2}</tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table></div>")


REWARD_PREFIX = "ödül: "


def _reward_parts(d):
    """En iyi modelin aşama sınavında ödül kalemlerinin uçuş başına ortalaması (degerlendirme.csv)."""
    br = _best_row(d)
    if not br:
        return {}
    rows = [r for r in d["csv"] if r.get("karar") == str(br["step"]) and r.get("sınav") == "aşama"]
    if not rows:
        return {}
    parts = {k[len(REWARD_PREFIX):]: 0.0 for k in rows[0] if k and k.startswith(REWARD_PREFIX)}
    for r in rows:
        for part in parts:
            parts[part] += fl(r.get(REWARD_PREFIX + part))
    parts = {part: total / len(rows) for part, total in parts.items()}
    parts["toplam"] = sum(fl(r.get("ödül")) for r in rows) / len(rows)
    return parts


def _reward_config_table(exps, pair_mode):
    """Deneylerin common.yaml → reward ayarlarını yan yana gösterir; farklı olan satırları vurgular."""
    names = [e["name"] for e in exps]
    keys = []
    for e in exps:
        for k in (e.get("reward_config") or {}):
            if k not in keys:
                keys.append(k)
    if not keys:
        return "<div class='meta'>common.yaml ödül ayarları bulunamadı.</div>"
    ths = "".join(f"<th>{html.escape(n)}</th>" for n in names) + ("<th>Fark (1−2)</th>" if pair_mode else "")
    trs = []
    for k in keys:
        vals = [(e.get("reward_config") or {}).get(k) for e in exps]
        is_diff = len({v for v in vals}) > 1
        row_style = " style='background:var(--warn-bg)'" if is_diff else ""
        label = f"<strong>{html.escape(k)}</strong>" if is_diff else html.escape(k)
        tds = []
        for v in vals:
            if v is None:
                tds.append("<td>—</td>")
            elif isinstance(v, (int, float)):
                tds.append(f"<td>{v:g}</td>")
            else:
                tds.append(f"<td>{html.escape(str(v))}</td>")
        if pair_mode:
            v0, v1 = vals[0], vals[1]
            if isinstance(v0, (int, float)) and isinstance(v1, (int, float)):
                diff = v0 - v1
                if abs(diff) < 1e-9:
                    tds.append("<td>0</td>")
                else:
                    tds.append(f"<td><strong>{diff:+g}</strong></td>")
            else:
                tds.append("<td>değişti</td>" if is_diff else "<td>—</td>")
        trs.append(f"<tr{row_style}><td class='left'>{label}</td>{''.join(tds)}</tr>")
    return (f"<div class='scroll'><table><thead><tr><th class='left'>Ödül ayarı (common.yaml)</th>{ths}</tr></thead>"
            f"<tbody>{''.join(trs)}</tbody></table></div>")


def _reward_tables(stages, exps, pair_mode):
    """Her aşama için bir tablo: satırlar ödül kalemleri, sütunlar deneyler yan yana."""
    names = [e["name"] for e in exps]
    blocks = []
    for st in stages:
        per_exp = [_reward_parts(e["stages"][st]) if st in e["stages"] else {} for e in exps]
        order = []
        for parts in per_exp:
            order += [part for part in parts if part not in order and part != "toplam"]
        if not order:
            continue
        ths = "".join(f"<th>{html.escape(n)}</th>" for n in names) + ("<th>Fark (1−2)</th>" if pair_mode else "")
        trs = []
        for part in order + ["toplam"]:
            vals = [parts.get(part) for parts in per_exp]
            if part != "toplam" and all(v is None or abs(v) < 5e-4 for v in vals):
                continue
            label = f"<strong>{part}</strong>" if part == "toplam" else html.escape(part)
            tds = "".join(f"<td>{'—' if v is None else f'{v:+.3f}'}</td>" for v in vals)
            if pair_mode:
                tds += _delta_cell(vals[0], vals[1])
            trs.append(f"<tr><td class='left'>{label}</td>{tds}</tr>")
        blocks.append(f"<div><h3>{html.escape(st)}</h3><div class='scroll'><table>"
                      f"<thead><tr><th class='left'>Ödül kalemi</th>{ths}</tr></thead>"
                      f"<tbody>{''.join(trs)}</tbody></table></div></div>")
    return "<div class='grid-3'>" + "".join(blocks) + "</div>"


def _last_tb(d, key):
    tb = d["tb"]
    return tb["series"][key][-1][1] if (tb and key in tb["series"]) else None


def generate_comparison(exp_dirs, out_path=None):
    exps = [load_experiment(d) for d in exp_dirs]
    # Tüm aşamaların birleşimi (sıralı)
    all_stages = sorted({st for e in exps for st in e["stages"].keys()})
    common_stages = [st for st in all_stages if sum(1 for e in exps if st in e["stages"]) >= 2]
    target_stages = common_stages if common_stages else all_stages

    names = [e["name"] for e in exps]
    pair_mode = (len(exps) == 2)

    # Üst Özet Kartları
    cards = []
    for e in exps:
        s7 = e["stages"].get("7_normal_dusman_genel")
        s8 = e["stages"].get("8_self_play")
        s7_t = fmt_pct(s7["rapor"]["test_success"]) if s7 else "—"
        s8_l = fmt_pct(s8["rapor"]["exam_rows"][-1]["success"]) if (s8 and s8["rapor"]["exam_rows"]) else "—"
        cards.append(
            f"<div class='card'><div class='label'>{html.escape(e['name'])}</div>"
            f"<div class='val'>7. Test: {s7_t}</div>"
            f"<div class='sub'>Eylem: {html.escape(e['action_set'])} · 8. Son: {s8_l} · {len(e['stages'])} aşama</div></div>"
        )

    # 1. Aşama Bazlı Başarı & Bağımsız Test Karşılaştırması
    def _test_delta(st):
        tests = [e["stages"][st]["rapor"]["test_success"] if st in e["stages"] else None for e in exps]
        return _delta_cell(tests[0], tests[1], is_pct=True, higher_better=True)

    perf_table = _metric_table(target_stages, exps, [
        ("En İyi Sınav", lambda d: fmt_pct(_best_row(d)["success"]) if _best_row(d) else "—"),
        ("Bağımsız Test", lambda d: f"<strong>{fmt_pct(d['rapor']['test_success'])}</strong>"),
        ("Ödül", lambda d: fmt(_best_row(d)["reward"], 2) if _best_row(d) else "—"),
    ], extra=("Test Farkı (1−2)", _test_delta) if pair_mode else None)

    perf_charts = "<div class='grid'>" + "".join([
        svg_grouped_bar("Aşama En İyi Sınav Başarısı (%)", target_stages,
                        [(e["name"], [_stage_metric(e, st, lambda d: _best_row(d)["success"] if _best_row(d) else None) for st in target_stages]) for e in exps],
                        y_fmt="pct"),
        svg_grouped_bar("Bağımsız Nihai Test Başarısı (%)", target_stages,
                        [(e["name"], [_stage_metric(e, st, lambda d: d["rapor"]["test_success"]) for st in target_stages]) for e in exps],
                        y_fmt="pct", note="Tohum 5000 üzerinde 24 uçuşluk genelleme testi."),
    ]) + "</div>"

    # 2. Uçuş & Davranış Karşılaştırması (İlk atış, füze sayısı, isabet %, Rmax, manevra değişimi)
    def _beh(fn):
        return lambda d: fn(d["behavior"]) if d["behavior"] else "—"

    beh_table = _metric_table(target_stages, exps, [
        ("İlk Atış", _beh(lambda bh: fmt(bh["b_first_t"], 0, " s"))),
        ("Füze/Uçuş", _beh(lambda bh: fmt(bh["b_shots_avg"], 2))),
        ("İsabet", _beh(lambda bh: fmt_pct(bh["b_hit_pct"]))),
        ("Manevra Değ.", _beh(lambda bh: fmt(bh["man_switches_avg"], 0))),
    ])

    beh_charts = "<div class='grid'>" + "".join([
        svg_grouped_bar("Mavi İlk Füze Atış Zamanı (s)", target_stages,
                        [(e["name"], [_stage_metric(e, st, lambda d: d["behavior"]["b_first_t"] if d["behavior"] else None) for st in target_stages]) for e in exps]),
        svg_grouped_bar("Mavi Uçuş Başına Füze Sayısı", target_stages,
                        [(e["name"], [_stage_metric(e, st, lambda d: d["behavior"]["b_shots_avg"] if d["behavior"] else None) for st in target_stages]) for e in exps]),
        svg_grouped_bar("Mavi Füze İsabet Oranı (%)", target_stages,
                        [(e["name"], [_stage_metric(e, st, lambda d: d["behavior"]["b_hit_pct"] if d["behavior"] else None) for st in target_stages]) for e in exps],
                        y_fmt="pct"),
        svg_grouped_bar("Manevra Değişimi (Adet / Uçuş)", target_stages,
                        [(e["name"], [_stage_metric(e, st, lambda d: d["behavior"]["man_switches_avg"] if d["behavior"] else None) for st in target_stages]) for e in exps],
                        note="Düşük olması daha sakin/kararlı uçuş anlamına gelir."),
    ]) + "</div>"

    # 3. PPO Sağlığı & Girdi Odak Karşılaştırması
    ppo_table = _metric_table(target_stages, exps, [
        ("KL (son)", lambda d: fmt(_last_tb(d, "train/approx_kl"), 4)),
        ("Exp.Var", lambda d: fmt(_last_tb(d, "train/explained_variance"), 2)),
        ("Düşman Füzesi %", lambda d: fmt_pct(d["rapor"]["importance"].get("manevra", {}).get("groups", {}).get("düşman füzeleri"))),
    ])

    reward_config_table = _reward_config_table(exps, pair_mode)
    reward_tables = _reward_tables(target_stages, exps, pair_mode)

    title_str = " vs ".join(names)
    html_doc = f"""<!DOCTYPE html>
<html lang="tr">
<head><meta charset="utf-8"><title>Karşılaştırma — {html.escape(title_str)}</title><style>{STYLE}</style></head>
<body>
<h1>Eğitim Karşılaştırması: {html.escape(title_str)}</h1>
<div class="meta">Kıyaslanan aşamalar: {', '.join(target_stages)}</div>
<div class="cards">{''.join(cards)}</div>

<h2>1. Başarı & Bağımsız Test Karşılaştırması</h2>
{perf_table}
{perf_charts}

<h2>2. Uçuş & Taktik Davranış Karşılaştırması</h2>
{beh_table}
{beh_charts}

<h2>3. PPO Eğitim Sağlığı & Tehdit Duyarlılığı</h2>
{ppo_table}

<h2>4. Ödül Ayarları (common.yaml)</h2>
<div class="meta">Koşularda kullanılan ödül ağırlıkları; deneyler arasında farklı olan satırlar vurgulanır.</div>
{reward_config_table}

<h2>5. Ödül Kalemleri (Uçuş Başına Ortalama)</h2>
<div class="meta">En iyi modelin aşama sınavında, uçuş başına ortalama. Hiçbir deneyde ödül getirmeyen kalemler gösterilmez.</div>
{reward_tables}
</body></html>"""

    if out_path is None:
        safe_name = "_vs_".join(names)[:80]
        out_dir = workspace_root() / "recordings" / "agent"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"karsilastirma_{safe_name}.html"
    else:
        out_path = Path(out_path)
    out_path.write_text(html_doc, encoding="utf-8")
    return out_path


def main():
    parser = argparse.ArgumentParser(description="İki veya daha fazla BVR RL deneyini aşama aşama kıyaslar.")
    parser.add_argument("experiments", nargs="+", help="En az 2 deney adı veya klasör yolu")
    parser.add_argument("--out", default=None, help="Çıktı HTML yolu (isteğe bağlı)")
    parser.add_argument("--no-open", action="store_true", help="Raporu tarayıcıda otomatik açma")
    args = parser.parse_args()
    if len(args.experiments) < 2:
        raise SystemExit("Kıyaslama için en az 2 deney vermelisiniz.")
    exp_dirs = [resolve_experiment_dir(x) for x in args.experiments]
    out_path = generate_comparison(exp_dirs, out_path=args.out)
    print(f"Karşılaştırma raporu oluşturuldu: {out_path}")
    if not args.no_open:
        webbrowser.open(out_path.as_uri())


if __name__ == "__main__":
    main()
