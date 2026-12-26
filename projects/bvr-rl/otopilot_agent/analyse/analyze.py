"""Tek deney derin analiz betiği: statlar, aşama aşama uçuş davranış istatistikleri,
Input→Output / Durum→Çıktı açıklanabilirliği (Seçenek B), TensorBoard, self-play ve yörüngeler.

Kullanım (Workspace-moduler içinden):
  .venv\\Scripts\\python.exe projects\\bvr-rl\\otopilot_agent\\analyse\\analyze.py donus_itki_1
  .venv\\Scripts\\python.exe projects\\bvr-rl\\otopilot_agent\\analyse\\analyze.py donus_itki_1 --flights 8 --no-open
  .venv\\Scripts\\python.exe projects\\bvr-rl\\otopilot_agent\\analyse\\analyze.py donus_itki_1 --fast   (model koşmadan ~2 sn)

Çıktı: <deney_klasörü>/derin_analiz.html"""

import argparse
import html
import re
import sys
import webbrowser
from collections import Counter, defaultdict
from pathlib import Path

# Doğrudan dosya olarak çalıştırıldığında paket importunu sağla
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analyse.common import (
    STYLE, fmt, fmt_pct, html_heatmap_table, load_experiment, resolve_experiment_dir,
    svg_flight_trajectory, svg_grouped_bar, svg_horiz_bars, svg_line_chart,
)
from analyse.explain import INPUT_GROUPS, run_explainability


def build_diagnostics(exp):
    diags = []
    stages = exp["stages"]
    s7 = stages.get("7_normal_dusman_genel")
    if s7:
        ts = s7["rapor"]["test_success"]
        if ts is not None:
            lvl = "ok" if ts >= 0.75 else ("warn" if ts >= 0.55 else "bad")
            diags.append((lvl, f"7. Aşama Bağımsız Test: {fmt_pct(ts)}",
                          f"Ödül {fmt(s7['rapor']['test_reward'], 2)} — {s7['rapor']['test_summary'].split(':', 1)[-1].strip()}"))
        bh = s7["behavior"]
        if bh:
            if bh["b_first_t"] and bh["r_first_t"] and bh["b_first_t"] > bh["r_first_t"] + 120:
                diags.append(("warn", "7. Aşamada 'Boşaltıp Vurma' (Matador) Taktiği",
                              f"Mavi ilk atışı ort. {bh['b_first_t']:.0f}s'de yapıyor (Kırmızı {bh['r_first_t']:.0f}s, {bh['r_shots_avg']:.1f} füze). NormalPilot'a karşı çok etkili ama sabırlı rakiplerde bekleme riski yaratır."))
            if bh["high_alt_losses"] > 0 and bh["total_losses"] > 0:
                diags.append(("warn", f"Yüksek İrtifa Kayıpları (32k+ ft): {bh['high_alt_losses']}/{bh['total_losses']}",
                              "Vurulan uçuşların önemli bölümü yüksek irtifada; ince havada hız/enerji koruması zayıflıyor."))
            if bh["zero_shot_losses"] > 0:
                diags.append(("warn", f"Atışsız Vurulma (7. Aşama): {bh['zero_shot_losses']}/{bh['total_losses']} kayıp",
                              "Mavi bu kayıplarda tek bir füze bile atmadan vuruldu."))

    s8 = stages.get("8_self_play")
    if s8:
        test8 = [r for r in s8["csv"] if r.get("sınav") == "test"]
        best_step = s8["rapor"]["best_timestep"]
        if test8 and best_step is not None:
            later = [r for r in test8 if re.search(r"sp_(\d+)", r.get("kırmızı", ""))
                     and int(re.search(r"sp_(\d+)", r.get("kırmızı", "")).group(1)) > best_step]
            if later:
                wins = sum(1 for r in later if r.get("sonuç") == "düşürdü")
                diags.append(("bad", f"Self-Play 'Kayan Çıta' Tuzağı (best_model @{best_step})",
                              f"Eski best_model ({best_step}), bağımsız testte kendisinden sonraki havuz modellerine karşı {wins}/{len(later)} yaptı. Sonraki havuz/final modelleri daha güçlü."))
        bh8_last = s8.get("behavior_last") or s8["behavior"]
        if bh8_last and bh8_last["no_fire_outcomes"] > 0:
            diags.append(("warn", f"Self-Play 'Meksika Açmazı': {bh8_last['no_fire_outcomes']} uçuşta atış yok",
                          "İki sabırlı model uzak menzilde 600s boyunca ateş etmeden birbirinden kaçıyor."))
        if s7 and s8["rapor"]["exam_rows"] and s7["rapor"]["exam_rows"]:
            s7_best = max(r["success"] for r in s7["rapor"]["exam_rows"])
            s8_tgt = s8["rapor"]["exam_rows"][-1]["target_success"]
            if s7_best - s8_tgt >= 0.12:
                diags.append(("warn", f"NormalPilot Hedefinde Hafif Unutma: {fmt_pct(s7_best)} → {fmt_pct(s8_tgt)}",
                              "Self-play sırasında kural tabanlı çapa başarısı hafif düşmüş; çapa payı %30 → %40 düşünülebilir."))

    kl_bad, ev_ok = [], []
    for st, d in stages.items():
        tb = d["tb"]
        if not tb:
            continue
        kls = [v for _, v in tb["series"].get("train/approx_kl", [])]
        evs = [v for _, v in tb["series"].get("train/explained_variance", [])]
        if kls and max(kls) > 0.04:
            kl_bad.append(f"{st} ({max(kls):.3f})")
        if evs and evs[-1] >= 0.75:
            ev_ok.append(f"{st} ({evs[-1]:.2f})")
    if kl_bad:
        diags.append(("bad", "Yüksek PPO KL Sıçraması", f"Güncelleme adımları fazla sert: {', '.join(kl_bad)}"))
    else:
        diags.append(("ok", "PPO Eğitim Dinamiği Sağlıklı",
                      f"Tüm aşamalarda approx_kl ideal bantta. Yüksek explained_variance: {', '.join(ev_ok) or '—'}."))

    for st in ("7_normal_dusman_genel", "8_self_play"):
        d = stages.get(st)
        if d and d["behavior"] and d["behavior"]["man_switches_avg"] and d["behavior"]["man_switches_avg"] > 55:
            diags.append(("warn", f"Manevra Titremesi ({st}): ~{d['behavior']['man_switches_avg']:.0f} değişim/uçuş",
                          f"Uçuş başı yaklaşık {-d['behavior']['man_switches_avg']*0.005:.2f} ödül manevra değişimine gidiyor."))
    return diags


def generate_report(exp_dir, run_explain=True, explain_flights=8):
    exp = load_experiment(exp_dir)
    stages = exp["stages"]
    diags = build_diagnostics(exp)

    # 1. Üst Kartlar & Teşhis
    s7 = stages.get("7_normal_dusman_genel")
    s8 = stages.get("8_self_play")
    s7_test = fmt_pct(s7["rapor"]["test_success"]) if s7 else "—"
    s7_sub = f"Ödül {fmt(s7['rapor']['test_reward'], 2)}" if s7 else ""
    s8_last = fmt_pct(s8["rapor"]["exam_rows"][-1]["success"]) if (s8 and s8["rapor"]["exam_rows"]) else "—"
    s8_tgt = fmt_pct(s8["rapor"]["exam_rows"][-1]["target_success"]) if (s8 and s8["rapor"]["exam_rows"]) else "—"

    cards_html = f"""
    <div class="cards">
      <div class="card"><div class="label">Aşama / Eylem Biçimi</div><div class="val">{len(stages)} / {html.escape(exp['action_set'])}</div><div class="sub">Süre: {html.escape(exp['total_dur'] or '—')}</div></div>
      <div class="card"><div class="label">7. Aşama Bağımsız Test</div><div class="val">{s7_test}</div><div class="sub">{html.escape(s7_sub)} (NormalPilot, tohum 5000)</div></div>
      <div class="card"><div class="label">8. Aşama Son Sınav</div><div class="val">{s8_last}</div><div class="sub">Hedef (NormalPilot): {s8_tgt}</div></div>
      <div class="card"><div class="label">Teşhis Özeti</div><div class="val">{sum(1 for l,_,_ in diags if l=='bad')} kritik · {sum(1 for l,_,_ in diags if l=='warn')} uyarı</div><div class="sub">{sum(1 for l,_,_ in diags if l=='ok')} sağlıklı kontrol</div></div>
    </div>"""
    diag_html = "".join(f"<div class='diag {lvl}'><strong>{html.escape(t)}</strong>{html.escape(msg)}</div>" for lvl, t, msg in diags)

    # 2. Aşama Özeti Tablosu
    sec2_rows = []
    for st, d in stages.items():
        rp = d["rapor"]
        best_r = next((r for r in rp["exam_rows"] if r["step"] == rp["best_timestep"]), rp["exam_rows"][-1] if rp["exam_rows"] else None)
        last_r = rp["exam_rows"][-1] if rp["exam_rows"] else None
        dur_txt = rp["duration_line"].split("bitti:", 1)[-1].split("(")[0].strip() if "bitti:" in rp["duration_line"] else "—"
        sec2_rows.append(
            f"<tr><td class='left'><strong>{html.escape(st)}</strong></td>"
            f"<td>{rp['best_timestep'] if rp['best_timestep'] is not None else '—'}</td>"
            f"<td>{fmt_pct(best_r['success']) if best_r else '—'}</td>"
            f"<td>{fmt(best_r['reward'], 2) if best_r else '—'}</td>"
            f"<td>{fmt_pct(best_r['target_success']) if best_r else '—'}</td>"
            f"<td>{fmt_pct(last_r['success']) if last_r else '—'}</td>"
            f"<td><strong>{fmt_pct(rp['test_success'])}</strong></td>"
            f"<td>{fmt(rp['test_reward'], 2)}</td>"
            f"<td>{html.escape(dur_txt)}</td></tr>"
        )

    # 3. Aşama Aşama Uçuş & Davranış İstatistikleri (2 sade tablo + 4 grafik)
    fire_rows, energy_rows, cat_names = [], [], []
    b_ft, r_ft, b_sh, r_sh, b_rng, r_rng, b_hit, r_hit = [], [], [], [], [], [], [], []
    for st, d in stages.items():
        items_to_show = [(st, d["behavior"], True)]
        if st == "8_self_play" and d["behavior_last"]:
            items_to_show.append((f"{st} (SON)", d["behavior_last"], False))
        for lbl, bh, add_chart in items_to_show:
            if not bh:
                continue
            if add_chart:
                cat_names.append(st)
                b_ft.append(bh["b_first_t"]); r_ft.append(bh["r_first_t"])
                b_sh.append(bh["b_shots_avg"]); r_sh.append(bh["r_shots_avg"])
                b_rng.append(bh["b_first_rng"]); r_rng.append(bh["r_first_rng"])
                b_hit.append(bh["b_hit_pct"]); r_hit.append(bh["r_hit_pct"])
            fire_rows.append(
                f"<tr><td class='left'><strong>{html.escape(lbl)}</strong> <span class='meta'>@{bh['step']}</span></td>"
                f"<td>{fmt(bh['b_first_t'], 0, ' s')}</td><td>{fmt(bh['r_first_t'], 0, ' s')}</td>"
                f"<td>{fmt_pct(bh['b_first_pct'])} / {fmt_pct(bh['r_first_pct'])}</td>"
                f"<td>{fmt(bh['b_shots_avg'], 2)} ({bh['b_shots_total']})</td>"
                f"<td>{fmt(bh['r_shots_avg'], 2)} ({bh['r_shots_total']})</td>"
                f"<td>{fmt(bh['b_first_rng'], 1, ' NM')} ({fmt(bh['b_rmax_avg'], 2)})</td>"
                f"<td>{fmt_pct(bh['b_hit_pct'])} / {fmt_pct(bh['r_hit_pct'])}</td></tr>"
            )
            energy_rows.append(
                f"<tr><td class='left'><strong>{html.escape(lbl)}</strong></td>"
                f"<td>{fmt(bh['dur_avg'], 0, ' s')}</td>"
                f"<td>{fmt(bh['b_spd_avg'], 0, ' kt')} ({fmt(bh['b_spd_min'], 0)})</td>"
                f"<td>{fmt(bh['b_g_avg'], 2, ' g')}</td>"
                f"<td>{fmt(bh['min_rng_avg'], 1, ' NM')}</td>"
                f"<td>{fmt(bh['man_switches_avg'], 0)}</td>"
                f"<td>{bh['zero_shot_losses']}/{bh['total_losses']}</td>"
                f"<td>{bh['no_fire_outcomes']}</td></tr>"
            )

    beh_charts = "<div class='grid'>" + "".join([
        svg_grouped_bar("İlk Füze Atış Zamanı (s) — Mavi vs Kırmızı", cat_names,
                        [("Mavi ilk atış", b_ft), ("Kırmızı ilk atış", r_ft)],
                        note="Mavi çok geç atıyorsa önce rakibin füzelerini boşalttırıyor demektir."),
        svg_grouped_bar("Uçuş Başına Füze Sayısı — Mavi vs Kırmızı", cat_names,
                        [("Mavi füze/uçuş", b_sh), ("Kırmızı füze/uçuş", r_sh)],
                        note="Ekonomik füze kullanımı vs erken füze harcaması."),
        svg_grouped_bar("İlk Atış Mesafesi (NM) — Mavi vs Kırmızı", cat_names,
                        [("Mavi ilk atış (NM)", b_rng), ("Kırmızı ilk atış (NM)", r_rng)],
                        note="Düşük mesafe = NEZ içi yüksek olasılıklı atış."),
        svg_grouped_bar("Füze İsabet Oranı (%) — Mavi vs Kırmızı", cat_names,
                        [("Mavi isabet %", b_hit), ("Kırmızı isabet %", r_hit)], y_fmt="pct",
                        note="Atılan füzelerin hedefi vurma oranı."),
    ]) + "</div>"

    # 4. Karar Açıklanabilirliği (Seçenek B: Input→Output & Durum→Çıktı + Aşama Aşama Girdi Önemi)
    explain_html_parts = []
    if run_explain:
        print(f"Model açıklanabilirliği hesaplanıyor ({explain_flights} uçuş)...", flush=True)
        hm_rows, state_rows, ex_meta = run_explainability(exp, n_flights=explain_flights)
        if hm_rows:
            explain_html_parts.append(
                f"<div class='note'>Model: <strong>{html.escape(ex_meta['stage'])} / {html.escape(ex_meta['model_name'])}</strong> "
                f"({ex_meta['n_flights']} uçuş, {ex_meta['total_decisions']} karar adımı üzerinde gerçek gradyan × girdi analizi).</div>"
            )
            explain_html_parts.append(
                html_heatmap_table(
                    "Eylem Bazlı Input → Output Duyarlılığı (|gradyan × girdi|)",
                    list(INPUT_GROUPS), hm_rows,
                    note="Her satır bir çıktıyı (en sık 8 eylem + ateş), sütunlar bu çıktıyı verirken hangi girdi grubuna yüzde kaç baktığını gösterir.",
                    extra_col_title="En Etkili 3 Girdi",
                )
            )
            if state_rows:
                st_trs = []
                for sr in state_rows:
                    st_trs.append(
                        f"<tr><td class='left'><strong>{html.escape(sr['group'])}</strong></td>"
                        f"<td class='left'>{html.escape(sr['state'])}</td>"
                        f"<td class='left'>{html.escape(sr['top_actions'])}</td>"
                        f"<td>{fmt_pct(sr['fire_prob'], 1)}</td>"
                        f"<td>{sr['count']}</td></tr>"
                    )
                explain_html_parts.append(
                    f"<div class='box' style='margin-top:16px'><h3>Durum → Çıktı Davranış Haritası</h3>"
                    f"<div class='note'>Ajanın farklı taktik durumlarda en çok seçtiği 3 çıktı ve tetik açıkken ortalama ateş olasılığı P(at):</div>"
                    f"<div class='scroll'><table><thead><tr>"
                    f"<th class='left'>Durum Grubu</th><th class='left'>Koşul</th><th class='left'>En Çok Seçilen 3 Çıktı</th>"
                    f"<th>Ort. P(at)</th><th>Karar</th></tr></thead><tbody>{''.join(st_trs)}</tbody></table></div></div>"
                )
        else:
            explain_html_parts.append(f"<div class='diag warn'><strong>Model Açıklanabilirliği Atlandı</strong>{html.escape(str(ex_meta))}</div>")
    else:
        explain_html_parts.append("<div class='note'>--fast seçildiği için canlı model açıklanabilirliği atlandı (sadece kayıtlı aşama girdi önemi gösteriliyor).</div>")

    # Aşama aşama girdi önemi (rapor.txt'den)
    imp_rows = []
    for st, d in stages.items():
        imp = d["rapor"]["importance"]
        if not imp:
            continue
        m_g = imp.get("manevra", {}).get("groups", {})
        f_g = imp.get("ateş", {}).get("groups", {})
        m_top = ", ".join(f"{k} %{v*100:.0f}" for k, v in imp.get("manevra", {}).get("top", [])[:3])
        f_top = ", ".join(f"{k} %{v*100:.0f}" for k, v in imp.get("ateş", {}).get("top", [])[:3])
        imp_rows.append(
            f"<tr><td class='left'><strong>{html.escape(st)}</strong></td>"
            f"<td>{fmt_pct(m_g.get('düşman uçak'))}</td><td>{fmt_pct(m_g.get('düşman füzeleri'))}</td>"
            f"<td>{fmt_pct(m_g.get('kendi füzelerim'))}</td><td class='left' style='font-size:12px'>{html.escape(m_top)}</td>"
            f"<td class='left' style='font-size:12px'>{html.escape(f_top)}</td></tr>"
        )
    if imp_rows:
        explain_html_parts.append(
            f"<details style='margin-top:14px'><summary>Aşama Aşama Girdi Önemi Evrimi (rapor.txt kayıtlarından)</summary>"
            f"<div class='scroll'><table><thead><tr>"
            f"<th class='left'>Aşama</th><th>Manevra: Düşman Uçak</th><th>Manevra: Düşman Füzesi</th><th>Manevra: Kendi Füzem</th>"
            f"<th class='left'>Manevra En Etkili 3</th><th class='left'>Ateş En Etkili 3</th></tr></thead>"
            f"<tbody>{''.join(imp_rows)}</tbody></table></div></details>"
        )

    # 5. TensorBoard PPO Sağlığı & Eylem Kullanımı (7 ve 8 açık, diğerleri kapalı)
    tb_blocks = []
    for st, d in stages.items():
        tb = d["tb"]
        if not tb:
            continue
        ser = tb["series"]
        c_kl = svg_line_chart("approx_kl & clip_fraction/10",
                              [("approx_kl", ser.get("train/approx_kl", [])),
                               ("clip/10", [(x, y/10.0) for x, y in ser.get("train/clip_fraction", [])])],
                              y_min=0, ref_lines=[(0.03, "KL sınır (0.03)")], w=400, h=175)
        c_ev = svg_line_chart("explained_variance",
                              [("explained_var", ser.get("train/explained_variance", []))],
                              y_min=0, y_max=1.0, ref_lines=[(0.75, "iyi (0.75)")], w=400, h=175)
        c_rw = svg_line_chart("ep_rew_mean & entropy",
                              [("ep_rew_mean", ser.get("rollout/ep_rew_mean", [])),
                               ("entropy_loss", ser.get("train/entropy_loss", []))], w=400, h=175)
        c_act = svg_horiz_bars("Son Rollout Eylem Dağılımı", tb["actions_end"],
                               note="Kırmızı barlar <%1 kullanılan (ölü) eylemlerdir.", w=460)
        open_attr = " open" if st in ("7_normal_dusman_genel", "8_self_play") else ""
        tb_blocks.append(f"<details{open_attr}><summary>{html.escape(st)} — PPO Sağlığı & Eylemler</summary>"
                         f"<div class='grid-3'>{c_kl}{c_ev}{c_rw}</div><div class='grid'>{c_act}</div></details>")

    # 6. Self-Play Havuz Kırılımı
    sp_html = ""
    if s8:
        rows8 = s8["csv"]
        steps8 = sorted({int(r["karar"]) for r in rows8 if r.get("sınav") == "aşama"})
        sp_pts, ch_pts = [], []
        for stp in steps8:
            sub = [r for r in rows8 if r["karar"] == str(stp) and r["sınav"] == "aşama"]
            sp = [r for r in sub if "self-play" in r.get("kırmızı", "")]
            ch = [r for r in sub if "self-play" not in r.get("kırmızı", "")]
            if sp:
                sp_pts.append((stp, sum(1 for r in sp if r["sonuç"] == "düşürdü") / len(sp)))
            if ch:
                ch_pts.append((stp, sum(1 for r in ch if r["sonuç"] == "düşürdü") / len(ch)))
        sp_chart = svg_line_chart("Self-Play Havuzu vs Çapa (NormalPilot) Başarısı",
                                  [("Self-Play havuzu", sp_pts), ("Çapa (NormalPilot)", ch_pts)],
                                  y_min=0, y_max=1.0, y_fmt="pct", ref_lines=[(0.60, "havuz eşiği (%60)")])
        test8 = [r for r in rows8 if r.get("sınav") == "test"]
        opp_oc = defaultdict(Counter)
        for r in test8:
            opp_oc[r.get("kırmızı", "?")][r.get("sonuç", "?")] += 1
        opp_rows = [
            f"<tr><td class='left'>{html.escape(k)}</td><td>{c.get('düşürdü',0)}/{sum(c.values())}</td>"
            f"<td>{fmt_pct(c.get('düşürdü',0)/sum(c.values()))}</td><td>{c.get('vuruldu',0)}</td></tr>"
            for k, c in sorted(opp_oc.items())
        ]
        sp_table = (
            f"<div class='box'><h3>Bağımsız Test Rakip Kırılımı (@{s8['rapor']['best_timestep']})</h3>"
            f"<div class='scroll'><table><thead><tr><th class='left'>Rakip</th><th>Galibiyet</th><th>Oran</th><th>Vuruldu</th></tr></thead>"
            f"<tbody>{''.join(opp_rows)}</tbody></table></div></div>"
        )
        sp_html = f"<h2 id='selfplay'>6. Self-Play Havuz & Rakip Kırılımı</h2><div class='grid'>{sp_chart}{sp_table}</div>"

    # 7. Kritik Uçuş Yörüngeleri (açılır blokta, boğmaması için)
    traj_cards = []
    for st in ("7_normal_dusman_genel", "8_self_play"):
        d = stages.get(st)
        if not d:
            continue
        bh = d.get("behavior_last") if (st == "8_self_play" and d.get("behavior_last")) else d["behavior"]
        if not bh:
            continue
        fls = bh["flights"]
        picked = ([f for f in fls if f["outcome"] == "vuruldu"][:2]
                  + [f for f in fls if f["outcome"] in ("atış yok", "kaçtı")][:1]
                  + [f for f in fls if f["outcome"] == "düşürdü"][:1])
        for fl_item in picked:
            traj_cards.append(svg_flight_trajectory(fl_item, f"{st} @{bh['step']}"))

    html_doc = f"""<!DOCTYPE html>
<html lang="tr">
<head><meta charset="utf-8"><title>Derin Analiz — {html.escape(exp['name'])}</title><style>{STYLE}</style></head>
<body>
<h1>Derin Deney Analizi: {html.escape(exp['name'])}</h1>
<div class="meta">{html.escape(str(exp['dir']))}</div>
<div class="nav">
  <a href="#diag">1. Teşhis</a>
  <a href="#stages">2. Aşama Özeti</a>
  <a href="#behavior">3. Uçuş & Davranış</a>
  <a href="#explain">4. Input → Output</a>
  <a href="#tb">5. TensorBoard</a>
  {'<a href="#selfplay">6. Self-Play</a>' if sp_html else ''}
  <a href="#trajs">7. Yörüngeler</a>
</div>
{cards_html}

<h2 id="diag">1. Otomatik Teşhis</h2>
<div class="diag-list">{diag_html}</div>

<h2 id="stages">2. Aşama Bazlı Genel Özet</h2>
<div class="scroll"><table>
  <thead><tr><th class="left">Aşama</th><th>En İyi Karar</th><th>En İyi Sınav</th><th>Ödül</th><th>Hedef</th><th>Son Sınav</th><th>Bağımsız Test</th><th>Test Ödül</th><th>Süre</th></tr></thead>
  <tbody>{''.join(sec2_rows)}</tbody>
</table></div>

<h2 id="behavior">3. Aşama Aşama Uçuş & Davranış İstatistikleri</h2>
<div class="note">İlk tablo atış ve füze ekonomisini, ikinci tablo uçuş enerjisi ve risk metriklerini özetler.</div>
<h3>Atış & Füze Davranışı</h3>
<div class="scroll"><table>
  <thead><tr><th class="left">Aşama @ Karar</th><th>Mavi İlk Atış</th><th>Kırmızı İlk Atış</th><th>Önce Atan (M/K)</th><th>Mavi Füze (Top)</th><th>Kırmızı Füze (Top)</th><th>Mavi İlk Menzil (Rmax)</th><th>İsabet (M/K)</th></tr></thead>
  <tbody>{''.join(fire_rows)}</tbody>
</table></div>
<h3>Uçuş Enerjisi & Riskler</h3>
<div class="scroll"><table>
  <thead><tr><th class="left">Aşama</th><th>Ort. Süre</th><th>Mavi Hız (Min)</th><th>Ort. G</th><th>Min Menzil</th><th>Manevra Değ.</th><th>Atışsız Kayıp</th><th>Atış Yok</th></tr></thead>
  <tbody>{''.join(energy_rows)}</tbody>
</table></div>
{beh_charts}

<h2 id="explain">4. Karar Açıklanabilirliği (Hangi Input → Hangi Output)</h2>
{''.join(explain_html_parts)}

<h2 id="tb">5. TensorBoard PPO Sağlığı & Eylem Kullanımı</h2>
{''.join(tb_blocks) if tb_blocks else '<p class="note">TensorBoard verisi bulunamadı.</p>'}

{sp_html}

<h2 id="trajs">7. Kritik Uçuş Yörüngeleri</h2>
<details open><summary>Seçilmiş Kayıp, Açmaz ve Örnek Galibiyet Uçuşları ({len(traj_cards)} uçuş)</summary>
<div class="grid">{''.join(traj_cards)}</div></details>
</body></html>"""

    out_path = exp_dir / "derin_analiz.html"
    out_path.write_text(html_doc, encoding="utf-8")
    return out_path


def main():
    parser = argparse.ArgumentParser(description="Tek BVR RL deneyi için derin grafikli HTML analiz raporu üretir.")
    parser.add_argument("experiment", help="Deney adı (ör. donus_itki_1) ya da klasör yolu")
    parser.add_argument("--flights", type=int, default=8, help="Input→Output açıklanabilirlik uçuş sayısı (varsayılan: 8)")
    parser.add_argument("--fast", action="store_true", help="Canlı model açıklanabilirliğini atla (~2 sn)")
    parser.add_argument("--no-open", action="store_true", help="Raporu tarayıcıda otomatik açma")
    args = parser.parse_args()
    exp_dir = resolve_experiment_dir(args.experiment)
    out_path = generate_report(exp_dir, run_explain=not args.fast, explain_flights=args.flights)
    print(f"Derin analiz raporu oluşturuldu: {out_path}")
    if not args.no_open:
        webbrowser.open(out_path.as_uri())


if __name__ == "__main__":
    main()
