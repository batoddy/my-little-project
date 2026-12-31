r"""ajan_v5 3 Sekmeli Interaktif Uzman Analiz Raporu (SVG + saf JS, sifir dis bagimlilik, acik/koyu tema).

Sekmeler:
  1. Savas & Basari                  : 60 C++ / 30 IOSM-Orta, Dort Soru, Isi Haritasi, McNemar, PFSP, Elo, Ucuslar
  2. Karar Dinamikleri (Beyin)       : 4 kafa girdi onemi, ates ozguveni & menzil profili, tehdit refleksi, manevra/itki
  3. Egitim Sagligi & Ag Rontgeni    : KL bagi, BC'den farklilasma, PPO loss/clip/EV, 3 kafa entropi, V(s) kalibrasyonu, noron sagligi

Kullanim (workspace-sade klasorunden):
  .\.venv\Scripts\python.exe projects\bvr-rl\otopilot_agent\v5\report_v5.py `
      --run-dir ajanlar\ajan_v5\v5.3
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from otopilot_agent.v5.report_charts import (
    OUTCOME_LABELS,
    REFRESH_SECONDS,
    REWARD_PART_LABELS,
    SCRIPT,
    STYLE,
    _esc,
    _fmt_step_long,
    _fmt_step_short,
    _format_pfsp_tag,
    _step_from_karne_name,
    _svg_line_chart,
    _svg_stacked_bar_chart,
    _svg_switchable_result_chart,
    _wilson_pct,
)
from otopilot_agent.v5.report_sections import (
    _build_expert_commentary,
    _build_four_questions,
    _build_heat_table_switcher,
    _build_paired_comparison,
    _build_tab2_brain,
    _build_tab3_health,
)

def _load_run_data(run_dir: Path, bc_karne_path: Path | None = None) -> dict:
    history: list[dict] = []
    jsonl_path = run_dir / "egitim_gunlugu.jsonl"
    if jsonl_path.is_file():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if history and row.get("steps", 0) <= history[-1].get("steps", 0):
                history = [row]
            else:
                history.append(row)

    mini_evals: list[dict] = []
    mini_path = run_dir / "mini_sinavlar.jsonl"
    if mini_path.is_file():
        for line in mini_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if mini_evals and row.get("steps", 0) <= mini_evals[-1].get("steps", 0):
                mini_evals = [row]
            else:
                mini_evals.append(row)

    exams: list[tuple[int, str, str, dict]] = []
    if bc_karne_path is None:
        for models_dir in (run_dir.parent / "models", run_dir.parent.parent / "models"):
            for cand in (models_dir / "bc_baslangic_karne.json", models_dir / "karne_bc_init" / "karne.json"):
                if cand.is_file():
                    bc_karne_path = cand
                    break
            if bc_karne_path is not None:
                break
    if bc_karne_path and bc_karne_path.is_file():
        exams.append((0, "BC Başlangıç", "BC Başlangıç (0 adım)", json.loads(bc_karne_path.read_text(encoding="utf-8"))))

    ckpt_dir = run_dir / "checkpoints"
    if ckpt_dir.is_dir():
        for p in sorted(ckpt_dir.glob("*.karne.json"), key=_step_from_karne_name):
            step = _step_from_karne_name(p)
            exams.append((step, _fmt_step_short(step), _fmt_step_long(step), json.loads(p.read_text(encoding="utf-8"))))

    for final_cand in (run_dir / "final_karne.json", run_dir / "karne_ajan_v5_final" / "karne.json"):
        if final_cand.is_file():
            max_step = max([e[0] for e in exams] + [history[-1]["steps"] if history else 0])
            exams.append((max_step + 1, "Final", "Final Model", json.loads(final_cand.read_text(encoding="utf-8"))))
            break

    pfsp: dict[str, float] = {}
    pfsp_path = run_dir / "pfsp_stats.json"
    if pfsp_path.is_file():
        try:
            pfsp = json.loads(pfsp_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass

    elo_data = None
    for cand in (run_dir / "elo_sonuclar.json", run_dir.parent / "eval" / "elo_league" / "elo_sonuclar.json", run_dir.parent.parent / "eval" / "elo_league" / "elo_sonuclar.json"):
        if cand.is_file():
            try:
                elo_data = json.loads(cand.read_text(encoding="utf-8"))
                break
            except json.JSONDecodeError:
                pass

    return {"history": history, "mini_evals": mini_evals, "exams": exams, "pfsp": pfsp, "elo": elo_data}


def _collect_xray_series(exams: list[tuple[int, str, str, dict]], mini_evals: list[dict]) -> list[tuple[int, str, dict]]:
    """Tam sinav + 50k mini-sinav rontgen noktalarini adim sirasina gore birlestirir."""
    by_step: dict[int, tuple[str, dict]] = {}
    for m in mini_evals:
        if m.get("xray"):
            st = int(m["steps"])
            by_step[st] = (_fmt_step_short(st), m["xray"])
    for step, short_l, _, d in exams:
        if d.get("xray"):
            by_step[step] = (short_l, d["xray"])
    return [(st, lbl, xr) for st, (lbl, xr) in sorted(by_step.items())]



def generate_v5_report(
    run_dir: Path,
    *,
    out_path: Path | None = None,
    bc_karne_path: Path | None = None,
    title: str | None = None,
) -> Path:
    run_dir = Path(run_dir)
    out = Path(out_path) if out_path else (run_dir / "rapor.html")
    data = _load_run_data(run_dir, bc_karne_path=bc_karne_path)
    history = data["history"]
    mini_evals = data["mini_evals"]
    exams = data["exams"]
    pfsp = data["pfsp"]
    elo_data = data["elo"]
    xray_pts = _collect_xray_series(exams, mini_evals)

    run_title = title or f"ajan_v5 ({run_dir.name}) — Uzman Eğitim ve Sınav Analiz Paneli"
    latest_step = history[-1]["steps"] if history else (exams[-1][0] if exams else 0)
    total_eps = history[-1]["episodes"] if history else 0

    expert_html = _build_expert_commentary(exams, xray_pts, pfsp)

    # ================= SEKME 1: SAVAS & BASARI =================
    kpis = [("Toplam Eğitim Adımı", f"{latest_step:,}", f"{total_eps:,} bölüm · {len(exams)} tam sınav · {len(mini_evals)} mini sınav", "")]
    if exams:
        bc_row = next((d for s, _, _, d in exams if s == 0), None)
        best_cpp = max(exams, key=lambda e: e[3]["cpp_60"]["total"]["avg_reward"])
        best_win = max(exams, key=lambda e: e[3]["cpp_60"]["total"]["win_pct"])
        _, lat_short, lat_long, lat_d = exams[-1]
        lc = lat_d["cpp_60"]["total"]
        li = lat_d.get("iosm_30", {}).get("total")
        cls_win = "good" if lc["win_pct"] >= 35 else ("warn" if lc["win_pct"] >= 15 else "bad")
        cls_loss = "good" if lc["loss_pct"] <= 15 else ("warn" if lc["loss_pct"] <= 35 else "bad")
        kpis.append((f"Son C++ Düşürme ({lat_short})", f"%{lc['win_pct']:.1f}", f"Hayatta: %{lc['survive_pct']:.1f} · Berabere: %{lc['draw_pct']:.1f}", cls_win))
        kpis.append((f"Son C++ Vurulma ({lat_short})", f"%{lc['loss_pct']:.1f}", f"Takas: %{lc['trade_pct']:.1f} · Ort. Ödül: {lc['avg_reward']:+.2f}", cls_loss))
        kpis.append((f"En İyi Ort. Ödül ({best_cpp[1]})", f"{best_cpp[3]['cpp_60']['total']['avg_reward']:+.2f}",
                     f"Düşürme %{best_cpp[3]['cpp_60']['total']['win_pct']:.1f} · Vurulma %{best_cpp[3]['cpp_60']['total']['loss_pct']:.1f}", ""))
        kpis.append((f"En Yüksek Düşürme ({best_win[1]})", f"%{best_win[3]['cpp_60']['total']['win_pct']:.1f}",
                     f"Vurulma %{best_win[3]['cpp_60']['total']['loss_pct']:.1f} · Atış: {best_win[3]['cpp_60']['total']['avg_shots']:.2f}", ""))
        if li:
            kpis.append((f"Son IOSM-Orta ({lat_short})", f"%{li['win_pct']:.1f}", f"Vurulma %{li['loss_pct']:.1f} · Ödül: {li['avg_reward']:+.2f}", ""))
        if bc_row:
            bc_c = bc_row["cpp_60"]["total"]
            kpis.append(("BC Başlangıç Referansı", f"{bc_c['avg_reward']:+.2f}", f"Düşürme %{bc_c['win_pct']:.1f} · Vurulma %{bc_c['loss_pct']:.1f}", ""))

    kpi_html = '<div class="kpi-grid">' + "".join(
        f'<div class="kpi"><div class="label">{_esc(lbl)}</div><div class="val {cls}">{_esc(val)}</div><div class="sub">{_esc(sub)}</div></div>'
        for lbl, val, sub, cls in kpis
    ) + "</div>"

    four_q_html = _build_four_questions(exams, elo_data)

    glossary_html = """
<details>
  <summary>Bu Rapor Nasıl Okunur? (Metrik Sözlüğü &amp; İnteraktif İpuçları)</summary>
  <ul class="glossary">
    <li><b>Grafik Etkileşimi:</b> Herhangi bir çizginin, sütunun veya lejantın <b>üzerine gelince</b> o seri parlar, diğerleri silikleşir ve anlık değer kutusu açılır. Lejanta <b>tıklayarak</b> seriyi gizleyip açabilirsin.</li>
    <li><b>3 Sekme:</b> <b>1. Savaş &amp; Başarı</b> (maç sonuçları, ısı haritası, rakipler), <b>2. Karar Dinamikleri</b> (ajan neye bakıyor, ateş özgüveni, tehdit refleksi), <b>3. Eğitim Sağlığı</b> (KL, BC farklılaşması, PPO loss, V(s) ve nöron sağlığı).</li>
    <li><b>Self-Play (<code>sp</code>):</b> Kalite kapısını geçen geçmiş kopyaların havuzu. <b>BC-IOSM:</b> 6 C++ pilotunun acemi/orta/usta sinir ağı kopyaları.</li>
  </ul>
</details>
"""

    exam_charts = []
    if exams:
        ex_steps = [e[0] for e in exams]
        ex_labels = [e[1] for e in exams]
        cpp_tots = [e[3]["cpp_60"]["total"] for e in exams]
        iosm_tots = [e[3].get("iosm_30", {}).get("total") for e in exams]
        bc_ref_rew = cpp_tots[0]["avg_reward"] if exams[0][0] == 0 else None

        exam_charts.append(_svg_switchable_result_chart(
            "Ana Sınav (60 Gerçek C++) — Maç Sonuç Dağılımı (%)",
            "cpp_60", exams, include_trade=True,
            note="Sağ üstten tüm rakipleri veya tek bir C++ pilotunu seçebilirsin.",
        ))
        if any(iosm_tots):
            exam_charts.append(_svg_switchable_result_chart(
                "İlerleme Nabzı (30 IOSM-Orta Maçı) — Sonuç Dağılımı (%)",
                "iosm_30", exams, include_trade=False,
                note="Sağ üstten tüm IOSM rakiplerini veya tek bir rakibi seçebilirsin.",
            ))
        exam_charts.append(_svg_line_chart(
            "Ortalama Maç Ödülü (60 C++ vs 30 IOSM-Orta)",
            ex_steps,
            [
                ("60 C++ Ort. Ödül", [t["avg_reward"] for t in cpp_tots]),
                ("30 IOSM-Orta Ort. Ödül", [t["avg_reward"] if t else None for t in iosm_tots]),
            ],
            x_labels=ex_labels,
            refs=[(bc_ref_rew, f"BC Başlangıç ({bc_ref_rew:+.2f})", "var(--s1)")] if bc_ref_rew is not None else None,
            note="Maç başına toplam ortalama ödül (yukarı daha iyi).",
        ))
        exam_charts.append(_svg_line_chart(
            "Füze Harcaması ve Ortalama Uçuş Süresi (60 C++)",
            ex_steps,
            [
                ("Ortalama Atış (füze / maç)", [t["avg_shots"] for t in cpp_tots]),
                ("Ortalama Uçuş Süresi (dakika)", [t["avg_time_s"] / 60.0 for t in cpp_tots]),
            ],
            ymin=0, x_labels=ex_labels,
            note="Mavi uçakta 4 füze vardır; üst süre sınırı 10 dakikadır (600 sn).",
        ))
        if any("pk_pct" in t for t in cpp_tots):
            exam_charts.append(_svg_line_chart(
                "Atış ve Savunma Kalitesi (60 C++, %)",
                ex_steps,
                [
                    ("İsabet Oranı — Pk (%)", [t.get("pk_pct") for t in cpp_tots]),
                    ("Pitbull Oranı (%)", [t.get("pitbull_pct") for t in cpp_tots]),
                    ("NEZ İçinden Atış (%)", [t.get("inside_nez_pct") for t in cpp_tots]),
                    ("Kırmızı Füzesinden Kurtulma (%)", [t.get("red_missile_survival_pct") for t in cpp_tots]),
                ],
                ymin=0, ymax=100, unit="%", x_labels=ex_labels,
                note="Pitbull yüksek ama Pk düşükse füzeler uzak/zayıf geometriden atılıyor demektir.",
            ))
        rp_exams = [(lbl, t["reward_parts"]) for _, lbl, _, d in exams for t in [d["cpp_60"]["total"]] if t.get("reward_parts")]
        if rp_exams:
            rp_keys = sorted({k for _, rp in rp_exams for k in rp.keys()})
            rp_series = [
                (REWARD_PART_LABELS.get(k, k), [float(rp.get(k, 0.0)) for _, rp in rp_exams])
                for k in rp_keys
            ]
            rp_series = [(lbl, ys) for lbl, ys in rp_series if any(abs(v) > 1e-4 for v in ys)]
            if rp_series:
                exam_charts.append(_svg_stacked_bar_chart(
                    "Ödül Dökümü — Kalem Kalem Ortalama Katkı (60 C++)",
                    [lbl for lbl, _ in rp_exams], rp_series,
                    note="Her dilimin üzerine gelerek tam ortalama ödül katkısını görebilirsin.",
                ))

    pilot_charts = []
    deep_blocks = []
    if exams:
        opps = sorted(exams[-1][3]["cpp_60"]["by_opp"].keys())
        ex_steps = [e[0] for e in exams]
        ex_labels = [e[1] for e in exams]
        pilot_charts.append(_svg_line_chart(
            "6 C++ Pilotuna Karşı Düşürme Oranı (%)",
            ex_steps,
            [(opp, [e[3]["cpp_60"]["by_opp"].get(opp, {}).get("win_pct") for e in exams]) for opp in opps],
            ymin=0, ymax=100, unit="%", x_labels=ex_labels,
        ))
        pilot_charts.append(_svg_line_chart(
            "6 C++ Pilotuna Karşı Vurulma / Ölüm Oranı (%)",
            ex_steps,
            [(opp, [e[3]["cpp_60"]["by_opp"].get(opp, {}).get("loss_pct") for e in exams]) for opp in opps],
            ymin=0, ymax=100, unit="%", x_labels=ex_labels,
        ))

        _, _, lat_long, lat_d = exams[-1]
        bc_d = next((d for s, _, _, d in exams if s == 0), None)
        heat_html = _build_heat_table_switcher(exams)
        if heat_html:
            deep_blocks.append(heat_html)
        paired_html = _build_paired_comparison(exams)
        if paired_html:
            deep_blocks.append(paired_html)

        has_tel = "pk_pct" in lat_d["cpp_60"]["total"]
        rows = []
        for opp in opps:
            s = lat_d["cpp_60"]["by_opp"][opp]
            b = bc_d["cpp_60"]["by_opp"].get(opp) if bc_d else None
            d_win = f" ({s['win_pct'] - b['win_pct']:+.0f})" if b else ""
            d_loss = f" ({s['loss_pct'] - b['loss_pct']:+.0f})" if b else ""
            tel_cells = ""
            if has_tel:
                lr = f"{s['mean_launch_ratio']:.2f}" if s.get("mean_launch_ratio") is not None else "—"
                tel_cells = (
                    f"<td>%{s.get('pk_pct', 0):.1f}</td><td>%{s.get('pitbull_pct', 0):.1f}</td>"
                    f"<td>%{s.get('inside_nez_pct', 0):.1f}</td><td>{lr}</td>"
                    f"<td>%{s.get('red_missile_survival_pct', 100):.1f}</td><td>{s.get('mach_avg', 0):.2f}</td>"
                )
            rows.append(
                f"<tr><td class='left'>{_esc(opp)}</td><td>{s['n']}</td>"
                f"<td>%{s['win_pct']:.1f}{d_win}</td><td>%{s['loss_pct']:.1f}{d_loss}</td>"
                f"<td>%{s['trade_pct']:.1f}</td><td>%{s['draw_pct']:.1f}</td>"
                f"<td>{s['avg_shots']:.2f}</td>{tel_cells}"
                f"<td>{s['avg_time_s']:.0f} sn</td><td>{s['avg_reward']:+.2f}</td>"
                f"<td>%{s['straight_pct']:.1f}</td><td>%{s['left_pct']:.1f} / %{s['right_pct']:.1f}</td></tr>"
            )
        t = lat_d["cpp_60"]["total"]
        tel_tot = ""
        if has_tel:
            lr_t = f"{t['mean_launch_ratio']:.2f}" if t.get("mean_launch_ratio") is not None else "—"
            tel_tot = (
                f"<td>%{t.get('pk_pct', 0):.1f}</td><td>%{t.get('pitbull_pct', 0):.1f}</td>"
                f"<td>%{t.get('inside_nez_pct', 0):.1f}</td><td>{lr_t}</td>"
                f"<td>%{t.get('red_missile_survival_pct', 100):.1f}</td><td>{t.get('mach_avg', 0):.2f}</td>"
            )
        rows.append(
            f"<tr class='hl'><td class='left'>TOPLAM ({_esc(lat_long)})</td><td>{t['n']}</td>"
            f"<td>%{t['win_pct']:.1f}</td><td>%{t['loss_pct']:.1f}</td>"
            f"<td>%{t['trade_pct']:.1f}</td><td>%{t['draw_pct']:.1f}</td>"
            f"<td>{t['avg_shots']:.2f}</td>{tel_tot}"
            f"<td>{t['avg_time_s']:.0f} sn</td><td>{t['avg_reward']:+.2f}</td>"
            f"<td>%{t['straight_pct']:.1f}</td><td>%{t['left_pct']:.1f} / %{t['right_pct']:.1f}</td></tr>"
        )
        tel_hdr = (
            "<th>İsabet (Pk)</th><th>Pitbull</th><th>NEZ İçi</th><th>Menzil/Rmax</th>"
            "<th>Kırmızı Füze Kurtulma</th><th>Ort. Mach</th>"
        ) if has_tel else ""
        deep_blocks.append(
            f'<div class="card"><h3>Son Sınav Rakip Bazlı Sonuç, Atış, Savunma ve Enerji — {_esc(lat_long)}</h3>'
            '<div class="note">Parantez içi değerler BC Başlangıç (0 adım) modeline göre puan farkını gösterir.</div>'
            '<div class="scroll"><table><thead><tr>'
            f'<th class="left">Rakip (Gerçek C++)</th><th>Maç</th><th>Düşürme</th><th>Vurulma</th><th>Takas</th><th>Beraberlik</th>'
            f'<th>Ort. Atış</th>{tel_hdr}<th>Ort. Uçuş Süresi</th><th>Ort. Ödül</th><th>Düz Uçuş</th><th>Sol / Sağ</th>'
            f'</tr></thead><tbody>{"".join(rows)}</tbody></table></div></div>'
        )
        so = t.get("shot_order") or {}
        if so:
            so_rows = "".join(
                f"<tr><td class='left'>{k}. Füze</td><td>{v['fired']}</td><td>{v['hits']}</td><td>%{v['pk_pct']:.1f}</td></tr>"
                for k, v in sorted(so.items(), key=lambda kv: int(kv[0]))
            )
            deep_blocks.append(
                f'<div class="card"><h3>Atış Sırasına Göre İsabet Oranı — {_esc(lat_long)} (60 C++)</h3>'
                '<div class="note">1. füze mi yoksa takip atışları mı vuruyor?</div>'
                '<div class="scroll"><table><thead><tr>'
                '<th class="left">Füze Sırası</th><th>Atış Sayısı</th><th>İsabet</th><th>İsabet Oranı (Pk)</th>'
                f'</tr></thead><tbody>{so_rows}</tbody></table></div></div>'
            )

    pfsp_html = ""
    if pfsp:
        sorted_opp = sorted(pfsp.items(), key=lambda kv: kv[1])
        p_rows = []
        for tag, score in sorted_opp:
            cat, badge, nice_name = _format_pfsp_tag(tag)
            pct = score * 100.0
            col = "var(--bad)" if pct < 35 else ("var(--warn)" if pct < 55 else "var(--good)")
            p_rows.append(
                f"<tr data-cat='{cat}'><td class='left'><span class='badge b-{cat}'>{_esc(badge)}</span>{_esc(nice_name)}</td>"
                f"<td style='width:55%'><div class='bar-wrap'><div class='bar-bg'>"
                f"<div class='bar-fill' style='width:{pct:.1f}%;background:{col}'></div></div>"
                f"<span>%{pct:5.1f}</span></div></td></tr>"
            )
        pfsp_html = (
            '<h2>PFSP Rakip Havuzu — Ajanın Her Rakibe Karşı Başarısı</h2>'
            '<div class="card">'
            '<div class="card-head"><h3>Rakip Havuzu Galibiyet Skorları (En Zor Üstte)</h3>'
            '<div class="pill-bar" data-pfsp-filter="1">'
            '<button type="button" class="pill active" data-cat="all">Tümü</button>'
            '<button type="button" class="pill" data-cat="cpp">Gerçek C++</button>'
            '<button type="button" class="pill" data-cat="iosm">BC-IOSM</button>'
            '<button type="button" class="pill" data-cat="sp">Self-Play (Kendi Kopyaları)</button>'
            '</div></div>'
            '<div class="note"><b>Self-Play:</b> Kalite kapısını geçen eski kopyalar. <b>BC-IOSM:</b> 6 stilin acemi/orta/usta sinir ağları. <b>Gerçek C++:</b> Kural tabanlı pilotlar.</div>'
            '<div class="scroll"><table><thead><tr><th class="left">Rakip</th><th class="left">Üstel Hareketli Galibiyet Skoru (%)</th></tr></thead>'
            f'<tbody>{"".join(p_rows)}</tbody></table></div></div>'
        )

    elo_html = ""
    if elo_data and isinstance(elo_data, dict) and elo_data.get("ratings"):
        e_rows = "".join(
            f"<tr><td>{idx}</td><td class='left'>{_esc(item.get('agent', ''))}</td>"
            f"<td>{item.get('elo', 1500):.1f}</td><td>{item.get('games', 0)}</td>"
            f"<td>{item.get('wins', 0)}-{item.get('losses', 0)}-{item.get('trades', 0)}-{item.get('draws', 0)}</td></tr>"
            for idx, item in enumerate(elo_data["ratings"], 1)
        )
        elo_html = (
            '<h2>Elo Lig Sıralaması</h2>'
            '<div class="card"><div class="note">Çapa: <code>cpp:standart_skate = 1500.0</code>.</div>'
            '<div class="scroll"><table><thead><tr><th>Sıra</th><th class="left">Ajan</th><th>Elo</th><th>Maç</th><th>W-L-T-D</th></tr></thead>'
            f'<tbody>{e_rows}</tbody></table></div></div>'
        )

    all_ckpt_html = ""
    if exams:
        c_rows = []
        for step, _, long_lbl, d in exams:
            c = d["cpp_60"]["total"]
            i = d.get("iosm_30", {}).get("total") or {}
            rcls = "base" if step == 0 else ("hl" if long_lbl == exams[-1][2] else "")
            pk_txt = f"%{c['pk_pct']:.1f}" if "pk_pct" in c else "—"
            mach_txt = f"{c['mach_avg']:.2f}" if "mach_avg" in c else "—"
            c_rows.append(
                f"<tr class='{rcls}'><td class='left'>{_esc(long_lbl)}</td>"
                f"<td>%{c['win_pct']:.1f}</td><td>%{c['loss_pct']:.1f}</td><td>%{c['trade_pct']:.1f}</td><td>%{c['draw_pct']:.1f}</td>"
                f"<td>{c['avg_reward']:+.2f}</td><td>{c['avg_shots']:.2f}</td><td>{pk_txt}</td><td>{mach_txt}</td>"
                f"<td>{c['avg_time_s']:.0f} sn</td><td>%{c['straight_pct']:.1f}</td><td>%{c['left_pct']:.1f} / %{c['right_pct']:.1f}</td>"
                f"<td>%{i.get('win_pct', 0.0):.1f}</td><td>%{i.get('loss_pct', 0.0):.1f}</td><td>{i.get('avg_reward', 0.0):+.2f}</td></tr>"
            )
        all_ckpt_html = (
            '<h2>Tüm Kontrol Noktalarının Sınav Karneleri</h2>'
            '<div class="card"><div class="scroll"><table><thead><tr>'
            '<th class="left">Kontrol Noktası</th><th>C++ Düşürme</th><th>C++ Vurulma</th><th>Takas</th><th>Beraberlik</th>'
            '<th>Ort. Ödül</th><th>Ort. Atış</th><th>İsabet (Pk)</th><th>Ort. Mach</th><th>Ort. Süre</th>'
            '<th>Düz Uçuş</th><th>Sol / Sağ</th><th>IOSM Düşürme</th><th>IOSM Vurulma</th><th>IOSM Ödül</th>'
            f'</tr></thead><tbody>{"".join(c_rows)}</tbody></table></div></div>'
        )

    flights_html = ""
    if exams and exams[-1][3].get("flights"):
        f_rows = []
        for fl in exams[-1][3]["flights"]:
            bat_lbl = "Gerçek C++" if fl["battery"] == "cpp" else "IOSM-Orta"
            out_lbl = OUTCOME_LABELS.get(fl["outcome"], fl["outcome"])
            fs_txt = f"{fl['first_shot_s']:.0f} sn" if fl.get("first_shot_s") is not None else "—"
            mach_txt = f"{fl['mach_avg']:.2f}" if fl.get("mach_avg") else "—"
            f_rows.append(
                f"<tr><td class='left'>{_esc(bat_lbl)}</td><td class='left'>{_esc(fl['opp'])}</td>"
                f"<td class='left'>{_esc(fl['geom'])}</td><td>{_esc(out_lbl)}</td>"
                f"<td>{fl['shots']}</td><td>{fl.get('red_shots', '—')}</td><td>{fl.get('pitbull', '—')}</td>"
                f"<td>{fs_txt}</td><td>{mach_txt}</td><td>{fl['time_s']:.0f} sn</td>"
                f"<td>{fl['reward']:+.2f}</td><td>%{fl['straight_pct']:.1f}</td></tr>"
            )
        flights_html = (
            f'<details><summary>Son Sınavın Tekil Uçuş Dökümü ({len(f_rows)} maç — {_esc(exams[-1][2])})</summary>'
            '<div class="scroll"><table><thead><tr>'
            '<th class="left">Sınav Grubu</th><th class="left">Rakip</th><th class="left">Geometri</th>'
            '<th>Sonuç</th><th>Mavi Atış</th><th>Kırmızı Atış</th><th>Pitbull</th><th>İlk Atış</th>'
            '<th>Ort. Mach</th><th>Süre</th><th>Ödül</th><th>Düz Uçuş</th>'
            f'</tr></thead><tbody>{"".join(f_rows)}</tbody></table></div></details>'
        )

    tab1_html = (
        f"{kpi_html}{four_q_html}{glossary_html}"
        + ("<h2>Sabit Sınav Karneleri Seyri (60 Gerçek C++ &amp; 30 IOSM-Orta)</h2><div class='grid'>" + "".join(exam_charts) + "</div>" if exam_charts else "")
        + ("<h2>6 Gerçek C++ Pilotu &amp; Derin Sınav Analizi</h2><div class='grid'>" + "".join(pilot_charts) + "</div><div style='margin-top:16px'>" + "".join(deep_blocks) + "</div>" if pilot_charts else "")
        + f"{pfsp_html}{elo_html}{all_ckpt_html}{flights_html}"
    )

    tab2_html = _build_tab2_brain(exams, xray_pts)
    tab3_html = _build_tab3_health(history, mini_evals, xray_pts)

    html_doc = f"""<!doctype html>
<html lang="tr">
<head>
<meta charset="utf-8">
<title>{_esc(run_title)}</title>
<style>{STYLE}</style>
</head>
<body>
<div id="v5-tip"></div>
<h1>{_esc(run_title)}</h1>
<div class="meta" style="display:flex;flex-wrap:wrap;align-items:center;gap:12px">
  <span>Koşu klasörü: <code>{_esc(run_dir)}</code> · Terminal günlüğü: <code>konsol.txt</code></span>
  <button type="button" id="v5-reload-btn" class="pill">↻ Şimdi Yenile</button>
  <label style="cursor:pointer;display:inline-flex;align-items:center;gap:5px"><input type="checkbox" id="v5-auto-refresh"> 60 sn otomatik yenile</label>
</div>
<div class="main-tabs">
  <button type="button" class="main-tab active" data-tab="tab-savas">1. Savaş &amp; Başarı</button>
  <button type="button" class="main-tab" data-tab="tab-beyin">2. Karar Dinamikleri (Modelin Beyni)</button>
  <button type="button" class="main-tab" data-tab="tab-saglik">3. Eğitim Sağlığı &amp; Ağ Röntgeni</button>
</div>
{expert_html}
<div id="tab-savas" class="tab-pane active">{tab1_html}</div>
<div id="tab-beyin" class="tab-pane">{tab2_html}</div>
<div id="tab-saglik" class="tab-pane">{tab3_html}</div>
<script>{SCRIPT}</script>
</body>
</html>
"""
    out.write_text(html_doc, encoding="utf-8")
    return out


def main():
    parser = argparse.ArgumentParser(description="ajan_v5 3 sekmeli interaktif HTML rapor uretici.")
    parser.add_argument("--run-dir", type=Path, required=True, help="Egitim kosusu klasoru (or. ajanlar/ajan_v5/runs/v5_1).")
    parser.add_argument("--out", type=Path, default=None, help="Cikti HTML dosyasi (varsayilan: <run-dir>/rapor.html).")
    parser.add_argument("--bc-karne", type=Path, default=None, help="Baz BC baslangic karne.json yolu (otomatik aranir).")
    args = parser.parse_args()
    out = generate_v5_report(args.run_dir, out_path=args.out, bc_karne_path=args.bc_karne)
    print(f"Rapor olusturuldu: {out}")


if __name__ == "__main__":
    main()
