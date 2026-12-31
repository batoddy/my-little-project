"""ajan_v5 HTML raporu icin uzman yorumu, Dort Soru, isi haritasi, McNemar, Sekme 2 (Beyin) ve Sekme 3 (Saglik)."""
from __future__ import annotations

from otopilot_agent.v5.report_charts import (
    HEAD_LABELS,
    OUTCOME_LABELS,
    PHASE_LABELS,
    PHASE_ORDER,
    SERIES_COLORS,
    _all_features_card,
    _esc,
    _group_color,
    _mcnemar_exact,
    _svg_line_chart,
    _svg_stacked_bar_chart,
    _wilson_pct,
)

def _build_expert_commentary(
    exams: list[tuple[int, str, str, dict]],
    xray_pts: list[tuple[int, str, dict]],
    pfsp: dict[str, float],
) -> str:
    """Sanki uzman bir RL muhendisi modeli inceleyip ozetliyormus gibi duz Turkce analiz."""
    notes: list[tuple[str, str]] = []
    if not exams:
        return ""
    bc = next((d for s, _, _, d in exams if s == 0), None)
    lat_step, _, lat_long, lat_d = exams[-1]
    lc = lat_d["cpp_60"]["total"]

    # 1. Savunma & Genel Sonuc
    if "red_missile_survival_pct" in lc:
        surv_m = lc["red_missile_survival_pct"]
        if surv_m >= 95.0:
            notes.append(("good", f"<span class='tag-good'>Savunma çok sağlam ({lat_long}):</span> Düşmanın attığı {lc['red_shots_total']} füzeden %{surv_m:.1f} oranında kurtuldu (C++ vurulma: %{lc['loss_pct']:.1f})."))
        elif surv_m < 80.0:
            notes.append(("bad", f"<span class='tag-bad'>Savunma zayıflamış ({lat_long}):</span> Kırmızı füzelerinden kurtulma %{surv_m:.1f}, C++ vurulma %{lc['loss_pct']:.1f}. Ajan füze savunmasından erken kopuyor."))

    if bc and lat_step > 0:
        bc_c = bc["cpp_60"]["total"]
        d_loss = lc["loss_pct"] - bc_c["loss_pct"]
        d_win = lc["win_pct"] - bc_c["win_pct"]
        if d_loss >= 20.0:
            notes.append(("bad", f"<span class='tag-bad'>BC'ye göre savunma çöküşü:</span> Vurulma oranı +{d_loss:.1f} puan arttı (%{bc_c['loss_pct']:.1f} → %{lc['loss_pct']:.1f}). Ödül dengesi veya KL çapası yetersiz."))
        elif d_win >= 10.0 and d_loss <= 10.0:
            notes.append(("good", f"<span class='tag-good'>Sağlıklı hücum artışı:</span> BC Başlangıç'a göre düşürme +{d_win:.1f} puan arttı (%{bc_c['win_pct']:.1f} → %{lc['win_pct']:.1f}) ve savunma korundu."))

    # 2. Sol/Sag & Itki
    lr_diff = abs(lc.get("left_pct", 0.0) - lc.get("right_pct", 0.0))
    if lr_diff >= 15.0:
        notes.append(("warn", f"<span class='tag-warn'>Sol/Sağ dönüş asimetrisi:</span> Sol %{lc['left_pct']:.1f} vs Sağ %{lc['right_pct']:.1f} ({lr_diff:.1f} puan fark) — tek yöne kilitlenme eğilimi var."))
    thr = lc.get("throttle_shares") or {}
    if thr.get("rölanti", 0.0) >= 2.0:
        notes.append(("warn", f"<span class='tag-warn'>Gereksiz rölanti itkisi:</span> Ajan kararların %{thr['rölanti']:.1f}'inde rölanti seçip hız/enerji kaybediyor (ort. {lc.get('mach_avg', 0):.2f} Mach)."))

    # 3. Ag Rontgeni (KL, BC farklilasma, V(s), Tanh doygunluk)
    if xray_pts and xray_pts[-1][0] > 0:
        _, x_lbl, xr = xray_pts[-1]
        drift = xr.get("bc_drift") or {}
        if drift:
            d_avg = 0.5 * (drift.get("diff_turn_no_threat_pct", 0.0) + drift.get("diff_turn_with_threat_pct", 0.0))
            kl_t = drift.get("kl_turn", 0.0)
            if d_avg < 8.0:
                notes.append(("warn", f"<span class='tag-warn'>Ajan BC'ye fazla kilitli ({x_lbl}):</span> Aynı durumlarda BC Başlangıç'tan yalnız %{d_avg:.1f} farklı dönüyor (KL={kl_t:.3f}). Savunma temiz ama yeni hücum taktiği keşfi yavaş — KL çapası biraz sıkı olabilir."))
            elif d_avg > 70.0:
                notes.append(("bad", f"<span class='tag-bad'>BC'den aşırı kopma ({x_lbl}):</span> Aynı durumların %{d_avg:.1f}'inde BC'den farklı karar veriyor (KL={kl_t:.2f}). Temel BVR refleksleri bozulmuş olabilir."))
            else:
                notes.append(("good", f"<span class='tag-good'>Sağlıklı politika değişimi ({x_lbl}):</span> BC Başlangıç'tan %{d_avg:.1f} farklılaşmış (KL={kl_t:.3f}) — temel uçuşu bozmadan yeni hamleler deniyor."))

        vc = xr.get("value_calibration") or {}
        if vc and vc.get("v_diff", 0.0) > 0.05:
            notes.append(("bad", f"<span class='tag-bad'>Kritik ağı V(s) ters yönde:</span> Düşman füzesi VARKEN ({vc['v_with_threat']:+.2f}) tehdit YOKKEN ({vc['v_no_threat']:+.2f}) durumundan daha yüksek değer tahmin ediyor (fark {vc['v_diff']:+.2f}). Ödül/zaman dengesi gözden geçirilmeli."))

        nh = xr.get("neuron_health") or {}
        if nh.get("activation") == "Tanh" and (nh.get("tanh_sat_pct") or 0.0) >= 60.0:
            notes.append(("warn", f"<span class='tag-warn'>Nöron doygunluğu (Tanh):</span> Gizli katmanın %{nh['tanh_sat_pct']:.1f}'i doygunlukta (|h|>0.98) — öğrenme esnekliği sınırlanıyor (LayerNorm + SiLU önerilir)."))
        elif nh.get("activation") == "SiLU" and (nh.get("dead_pct") or 0.0) >= 35.0:
            notes.append(("warn", f"<span class='tag-warn'>Sönük nöron uyarısı (SiLU):</span> Gizli katmanın %{nh['dead_pct']:.1f}'i sıfıra yakın (|h|<0.01)."))

        fp = xr.get("fire_profile") or {}
        if fp.get("p_fire_good_geom") is not None and fp.get("p_fire_bad_geom") is not None:
            notes.append(("good" if fp["p_fire_good_geom"] > fp["p_fire_bad_geom"] else "warn",
                          f"<b>Ateş disiplini ({x_lbl}):</b> İyi geometride P(at) %{fp['p_fire_good_geom']:.1f}, uzak/hizasız geometride %{fp['p_fire_bad_geom']:.1f}, tepe özgüven (P90) %{fp.get('p_fire_p90', 0):.1f}."))

    # 4. PFSP SP vs C++ dengesizligi
    sp_vals = [v for k, v in pfsp.items() if k.startswith("sp:")]
    cpp_vals = [v for k, v in pfsp.items() if k.startswith("cpp:") and k != "cpp:banzai"]
    if sp_vals and cpp_vals and (sum(sp_vals) / len(sp_vals) - sum(cpp_vals) / len(cpp_vals)) > 0.35:
        notes.append(("bad", f"<span class='tag-bad'>Self-Play dengesizliği:</span> Ajan kendi eski SP kopyalarına karşı ort. %{100*sum(sp_vals)/len(sp_vals):.0f}, gerçek C++ (banzai hariç) rakiplerine %{100*sum(cpp_vals)/len(cpp_vals):.0f} skor alıyor."))

    if not notes:
        return ""
    lis = "".join(f"<li class='{cls}'>{msg}</li>" for cls, msg in notes)
    return f'<div class="expert-box"><h3>Otomatik Uzman Analizi</h3><ul class="expert-list">{lis}</ul></div>'


def _build_four_questions(exams: list[tuple[int, str, str, dict]], elo_data) -> str:
    if not exams:
        return ""
    bc_d = next((d for s, _, _, d in exams if s == 0), None)
    _, _, lat_long, lat_d = exams[-1]
    c = lat_d["cpp_60"]["total"]
    i = (lat_d.get("iosm_30") or {}).get("total")

    n_c = c["n"]
    w_c = c.get("wins", round(c["win_pct"] * n_c / 100.0))
    l_c = c.get("losses", round(c["loss_pct"] * n_c / 100.0))
    t_c = c.get("trades", round(c["trade_pct"] * n_c / 100.0))
    shots_c = c.get("shots_total", round(c["avg_shots"] * n_c))
    mpk = f"{shots_c / w_c:.1f} füze/düşürme" if w_c > 0 else "—"

    rows = [
        ("Kazanıyor mu?", "60 Gerçek C++: Düşürdü / Kayıp (Vuruldu+Takas) / Takas",
         f"{_wilson_pct(w_c, n_c)}  /  {_wilson_pct(l_c + t_c, n_c)}  /  {t_c} maç"),
        ("", "60 Gerçek C++: Düşürme başına harcanan füze", f"{mpk} (ort. {c['avg_shots']:.2f} atış/maç)"),
    ]
    if i:
        n_i = i["n"]
        w_i = i.get("wins", round(i["win_pct"] * n_i / 100.0))
        l_i = i.get("losses", round(i["loss_pct"] * n_i / 100.0))
        t_i = i.get("trades", round(i["trade_pct"] * n_i / 100.0))
        rows.append(("", "30 IOSM-Orta Nabzı: Düşürdü / Kayıp", f"{_wilson_pct(w_i, n_i)}  /  {_wilson_pct(l_i + t_i, n_i)}"))

    if bc_d:
        bc_c = bc_d["cpp_60"]["total"]
        rows.append(("Ne kadar güçlü?", "BC Başlangıç (0 adım) çıtasına göre C++ farkı",
                     f"Düşürme {c['win_pct'] - bc_c['win_pct']:+.1f} puan · Vurulma {c['loss_pct'] - bc_c['loss_pct']:+.1f} puan · "
                     f"Ödül {c['avg_reward'] - bc_c['avg_reward']:+.2f}"))
    if elo_data and isinstance(elo_data, dict) and elo_data.get("ratings"):
        top = elo_data["ratings"][0]
        rows.append(("", "Elo Lig Lideri", f"{top.get('agent')} ({top.get('elo', 1500):.1f} Elo)"))

    if "pk_pct" in c:
        hits_c = c.get("hits_total", 0)
        r_shots = c.get("red_shots_total", 0)
        r_hits = c.get("red_hits_total", 0)
        rows.append(("Doğru yoldan mı?", "Atış kalitesi: İsabet (Pk) / Pitbull / NEZ içinden / Datalink kopması",
                     f"{_wilson_pct(hits_c, shots_c)}  /  %{c['pitbull_pct']:.1f}  /  %{c['inside_nez_pct']:.1f}  /  %{c['dl_lost_pct']:.1f}"))
        lr_txt = f"{c['mean_launch_ratio']:.2f} Rmax" if c.get("mean_launch_ratio") is not None else "—"
        fs_txt = f"{c['mean_first_shot_s']:.0f} sn" if c.get("mean_first_shot_s") is not None else "—"
        rows.append(("", "Atış menzili ve ilk atış zamanı", f"Ort. menzil/Rmax: {lr_txt} · İlk atış: {fs_txt}"))
        rows.append(("", "Savunma: Kırmızı füzelerinden kurtulma oranı",
                     f"{_wilson_pct(max(0, r_shots - r_hits), r_shots)} ({r_shots} düşman füzesinden {max(0, r_shots - r_hits)} kurtulma)"))
        rows.append(("", "Enerji: Ortalama Mach / En düşük Mach / <0.5 Mach süresi",
                     f"{c['mach_avg']:.2f} Mach  /  {c['mach_min']:.2f} Mach  /  %{c['low_energy_pct']:.1f}"))

    by_opp = lat_d["cpp_60"]["by_opp"]
    best_opp = max(by_opp.items(), key=lambda kv: (kv[1]["win_pct"], -kv[1]["loss_pct"]))
    worst_opp = min(by_opp.items(), key=lambda kv: (kv[1]["win_pct"], -kv[1]["loss_pct"]))
    rows.append(("Nerede güçlü / zayıf?", "En iyi ve en zorlu C++ rakipleri",
                 f"En iyi: {best_opp[0]} (Düşürme %{best_opp[1]['win_pct']:.0f}, Vurulma %{best_opp[1]['loss_pct']:.0f}) · "
                 f"En zorlu: {worst_opp[0]} (Düşürme %{worst_opp[1]['win_pct']:.0f}, Vurulma %{worst_opp[1]['loss_pct']:.0f})"))

    tr_html = "".join(
        f"<tr><td class='left'><b>{_esc(q)}</b></td><td class='left'>{_esc(m)}</td><td class='left'>{_esc(v)}</td></tr>"
        for q, m, v in rows
    )
    return (
        f'<div class="card" style="margin-bottom:16px"><h3>Dört Soru — Yönetici Özeti ({_esc(lat_long)})</h3>'
        '<div class="note">Köşeli parantez içindeki aralıklar %95 Wilson güven aralığıdır.</div>'
        '<div class="scroll"><table><thead><tr>'
        '<th class="left">Soru</th><th class="left">Ölçüt</th><th class="left">Değer</th>'
        f'</tr></thead><tbody>{tr_html}</tbody></table></div></div>'
    )


def _render_single_heat_table(d: dict) -> str:
    flights = [f for f in d.get("flights", []) if f.get("battery") == "cpp"]
    if not flights:
        return ""
    opps = sorted({f["opp"] for f in flights})
    geoms = sorted({f["geom"] for f in flights})
    lookup = {(f["opp"], f["geom"]): f for f in flights}
    hdr = '<th class="left">Rakip \\ Geometri</th>' + "".join(f'<th class="center">{_esc(g)}</th>' for g in geoms)
    rows = []
    for opp in opps:
        cells = [f'<td class="left"><b>{_esc(opp)}</b></td>']
        for g in geoms:
            fl = lookup.get((opp, g))
            if not fl:
                cells.append('<td class="center">—</td>')
                continue
            oc = fl["outcome"]
            lbl = OUTCOME_LABELS.get(oc, oc)
            mach_s = f" · Ort. Mach: {fl['mach_avg']:.2f}" if fl.get("mach_avg") else ""
            tip_val = f"{lbl} · Atış: {fl['shots']} · Süre: {fl['time_s']:.0f} sn · Ödül: {fl['reward']:+.2f}{mach_s}"
            cells.append(
                f'<td class="center h-{oc}" data-tip-title="{_esc(opp)} @ {_esc(g)}" data-tip-val="{_esc(tip_val)}">'
                f'{_esc(lbl)}<br><span style="font-size:10.5px;color:var(--muted)">{fl["shots"]}f · {fl["time_s"]:.0f}s</span></td>'
            )
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return f'<div class="scroll"><table><thead><tr>{hdr}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def _build_heat_table_switcher(exams: list[tuple[int, str, str, dict]]) -> str:
    with_flights = [(step, short_l, long_l, d) for step, short_l, long_l, d in exams if d.get("flights")]
    if not with_flights:
        return ""
    pills = "".join(
        f'<button type="button" class="pill" data-target="h_{step}">{_esc(short_l)}</button>'
        for step, short_l, _, _ in with_flights
    )
    panels = []
    for step, _, long_l, d in with_flights:
        t = d["cpp_60"]["total"]
        sub = (
            f'<div class="note" style="margin-top:6px"><b>{_esc(long_l)}</b> — '
            f'Düşürme %{t["win_pct"]:.1f} · Vurulma %{t["loss_pct"]:.1f} · Beraberlik %{t["draw_pct"]:.1f} · '
            f'Ort. Ödül {t["avg_reward"]:+.2f} · Ort. Atış {t["avg_shots"]:.2f}</div>'
        )
        panels.append(f'<div class="v5-switch-panel" data-panel="h_{step}">{sub}{_render_single_heat_table(d)}</div>')

    last_key = f"h_{with_flights[-1][0]}"
    return (
        f'<div class="card" data-switcher="1" data-init-panel="{last_key}">'
        '<div class="card-head"><h3>6 Gerçek C++ Rakibi × 10 Başlangıç Geometrisi Isı Haritası (Gelişim Takibi)</h3>'
        f'<div class="pill-bar"><button type="button" class="pill" data-step-prev="1">◀ Önceki</button>'
        f'{pills}<button type="button" class="pill" data-step-next="1">Sonraki ▶</button></div></div>'
        '<div class="note">Yeşil: Düşürdü · Sarı: Berabere · Turuncu: Takas · Kırmızı: Vuruldu. Hücreye gelince detay açılır.</div>'
        f'{"".join(panels)}</div>'
    )


def _build_paired_comparison(exams: list[tuple[int, str, str, dict]]) -> str:
    bc_entry = next((e for e in exams if e[0] == 0), None)
    if not bc_entry or len(exams) < 2:
        return ""
    _, _, bc_long, bc_d = bc_entry
    _, _, lat_long, lat_d = exams[-1]
    fa = bc_d.get("flights") or []
    fb = lat_d.get("flights") or []
    if not fa or not fb:
        return ""

    map_a = {(f["battery"], f["opp"], f["geom"]): f for f in fa}
    map_b = {(f["battery"], f["opp"], f["geom"]): f for f in fb}
    rows = []
    for bat_key, bat_lbl in (("cpp", "60 Gerçek C++"), ("iosm", "30 IOSM-Orta")):
        keys = sorted(k for k in map_a.keys() & map_b.keys() if k[0] == bat_key)
        if not keys:
            continue
        n = len(keys)
        win_a = sum(map_a[k]["outcome"] == "win" for k in keys)
        win_b = sum(map_b[k]["outcome"] == "win" for k in keys)
        only_a_w = sum(map_a[k]["outcome"] == "win" and map_b[k]["outcome"] != "win" for k in keys)
        only_b_w = sum(map_b[k]["outcome"] == "win" and map_a[k]["outcome"] != "win" for k in keys)
        p_win = _mcnemar_exact(only_a_w, only_b_w)

        loss_a = sum(map_a[k]["outcome"] in ("loss", "trade") for k in keys)
        loss_b = sum(map_b[k]["outcome"] in ("loss", "trade") for k in keys)
        only_a_l = sum(map_a[k]["outcome"] in ("loss", "trade") and map_b[k]["outcome"] not in ("loss", "trade") for k in keys)
        only_b_l = sum(map_b[k]["outcome"] in ("loss", "trade") and map_a[k]["outcome"] not in ("loss", "trade") for k in keys)
        p_loss = _mcnemar_exact(only_a_l, only_b_l)

        rows.append(
            f"<tr><td class='left'><b>{_esc(bat_lbl)} — Düşürme</b></td><td>{n}</td>"
            f"<td>{_wilson_pct(win_a, n, False)}</td><td>{_wilson_pct(win_b, n, False)}</td>"
            f"<td>{(win_b - win_a) * 100.0 / n:+.1f} puan</td><td>{only_a_w}</td><td>{only_b_w}</td>"
            f"<td>{p_win:.3f}{' *' if p_win < 0.05 else ''}</td></tr>"
        )
        rows.append(
            f"<tr><td class='left'><b>{_esc(bat_lbl)} — Kayıp (Vuruldu+Takas)</b></td><td>{n}</td>"
            f"<td>{_wilson_pct(loss_a, n, False)}</td><td>{_wilson_pct(loss_b, n, False)}</td>"
            f"<td>{(loss_b - loss_a) * 100.0 / n:+.1f} puan</td><td>{only_a_l}</td><td>{only_b_l}</td>"
            f"<td>{p_loss:.3f}{' *' if p_loss < 0.05 else ''}</td></tr>"
        )

    if not rows:
        return ""
    return (
        f'<div class="card"><h3>Eşleştirilmiş Karşılaştırma: {_esc(bc_long)} (A) ↔ {_esc(lat_long)} (B)</h3>'
        '<div class="note">Birebir aynı uçuşlar eşleştirilir. Kesin McNemar <b>p &lt; 0.05 (*)</b> ise fark istatistiksel olarak anlamlıdır.</div>'
        '<div class="scroll"><table><thead><tr>'
        '<th class="left">Sınav / Ölçüt</th><th>Eşleşen Maç</th><th>A (BC)</th><th>B (Son)</th>'
        '<th>Fark (B − A)</th><th>Yalnız A</th><th>Yalnız B</th><th>McNemar p</th>'
        f'</tr></thead><tbody>{"".join(rows)}</tbody></table></div></div>'
    )


def _build_tab2_brain(exams: list[tuple[int, str, str, dict]], xray_pts: list[tuple[int, str, dict]]) -> str:
    """Sekme 2: Karar Dinamikleri (Modelin Beyni)."""
    parts = []
    if not xray_pts:
        return (
            '<div class="empty-msg">Bu koşu için henüz ağ röntgeni (<code>xray</code>) verisi yok. '
            'Üretmek için: <code>.\\.venv\\Scripts\\python.exe projects\\bvr-rl\\otopilot_agent\\v5\\xray_v5.py --run-dir &lt;kosu&gt;</code></div>'
        )

    x_steps = [p[0] for p in xray_pts]
    x_labels = [p[1] for p in xray_pts]
    _, lat_lbl, lat_xr = xray_pts[-1]
    src_note = "ajanın kendi sınav uçuşları (on-policy)" if lat_xr.get("obs_source") == "on_policy" else "sabit 1500 referans savaş anı"

    # 1. Ates ozguveni & menzil/geometri profili
    fire_charts = []
    fire_charts.append(_svg_line_chart(
        "Ateş Olasılığı — Menzil / Rmax Bantlarına Göre P(at) (%)",
        x_steps,
        [
            ("Uzak (>0.85 Rmax)", [(p[2].get("fire_profile") or {}).get("p_fire_far") for p in xray_pts]),
            ("Orta (0.60–0.85 Rmax)", [(p[2].get("fire_profile") or {}).get("p_fire_mid") for p in xray_pts]),
            ("Yakın (<0.60 Rmax)", [(p[2].get("fire_profile") or {}).get("p_fire_close") for p in xray_pts]),
            ("NEZ İçi (≤ NEZ)", [(p[2].get("fire_profile") or {}).get("p_fire_nez") for p in xray_pts]),
        ],
        ymin=0, ymax=100, unit="%", x_labels=x_labels,
        note=f"Tetik açıkken farklı menzil bantlarında ajanın 'at' deme olasılığı ({src_note}). Uzakta düşük, yakın/NEZ'de yüksek olması sağlıklıdır.",
    ))

    fire_charts.append(_svg_line_chart(
        "Ateş Özgüveni & Geometri Disiplini — P(at) (%)",
        x_steps,
        [
            ("Tepe Özgüven (P90)", [(p[2].get("fire_profile") or {}).get("p_fire_p90") for p in xray_pts]),
            ("İyi Geometri (|ATA|≤15°, R≤0.75)", [(p[2].get("fire_profile") or {}).get("p_fire_good_geom") for p in xray_pts]),
            ("Erken / Hizasız (|ATA|>20° veya R>0.85)", [(p[2].get("fire_profile") or {}).get("p_fire_bad_geom") for p in xray_pts]),
            ("Genel Ort. P(at)", [(p[2].get("fire_profile") or {}).get("p_fire_mean") for p in xray_pts]),
        ],
        ymin=0, ymax=100, unit="%", x_labels=x_labels,
        refs=[(50.0, "Deterministik atış eşiği (%50)", "var(--muted)")],
        note="Tepe özgüven %90+ ise karar keskin, %50 civarı ise kararsızdır. İyi geometrinin erken/hizasızdan belirgin yüksek olması beklenir.",
    ))

    fire_charts.append(_svg_line_chart(
        "Tehdit Refleksi — Sert Dönüş (3g / 4g) Oranı (%)",
        x_steps,
        [
            ("Düşman Füzesi VARKEN Sert Dönüş", [(p[2].get("threat_reflex") or {}).get("hard_turn_with_threat_pct") for p in xray_pts]),
            ("Düşman Füzesi YOKKEN Sert Dönüş", [(p[2].get("threat_reflex") or {}).get("hard_turn_no_threat_pct") for p in xray_pts]),
        ],
        ymin=0, ymax=100, unit="%", x_labels=x_labels,
        note="Havada düşman füzesi varken ajanın 3g/4g savunma dönüşlerini ne kadar artırdığını gösterir.",
    ))

    # 2. Manevra & Itki davranis grafikleri (sinavlardan)
    if exams:
        ex_steps = [e[0] for e in exams]
        ex_labels = [e[1] for e in exams]
        cpp_tots = [e[3]["cpp_60"]["total"] for e in exams]
        fire_charts.append(_svg_line_chart(
            "Manevra Yönelim Dengesi — Düz / Sol / Sağ (60 C++)",
            ex_steps,
            [
                ("Düz Uçuş (%)", [t["straight_pct"] for t in cpp_tots]),
                ("Sola Dönüş (%)", [t["left_pct"] for t in cpp_tots]),
                ("Sağa Dönüş (%)", [t["right_pct"] for t in cpp_tots]),
            ],
            ymin=0, ymax=100, unit="%", x_labels=ex_labels,
            note="Sol ve Sağ dönüş oranlarının yakın olması beklenir; büyük fark tek yöne kilitlenmeyi gösterir.",
        ))

        ms_exams = [(lbl, t["maneuver_shares"]) for _, lbl, _, d in exams for t in [d["cpp_60"]["total"]] if t.get("maneuver_shares")]
        if ms_exams:
            ms_keys = list(ms_exams[-1][1].keys())
            ms_series = [(k, [float(ms.get(k, 0.0)) for _, ms in ms_exams]) for k in ms_keys]
            fire_charts.append(_svg_stacked_bar_chart(
                "9-Kafa Manevra Payları (60 C++, %)",
                [lbl for lbl, _ in ms_exams], ms_series, percent=True,
                note="Sınav kararlarında sol 4g .. düz .. sağ 4g eylemlerinin dağılımı.",
            ))

        th_exams = [(lbl, t["throttle_shares"]) for _, lbl, _, d in exams for t in [d["cpp_60"]["total"]] if t.get("throttle_shares")]
        if th_exams:
            th_keys = list(th_exams[-1][1].keys())
            th_series = [(k, [float(th.get(k, 0.0)) for _, th in th_exams]) for k in th_keys]
            fire_charts.append(_svg_stacked_bar_chart(
                "3-Kafa İtki Payları & Enerji Disiplini (60 C++, %)",
                [lbl for lbl, _ in th_exams], th_series, percent=True,
                note="2D BVR'da genelde %95–100 'askeri' gaz beklenir; rölanti artışı enerji kaybı işaretidir.",
            ))

    parts.append('<h2>1. Ateş Özgüveni, Tehdit Refleksi ve Manevra/İtki Profili</h2><div class="grid">' + "".join(fire_charts) + "</div>")

    # 2. 8 BVR Taktik Fazinda Davranis & V(s) Ozeti
    pb = lat_xr.get("phase_behavior") or {}
    if pb:
        pb_rows = []
        for pk in PHASE_ORDER:
            if pk not in pb:
                continue
            r = pb[pk]
            pf_s = f"%{r['p_fire_pct']:.1f}" if r.get("p_fire_pct") is not None else "—"
            rcls = "hl" if pk == "tumu" else ""
            pb_rows.append(
                f"<tr class='{rcls}'><td class='left'><b>{_esc(PHASE_LABELS[pk])}</b></td><td>{r['n']}</td>"
                f"<td>%{r['straight_pct']:.1f}</td><td>%{r['soft_turn_pct']:.1f}</td><td>%{r['hard_turn_pct']:.1f}</td>"
                f"<td>{pf_s}</td><td>{r['v_mean']:+.3f}</td></tr>"
            )
        parts.append(
            f'<h2>2. Taktik Fazlara Göre Uçuş Davranışı ve Beklenti V(s) ({_esc(lat_lbl)})</h2>'
            '<div class="card"><div class="note">Her BVR fazında ajanın düz mü uçtuğunu, yumuşak (1.5–2g) mı yoksa sert (3–4g) mi döndüğünü, '
            'tetik açıkken ne kadar ateş ettiğini ve kritik ağının o fazı ne kadar iyi/kötü (V(s)) değerlendirdiğini gösterir.</div>'
            '<div class="scroll"><table><thead><tr>'
            '<th class="left">Taktik Faz</th><th>Karar Anı</th><th>Düz Uçuş</th><th>Yumuşak Dönüş (1.5–2g)</th>'
            '<th>Sert Dönüş (3–4g)</th><th>Ort. P(at)</th><th>Kritik V(s)</th>'
            f'</tr></thead><tbody>{"".join(pb_rows)}</tbody></table></div></div>'
        )

    # 3. Ajan Neye Bakiyor? (4 kafa x 8 taktik faz, renkler gruplarla birebir eslesik, tum 129 girdi)
    head_pills = "".join(
        f'<button type="button" class="pill" data-target="head_{h}">{_esc(HEAD_LABELS[h])}</button>'
        for h in ("manevra", "itki", "ateş", "beklenti")
    )
    head_panels = []
    for h in ("manevra", "itki", "ateş", "beklenti"):
        all_groups = sorted({g for _, _, xr in xray_pts for g in ((xr.get("input_importance") or {}).get(h) or {}).get("groups", {}).keys()})
        grp_colors = [_group_color(g, idx) for idx, g in enumerate(all_groups)]
        grp_chart = _svg_line_chart(
            f"Girdi Gruplarının Zaman İçi Payı — {HEAD_LABELS[h]} (%)",
            x_steps,
            [(g, [((xr.get("input_importance") or {}).get(h) or {}).get("groups", {}).get(g) for _, _, xr in xray_pts]) for g in all_groups],
            ymin=0, unit="%", x_labels=x_labels, colors=grp_colors,
            note="Gradyan × girdi yöntemiyle her grubun toplam etkisi (%100'e tamamlanır). Renkler sağdaki tekil girdi çubuklarıyla birebir aynıdır.",
        )

        head_data = (lat_xr.get("input_importance") or {}).get(h) or {}
        by_phase = head_data.get("by_phase") or {}
        if by_phase:
            ph_keys = [k for k in PHASE_ORDER if k in by_phase]
            ph_pills = "".join(
                f'<button type="button" class="pill" data-target="ph_{h}_{pk}">{_esc(PHASE_LABELS[pk])} ({by_phase[pk].get("n", 0)})</button>'
                for pk in ph_keys
            )
            ph_panels = []
            for pk in ph_keys:
                p_items = by_phase[pk].get("all") or by_phase[pk].get("top10") or []
                ph_panels.append(
                    f'<div class="v5-switch-panel" data-panel="ph_{h}_{pk}">'
                    + _all_features_card(
                        f"Tüm Girdiler ({lat_lbl}) — {PHASE_LABELS[pk]}",
                        p_items,
                        note=f"Veri kaynağı: {src_note} · Bu fazda {by_phase[pk].get('n', 0)} karar anı ortalaması. Çubuk renkleri soldaki girdi grubu renkleriyle aynıdır.",
                    )
                    + "</div>"
                )
            right_col = (
                f'<div data-switcher="1" data-init-panel="ph_{h}_tumu">'
                f'<div class="pill-bar" style="margin-bottom:8px">{ph_pills}</div>'
                f'{"".join(ph_panels)}</div>'
            )
        else:
            items = head_data.get("all") or head_data.get("top10") or []
            right_col = _all_features_card(
                f"Tüm Girdiler ({lat_lbl}) — {HEAD_LABELS[h]}",
                items,
                note=f"Veri kaynağı: {src_note} ({lat_xr.get('obs_count', 0)} an). Çubuk renkleri soldaki girdi grubu renkleriyle aynıdır.",
            )

        head_panels.append(f'<div class="v5-switch-panel" data-panel="head_{h}"><div class="grid">{grp_chart}{right_col}</div></div>')

    parts.append(
        '<h2>3. Ajan Neye Bakıyor? (4 Kafa × 8 Taktik Faz — Tüm 129 Girdi)</h2>'
        '<div class="card" data-switcher="1" data-init-panel="head_manevra">'
        f'<div class="card-head"><h3>Karar Kafası Seç</h3><div class="pill-bar">{head_pills}</div></div>'
        '<div class="note">Her kafa için hem girdi gruplarının zaman içi değişimini hem de 8 BVR taktik fazında (Yaklaşma, Ateş Fırsatı, Crank/Datalink, Yakın/NEZ, Füze Geliyor, Pitbull Tehdidi, Mühimmat Bitti) tüm 129 girdinin sıralamasını renk eşleşmeli olarak inceleyebilirsin.</div>'
        f'{"".join(head_panels)}</div>'
    )
    return "".join(parts)


def _build_tab3_health(
    history: list[dict],
    mini_evals: list[dict],
    xray_pts: list[tuple[int, str, dict]],
) -> str:
    """Sekme 3: Egitim Sagligi & Ag Rontgeni."""
    parts = []

    # 1. Ag Rontgeni grafikleri (sabit referans + 50k mini-sinav)
    if xray_pts:
        x_steps = [p[0] for p in xray_pts]
        x_labels = [p[1] for p in xray_pts]
        xr_charts = []

        if any(p[2].get("bc_drift") for p in xray_pts):
            xr_charts.append(_svg_line_chart(
                "BC Başlangıç'tan Farklı Karar Oranı (%)",
                x_steps,
                [
                    ("Tehdit YOKKEN Farklı Dönüş (%)", [(p[2].get("bc_drift") or {}).get("diff_turn_no_threat_pct") for p in xray_pts]),
                    ("Tehdit VARKEN Farklı Dönüş (%)", [(p[2].get("bc_drift") or {}).get("diff_turn_with_threat_pct") for p in xray_pts]),
                ],
                ymin=0, ymax=100, unit="%", x_labels=x_labels,
                refs=[(15.0, "Sağlıklı hareket alt sınırı (%15)", "var(--s2)"), (55.0, "Aşırı kopma uyarısı (%55)", "var(--s3)")],
                note="Aynı 1.500 savaş anında modelin BC Başlangıç'tan kaçta kaç farklı dönüş seçtiği. <%8 fazla kilitli, %15–55 sağlıklı öğrenme, >%70 aşırı kopma.",
            ))
            xr_charts.append(_svg_line_chart(
                "BC Başlangıç'a Göre KL Uzaklığı (Sabit Referans)",
                x_steps,
                [
                    ("KL (Manevra / Dönüş)", [(p[2].get("bc_drift") or {}).get("kl_turn") for p in xray_pts]),
                    ("KL (Ateş — Tetik Açık)", [(p[2].get("bc_drift") or {}).get("kl_fire") for p in xray_pts]),
                    ("KL (İtki)", [(p[2].get("bc_drift") or {}).get("kl_throttle") for p in xray_pts]),
                ],
                ymin=0, x_labels=x_labels,
                note="KL = 0 ise BC ile birebir aynı. Kontrollü yükselme (0.2–1.5) öğrenmeyi, aşırı fırlama (>4.0) BC'den kopmayı gösterir.",
            ))

        xr_charts.append(_svg_line_chart(
            "3 Kafa Entropi (Keşif) Seyri",
            x_steps,
            [
                ("Manevra Entropisi", [(p[2].get("entropy") or {}).get("turn") for p in xray_pts]),
                ("Ateş Entropisi (Tetik Açık)", [(p[2].get("entropy") or {}).get("fire") for p in xray_pts]),
                ("İtki Entropisi", [(p[2].get("entropy") or {}).get("throttle") for p in xray_pts]),
            ],
            ymin=0, x_labels=x_labels,
            note="Entropi keşif canlılığını ölçer. Manevrada 0.25–0.65 sağlıklıdır; 0'a yakınsa donuk, >0.85 ise aşırı dağınık/rastgele demektir.",
        ))

        xr_charts.append(_svg_line_chart(
            "Kritik Ağı V(s) Tehdit Kalibrasyonu",
            x_steps,
            [
                ("Tehdit YOKKEN Ort. V(s)", [(p[2].get("value_calibration") or {}).get("v_no_threat") for p in xray_pts]),
                ("Tehdit VARKEN Ort. V(s)", [(p[2].get("value_calibration") or {}).get("v_with_threat") for p in xray_pts]),
            ],
            x_labels=x_labels,
            note="Sağlıklı kritik ağı düşman füzesi havadayken (turuncu/yeşil) daha DÜŞÜK değer tahmin etmelidir. Tersi çıkarsa ödül/zaman dengesi bozuktur.",
        ))

        latest_act = ((xray_pts[-1][2].get("neuron_health") or {}).get("activation")) or "SiLU"
        if latest_act == "Tanh":
            xr_charts.append(_svg_line_chart(
                "Nöron Sağlığı — Tanh Aktivasyon Doygunluğu (%)",
                x_steps,
                [("Doygun Nöron (|h| > 0.98)", [(p[2].get("neuron_health") or {}).get("tanh_sat_pct") for p in xray_pts])],
                ymin=0, ymax=100, unit="%", x_labels=x_labels,
                refs=[(60.0, "Yüksek doygunluk uyarısı (%60)", "var(--s4)")],
                note="Tanh gizli katmanında ±1 uçlarına yapışıp gradyanı sönen nöron oranı. Yüksek değer öğrenme esnekliğini azaltır.",
            ))
        else:
            xr_charts.append(_svg_line_chart(
                f"Nöron Sağlığı — {latest_act} Sönük Nöron Oranı (%)",
                x_steps,
                [(f"Sönük Nöron (|h| < 0.01, {latest_act})", [(p[2].get("neuron_health") or {}).get("dead_pct") for p in xray_pts])],
                ymin=0, ymax=100, unit="%", x_labels=x_labels,
                refs=[(35.0, "Sönük nöron uyarısı (%35)", "var(--s4)")],
                note="LayerNorm + SiLU gizli katmanında sıfıra çok yakın kalan pasif nöron oranı. Düşük değer (%5–%20) sağlıklı aktif temsil demektir.",
            ))

        xr_charts.append(_svg_line_chart(
            "Ağırlık L2 Normu (Aktör & Kritik MLP)",
            x_steps,
            [
                ("Aktör MLP Normu", [(p[2].get("neuron_health") or {}).get("actor_weight_norm") for p in xray_pts]),
                ("Kritik MLP Normu", [(p[2].get("neuron_health") or {}).get("critic_weight_norm") for p in xray_pts]),
            ],
            ymin=0, x_labels=x_labels,
            note="Ağırlıkların kontrollü büyümesi normaldir; aşırı hızlı şişme aşırı öğrenme (overfitting) veya kararsızlık işaretidir.",
        ))

        parts.append('<h2>1. Ağ Röntgeni: KL Bağı, BC Farklılaşması, Entropi, V(s) ve Nöron Sağlığı</h2><div class="grid">' + "".join(xr_charts) + "</div>")

    # 2. 50k Mini-Sinav Seyri (varsa)
    if mini_evals:
        m_xs = [int(m["steps"]) for m in mini_evals]
        m_charts = [
            _svg_line_chart(
                "50k Mini-Sınav Nabzı (12 Gerçek C++ Maçı — Sonuç %)",
                m_xs,
                [
                    ("Düşürme (%)", [m["cpp_12"]["win_pct"] for m in mini_evals]),
                    ("Hayatta Kalma (%)", [m["cpp_12"]["survive_pct"] for m in mini_evals]),
                    ("Vurulma (%)", [m["cpp_12"]["loss_pct"] for m in mini_evals]),
                ],
                ymin=0, ymax=100, unit="%",
                note="Her 50k adımda 6 C++ pilotu × 2 geometri (12 maç) ile hızlı deterministik nabız.",
            ),
            _svg_line_chart(
                "50k Mini-Sınav Nabzı — Ortalama Ödül & Atış",
                m_xs,
                [
                    ("Ort. Ödül", [m["cpp_12"]["avg_reward"] for m in mini_evals]),
                    ("Ort. Atış / 4", [m["cpp_12"]["avg_shots"] / 4.0 for m in mini_evals]),
                ],
                note="50k çözünürlükte ödül ve normalize atış (atis / 4) seyri.",
            ),
        ]
        parts.append('<h2>2. 50k Mini-Sınav Nabzı (12 Gerçek C++)</h2><div class="grid">' + "".join(m_charts) + "</div>")

    # 3. PPO Optimizasyon Kayiplari & Canli Egitim Penceresi
    if history:
        stride = max(1, len(history) // 240)
        h_sub = history[::stride]
        if h_sub[-1] is not history[-1]:
            h_sub.append(history[-1])
        h_xs = [r["steps"] for r in h_sub]
        opt_charts = []

        if any("value_loss" in r for r in h_sub):
            opt_charts.append(_svg_line_chart(
                "PPO Kayıpları — Value Loss & Policy Loss",
                h_xs,
                [
                    ("Value Loss (Kritik Hatası)", [r.get("value_loss") for r in h_sub]),
                    ("Policy Loss", [r.get("policy_loss") for r in h_sub]),
                ],
                note="Value Loss düştükçe kritik ağı V(s) gerçek getirileri daha iyi tahmin ediyor demektir.",
            ))
            opt_charts.append(_svg_line_chart(
                "PPO Optimizasyon Sağlığı — Explained Variance & Clip Fraction (%)",
                h_xs,
                [
                    ("Explained Variance (%)", [r["explained_variance"] * 100.0 if "explained_variance" in r else None for r in h_sub]),
                    ("Clip Fraction (%)", [r["clip_fraction"] * 100.0 if "clip_fraction" in r else None for r in h_sub]),
                ],
                unit="%",
                refs=[(25.0, "Clip Fraction üst bandı (%25)", "var(--s4)")],
                note="Explained Variance %70+ ise kritik çok güçlüdür; Clip Fraction %5–25 sağlıklı, >%40 ise öğrenme hızı (lr) fazla yüksektir.",
            ))

        if any("kl_beta" in r for r in h_sub):
            opt_charts.append(_svg_line_chart(
                "Eğitim İçi KL-Çapası (β) ve Rollout KL Değeri",
                h_xs,
                [
                    ("KL Değeri (Eğitim Batch)", [r.get("kl_value") for r in h_sub]),
                    ("KL-Çapası β (×10 ölçekli)", [r["kl_beta"] * 10.0 if "kl_beta" in r else None for r in h_sub]),
                ],
                ymin=0,
                note="KL-Çapası β zamanla azalırken (×10 ölçekli; ör. 1.2 = β 0.12) eğitim içi KL değerinin kontrollü seyretmesi beklenir.",
            ))

        opt_charts.append(_svg_line_chart(
            "Canlı Eğitim Penceresi (Son 160 Bölüm) — Sonuç Oranları (%)",
            h_xs,
            [
                ("Düşürme (%)", [r["win_pct"] for r in h_sub]),
                ("Hayatta Kalma (%)", [r["survive_pct"] for r in h_sub]),
                ("Beraberlik (%)", [r["draw_pct"] for r in h_sub]),
            ],
            ymin=0, ymax=100, unit="%",
            note="Eğitim sırasında stokastik politika ile karışık rakiplere (C++ + IOSM + PFSP) karşı son 160 bölümün hareketli ortalaması.",
        ))
        opt_charts.append(_svg_line_chart(
            "Canlı Eğitim Penceresi — Ortalama Bölüm Ödülü",
            h_xs,
            [("Ortalama Ödül", [r["avg_reward"] for r in h_sub])],
            note="Son 160 eğitim bölümünün ortalama toplam ödülü.",
        ))
        opt_charts.append(_svg_line_chart(
            "Canlı Eğitim Penceresi — Düz Uçuş (%) ve Ortalama Atış",
            h_xs,
            [
                ("Düz Uçuş (%)", [r["straight_pct"] for r in h_sub]),
                ("Ort. Atış (×20 ölçekli)", [r["avg_shots"] * 20.0 for r in h_sub]),
            ],
            ymin=0, ymax=100, unit="%",
            note="Ortalama Atış aynı eksende görmek için 20 ile çarpılmıştır (ör. %80 = maç başına 4.0 füze).",
        ))

        parts.append('<h2>3. PPO Optimizasyon Kayıpları &amp; Canlı Eğitim Penceresi</h2><div class="grid">' + "".join(opt_charts) + "</div>")

    return "".join(parts) or '<div class="empty-msg">Henüz eğitim günlüğü veya röntgen verisi yok.</div>'
