r"""ajan_v5 3 Sekmeli Interaktif Uzman Analiz Raporu (SVG + saf JS, sifir dis bagimlilik, acik/koyu tema).

Sekmeler:
  1. Savas & Basari                  : 60 C++ / 30 IOSM-Orta, Dort Soru, Isi Haritasi, McNemar, PFSP, Elo, Ucuslar
  2. Karar Dinamikleri (Beyin)       : 4 kafa girdi onemi, ates ozguveni & menzil profili, tehdit refleksi, manevra/itki
  3. Egitim Sagligi & Ag Rontgeni    : KL bagi, BC'den farklilasma, PPO loss/clip/EV, 3 kafa entropi, V(s) kalibrasyonu, noron sagligi

Kullanim (workspace-sade klasorunden):
  .\.venv\Scripts\python.exe projects\bvr-rl\otopilot_agent\v5\report_v5.py `
      --run-dir ajanlar\ajan_v5\runs\v5_1
"""
from __future__ import annotations

import argparse
import html
import json
import math
import re
from pathlib import Path

REFRESH_SECONDS = 60

CHART_W = 640
CHART_H = 235
ML, MR, MT, MB = 54, 18, 14, 30

SERIES_COLORS = [
    "var(--s1)", "var(--s2)", "var(--s3)", "var(--s4)",
    "var(--s5)", "var(--s6)", "var(--s7)", "var(--s8)",
]

REWARD_PART_LABELS = {
    "vurma": "Düşmanı Düşürme (+)",
    "fuze_tasarrufu": "Rafta Kalan Füze (+)",
    "vuramama": "Beraberlik / Süre Dolumu (−)",
    "takas": "Takas / İki Taraf Düştü (−)",
    "vurulma": "Vurulma / Ölüm (−)",
    "zaman": "Geçen Zaman Cezası (−)",
    "dusuk_enerji": "Düşük Hız (<0.5 Mach) (−)",
    "pbrs_enerji": "Özgül Enerji Değişimi (PBRS)",
}

OUTCOME_LABELS = {
    "win": "Düşürdü",
    "loss": "Vuruldu",
    "trade": "Takas",
    "draw": "Berabere",
}

HEAD_LABELS = {
    "manevra": "Manevra Kararı (Dönüş)",
    "itki": "İtki Kararı (Gaz)",
    "ateş": "Ateş Kararı (Tetik Açıkken)",
    "beklenti": "Beklenti V(s) (Kritik Ağı)",
}

PHASE_ORDER = (
    "tumu",
    "yaklasma",
    "atis_firsati",
    "crank_destek",
    "yakin_nez",
    "fuze_oncesi",
    "pitbull",
    "muhimmat_bitti",
)

PHASE_LABELS = {
    "tumu": "Tümü (Genel)",
    "yaklasma": "Yaklaşma (Tehdit Yok)",
    "atis_firsati": "Ateş Fırsatı (Tetik Açık)",
    "crank_destek": "Kendi Füzem Havada (Crank)",
    "yakin_nez": "Yakın / NEZ Baskısı (<0.65 Rmax)",
    "fuze_oncesi": "Füze Geliyor (Pitbull Öncesi)",
    "pitbull": "Pitbull Tehdidi (Aktif Füze!)",
    "muhimmat_bitti": "Mühimmat Bitti (Winchester)",
}

# Girdi grubu -> sabit renk (hem grup grafigi hem tekil 129 girdi cubuklari birebir ayni renk!)
GROUP_COLORS = {
    "kendim": "var(--s1)",
    "düşman uçak": "var(--s2)",
    "dusman ucak": "var(--s2)",
    "düşman füzeleri": "var(--s3)",
    "dusman fuzeleri": "var(--s3)",
    "kendi füzelerim": "var(--s4)",
    "kendi fuzelerim": "var(--s4)",
    "füze sayıları": "var(--s5)",
    "fuze sayilari": "var(--s5)",
    "son eylem": "var(--s6)",
    "son itki": "var(--s7)",
}


def _group_color(group_name: str, fallback_idx: int = 0) -> str:
    return GROUP_COLORS.get(group_name.lower(), SERIES_COLORS[fallback_idx % len(SERIES_COLORS)])

STYLE = """
:root {
  color-scheme: light dark;
  --bg: #0f172a; --card: #1e293b; --card2: #162033; --border: #334155;
  --text: #e2e8f0; --muted: #94a3b8; --grid: #293548; --axis: #64748b;
  --s1: #38bdf8; --s2: #22c55e; --s3: #f43f5e; --s4: #f59e0b;
  --s5: #a78bfa; --s6: #14b8a6; --s7: #fb7185; --s8: #eab308;
  --good: #22c55e; --warn: #f59e0b; --bad: #f43f5e;
  --heat-win: rgba(34, 197, 94, 0.25); --heat-draw: rgba(245, 158, 11, 0.22);
  --heat-trade: rgba(251, 146, 60, 0.28); --heat-loss: rgba(244, 63, 94, 0.28);
  --tip-bg: #0b1220; --tip-border: #475569;
}
@media (prefers-color-scheme: light) {
  :root {
    --bg: #f8fafc; --card: #ffffff; --card2: #f1f5f9; --border: #cbd5e1;
    --text: #0f172a; --muted: #475569; --grid: #e2e8f0; --axis: #94a3b8;
    --s1: #0284c7; --s2: #16a34a; --s3: #e11d48; --s4: #d97706;
    --s5: #7c3aed; --s6: #0d9488; --s7: #db2777; --s8: #ca8a04;
    --good: #16a34a; --warn: #d97706; --bad: #e11d48;
    --heat-win: #dcfce7; --heat-draw: #fef3c7;
    --heat-trade: #ffedd5; --heat-loss: #ffe4e6;
    --tip-bg: #0f172a; --tip-border: #334155;
  }
}
* { box-sizing: border-box; }
body {
  margin: 0; padding: 20px 28px 56px; background: var(--bg); color: var(--text);
  font: 13.5px/1.55 system-ui, "Segoe UI", Roboto, sans-serif;
}
h1 { font-size: 22px; margin: 0 0 4px; letter-spacing: -0.01em; }
h2 { font-size: 16.5px; margin: 26px 0 10px; padding-bottom: 6px; border-bottom: 1px solid var(--border); }
h3 { font-size: 14px; margin: 0 0 4px; font-weight: 600; }
.meta { color: var(--muted); font-size: 12.5px; margin-bottom: 12px; }
.main-tabs {
  display: flex; flex-wrap: wrap; gap: 8px; margin: 12px 0 16px;
  padding-bottom: 10px; border-bottom: 2px solid var(--border);
}
.main-tab {
  font: inherit; font-size: 14px; font-weight: 600; padding: 8px 16px;
  border-radius: 9px; border: 1px solid var(--border);
  background: var(--card); color: var(--muted); cursor: pointer; transition: all 0.15s ease;
}
.main-tab:hover { border-color: var(--s1); color: var(--text); }
.main-tab.active { background: var(--s1); border-color: var(--s1); color: #0b1220; }
.tab-pane { display: none; }
.tab-pane.active { display: block; }
.expert-box {
  background: var(--card); border: 1px solid var(--border); border-left: 4px solid var(--s1);
  border-radius: 10px; padding: 12px 16px; margin-bottom: 16px;
}
.expert-box h3 { margin: 0 0 6px; font-size: 14px; }
.expert-list { margin: 0; padding-left: 18px; font-size: 13px; }
.expert-list li { margin: 4px 0; }
.expert-list li.good::marker { color: var(--good); }
.expert-list li.warn::marker { color: var(--warn); }
.expert-list li.bad::marker { color: var(--bad); }
.tag-good { color: var(--good); font-weight: 600; }
.tag-warn { color: var(--warn); font-weight: 600; }
.tag-bad { color: var(--bad); font-weight: 600; }
.kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px; margin-bottom: 16px; }
.kpi {
  background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px;
}
.kpi .label { font-size: 11.5px; color: var(--muted); font-weight: 600; }
.kpi .val { font-size: 21px; font-weight: 700; margin: 3px 0; }
.kpi .sub { font-size: 11.5px; color: var(--muted); }
.good { color: var(--good); } .warn { color: var(--warn); } .bad { color: var(--bad); }
.grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(540px, 1fr)); gap: 16px; }
.card {
  background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px;
}
.card + .card { margin-top: 16px; }
.card .note { font-size: 12px; color: var(--muted); margin: 0 0 8px; line-height: 1.45; }
.card-head { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px; margin-bottom: 4px; }
.card-head h3 { margin: 0; }
.pill-bar { display: flex; flex-wrap: wrap; gap: 5px; align-items: center; }
.pill {
  font: inherit; font-size: 11.5px; padding: 3px 9px; border-radius: 999px;
  border: 1px solid var(--border); background: var(--card2); color: var(--muted);
  cursor: pointer; transition: all 0.15s ease;
}
.pill:hover { border-color: var(--s1); color: var(--text); }
.pill.active { background: var(--s1); border-color: var(--s1); color: #0b1220; font-weight: 600; }
.sel-box {
  font: inherit; font-size: 12px; padding: 3px 8px; border-radius: 6px;
  border: 1px solid var(--border); background: var(--card2); color: var(--text); cursor: pointer;
}
svg { width: 100%; height: auto; display: block; overflow: visible; }
svg text { fill: var(--muted); font-size: 10.5px; font-family: system-ui, "Segoe UI", sans-serif; user-select: none; }
.v5-series { transition: opacity 0.16s ease; cursor: pointer; }
.v5-series .v5-line { transition: stroke-width 0.16s ease; }
.v5-series.dim { opacity: 0.15; }
.v5-series.bright .v5-line { stroke-width: 3.4; }
.v5-series.hidden { display: none; }
.v5-bar { transition: opacity 0.14s ease, filter 0.14s ease; cursor: pointer; }
.v5-bar.dim { opacity: 0.18; }
.v5-bar:hover { filter: brightness(1.18); }
.legend { display: flex; flex-wrap: wrap; gap: 6px 14px; font-size: 12px; margin-top: 8px; }
.leg-item {
  display: inline-flex; align-items: center; gap: 5px; cursor: pointer;
  padding: 2px 5px; border-radius: 5px; transition: opacity 0.15s ease, background 0.15s ease;
  user-select: none;
}
.leg-item:hover { background: var(--card2); }
.leg-item.dim { opacity: 0.35; }
.leg-item.off { opacity: 0.35; text-decoration: line-through; }
.legend i { width: 10px; height: 10px; border-radius: 2px; display: inline-block; }
.legend i.dash { height: 0; border-top: 2px dashed var(--muted); border-radius: 0; }
.scroll { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; font-size: 12.5px; margin-top: 6px; }
th, td { padding: 6px 9px; border-bottom: 1px solid var(--grid); text-align: right; white-space: nowrap; }
th { color: var(--muted); font-weight: 600; background: var(--card2); position: sticky; top: 0; }
th.left, td.left { text-align: left; }
td.center, th.center { text-align: center; }
tr.hl td { background: rgba(56, 189, 248, 0.09); font-weight: 600; }
tr.base td { background: rgba(34, 197, 94, 0.09); }
td.h-win { background: var(--heat-win); font-weight: 600; }
td.h-draw { background: var(--heat-draw); }
td.h-trade { background: var(--heat-trade); }
td.h-loss { background: var(--heat-loss); }
.bar-wrap { display: flex; align-items: center; gap: 8px; }
.bar-bg { flex: 1; height: 9px; background: var(--grid); border-radius: 4px; overflow: hidden; min-width: 90px; }
.bar-fill { height: 100%; border-radius: 4px; }
.badge {
  display: inline-block; font-size: 10.5px; padding: 1px 6px; border-radius: 4px;
  font-weight: 600; margin-right: 6px;
}
.b-cpp { background: rgba(56, 189, 248, 0.18); color: var(--s1); }
.b-iosm { background: rgba(167, 139, 250, 0.20); color: var(--s5); }
.b-sp { background: rgba(245, 158, 11, 0.20); color: var(--s4); }
details {
  margin: 12px 0; background: var(--card); border: 1px solid var(--border);
  border-radius: 10px; padding: 10px 14px;
}
summary { cursor: pointer; font-weight: 600; font-size: 13.5px; }
.glossary { margin: 8px 0 0; padding-left: 18px; font-size: 12.5px; color: var(--muted); }
.glossary li { margin: 4px 0; }
.glossary b { color: var(--text); }
.empty-msg { color: var(--muted); padding: 18px; background: var(--card); border: 1px dashed var(--border); border-radius: 10px; }
#v5-tip {
  position: fixed; z-index: 9999; pointer-events: none; display: none;
  background: var(--tip-bg); color: #f8fafc; border: 1px solid var(--tip-border);
  border-radius: 7px; padding: 7px 10px; font-size: 12px; line-height: 1.4;
  box-shadow: 0 8px 24px rgba(0, 0, 0, 0.35); max-width: 320px;
}
#v5-tip .t-title { font-weight: 700; margin-bottom: 2px; }
#v5-tip .t-val { color: #38bdf8; font-weight: 600; }
"""

SCRIPT = """
(function() {
  // 0. Ana 3 sekme degistirici (URL hash ile yenilemede korunur)
  const mainBtns = Array.from(document.querySelectorAll('.main-tab'));
  const mainPanes = Array.from(document.querySelectorAll('.tab-pane'));
  function activateMainTab(id) {
    if (!mainPanes.some(p => p.id === id)) id = mainPanes[0]?.id;
    mainBtns.forEach(b => b.classList.toggle('active', b.getAttribute('data-tab') === id));
    mainPanes.forEach(p => p.classList.toggle('active', p.id === id));
    if (id && history.replaceState) history.replaceState(null, '', '#' + id);
  }
  mainBtns.forEach(b => b.addEventListener('click', () => activateMainTab(b.getAttribute('data-tab'))));
  const initHash = (window.location.hash || '').replace('#', '');
  activateMainTab(initHash || 'tab-savas');

  // 0b. Isteye bagli otomatik yenileme (varsayilan KAPALI; acilirsa scroll konumunu korur)
  const autoKey = 'v5_auto_refresh_' + window.location.pathname;
  const scrollKey = 'v5_scroll_y_' + window.location.pathname;
  const savedY = sessionStorage.getItem(scrollKey);
  if (savedY !== null) {
    sessionStorage.removeItem(scrollKey);
    window.scrollTo(0, parseInt(savedY, 10) || 0);
  }
  const autoChk = document.getElementById('v5-auto-refresh');
  const reloadBtn = document.getElementById('v5-reload-btn');
  let refreshTimer = null;
  function doReload() {
    sessionStorage.setItem(scrollKey, String(window.scrollY));
    window.location.reload();
  }
  if (reloadBtn) reloadBtn.addEventListener('click', doReload);
  if (autoChk) {
    autoChk.checked = localStorage.getItem(autoKey) === '1';
    function syncTimer() {
      if (refreshTimer) { clearInterval(refreshTimer); refreshTimer = null; }
      if (autoChk.checked) refreshTimer = setInterval(doReload, 60000);
    }
    autoChk.addEventListener('change', function() {
      localStorage.setItem(autoKey, autoChk.checked ? '1' : '0');
      syncTimer();
    });
    syncTimer();
  }

  // 1. Floating tooltip
  const tip = document.getElementById('v5-tip');
  function showTip(ev, title, body) {
    tip.innerHTML = '<div class="t-title">' + title + '</div><div class="t-val">' + body + '</div>';
    tip.style.display = 'block';
    moveTip(ev);
  }
  function moveTip(ev) {
    if (tip.style.display !== 'block') return;
    const pad = 14;
    let x = ev.clientX + pad, y = ev.clientY + pad;
    const r = tip.getBoundingClientRect();
    if (x + r.width > window.innerWidth - 8) x = ev.clientX - r.width - pad;
    if (y + r.height > window.innerHeight - 8) y = ev.clientY - r.height - pad;
    tip.style.left = Math.max(6, x) + 'px';
    tip.style.top = Math.max(6, y) + 'px';
  }
  function hideTip() { tip.style.display = 'none'; }
  document.addEventListener('mouseover', function(ev) {
    const el = ev.target.closest('[data-tip-title]');
    if (el) showTip(ev, el.getAttribute('data-tip-title'), el.getAttribute('data-tip-val') || '');
  });
  document.addEventListener('mousemove', moveTip);
  document.addEventListener('mouseout', function(ev) {
    if (ev.target.closest('[data-tip-title]')) hideTip();
  });

  // 2. Seri vurgulama (hover) + lejant tiklama (gizle/goster)
  document.querySelectorAll('.v5-chart-box').forEach(function(box) {
    function setHover(si) {
      const has = si !== null;
      box.querySelectorAll('.v5-series, .v5-bar').forEach(function(el) {
        const match = el.getAttribute('data-si') === String(si);
        el.classList.toggle('bright', has && match);
        el.classList.toggle('dim', has && !match);
      });
      box.querySelectorAll('.leg-item[data-si]').forEach(function(el) {
        const match = el.getAttribute('data-si') === String(si);
        el.classList.toggle('dim', has && !match);
      });
    }
    box.querySelectorAll('.v5-series, .v5-bar, .leg-item[data-si]').forEach(function(el) {
      const si = el.getAttribute('data-si');
      el.addEventListener('mouseenter', function() { setHover(si); });
      el.addEventListener('mouseleave', function() { setHover(null); });
    });
    box.querySelectorAll('.leg-item[data-si]').forEach(function(leg) {
      leg.addEventListener('click', function() {
        const si = leg.getAttribute('data-si');
        const off = leg.classList.toggle('off');
        box.querySelectorAll('.v5-series[data-si="' + si + '"], .v5-bar[data-si="' + si + '"]').forEach(function(el) {
          el.classList.toggle('hidden', off);
        });
      });
    });
  });

  // 3. Alt panel degistiriciler (rakip secici, isi haritasi, kafa secici)
  document.querySelectorAll('[data-switcher]').forEach(function(wrap) {
    const panels = Array.from(wrap.querySelectorAll(':scope > .v5-switch-panel'));
    const pills = Array.from(wrap.querySelectorAll(':scope > .card-head .pill[data-target], :scope > .pill-bar .pill[data-target]'));
    const sel = wrap.querySelector(':scope > .card-head select[data-switch-select]');
    const prevBtn = wrap.querySelector(':scope > .card-head [data-step-prev]');
    const nextBtn = wrap.querySelector(':scope > .card-head [data-step-next]');
    let keys = panels.map(p => p.getAttribute('data-panel'));
    let cur = keys[keys.length - 1];
    const initPanel = wrap.getAttribute('data-init-panel');
    if (initPanel && keys.includes(initPanel)) cur = initPanel;

    function activate(key) {
      cur = key;
      panels.forEach(p => { p.style.display = (p.getAttribute('data-panel') === key) ? '' : 'none'; });
      pills.forEach(b => { b.classList.toggle('active', b.getAttribute('data-target') === key); });
      if (sel) sel.value = key;
    }
    pills.forEach(b => b.addEventListener('click', () => activate(b.getAttribute('data-target'))));
    if (sel) sel.addEventListener('change', () => activate(sel.value));
    if (prevBtn) prevBtn.addEventListener('click', () => {
      const idx = keys.indexOf(cur);
      if (idx > 0) activate(keys[idx - 1]);
    });
    if (nextBtn) nextBtn.addEventListener('click', () => {
      const idx = keys.indexOf(cur);
      if (idx >= 0 && idx < keys.length - 1) activate(keys[idx + 1]);
    });
    activate(cur);
  });

  // 4. PFSP kategori filtresi
  document.querySelectorAll('[data-pfsp-filter]').forEach(function(bar) {
    const tbl = bar.closest('.card').querySelector('table tbody');
    bar.querySelectorAll('.pill').forEach(function(btn) {
      btn.addEventListener('click', function() {
        const cat = btn.getAttribute('data-cat');
        bar.querySelectorAll('.pill').forEach(b => b.classList.toggle('active', b === btn));
        tbl.querySelectorAll('tr').forEach(function(tr) {
          tr.style.display = (cat === 'all' || tr.getAttribute('data-cat') === cat) ? '' : 'none';
        });
      });
    });
  });
})();
"""


def _esc(s: object) -> str:
    return html.escape(str(s))


def _wilson_pct(k: int, n: int, with_ci: bool = True) -> str:
    if n <= 0:
        return "—"
    p = k / n
    if not with_ci:
        return f"%{p * 100:.1f}"
    z = 1.959964
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    lo = max(0.0, center - half) * 100.0
    hi = min(1.0, center + half) * 100.0
    return f"%{p * 100:.1f} [{lo:.0f}–{hi:.0f}]"


def _mcnemar_exact(only_a: int, only_b: int) -> float:
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def _fmt_step_short(step: int) -> str:
    if step == 0:
        return "BC Başlangıç"
    if step >= 1_000_000:
        return f"{step / 1_000_000:.2f}M"
    if step >= 1_000:
        return f"{step // 1000} bin"
    return str(step)


def _fmt_step_long(step: int) -> str:
    if step == 0:
        return "BC Başlangıç (0 adım)"
    if step >= 1_000_000:
        return f"{step / 1_000_000:.2f}M adım"
    if step >= 1_000:
        return f"{step // 1000} bin adım"
    return f"{step} adım"


def _step_from_karne_name(path: Path) -> int:
    name = path.stem.replace(".karne", "")
    if "bc_init" in name or "bc_baslangic" in name:
        return 0
    m = re.search(r"(\d+)\s*k", name, re.IGNORECASE)
    if m:
        return int(m.group(1)) * 1000
    m2 = re.search(r"(\d+)", name)
    return int(m2.group(1)) if m2 else 0


def _format_pfsp_tag(tag: str) -> tuple[str, str, str]:
    if tag.startswith("cpp:"):
        return "cpp", "Gerçek C++", tag[4:]
    if tag.startswith("iosm:"):
        rest = tag[5:].replace("iosm_", "")
        m = re.match(r"(.+)_ep(\d+)$", rest)
        if m:
            ep = int(m.group(2))
            lvl = "acemi" if ep <= 4 else ("orta" if ep <= 12 else "usta")
            return "iosm", "BC-IOSM", f"{m.group(1)} ({ep}. epoch · {lvl})"
        return "iosm", "BC-IOSM", rest
    if tag.startswith("sp:"):
        rest = tag[3:].replace("sp_", "")
        return "sp", "Self-Play", f"Kendi kopyası ({rest} adım)"
    return "other", "Diğer", tag


def _render_line_svg(
    xs: list[int],
    series: list[tuple[str, list[float | None]]],
    *,
    ymin: float | None = None,
    ymax: float | None = None,
    unit: str = "",
    refs: list[tuple[float, str, str]] | None = None,
    x_labels: list[str] | None = None,
    colors: list[str] | None = None,
) -> tuple[str, str]:
    flat = [v for _, ys in series for v in ys if v is not None]
    if refs:
        flat.extend(r[0] for r in refs)
    if not xs or not flat:
        return "", ""

    lo = min(flat) if ymin is None else ymin
    hi = max(flat) if ymax is None else ymax
    if hi - lo < 1e-6:
        lo -= 1.0
        hi += 1.0
    elif ymin is None or ymax is None:
        pad = (hi - lo) * 0.08
        if ymin is None:
            lo -= pad
        if ymax is None:
            hi += pad

    pw = CHART_W - ML - MR
    ph = CHART_H - MT - MB
    xmin, xmax = min(xs), max(xs)
    xspan = max(1, xmax - xmin)

    def px(x: int) -> float:
        return ML + (x - xmin) / xspan * pw if len(xs) > 1 else ML + pw / 2

    def py(y: float) -> float:
        clamped = max(lo, min(hi, y))
        return MT + ph - (clamped - lo) / (hi - lo) * ph

    svg = [f'<svg viewBox="0 0 {CHART_W} {CHART_H}">']
    for i in range(5):
        frac = i / 4.0
        yv = lo + (hi - lo) * frac
        yy = MT + ph - frac * ph
        svg.append(f'<line x1="{ML}" y1="{yy:.1f}" x2="{CHART_W - MR}" y2="{yy:.1f}" stroke="var(--grid)" stroke-width="1"/>')
        lbl = f"%{yv:.0f}" if unit == "%" else f"{yv:.2f}{unit}"
        svg.append(f'<text x="{ML - 6}" y="{yy + 3.5:.1f}" text-anchor="end">{_esc(lbl)}</text>')

    svg.append(f'<line x1="{ML}" y1="{MT + ph}" x2="{CHART_W - MR}" y2="{MT + ph}" stroke="var(--axis)"/>')
    svg.append(f'<line x1="{ML}" y1="{MT}" x2="{ML}" y2="{MT + ph}" stroke="var(--axis)"/>')

    n_ticks = min(7, len(xs))
    if n_ticks > 0:
        idxs = sorted({round(i * (len(xs) - 1) / max(1, n_ticks - 1)) for i in range(n_ticks)})
        for idx in idxs:
            xx = px(xs[idx])
            lbl = x_labels[idx] if x_labels else _fmt_step_short(xs[idx])
            svg.append(f'<text x="{xx:.1f}" y="{CHART_H - 8}" text-anchor="middle">{_esc(lbl)}</text>')

    if refs:
        for val, rlabel, rcolor in refs:
            yy = py(val)
            svg.append(
                f'<line x1="{ML}" y1="{yy:.1f}" x2="{CHART_W - MR}" y2="{yy:.1f}" '
                f'stroke="{rcolor}" stroke-width="1.4" stroke-dasharray="5,4" opacity="0.85" '
                f'data-tip-title="Referans" data-tip-val="{_esc(rlabel)}"/>'
            )

    leg_items = []
    for si, (label, ys) in enumerate(series):
        col = colors[si] if (colors and si < len(colors)) else SERIES_COLORS[si % len(SERIES_COLORS)]
        pts = []
        circles = []
        for idx, (x, y) in enumerate(zip(xs, ys)):
            if y is None:
                continue
            xx, yy = px(x), py(y)
            pts.append(f"{xx:.1f},{yy:.1f}")
            xl = x_labels[idx] if x_labels else _fmt_step_short(x)
            val_str = f"%{y:.1f}" if unit == "%" else f"{y:+.3f}{unit}"
            if len(xs) <= 45:
                circles.append(
                    f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="3.6" fill="{col}" stroke="var(--card)" stroke-width="1.5"/>'
                    f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="10" fill="transparent" '
                    f'data-tip-title="{_esc(label)} · {_esc(xl)}" data-tip-val="{_esc(val_str)}"/>'
                )
            elif idx % max(1, len(xs) // 40) == 0 or idx == len(xs) - 1:
                circles.append(
                    f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="7" fill="transparent" '
                    f'data-tip-title="{_esc(label)} · {_esc(xl)}" data-tip-val="{_esc(val_str)}"/>'
                )
        if pts:
            svg.append(f'<g class="v5-series" data-si="{si}">')
            svg.append(f'<polyline class="v5-line" fill="none" stroke="{col}" stroke-width="2.2" stroke-linejoin="round" points="{" ".join(pts)}"/>')
            svg.append(f'<polyline fill="none" stroke="transparent" stroke-width="12" points="{" ".join(pts)}"/>')
            svg.extend(circles)
            svg.append("</g>")
        leg_items.append(f'<span class="leg-item" data-si="{si}" title="Üzerine gel: vurgula · Tıkla: gizle/göster"><i style="background:{col}"></i>{_esc(label)}</span>')

    if refs:
        for _, rlabel, rcolor in refs:
            leg_items.append(f'<span class="leg-item"><i class="dash" style="border-color:{rcolor}"></i>{_esc(rlabel)}</span>')

    svg.append("</svg>")
    return "".join(svg), f'<div class="legend">{"".join(leg_items)}</div>'


def _svg_line_chart(
    title: str,
    xs: list[int],
    series: list[tuple[str, list[float | None]]],
    *,
    ymin: float | None = None,
    ymax: float | None = None,
    unit: str = "",
    note: str = "",
    refs: list[tuple[float, str, str]] | None = None,
    x_labels: list[str] | None = None,
    colors: list[str] | None = None,
) -> str:
    svg_html, leg_html = _render_line_svg(xs, series, ymin=ymin, ymax=ymax, unit=unit, refs=refs, x_labels=x_labels, colors=colors)
    if not svg_html:
        return ""
    note_html = f'<div class="note">{_esc(note)}</div>' if note else ""
    return f'<div class="card v5-chart-box"><h3>{_esc(title)}</h3>{note_html}{svg_html}{leg_html}</div>'


def _svg_switchable_result_chart(
    title: str,
    battery_key: str,
    exams: list[tuple[int, str, str, dict]],
    *,
    note: str = "",
    include_trade: bool = True,
) -> str:
    if not exams:
        return ""
    ex_steps = [e[0] for e in exams]
    ex_labels = [e[1] for e in exams]
    opps = sorted({o for _, _, _, d in exams for o in (d.get(battery_key) or {}).get("by_opp", {}).keys()})
    if not opps:
        return ""

    options = [("__all__", "Tümü (Toplam)")] + [(o, o) for o in opps]
    opt_html = "".join(f'<option value="{_esc(k)}">{_esc(lbl)}</option>' for k, lbl in options)
    panels = []
    for key, _ in options:
        tots = []
        for _, _, _, d in exams:
            sec = d.get(battery_key) or {}
            tots.append(sec.get("total") if key == "__all__" else (sec.get("by_opp") or {}).get(key))
        series = [
            ("Düşürme (%)", [t["win_pct"] if t else None for t in tots]),
            ("Hayatta Kalma (%)", [t["survive_pct"] if t else None for t in tots]),
            ("Vurulma / Ölüm (%)", [t["loss_pct"] if t else None for t in tots]),
            ("Beraberlik (%)", [t["draw_pct"] if t else None for t in tots]),
        ]
        if include_trade:
            series.append(("Takas (%)", [t["trade_pct"] if t else None for t in tots]))
        bc_ref = tots[0]["win_pct"] if (exams[0][0] == 0 and tots[0] is not None) else None
        refs = [(bc_ref, f"BC Başlangıç Düşürme (%{bc_ref:.1f})", "var(--s2)")] if bc_ref is not None else None
        svg_html, leg_html = _render_line_svg(ex_steps, series, ymin=0, ymax=100, unit="%", refs=refs, x_labels=ex_labels)
        panels.append(f'<div class="v5-switch-panel v5-chart-box" data-panel="{_esc(key)}">{svg_html}{leg_html}</div>')

    note_html = f'<div class="note">{_esc(note)}</div>' if note else ""
    return (
        f'<div class="card" data-switcher="1" data-init-panel="__all__">'
        f'<div class="card-head"><h3>{_esc(title)}</h3>'
        f'<label style="font-size:12px;color:var(--muted)">Rakip: <select class="sel-box" data-switch-select="1">{opt_html}</select></label>'
        f'</div>{note_html}{"".join(panels)}</div>'
    )


def _svg_stacked_bar_chart(
    title: str,
    x_labels: list[str],
    series: list[tuple[str, list[float]]],
    *,
    note: str = "",
    percent: bool = False,
) -> str:
    if not x_labels or not series:
        return ""
    n = len(x_labels)
    pos_totals = [sum(max(0.0, ys[i]) for _, ys in series) for i in range(n)]
    neg_totals = [sum(min(0.0, ys[i]) for _, ys in series) for i in range(n)]
    lo = 0.0 if percent else min(0.0, min(neg_totals) * 1.08)
    hi = 100.0 if percent else max(0.05, max(pos_totals) * 1.08)

    pw = CHART_W - ML - MR
    ph = CHART_H - MT - MB

    def py(v: float) -> float:
        return MT + ph - (v - lo) / max(1e-6, hi - lo) * ph

    svg = [f'<svg viewBox="0 0 {CHART_W} {CHART_H}">']
    for i in range(5):
        frac = i / 4.0
        yv = lo + (hi - lo) * frac
        yy = py(yv)
        svg.append(f'<line x1="{ML}" y1="{yy:.1f}" x2="{CHART_W - MR}" y2="{yy:.1f}" stroke="var(--grid)"/>')
        lbl = f"%{yv:.0f}" if percent else f"{yv:+.2f}"
        svg.append(f'<text x="{ML - 6}" y="{yy + 3.5:.1f}" text-anchor="end">{_esc(lbl)}</text>')

    y0 = py(0.0)
    svg.append(f'<line x1="{ML}" y1="{y0:.1f}" x2="{CHART_W - MR}" y2="{y0:.1f}" stroke="var(--axis)" stroke-width="1.2"/>')

    slot_w = pw / max(1, n)
    bar_w = min(44.0, slot_w * 0.65)
    for i in range(n):
        cx = ML + (i + 0.5) * slot_w
        bx = cx - bar_w / 2
        pos_acc, neg_acc = 0.0, 0.0
        for si, (label, ys) in enumerate(series):
            val = ys[i]
            if abs(val) < 1e-6:
                continue
            col = SERIES_COLORS[si % len(SERIES_COLORS)]
            if val >= 0:
                top, bot = py(pos_acc + val), py(pos_acc)
                pos_acc += val
            else:
                top, bot = py(neg_acc), py(neg_acc + val)
                neg_acc += val
            h = max(1.0, bot - top)
            vstr = f"%{val:.1f}" if percent else f"{val:+.3f}"
            svg.append(
                f'<rect class="v5-bar" data-si="{si}" x="{bx:.1f}" y="{top:.1f}" width="{bar_w:.1f}" height="{h:.1f}" '
                f'fill="{col}" rx="2" data-tip-title="{_esc(label)} · {_esc(x_labels[i])}" data-tip-val="{_esc(vstr)}"/>'
            )
        if n <= 14 or i % max(1, n // 10) == 0 or i == n - 1:
            svg.append(f'<text x="{cx:.1f}" y="{CHART_H - 8}" text-anchor="middle">{_esc(x_labels[i])}</text>')

    svg.append("</svg>")
    leg = "".join(
        f'<span class="leg-item" data-si="{si}" title="Üzerine gel: vurgula · Tıkla: gizle/göster">'
        f'<i style="background:{SERIES_COLORS[si % len(SERIES_COLORS)]}"></i>{_esc(lbl)}</span>'
        for si, (lbl, _) in enumerate(series)
    )
    note_html = f'<div class="note">{_esc(note)}</div>' if note else ""
    return f'<div class="card v5-chart-box"><h3>{_esc(title)}</h3>{note_html}{"".join(svg)}<div class="legend">{leg}</div></div>'


def _all_features_card(title: str, items: list[dict], *, note: str = "") -> str:
    """Tum 129 tekil girdiyi grup rengiyle eslesmis yatay cubuklar olarak gosterir (ilk 15 + tam liste)."""
    if not items:
        return ""
    vmax = max(1e-6, max(float(it["pct"]) for it in items))

    def _rows(sub_items: list[dict], start_rank: int) -> str:
        out = []
        for idx, it in enumerate(sub_items, start_rank):
            grp = it.get("group") or (it["feature"].split(":", 1)[0].strip() if ":" in it["feature"] else "")
            col = _group_color(grp, idx)
            val = float(it["pct"])
            w = min(100.0, val / vmax * 100.0)
            dim_cls = " style='opacity:0.45'" if val < 0.05 else ""
            out.append(
                f"<tr{dim_cls}><td style='width:28px;color:var(--muted)'>{idx}</td>"
                f"<td class='left'><span style='display:inline-block;width:9px;height:9px;border-radius:2px;background:{col};margin-right:6px'></span>{_esc(it['feature'])}</td>"
                f"<td style='width:46%'><div class='bar-wrap'><div class='bar-bg'>"
                f"<div class='bar-fill' style='width:{w:.1f}%;background:{col}'></div></div>"
                f"<span>%{val:5.2f}</span></div></td></tr>"
            )
        return "".join(out)

    top_html = f"<table><tbody>{_rows(items[:15], 1)}</tbody></table>"
    rest_html = ""
    if len(items) > 15:
        rest_html = (
            f"<details style='margin-top:8px'><summary>Kalan {len(items) - 15} girdiyi göster (toplam {len(items)} girdi)</summary>"
            f"<div class='scroll' style='max-height:420px;overflow-y:auto'><table><tbody>{_rows(items[15:], 16)}</tbody></table></div></details>"
        )
    note_html = f'<div class="note">{_esc(note)}</div>' if note else ""
    return f'<div class="card"><h3>{_esc(title)}</h3>{note_html}{top_html}{rest_html}</div>'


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
        models_dir = run_dir.parent.parent / "models"
        for cand in (models_dir / "bc_baslangic_karne.json", models_dir / "karne_bc_init" / "karne.json"):
            if cand.is_file():
                bc_karne_path = cand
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
    for cand in (run_dir / "elo_sonuclar.json", run_dir.parent.parent / "eval" / "elo_league" / "elo_sonuclar.json"):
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
