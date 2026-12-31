"""ajan_v5 HTML raporu icin sabitler, CSS stili, istatistik yardimcilari ve SVG grafik ureticileri."""
from __future__ import annotations

import html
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

