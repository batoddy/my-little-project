"""Kaçan hedefe karşı GERÇEK İSABET menzili taraması (tam sim, sensors=False, iki gerçek F-16).
Atan: kuzeyde, aynı irtifada, shooter_mps hızında, MRT (0.5); ilk adımda atar, sonra burnu hedefte (destek).
Hedef: güneyde, sırtı atana dönük, düz kaçar, gazı thr. İsabet: sim'in missile_hit olayı (menzil_tarama.py'nin "erişim"
kriteri değil). Her senaryoda 1 NM adımlı kaba tarama, sonra 0.2 NM'ye ikiye bölme; sonuç mesafeye göre tek yönlü mü denetlenir.
Sonuç: bvr_pilots.engagement.AIM120C_KILL_COLD (art yakıcısız, atan 583 kt satırlarına uydurulur).

Depo kökünden:  .venv/Scripts/python.exe packages/bvr-sim/simulator/tools/isabet_menzili.py [çıktı.csv]
Varsayılan çıktı: projects/otopilot-cpp/olcumler/r_cold/isabet_menzili.csv"""
import csv, math, sys, time
from multiprocessing import Pool
from simulator import Sim
NM, R_EARTH, KT = 1852.0, 6371000.0, 1852.0 / 3600.0

def fly_once(alt_m, target_mps, thr, range_nm, shooter_mps):
    sim = Sim(duration_s=400.0, sensors=False)
    d_lat = math.degrees(range_nm * NM / (R_EARTH + alt_m))
    red = sim.add_aircraft("red", team="Red", lat=59.0 + d_lat, lon=18.0, alt_m=alt_m, speed_mps=shooter_mps, heading_deg=180.0, throttle=0.5)
    blue = sim.add_aircraft("blue", team="Blue", lat=59.0, lon=18.0, alt_m=alt_m, speed_mps=target_mps, heading_deg=180.0, throttle=thr)
    red.add_missile("aim120c5", count=1)
    sim.reset(); red.fire(blue)
    speeds = []
    try:
        while not sim.done:
            red.fly(heading_deg=red.bearing_deg(blue), altitude_m=alt_m, throttle=0.5)
            blue.fly(heading_deg=180.0, altitude_m=alt_m, throttle=thr)
            st = sim.step()
            speeds.append(st["aircraft"]["blue"]["own"]["kinematics"]["tas_mps"] / KT)
            for e in st["aircraft"]["red"]["events"]:
                if e["type"] == "launch_rejected": return None, 0.0, 0.0
                if e["type"] in ("missile_hit", "missile_lost"):
                    return e["type"] == "missile_hit", sim.time_s, sum(speeds) / len(speeds)
    finally:
        sim.close()
    return False, 0.0, 0.0

def boundary(args):
    alt_m, target_mps, thr, shooter_mps = args
    t0 = time.time(); hits = []
    last_hit, first_miss, info = None, None, None
    for r in range(2, 41):                       # kaba: 1 NM adım
        hit, t, v = fly_once(alt_m, target_mps, thr, float(r), shooter_mps)
        hits.append((r, hit))
        if hit: last_hit, info = float(r), (t, v)
        elif last_hit is not None and first_miss is None: first_miss = float(r)
        if first_miss is not None and r >= first_miss + 3: break
    if last_hit is None: return (*args, None, None, None, None, time.time() - t0)
    nonmono = any(h for r, h in hits if first_miss and r > first_miss)
    lo, hi = last_hit, (first_miss or last_hit + 1)
    while hi - lo > 0.2:                          # ikiye bölme
        mid = 0.5 * (lo + hi); hit, t, v = fly_once(alt_m, target_mps, thr, mid, shooter_mps)
        if hit: lo, info = mid, (t, v)
        else: hi = mid
    return (*args, round(lo, 2), round(info[0], 1), round(info[1], 0), nonmono, round(time.time() - t0))

if __name__ == "__main__":
    grid = [(a, v, thr, 300.0) for a in (5000, 7000, 9000, 11000) for v in (250.0, 300.0, 350.0) for thr in (0.5, 1.0)]
    grid += [(9000, 300.0, thr, 350.0) for thr in (0.5, 1.0)] + [(5000, 300.0, thr, 350.0) for thr in (0.5, 1.0)]
    out = sys.argv[1] if (len(sys.argv) > 1) else "projects/otopilot-cpp/olcumler/r_cold/isabet_menzili.csv"
    with Pool(12) as pool, open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["alt_m", "target_mps", "target_throttle", "shooter_mps", "kill_range_nm", "flight_s", "target_avg_kt", "non_monotonic", "wall_s"])
        for row in pool.imap_unordered(boundary, grid):
            w.writerow(row); f.flush(); print(row, flush=True)
