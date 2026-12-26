"""Simülatörü doğrudan Python'dan kullanmak: uçak ekle, füze ekle, başlat, kontrol et, durumu oku.

    from simulator import Sim

    sim = Sim()
    mavi = sim.add_aircraft("mavi", team="Blue", lat=59.0, lon=18.0, alt_m=10000, speed_mps=300, heading_deg=0)
    mavi.add_missile("aim120c5", count=4)
    state = sim.reset()
    while not sim.done:
        mavi.fly(heading_deg=90, altitude_m=9000, throttle=0.8)
        state = sim.step()

Config dosyası, TCP ve Controller sınıfı gerekmez. Altında aynı motor vardır (simulation.Simulation); durum sözlüğü protokol v3
paketidir. Değiştirerek başlamak için: examples/sablon.py.
"""
from datetime import datetime
from pathlib import Path

from simulator.physics import earth
from simulator.recorder import Recorder
from simulator.scenario import RECORDINGS_DIRECTORY
from simulator.simulation import Simulation
from simulator.vec3 import norm3

METERS_PER_NM = 1852.0
PHYSICS_STEPS_PER_TICK = 10      # 10 × 1/120 s = 1/12 s; scenario.yaml ile aynı


class SimAircraft:
    """Sim'deki bir uçak; Sim.add_aircraft döndürür. Komutlar kalıcıdır: yenisi gelene kadar sonuncusu uygulanır."""

    def __init__(self, sim, aircraft_id, settings):
        self._sim = sim
        self._settings = settings
        self.id = aircraft_id
        self._command = None          # bu tick'te verilen komut; step'te uygulanır
        self._launches = []           # bu tick'in atış emirleri

    # =========================================================================
    # KURULUM
    # =========================================================================

    def add_missile(self, name="aim120c5", count=1):
        """Füze ekle. name: data/missiles/<ad>.yaml, define_missile ile tanımlanan ad ya da .yaml yolu. reset()'ten önce."""
        self._sim._require_not_started("add_missile")
        ammo = self._settings["ammo"]
        ammo[str(name)] = ammo.get(str(name), 0) + count
        return self

    def set_start(self, lat=None, lon=None, alt_m=None, speed_mps=None, heading_deg=None, throttle=None):
        """Başlangıç durumunu değiştir; bir sonraki reset()'te geçerli olur (ör. her bölümde başka konum)."""
        spawn = self._settings["spawn"]
        heading = None if heading_deg is None else heading_deg % 360.0
        for key, value in (("lat", lat), ("long", lon), ("alt", alt_m), ("vel", speed_mps), ("heading", heading)):
            if value is not None:
                spawn[key] = value
        if throttle is not None:
            self._settings["throttle"] = throttle

    # =========================================================================
    # KONTROL
    # =========================================================================

    def fly(self, heading_deg=None, altitude_m=None, throttle=None, g_limit=None, bank_deg=None, g=None):
        """Otopilotla uçur. Verilmeyen alan son değerinde kalır. İki biçim (karıştırılamaz):
          fly(heading_deg, altitude_m, throttle, g_limit)  yön ve irtifa hedefi
          fly(bank_deg, g, throttle)                       doğrudan yatış (+ sağ) ve yük
        throttle: 0..0.5 normal güç, 0.5..1 art yakıcı."""
        is_direct = bank_deg is not None or g is not None
        if is_direct and any(value is not None for value in (heading_deg, altitude_m, g_limit)):
            raise ValueError("fly: ya heading_deg/altitude_m/g_limit ya da bank_deg/g verin, ikisi birden olmaz.")
        last = self._last_command()
        if not is_direct and last.mode == "direct" and heading_deg is None and altitude_m is None and g_limit is None:
            is_direct = True                           # yalnız gaz değişti: kip aynı kalır
        throttle = last.throttle if throttle is None else throttle
        if is_direct:
            bank_deg = last.bank_deg if bank_deg is None else bank_deg
            g = last.g if g is None else g
            if bank_deg is None or g is None:
                raise ValueError("fly: ilk kez bank_deg ile g birlikte verilmeli.")
            item = dict(mode="direct", bank_deg=bank_deg, g=g, throttle=throttle)
        else:
            item = dict(mode="target", heading_deg=(last.heading_deg if heading_deg is None else heading_deg) % 360.0,
                        altitude_m=last.altitude_m if altitude_m is None else altitude_m, throttle=throttle,
                        g_limit=last.g_limit if g_limit is None else g_limit)
        self._set_command(item)

    def stick(self, aileron=0.0, elevator=0.0, rudder=0.0, throttle=None):
        """Ham çubuk: otopilot devre dışı. Yüzeyler −1..1: aileron + sağa yatış, elevator − çek (burun yukarı).
        F-16'da çubuk yine uçağın fly-by-wire'ından geçer. fly() çağrılınca otopilot geri gelir."""
        throttle = self._last_command().throttle if throttle is None else throttle
        self._set_command(dict(mode="stick", aileron=aileron, elevator=elevator, rudder=rudder, throttle=throttle))

    def fire(self, target, missile=None):
        """Bir füze at; bir sonraki step()'te çıkar. target: uçak ya da id. missile: füze adı (yoksa sıradaki hazır füze).
        Sonuç events'te: launch_accepted ya da launch_rejected (sebebiyle)."""
        self._sim._require_started("fire")
        target_id = target.id if isinstance(target, SimAircraft) else target
        profile = None if missile is None else self._sim._missile_profile(self.id, str(missile))
        self._launches.append(dict(id=self.id, target_id=target_id, profile=profile))

    # =========================================================================
    # DURUM
    # =========================================================================

    @property
    def state(self):
        """Uçağın paketi (protokol v3): own, weapons, contacts, warnings, rwr, events."""
        return self._sim._running("state").packet(self.id)

    @property
    def events(self):
        """Son step'te bu uçağın başına gelenler: [{type, ...}]."""
        return self.state["events"]

    @property
    def is_alive(self):
        return self._plane().is_alive

    @property
    def ammo(self):
        """Atılmamış füze sayısı."""
        return self._plane().ammo

    def range_nm(self, other):
        """Diğer uçağa gerçek mesafe, NM (sensörlerden bağımsız)."""
        return norm3(other._plane().position_ecef() - self._plane().position_ecef()) / METERS_PER_NM

    def bearing_deg(self, other):
        """Diğer uçağın gerçek kerterizi, 0..360 kuzeyden (sensörlerden bağımsız)."""
        return Simulation._bearing_deg(self._plane(), other._plane())

    # =========================================================================
    # İÇ
    # =========================================================================

    def _plane(self):
        return self._sim._running("uçak durumu").aircraft[self.id]

    def _last_command(self):
        return self._command or self._plane().command

    def _set_command(self, item):
        self._command = self._sim._running("komut").flight_command(self.id, item)   # hatalı değer burada hata verir


class Sim:
    """Simülasyon. sensors: True ise radar (menzil, notch) ve RWR çalışır; False ise herkes görünür.
    record: kayıt adı (görüntüleyicide açılır) ya da True (tarih-saat). Her reset ayrı kayıttır; aynı ad varsa _2, _3 eklenir."""

    def __init__(self, duration_s=700.0, sensors=False, record=None, recordings_directory=RECORDINGS_DIRECTORY,
                 physics_steps_per_tick=PHYSICS_STEPS_PER_TICK):
        self._scenario = dict(world=dict(duration_s=duration_s, sleep_s=0.0, sensors=sensors,
                                         physics_steps_per_tick=physics_steps_per_tick), agents={})
        self._aircraft = {}
        self._record = record
        self._recordings_directory = Path(recordings_directory)
        self._recorder = None
        self._simulation = None
        self.recording_path = None         # son kaydın klasörü

    def add_aircraft(self, aircraft_id, model="f16", team="Blue", lat=59.0, lon=18.0, alt_m=10000.0, speed_mps=300.0,
                     heading_deg=0.0, throttle=0.45, name=None):
        """Uçak ekle → SimAircraft. reset()'ten önce. model: data/aircraft/<ad>.yaml, define_aircraft ile tanımlanan ad ya da
        .yaml yolu. DİKKAT: otopilot F-16'ya göre ayarlıdır; başka bir uçakta otopilot ayarı yapılmalı (profilde control)."""
        self._require_not_started("add_aircraft")
        if aircraft_id in self._aircraft:
            raise ValueError(f"Bu id zaten var: {aircraft_id}")
        settings = dict(name=name or aircraft_id, type=str(model).replace("\\", "/").split("/")[-1].split(".")[0].upper(),
                        model=str(model), team=team, ammo={}, throttle=throttle,
                        spawn=dict(lat=lat, long=lon, alt=alt_m, vel=speed_mps, heading=heading_deg % 360.0))
        self._scenario["agents"][aircraft_id] = settings
        self._aircraft[aircraft_id] = SimAircraft(self, aircraft_id, settings)
        return self._aircraft[aircraft_id]

    # =========================================================================
    # DÖNGÜ
    # =========================================================================

    def reset(self):
        """Kurulan senaryoyu başa al → ilk durum. Tekrar çağrılabilir."""
        self.close()
        self._simulation = Simulation(self._scenario)
        for aircraft in self._aircraft.values():
            aircraft._command, aircraft._launches = None, []
        if self._record:
            self._recorder = Recorder(self._recordings_directory, scenario=self._scenario, name=self._recording_name())
            self.recording_path = self._recorder.directory
            self._recorder.record(self._simulation)
        return self.state

    def step(self):
        """Bir tick (varsayılan 1/12 s) ilerlet → yeni durum. Bitince kayıt kapanır."""
        simulation = self._running("step")
        if self.done:
            raise RuntimeError("Simülasyon bitti; yeniden başlatmak için reset() çağırın.")
        launches = [order for aircraft in self._aircraft.values() for order in aircraft._launches]
        for aircraft_id, aircraft in self._aircraft.items():
            if aircraft._command is not None:
                simulation.aircraft[aircraft_id].command = aircraft._command      # fly/stick'te doğrulandı
            aircraft._command, aircraft._launches = None, []
        simulation.step(simulation.read_flight_commands(), launches)
        if self._recorder is not None:
            self._recorder.record(simulation)
        if self.done:
            self.close()
        return self.state

    @property
    def done(self):
        """Süre doldu ya da tek takım kaldı (havada füze yokken)."""
        return self._running("done").finished()

    @property
    def time_s(self):
        """reset'ten beri geçen sim süresi."""
        simulation = self._running("time_s")
        return simulation.time_s - simulation.start_time_s

    @property
    def state(self):
        """{time_s, aircraft: {id: paket}}"""
        return dict(self._running("state").read_state(), time_s=self.time_s)

    def close(self):
        """Kaydı kapat. Sim bitince ve reset'te kendiliğinden çağrılır; yarıda bırakırken siz çağırın ya da `with Sim(...)` kullanın."""
        if self._recorder is not None:
            self._recorder.close()
            self._recorder = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    # =========================================================================
    # İÇ
    # =========================================================================

    def _running(self, what):
        self._require_started(what)
        return self._simulation

    def _require_started(self, what):
        if self._simulation is None:
            raise RuntimeError(f"{what}: önce reset() çağırın.")

    def _require_not_started(self, what):
        if self._simulation is not None:
            raise RuntimeError(f"{what}: kurulum reset()'ten önce yapılır. Başka bir kurulum için yeni bir Sim oluşturun; "
                               "yalnız başlangıç konumu değişecekse set_start() kullanın.")

    def _missile_profile(self, aircraft_id, missile):
        """fire'daki füze adı → motorun profil adı (.yaml yolu verildiyse dosya adı). Uçakta hiç yoksa hata."""
        name = missile.replace("\\", "/").split("/")[-1].removesuffix(".yaml").removesuffix(".yml")
        loaded = {m.profile.profile for m in self._simulation.aircraft[aircraft_id].missiles}
        if name not in loaded:
            raise ValueError(f"{aircraft_id}: {missile!r} füzesi yüklü değil. Yüklü olanlar: {sorted(loaded)}")
        return name

    def _recording_name(self):
        base = datetime.now().strftime("%Y%m%d_%H%M%S") if self._record is True else str(self._record)
        name, number = base, 2
        while (self._recordings_directory / name).exists():
            name, number = f"{base}_{number}", number + 1
        return name
