"""Ayarları okur: common.yaml (aşamalar arası sabit), target_exam.yaml (sabit hedef sınavı) ve stages/<aşama>/ (her aşamanın
4 dosyası).
Bir aşama klasörü:
  scenario.yaml  sim senaryosu (sim'in kendi biçimi: başlangıç konumları, mühimmat)
  episode.yaml   bölümün örneklenmesi, süre sınırı, sınav uçuşları, önceki aşamalardan karışım
  train.yaml     karar sayısı, paralel ortam, PPO ayarları, sınav aralığı
  pilot.py       yalnız episode.yaml'da enemy_pilot yoksa: kırmızının pilotu, enemy_pilot(rng) → (pilot, rapor için açıklama);
                 pilot yerine hazır bir kontrolcü de dönebilir (ör. C++ köprüsü, otopilot_bridge.controller.CppController)
Kırmızının pilotu çoğunlukla bir pilot dosyasıdır: episode.yaml → enemy_pilot: <ad> → packages/bvr-pilots/pilotlar/<ad>.yaml.
pilot.py yalnız dosyaya sığmayan pilotlarda kalır (1_atis, 3_savunma, 8_self_play)."""
import functools
import importlib.util
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from bvr_pilots.pilot_file import doctrine_names, load_pilot_file, pilot_from_file, pilot_path
from simulator.scenario import load_scenario

PACKAGE_DIRECTORY = Path(__file__).resolve().parent
COMMON_PATH = PACKAGE_DIRECTORY / "common.yaml"
STAGES_DIRECTORY = PACKAGE_DIRECTORY / "stages"
TARGET_EXAM_PATH = PACKAGE_DIRECTORY / "target_exam.yaml"
STAGE_FILES = ("scenario.yaml", "episode.yaml", "train.yaml")   # kırmızının pilotu ayrıca: stage_pilot_file


@dataclass(frozen=True)
class RewardSettings:
    hit: float
    enemy_down: float
    no_kill: float
    miss: float
    launch: float
    aligned_launch: float
    misaligned_launch: float
    aligned_launch_ata_deg: float
    pitbull: float
    datalink: float
    datalink_lost: float
    retreat: float
    idle_step: float
    maneuver_switch: float
    throttle_switch: float = -0.002
    low_mach_threshold: float = 0.70
    low_energy: float = 0.0
    # Varsayılanlar eski davranıştır (eski common.yaml kopyaları aynı anlamla okunur); güncel değerler common.yaml'da.
    idle_exempt_in_flight: bool = True           # true: pasiflik yalnız havada hiç füze yokken; false: her adım (zaman maliyeti)
    datalink_cap: float = 0.0                    # füze başına birikebilecek en çok datalink ödülü (0: tavan yok, eski hâl)
    miss_refund: float = 0.0                     # ıskalayan füzenin datalink + pitbull ödülünün geri alınan payı (0: iade yok)
    refund_near_nm: float = 0.25                 # en yakın geçiş bu kadar ya da yakınsa iade yok
    refund_far_nm: float = 2.0                   # en yakın geçiş bu kadar ya da uzaksa tam iade (arası doğrusal)
    refund_keep_cap: float = 0.15                # ıskalayan füzede kalabilecek en çok ara ödül


@dataclass(frozen=True)
class CommonSettings:
    agent_id: str
    enemy_id: str
    missile_slots: int
    decision_ticks: int
    fire_cooldown_s: float
    fire_confirm_steps: int
    gamma: float
    test_exam_flights: int
    reward: RewardSettings
    action_set: str = "turns"                    # 9 dönüş + 3 itki + ateş (env/actions.py)
    red_version: str = "v4.1"                    # 6-7. aşama ve self-play çapa kırmızısı (pilot_v4.1)
    net_arch: list = field(default_factory=lambda: [256, 256])   # PPO aktör/kritik gizli katman boyutları
    episode_defaults: dict = field(default_factory=dict)
    training_defaults: dict = field(default_factory=dict)


# Bölümün örneklenmesi. Bant [en az, en çok]: her bölümde aralıktan düzgün seçilir; [x, x] sabit demek.
# İrtifa ve hız bandı verilmezse (None) scenario.yaml'daki değer kalır.
@dataclass(frozen=True)
class EpisodeSettings:
    start_range_nm: list                         # kırmızı mavinin tam kuzeyine bu menzilde konur
    fire_time_limit_s: float                     # bu süre dolunca (havada füze yoksa) bölüm biter
    exam_flights: int                            # aşama sınavının uçuş sayısı; başlangıç menzilleri banda eşit dağılır
    success_outcomes: list                       # başarı sayılan bölüm sonuçları, ör. [düşürdü] ya da [kaçtı, düşürdü]
    agent_heading_offset_deg: list = (0.0, 0.0)  # mavinin burnu kırmızıya bakan yönden bu kadar sapık başlar (+ sağa)
    enemy_heading_offset_deg: list = (0.0, 0.0)  # kırmızının burnu maviye bakan yönden bu kadar sapık başlar
    agent_altitude_ft: list | None = None
    enemy_altitude_ft: list | None = None
    agent_speed_kt: list | None = None
    enemy_speed_kt: list | None = None
    enemy_missiles: list | None = None           # kırmızının füze sayısı [en az, en çok] (tam sayı); None: scenario.yaml'daki
    mix: dict = field(default_factory=dict)      # {önceki aşama: oran}: eğitim bölümlerinin bu oranı o aşamadan gelir
    self_play_share: float = 0.70                # 8_self_play: havuzdan kendi modeline karşı oynama oranı (kalanı çapa)
    anchor_pilots: dict = field(default_factory=dict)    # 8_self_play: çapa pilotları {pilot dosyası adı: ağırlık} (ör. pilot_v4.1)
    enemy_pilot: str | None = None               # kırmızının pilot dosyası (bvr-pilots/pilotlar/<ad>.yaml); None: aşamanın pilot.py'si


@dataclass(frozen=True)
class TrainingSettings:
    total_timesteps: int
    n_envs: int
    seed: int
    learning_rate: float
    n_steps: int
    batch_size: int
    n_epochs: int
    ent_coef: float
    fire_entropy_scale: float                    # ateş kafasının entropi teşviki, manevranınkine göre (0: yok, 1: eşit)
    eval_interval_steps: int
    early_stop_success: float                    # aşama sınavında bu başarı oranı ve üstü geçer sayılır
    early_stop_exams: int                        # arka arkaya bu kadar geçen sınav (0. karar sınavı hariç) → aşama biter
    checkpoint_interval_steps: int
    record_exam_flights: bool                    # aşama sınavının uçuşları ucuslar/ altına kaydedilsin mi
    throttle_entropy_scale: float = 0.15         # itki kafasının entropi teşviki, manevranınkine göre (0: yok, 1: eşit)
    self_play_pool_min_success: float = 0.60     # 8_self_play: havuza girmek için en düşük aşama sınavı başarısı
    self_play_pool_size: int = 6                 # 8_self_play: havuzda tutulan en fazla model sayısı


@dataclass(frozen=True)
class Stage:
    name: str
    directory: Path
    scenario: dict                               # sim biçiminde senaryo (simulator.scenario.load_scenario)
    episode: EpisodeSettings
    training: TrainingSettings
    enemy_pilot: object                          # enemy_pilot(rng, exam_flight_index) → (pilot, açıklama)


def load_common(path=COMMON_PATH):
    data = read_yaml(path)
    common = CommonSettings(**{**data, "reward": RewardSettings(**data["reward"])})
    return common


# Sabit hedef sınavının bir uçuşu (target_exam.yaml → flights). doctrine_index: kırmızının pilot dosyasındaki doktrin sırası.
@dataclass(frozen=True)
class TargetFlight:
    range_nm: float
    doctrine: str
    agent_heading_deg: float
    enemy_heading_deg: float
    altitude_ft: float
    agent_speed_kt: float
    enemy_speed_kt: float
    doctrine_index: int


@dataclass(frozen=True)
class TargetExam:
    enemy_stage: str                             # kırmızının pilotu ve uçak / füze tipleri bu aşamadan
    enemy_missiles: int
    fire_time_limit_s: float
    success_outcomes: tuple
    flights: tuple                               # TargetFlight


# Sabit hedef sınavını okur; doktrin adları enemy_stage'in kırmızısının pilot dosyasına göre denetlenir.
@functools.cache
def load_target_exam(path=TARGET_EXAM_PATH):
    data = read_yaml(path)
    names = doctrine_names(load_pilot_file(load_stage(data["enemy_stage"]).episode.enemy_pilot))
    flights = []
    for flight in data["flights"]:
        if (flight["doctrine"] not in names):
            raise ValueError(f"target_exam.yaml: bilinmeyen doktrin {flight['doctrine']!r}; olabilecekler: {names}")
        flights.append(TargetFlight(**flight, doctrine_index=names.index(flight["doctrine"])))
    target_exam = TargetExam(enemy_stage=data["enemy_stage"], enemy_missiles=int(data["enemy_missiles"]),
                             fire_time_limit_s=float(data["fire_time_limit_s"]),
                             success_outcomes=tuple(data["success_outcomes"]), flights=tuple(flights))
    return target_exam


# Aşamayı klasöründen okur: common.yaml'daki varsayılanların üstüne aşamanın episode.yaml ve train.yaml alanlarını yazar.
# Aynı işlemde bir kez okunur (ortam her bölümde yeniden sormaz).
@functools.cache
def load_stage(stage_name):
    common = load_common()
    directory = STAGES_DIRECTORY / stage_name
    episode_data = {**common.episode_defaults, **(read_yaml(directory / "episode.yaml") or {})}
    training_data = {**common.training_defaults, **(read_yaml(directory / "train.yaml") or {})}
    episode = EpisodeSettings(**episode_data)
    if (episode.enemy_pilot is not None):
        enemy_pilot = functools.partial(pilot_from_file, episode.enemy_pilot)
    else:
        enemy_pilot = load_pilot_module(directory / "pilot.py").enemy_pilot
    stage = Stage(name=stage_name,
                  directory=directory,
                  scenario=load_scenario(directory / "scenario.yaml"),
                  episode=episode,
                  training=TrainingSettings(**training_data),
                  enemy_pilot=enemy_pilot)
    return stage


# Aşamanın kırmızısını tanımlayan dosya (eğitim kaydının ayarlar/ kopyasına girer): pilot dosyası ya da pilot.py.
def stage_pilot_file(stage):
    if (stage.episode.enemy_pilot is not None):
        return pilot_path(stage.episode.enemy_pilot)
    return stage.directory / "pilot.py"


def read_yaml(path):
    with Path(path).open(encoding="utf-8") as file:
        data = yaml.safe_load(file)
    return data


# pilot.py'yi dosya yolundan modül olarak yükler (aşama klasör adları rakamla başladığı için import edilemez).
def load_pilot_module(path):
    spec = importlib.util.spec_from_file_location(f"stage_pilot_{path.parent.name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
