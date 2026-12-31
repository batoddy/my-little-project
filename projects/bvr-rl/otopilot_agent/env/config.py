"""Tek YAML dosyasiyla (config.yaml) ajan egitim, ortam, sensor, mimari, odul ve rakip yapilandirmasi.

--config verilmezse mevcut v5 (sensörsuz MLP, 50-90 NM) varsayilanlari uretilir;
boylece v5 komutlari (DEVAM_KOMUTU_v5_3.txt) hic degismeden calismaya devam eder.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from otopilot_agent.env.reward import V5RewardConfig

DEFAULT_TICK_S = 1.0 / 12.0


@dataclass
class SensorSettings:
    radar_tarama_suresi_sn: float = 0.0
    rwr_tespit_menzili_nm: float = 110.0
    fuze_uyari_modu: str = "motor_yanarken_yon"     # "yok" | "motor_yanarken_yon"
    fuze_motor_tespit_menzili_nm: float = 30.0
    asagi_bakis_notch_esigi_m: float = 300.0
    notch_kor_hizi_kt: float = 15.0
    radar_kaybi_ongoru_siniri_sn: float = 30.0

    def to_sim_world_dict(self) -> dict:
        """bvr-sim scenario['world']['sensor_config'] sozlugune cevirir."""
        maw_map = {"yok": "none", "none": "none", "motor_yanarken_yon": "uv_boost", "uv_boost": "uv_boost"}
        maw_mode = maw_map.get(self.fuze_uyari_modu, self.fuze_uyari_modu)
        return {
            "scan_period_s": float(self.radar_tarama_suresi_sn),
            "rwr_range_nm": float(self.rwr_tespit_menzili_nm),
            "maw_mode": maw_mode,
            "maw_boost_range_nm": float(self.fuze_motor_tespit_menzili_nm),
            "look_down_margin_m": float(self.asagi_bakis_notch_esigi_m),
            "notch_speed_kt": float(self.notch_kor_hizi_kt),
        }


@dataclass
class EnvSettings:
    ucak_profili: str = "f16"
    ucus_boyutu: str = "2d"
    sabit_irtifa_m: float = 10000.0
    baslangic_menzili_nm: tuple[float, float] = (50.0, 90.0)
    azami_ucus_suresi_sn: float = 900.0
    fuze_adedi: int = 4
    karar_araligi_sn: float = 2.0
    atis_bekleme_sn: float = 10.0
    atis_onay_adimi: int = 2
    gercekci_sensorler: bool = False

    @property
    def decision_ticks(self) -> int:
        return max(1, int(round(self.karar_araligi_sn / DEFAULT_TICK_S)))


@dataclass
class ArchSettings:
    mimari_tipi: str = "mlp"                        # "mlp" | "gru"
    gru_gizli_boyut: int = 128
    aktor_katmanlari: tuple[int, ...] = (256, 256)
    kritik_katmanlari: tuple[int, ...] = (256, 256)
    asimetrik_kritik: bool = False
    gru_sekans_uzunlugu_adim: int = 32


@dataclass
class OpponentSettings:
    gercek_cpp_orani: float = 0.45
    sensorlu_iosm_orani: float = 0.35
    sensorlu_self_play_orani: float = 0.20
    cpp_esik_gurultusu_jitter: float = 0.08
    self_play_hayatta_kalma_esigi_yuzde: float = 65.0
    self_play_odul_esigi: float = -0.60


@dataclass
class TrainSettings:
    paralel_ortam_sayisi: int = 14
    kritik_on_isitma_adimi: int = 50_000
    toplam_ppo_adimi: int = 3_000_000
    ogrenme_hizi: float = 1.5e-4
    kesif_entropi_katsayisi: float = 0.002
    kl_capasi_baslangic: float = 0.06
    kl_capasi_taban: float = 0.00
    kl_sonumleme_adimi: int = 500_000
    rollout_adimi: int = 512
    mini_yigin_boyutu: int = 256
    epoch_sayisi: int = 10
    indirim_faktoru_gamma: float = 0.995
    gae_lambda: float = 0.95
    ppo_kirpma_araligi: float = 0.20
    mini_sinav_araligi: int = 50_000
    tam_sinav_araligi: int = 250_000
    sinav_isci_sayisi: int = 12
    sinavda_kayit_al: bool = True
    rastgelelik_tohumu: int = 0


@dataclass
class AgentConfig:
    ajan_adi: str = "ajan_v5"
    kosu_klasoru: Path = Path("ajanlar/ajan_v5/v5.3")
    baslangic_bc_modeli: Path | None = None
    kl_referans_modeli: Path | None = None
    iosm_klasoru: Path = Path("ajanlar/ajan_v5/models/iosm")
    ortam: EnvSettings = field(default_factory=EnvSettings)
    sensorler: SensorSettings = field(default_factory=SensorSettings)
    ag_mimarisi: ArchSettings = field(default_factory=ArchSettings)
    odul: V5RewardConfig = field(default_factory=V5RewardConfig)
    rakipler: OpponentSettings = field(default_factory=OpponentSettings)
    egitim: TrainSettings = field(default_factory=TrainSettings)


def _check_keys(section: str, data: dict, allowed: set[str]) -> None:
    unknown = set(data) - allowed
    if unknown:
        raise ValueError(f"config.yaml [{section}] bilinmeyen alanlar: {sorted(unknown)}")


def load_agent_config(path: str | Path) -> AgentConfig:
    """Turkce config.yaml dosyasini okur, alanlari dogrular ve AgentConfig dondurur."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    _check_keys("kok", raw, {"kimlik", "ortam", "sensorler", "ag_mimarisi", "odul", "rakipler", "egitim"})

    cfg = AgentConfig()
    if "kimlik" in raw:
        k = raw["kimlik"] or {}
        _check_keys("kimlik", k, {"ajan_adi", "kosu_klasoru", "baslangic_bc_modeli", "kl_referans_modeli", "iosm_klasoru"})
        if "ajan_adi" in k:
            cfg.ajan_adi = str(k["ajan_adi"])
        if "kosu_klasoru" in k:
            cfg.kosu_klasoru = Path(k["kosu_klasoru"])
        if k.get("baslangic_bc_modeli"):
            cfg.baslangic_bc_modeli = Path(k["baslangic_bc_modeli"])
        if k.get("kl_referans_modeli"):
            cfg.kl_referans_modeli = Path(k["kl_referans_modeli"])
        if "iosm_klasoru" in k and k["iosm_klasoru"]:
            cfg.iosm_klasoru = Path(k["iosm_klasoru"])

    if "ortam" in raw:
        o = raw["ortam"] or {}
        _check_keys("ortam", o, set(EnvSettings.__dataclass_fields__))
        if "baslangic_menzili_nm" in o:
            r = o["baslangic_menzili_nm"]
            o = {**o, "baslangic_menzili_nm": (float(r[0]), float(r[1]))}
        cfg.ortam = EnvSettings(**{**cfg.ortam.__dict__, **o})

    if "sensorler" in raw:
        s = raw["sensorler"] or {}
        _check_keys("sensorler", s, set(SensorSettings.__dataclass_fields__))
        cfg.sensorler = SensorSettings(**{**cfg.sensorler.__dict__, **s})

    if "ag_mimarisi" in raw:
        a = dict(raw["ag_mimarisi"] or {})
        _check_keys("ag_mimarisi", a, set(ArchSettings.__dataclass_fields__))
        for key in ("aktor_katmanlari", "kritik_katmanlari"):
            if key in a:
                a[key] = tuple(int(x) for x in a[key])
        cfg.ag_mimarisi = ArchSettings(**{**cfg.ag_mimarisi.__dict__, **a})

    if "egitim" in raw:
        e = raw["egitim"] or {}
        _check_keys("egitim", e, set(TrainSettings.__dataclass_fields__))
        cfg.egitim = TrainSettings(**{**cfg.egitim.__dict__, **e})

    if "odul" in raw:
        d = raw["odul"] or {}
        reward_map = {
            "dusmani_dusurme": "enemy_down",
            "vurulma_veya_cakilma": "hit",
            "takas": "trade",
            "vuramama_beraberlik": "no_kill",
            "kalan_fuze_tasarrufu": "missile_value",
            "bos_adim_cezasi": "idle_step",
            "dusuk_enerji_cezasi": "low_energy",
            "ilk_pitbull_odulu": "pitbull_bonus",
            "sol_sag_zikzak_cezasi": "turn_reversal",
            "ozgul_enerji_pbrs_agirligi": "energy_weight",
        }
        _check_keys("odul", d, set(reward_map))
        mapped = {reward_map[k]: float(v) for k, v in d.items()}
        mapped["gamma"] = float(cfg.egitim.indirim_faktoru_gamma)
        cfg.odul = V5RewardConfig(**mapped)

    if "rakipler" in raw:
        r = raw["rakipler"] or {}
        _check_keys("rakipler", r, set(OpponentSettings.__dataclass_fields__))
        cfg.rakipler = OpponentSettings(**{**cfg.rakipler.__dict__, **r})

    return cfg
