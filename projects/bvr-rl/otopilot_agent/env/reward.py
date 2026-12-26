"""Ödül: doğru davranışa ödül, yanlış davranışa ceza. Bir adımın ödülü üç parçanın toplamı:
  olaylar : bu adımda olanlar (adımdan önceki ve sonraki sayımların farkı)
              mavi vuruldu −, kırmızı düştü +, füzem ıskaladı − (kırmızı hayattayken),
              füzem pitbull'a girdi +, füzemin datalink'i pitbull'dan önce koptu −
  atışlar : bu adımda atılan her füze: atış cezası + açı (ATA) ödülü ya da cezası.
            Boşa giden atış net kâr bırakmaz, asıl kazanç vuruştan gelir. WEZ, radar gimbal ve salvo bekleme süresi
            tetik maskesiyle korunur (training/policy.py).
  adım    : datalink'le güdülen her füzem için küçük ödül (füzeyi desteklemek); pasiflik cezası (zaman maliyeti; eski
            ayarda yalnız havada hiç füze yokken), havada hiç füze yokken düşmandan uzağa uçuyorsam uzaklaşma cezası;
            manevra değişimi cezası; bölüm mavi sağ ama kırmızı düşmeden bittiyse vuramama cezası −.
  iade    : ıskalayan füzemin topladığı datalink + pitbull ödülü geri alınır (MissileLedger). Füze kırmızıya ne kadar
            yaklaştıysa o kadar azı alınır: kıl payı kaçan iyi atış ödülünün bir kısmını tutar, boşa giden atış hepsini
            geri verir. Böylece ara ödülün net kazancı yalnız vuran (ya da kıl payı kaçan) füzede kalır.
Değerler ve hesapları common.yaml → reward; aşamalar arası sabit.
Her parça kalemlerine ayrılmış bir sözlük döner ({kalem: değer}); adımın ödülü kalemlerin toplamıdır.
Kalem dökümü rapora, TensorBoard'a ve sınav kayıtlarına gider: ajanın ödülü nereden topladığı görülür."""
import math
from dataclasses import dataclass

from bvr_pilots.geometry import los_nm
from otopilot_agent.env import conditions

RETREAT_ATA_DEG = 90.0   # düşman burnumun bu açısından gerideyse (|ATA| > 90°) ondan uzağa uçuyorum: tanım, ayar değil
FIRST_SAMPLE_WINDOW_S = 2.0   # füzenin ilk örneğinde en yakın geçiş penceresi (sonrakilerde iki örnek arası uçuş süresi)

REWARD_PARTS = ("vurulma", "vurma", "vuramama", "ıska", "pitbull", "datalink kopması", "atış", "atış açısı",
                "datalink", "uzaklaşma", "pasif", "manevra değişimi", "itki değişimi", "düşük enerji", "iade")
REWARD_GROUPS = {"sonuç": ("vurulma", "vurma", "vuramama"),                         # raporun grafiği için kalemlerin grupları
                 "atış": ("atış", "ıska", "atış açısı", "iade"),
                 "pitbull": ("pitbull",),
                 "datalink": ("datalink", "datalink kopması"),
                 "angajman": ("uzaklaşma", "pasif"),
                 "uçuş": ("manevra değişimi", "itki değişimi", "düşük enerji")}


# Olay ödülünün sayımları: adımdan önce ve sonra okunur, fark o adımda olanlardır.
@dataclass(frozen=True)
class EventCounts:
    is_agent_down: bool
    is_enemy_down: bool
    own_missed_count: int
    pitbull_count: int
    datalink_lost_count: int


def event_counts(runner, common):
    picture = conditions.agent_picture(runner, common)
    counts = EventCounts(is_agent_down=conditions.is_agent_down(runner, common),
                         is_enemy_down=conditions.is_enemy_down(runner, common),
                         own_missed_count=conditions.own_missed_count(picture),
                         pitbull_count=conditions.pitbull_count(picture),
                         datalink_lost_count=conditions.datalink_lost_count(picture))
    return counts


# Bu adımdaki olayların ödülü, kalemleriyle.
# Iska: bu adımda "ıska" sonucuyla biten füzelerim, kırmızı adım sonunda hâlâ hayattaysa (kırmızı düştüğü adımda biten
# füze cezalanmaz: hedefi kalmadığı için biter, kötü atış değildir).
def event_reward(counts_before, counts_after, reward_settings):
    new_misses = counts_after.own_missed_count - counts_before.own_missed_count
    is_enemy_alive = (not counts_after.is_enemy_down)
    parts = {"vurulma": (counts_after.is_agent_down and not counts_before.is_agent_down) * reward_settings.hit,
             "vurma": (counts_after.is_enemy_down and not counts_before.is_enemy_down) * reward_settings.enemy_down,
             "ıska": (is_enemy_alive * new_misses) * reward_settings.miss,
             "pitbull": (counts_after.pitbull_count - counts_before.pitbull_count) * reward_settings.pitbull,
             "datalink kopması": ((counts_after.datalink_lost_count - counts_before.datalink_lost_count)
                                  * reward_settings.datalink_lost)}
    return parts


# Bu adımda atılan füzelerin ödülü (launches: pilots.Launch listesi), kalemleriyle. Her atış:
#   atış cezası + (|ATA| eşiğin içindeyse açı ödülü, değilse açı cezası)
def launch_reward(launches, reward_settings):
    parts = {"atış": len(launches) * reward_settings.launch,
             "atış açısı": sum(reward_settings.aligned_launch
                               if (abs(launch.ata_deg) <= reward_settings.aligned_launch_ata_deg)
                               else reward_settings.misaligned_launch
                               for launch in launches)}
    return parts


def is_episode_over(runner, common, episode):
    is_over = (conditions.is_terminated(runner, common, episode)
               or conditions.is_truncated(runner, common, episode))
    return is_over


# Adım başı ödül ve bölüm sonu vuramama cezası, kalemleriyle:
#   datalink'le güdülen her füzem için datalink ödülü;
#   pasiflik cezası: idle_exempt_in_flight false ise her adım (zaman maliyeti: füze atmak da kırmızıyı ateşe kışkırtmak da
#   saati durdurmaz, yalnız kırmızıyı düşürmek durdurur); true ise (eski) yalnız havada hiç füze yokken;
#   havada hiç füze yokken düşmandan uzağa uçuyorsam (|ATA| > 90°) uzaklaşma cezası (gelen füzeden drag ve pitbull
#   sonrası dönüş serbest); manevra değişimi cezası; bölüm bittiğinde mavi sağ ama kırmızı düşmediyse vuramama cezası (no_kill).
def step_reward(runner, common, episode, reward_settings, is_maneuver_switched=False, is_throttle_switched=False):
    picture = conditions.agent_picture(runner, common)
    is_missile_in_air = conditions.is_missile_in_flight(runner)
    is_idle = ((not is_missile_in_air) or (not reward_settings.idle_exempt_in_flight))
    is_retreating = ((not is_missile_in_air) and picture.has_enemy and abs(picture.ata_deg) > RETREAT_ATA_DEG)
    is_low_energy = (picture.own is not None and picture.own.mach < reward_settings.low_mach_threshold)
    is_over = is_episode_over(runner, common, episode)
    is_running = (not is_over)
    is_no_kill = (is_over and not conditions.is_agent_down(runner, common)
                  and not conditions.is_enemy_down(runner, common))
    parts = {"vuramama": is_no_kill * reward_settings.no_kill,
             "datalink": is_running * conditions.datalink_missile_count(picture) * reward_settings.datalink,
             "uzaklaşma": (is_running and is_retreating) * reward_settings.retreat,
             "pasif": (is_running and is_idle) * reward_settings.idle_step,
             "manevra değişimi": (is_running and is_maneuver_switched) * reward_settings.maneuver_switch,
             "itki değişimi": (is_running and is_throttle_switched) * reward_settings.throttle_switch,
             "düşük enerji": (is_running and is_low_energy) * reward_settings.low_energy}
    return parts


# Füzenin hedefe en yakın geçişi (NM), bu örnekten window_s sonrasına kadar, ikisi de düz gidiyormuş gibi (doğrusal).
# Karar adımı 2 s: Mach 3 füze bu sürede ~1 NM yol alır, yalnız örnek noktalarına bakmak yakın geçişi kaçırır.
def closest_approach_nm(missile, target, window_s):
    relative_nm = los_nm(missile, target)                                        # füzeden hedefe, (kuzey, doğu, aşağı)
    relative_kt = tuple(t - m for t, m in zip(target.velocity_ned_kt, missile.velocity_ned_kt))
    speed_sq = sum(v * v for v in relative_kt)
    window_h = max(window_s, 0.0) / 3600.0
    time_h = 0.0
    if (speed_sq > 1e-9):
        time_h = min(max(-sum(r * v for r, v in zip(relative_nm, relative_kt)) / speed_sq, 0.0), window_h)
    distance_nm = math.sqrt(sum((r + v * time_h) ** 2 for r, v in zip(relative_nm, relative_kt)))
    return distance_nm


# Iskanın iadesi: füzenin topladığı ara ödülün (datalink + pitbull) geri alınan kısmı, eksi işaretli.
#   en yakın geçiş ≤ refund_near_nm: iade yok (kıl payı kaçtı, iyi atış);  ≥ refund_far_nm: hepsi;  arası doğrusal.
#   Füzede kalan ödül en çok refund_keep_cap: ıskalayan hiçbir füze kâr bırakmaz (atış + ıska cezası her zaman kalır).
def miss_refund(collected, closest_nm, reward_settings):
    span_nm = max(reward_settings.refund_far_nm - reward_settings.refund_near_nm, 1e-9)
    refund_share = min(max((closest_nm - reward_settings.refund_near_nm) / span_nm, 0.0), 1.0)
    kept = min(collected * (1.0 - refund_share), reward_settings.refund_keep_cap)
    refund = -reward_settings.miss_refund * (collected - kept)
    return refund


class MissileLedger:
    """Füze başına iade defteri: her füzemin topladığı datalink + pitbull ödülünü ve kırmızıya en yakın geçişini tutar;
    füze ıskalayınca (kırmızı hayattayken) iadeyi "iade" kalemiyle verir. Bölüm bittiğinde havada kalan füzeler de
    ıskalamış sayılır (vurmadan biten bölümde ara ödül tutulmaz). Her bölümde yenisi kurulur; karar adımı sonunda,
    step_reward ile aynı anda çağrılır (datalink ve pitbull ödülüyle aynı kurala göre biriktirir)."""

    def __init__(self):
        self.collected = {}          # slot → toplanan datalink + pitbull ödülü
        self.datalink_collected = {} # slot → toplanan datalink ödülü (datalink_cap tavanı için)
        self.closest_nm = {}         # slot → kırmızıya en yakın geçiş, NM
        self.last_flight_time_s = {} # slot → son örnekteki uçuş süresi (en yakın geçiş penceresi için)
        self.pitbull_slots = set()   # pitbull ödülü verilmiş füzeler
        self.settled_slots = set()   # hesabı kapanmış füzeler (vurdu ya da iadesi verildi)

    def step(self, runner, common, episode, reward_settings):
        picture = conditions.agent_picture(runner, common)
        is_over = is_episode_over(runner, common, episode)
        is_enemy_alive = (not conditions.is_enemy_down(runner, common))
        enemy = picture.enemy if picture.has_enemy else None
        datalink_total = 0.0
        refund = 0.0
        for missile in picture.own_missiles:
            slot = missile.slot
            if (missile.state not in conditions.FIRED_STATES or slot in self.settled_slots):
                continue
            self.collected.setdefault(slot, 0.0)
            self.datalink_collected.setdefault(slot, 0.0)
            if (missile.is_pitbull and slot not in self.pitbull_slots):
                self.pitbull_slots.add(slot)
                self.collected[slot] += reward_settings.pitbull
            if (missile.state == "in_flight"):
                if ((not is_over) and (not missile.is_pitbull) and missile.guidance_mode == "datalink"):
                    if (reward_settings.datalink_cap > 0.0):
                        dl_step = min(reward_settings.datalink,
                                      max(0.0, reward_settings.datalink_cap - self.datalink_collected[slot]))
                    else:
                        dl_step = reward_settings.datalink
                    self.datalink_collected[slot] += dl_step
                    self.collected[slot] += dl_step
                    datalink_total += dl_step
                if (missile.kinematics is not None and enemy is not None):
                    window_s = missile.flight_time_s - self.last_flight_time_s.get(slot, missile.flight_time_s - FIRST_SAMPLE_WINDOW_S)
                    self.last_flight_time_s[slot] = missile.flight_time_s
                    distance_nm = closest_approach_nm(missile.kinematics, enemy, window_s)
                    self.closest_nm[slot] = min(self.closest_nm.get(slot, math.inf), distance_nm)
            is_hit = (missile.outcome == "hit")
            is_missed = ((missile.state == "ended" and missile.outcome == "lost") or (is_over and not is_hit))
            if (is_hit):
                self.settled_slots.add(slot)
            elif (is_missed):
                self.settled_slots.add(slot)
                if (is_enemy_alive):
                    refund += miss_refund(self.collected[slot], self.closest_nm.get(slot, math.inf), reward_settings)
        parts = {"datalink": datalink_total, "iade": refund}
        return parts
