# BVR RL ajanı: geliştirme rehberi

`otopilot_agent`, mavi uçağı (F-16) PPO ile eğiten müfredatlı RL projesidir. Eğitim döngüsü
`training/train.py`'dedir (ortam, aşamalar, sınavlar hep orada). Eğitim akışı: [docs/rehberler/03_rl_gorevi.md](../../docs/rehberler/03_rl_gorevi.md). Girdi/çıktı/ödül
ayrıntısı: [AJAN_REFERANS.md](otopilot_agent/AJAN_REFERANS.md), kırmızının davranışı: [KIRMIZI_PILOT.md](otopilot_agent/KIRMIZI_PILOT.md).

## Eğitmek

Depo kökünden:

```powershell
.venv\Scripts\python.exe projects\bvr-rl\otopilot_agent\run.py <deney adı>
```

Çıktı `recordings/agent/<deney>/` altına gider (kaynak: `training/train.py` başlık notu):

| Yol | İçerik |
|---|---|
| `<deney>/konsol.txt`, `rapor.html`, `self_play_pool.json` | terminal kopyası; aşamaları bağlayan rapor; self-play havuzu |
| `<aşama>/ayarlar/` | o aşamanın 4 dosyası + `common.yaml` kopyası (aynı ayarla tekrar edilebilsin) |
| `<aşama>/rapor.txt`, `rapor.html`, `degerlendirme.csv` | sınav özetleri; grafikli rapor (açıkken dakikada bir yenilenir); sınav uçuşları tek tek |
| `<aşama>/ucuslar/` | kaydedilen sınav uçuşları (görüntüleyicide bu klasör seçilir) |
| `<aşama>/modeller/` | `best_model.zip` (aşama sınavında en iyi), `final_model.zip`, `ara/`, `model_bilgisi.json` |
| `<aşama>/tensorboard/` | öğrenme eğrileri |

## Dizin haritası

Hepsi `projects/bvr-rl/otopilot_agent/` altında.

| Dosya | Rol | Ne zaman düzenlenir |
|---|---|---|
| `run.py` | başlangıç modeli, aşama listesi | devam etmek, aşama seçmek/eklemek |
| `common.yaml` | ortak sabitler, ortak PPO varsayılanları, ödül katsayıları | karar aralığı, eylem biçimi, ödül ağırlığı |
| `settings.py` | yaml'ları okur (`CommonSettings`, `EpisodeSettings`, `TrainingSettings`, `Stage`) | yeni yaml alanı eklerken (dataclass'a alan) |
| `agent_pilots.py` | `AgentPilot` (ağın eylemini uçar), `ModelPilot` (donmuş model, self-play) | nadiren |
| `model_info.py` | `model_bilgisi.json` yazar/okur | nadiren |
| `env/actions.py` | eylem listesi (`turns`: 9 dönüş + 3 itki + ateş) | yeni eylem |
| `env/observation.py` | gözlem vektörü (`bvr-gozlem-2`, 116 girdi), tetik maskesi indeksi | girdi eklemek |
| `env/reward.py` | ödül kalemleri (olay, atış, adım, kademeli iade) | yeni ödül terimi |
| `env/conditions.py` | bitiş/başarı koşulları, resimden sayımlar | yeni olay/koşul |
| `env/combat_env.py` | gymnasium ortamı (bölüm kurma, adım) | nadiren |
| `stages/<aşama>/` | `episode.yaml` (kırmızı: `enemy_pilot`), `scenario.yaml`, `train.yaml`; dosyaya sığmayan kırmızılarda `pilot.py` | aşama ayarı, rakip |
| `bridge/controllers.py` | sim'in `model:` kontrolcüsü | sime model takarken (okumak yeter) |
| `bridge/episode_runner.py`, `episode_sampler.py` | sim'i sürer; bölüm başlangıcını banttan örnekler | yeni örnekleme alanı |
| `recording/episode_recorder.py` | sınav uçuşu kaydı, karar kanalları | kayıt sütunu |
| `training/train.py` | müfredat sürücüsü: `run_curriculum`, aşama döngüsü, model kurma/devri, self-play havuzu | havuza girecek aşamalar (`SELF_PLAY_POOL_STAGES`), sınav akışı, ağ boyu (`POLICY_NET_ARCH`) |
| `training/policy.py` | `MaskedActorCriticPolicy` (tetik maskeli ağ) | ağ yapısı; **taşınmaz** |
| `training/monitor.py`, `report_html.py`, `insight.py` | sınav geri çağrısı, rapor, karar içgörüsü, süre dökümü, yazı biçimleri | rapor/sınav metriği |

## Ayarlar

### run.py

```python
MODEL = None                       # None: sıfırdan; ya da "recordings/agent/<deney>/<aşama>/modeller/final_model.zip"
NEXT_STAGE_MODEL = "best_model"    # aşamadan aşamaya taşınan: "best_model" (sınavda en iyi) ya da "final_model"
STAGES = ["1_atis", "3_savunma", "4_bvr_temel", "6_normal_dusman", "7_normal_dusman_genel", "8_self_play"]
```

Aşamalar listedeki sırayla eğitilir; her biri öncekinin modelinden başlar.

### common.yaml

| Anahtar | Ne yapar | Değişirse |
|---|---|---|
| `agent_id` / `enemy_id` | ajan (`blue`) ve rakip (`red`) | senaryodaki adlarla eşleşmeli |
| `missile_slots` | gözlemde her tarafın füze yuvası (6) | gözlem boyu değişir (model uyumsuz) |
| `decision_ticks` | karar aralığı: 24 × 1/12 s = 2 s | davranış ve ödül ölçeği değişir |
| `action_set` | `turns` (9 dönüş + 3 itki + maskeli ateş, 116 girdi) | model uyumluluğu |
| `fire_cooldown_s` | iki atış arası en az bekleme (10 s) | tetik maskesi |
| `fire_confirm_steps` | art arda kaç kararda "at" denince füze çıkar (2) | atış davranışı |
| `gamma` | indirim (0.995) | ödül hesabı notuna bakın (`common.yaml` yorumu) |
| (`target_exam.yaml`) | her sınavda ayrıca uçulan hedef sınavı: 18 sabit uçuş (40-90 NM × wez/dor/nez; yön, irtifa, hız dosyada), 7. aşamanın kırmızısına karşı | eğitimler arası karşılaştırma; değişirse eski sonuçlarla kıyas bozulur |
| `test_exam_flights` | aşama sonu bağımsız test (farklı tohum, `best_model` seçimine girmez) | |
| `episode_defaults` | her `episode.yaml`'ın varsayılanı (`exam_flights: 12`) | aşama dosyası ezer |
| `training_defaults` | her `train.yaml`'ın varsayılanı (PPO, `n_envs: 14`, erken durdurma, ara kayıt) | aşama dosyası ezer |
| `reward` | ödül katsayıları ve iade ayarları (`hit`, `enemy_down`, `no_kill`, `miss`, `launch`, `pitbull`, `datalink`, `miss_refund`, `idle_exempt_in_flight` ...) | davranış değişir; yorumlardaki hesabı yeniden gözden geçirin |

### Aşama dosyaları

| Dosya | Anahtarlar (kaynak: `settings.py`) |
|---|---|
| `episode.yaml` | `start_range_nm` [en az, en çok] (kırmızı mavinin kuzeyine bu menzilde); `agent_/enemy_heading_offset_deg` (burun sapması); `agent_/enemy_altitude_ft`, `agent_/enemy_speed_kt` (verilmezse `scenario.yaml`); `fire_time_limit_s` (süre dolunca ve havada füze yoksa bölüm biter); `enemy_missiles` [en az, en çok]; `exam_flights`; `success_outcomes` (`[düşürdü]`); `mix` (`{önceki aşama: oran}`: eğitim bölümlerinin o oranı o aşamadan gelir); `enemy_pilot` (kırmızının pilot dosyası: `packages/bvr-pilots/pilotlar/<ad>.yaml`; yazılmazsa aşamanın `pilot.py`'si) |
| `train.yaml` | `total_timesteps` (üst sınır); `eval_interval_steps` (kaç kararda bir sınav); `n_envs`, `seed`, `learning_rate`, `n_steps`, `batch_size`, `n_epochs`, `ent_coef`, `fire_entropy_scale` (ateş kafasının entropisi, manevranınkine göre); `early_stop_success` + `early_stop_exams` (sınav bu başarıyı üst üste bu kadar geçerse aşama biter; 999 = kapalı); `checkpoint_interval_steps`; `record_exam_flights` |
| `scenario.yaml` | sim senaryosu: `world` (süre, `sensors`), `agents.blue/red` (tip, `ammo`, gaz, `spawn`). Konum/irtifa/hız bölüm başında `episode.yaml` bantlarıyla ezilir |
| `pilot.py` | yalnız `enemy_pilot` yazılmayan aşamada: `enemy_pilot(rng, exam_flight_index=None) → (pilot, açıklama)` |

Yeni bir alan eklemek istersen `settings.py`'deki ilgili dataclass'a da eklenmeli, yoksa yaml okunurken hata verir.

## Sık yapılan değişiklikler

### 1. Önceki bir modelden devam etmek

`run.py`'de `MODEL` yolu verilir (depo köküne göre). Model **116 girdili** (`turns`, `bvr-gozlem-2`, 3 kafalı) olmalı.

```python
MODEL = "recordings/agent/deneme/3_savunma/modeller/final_model.zip"
```

### 2. Tek aşama eğitmek

`STAGES` listesini tek elemana indir (ya da diğer satırları yoruma al). İlk aşamanın modeli `MODEL`'dir; önceki aşamadan
devam ediyorsan onu da ver.

```python
STAGES = ["6_normal_dusman"]
```

### 3. Yeni aşama eklemek

1. `stages/` altında yakın bir aşama klasörünü kopyala (ör. `6_normal_dusman` → `9_yeni`). Klasör adı rakamla
   başlayabilir.
2. Dosyaları düzenle: `scenario.yaml`, `episode.yaml` (kırmızı: `enemy_pilot: <ad>`), `train.yaml`. Pilot dosyasına sığmayan
   bir kırmızı için `enemy_pilot` yazılmaz, `pilot.py` eklenir (dosya yolundan yüklenir).
3. `run.py` `STAGES`'e ekle.
4. Önceki aşamayı unutmasın istiyorsan `episode.yaml`'a `mix: {3_savunma: 0.05}`.

### 4. Ödülü değiştirmek

Katsayı yeterliyse `common.yaml` `reward:` değerini değiştir. Yeni terim için üç yer: `RewardSettings` (`settings.py`),
`reward:` bloğu (`common.yaml`) ve `env/reward.py`'deki kalem sözlüğü. Örnek, adım başı bir ceza:

```python
# env/reward.py, step_reward içindeki parts sözlüğüne
"alçak irtifa": (is_running and picture.altitude_ft < 10000) * reward_settings.low_altitude,
```
```yaml
# common.yaml reward:
  low_altitude: -0.01
```

Yeni kalem adını `reward.py` başındaki `REWARD_PARTS` listesine ve bir `REWARD_GROUPS` grubuna (ör. `"angajman"`) da ekle;
rapor bunlardan çizilir. Ödül ölçeğini `common.yaml` başındaki hesap
notlarıyla (vurulmak, kaçmak, atmaya değer p) karşılaştır.

### 5. Gözleme girdi eklemek

1. **Değiştirmeden önce** `env/observation.py`'yi `env/observation_versions/bvr_gozlem_1.py` olarak kopyala; içindeki
   `OBSERVATION_VERSION` `"bvr-gozlem-1"` kalsın.
2. `env/observation.py`'de girdiyi ekle (`observation_size`, `observation_feature_names`, ilgili `*_features`) ve
   `OBSERVATION_VERSION`'ı yükselt (ör. `"bvr-gozlem-2"`).
3. `env/observation_versions/__init__.py` `VERSIONS` sözlüğüne eski sürümü kaydet:
   `"bvr-gozlem-1": "otopilot_agent.env.observation_versions.bvr_gozlem_1"`. Modül `build_observation`,
   `observation_size`, `CAN_FIRE_INDEX` vermeli.
4. Bu sürümle yeni eğitim gözlem boyu değiştiği için sıfırdan başlar (`MODEL = None`).

Eğitim her `modeller/` klasörüne `model_bilgisi.json` yazar (`observation_version`, `observation_size`, `action_set`,
`action_names`). `model:<zip>` kontrolcüsü ve self-play modeli bunu okuyup doğru gözlemle besler; dosya yoksa boyu bugünkü
sürümle tutan model bugünküsü sayılır. Sürümü yükseltmeyi unutursan eski model sessizce yanlış girdiyle çalışır.

### 6. Eylem setini değiştirmek

`common.yaml` `action_set: maneuvers | turn_throttle`. Biçim değişince eylem sayısı ve gözlem boyu değişir (10/114 ↔
18/122); o biçimle eğitilmemiş model yüklenmez. Yeni biçim: `env/actions.py`'de eylem listesi üreten fonksiyon yaz
(`[(ad, manevra)]`), `ACTION_SETS`'e ekle:

```python
ACTION_SETS = {"maneuvers": maneuver_actions, "turn_throttle": turn_throttle_actions, "yeni": yeni_actions}
```

Mevcut sette eylem eklersen **sona** ekle (sıra modelin parçasıdır); `ACTION_COUNT` gözlemdeki "son eylem" bloğunu da
büyüttüğü için gözlem boyu değişir, sürüm kuralı (5) geçerli. Manevra sınıfları `packages/bvr-pilots` içindedir.

### 7. Kırmızı rakibi değiştirmek

Normal pilot (`NormalPilot`) için aşamanın `episode.yaml`'ında `enemy_pilot: <ad>` satırı değişir; ad
`packages/bvr-pilots/pilotlar/<ad>.yaml`'dır (biçim: [pilotlar/README.md](../../packages/bvr-pilots/pilotlar/README.md)). Yeni
bir ayar için en yakın dosyayı kopyalayıp değiştirmek yeter; sim de aynı dosyayı `--controller red=pilot:<ad>` ile uçurur.

Dosyaya sığmayan pilotlar (iç içe kurulumlar, model) aşamanın `pilot.py`'sinde kalır: `enemy_pilot` yazılmaz ve
`enemy_pilot(rng, exam_flight_index=None)` başka bir pilot döndürür. Kurallı pilotlar
(`ShooterPilot`, `ReactingPilot`, `NormalPilot`, manevra sınıfları) [packages/bvr-pilots](../../packages/bvr-pilots/README.md)
içindedir; yeni pilot da oraya yazılır. Mevcut örnek (`1_atis/pilot.py`):

```python
crank_side = LEFT if (rng.random() < 0.5) else RIGHT
return ReactingPilot(crank_side), f"kovalar, füzeye crank {'sol' if crank_side == LEFT else 'sağ'}"
```

`exam_flight_index` sınavda uçuş sırasını verir (eğitimde `None`): ör. 7. aşamanın kırmızısı ilk atış doktrinini buna göre sırayla seçer (wez/dor/nez, 24 uçuşta 8/8/8).
Füze sayısı pilotta değil `episode.yaml` `enemy_missiles`'tedir.

`enemy_pilot` pilot yerine hazır bir **kontrolcü** de döndürebilir (`bvr_protocol.controller.Controller`); `EpisodeRunner` onu
sarmadan kullanır ve uçağın `Picture`'ını kendisi günceller. Örnek, kırmızıyı C++ otopilot uçursun
([packages/otopilot-bridge](../../packages/otopilot-bridge/README.md); DLL derlenmiş olmalı):

```python
from otopilot_bridge.controller import CppController
from otopilot_agent.settings import load_common

def enemy_pilot(rng, exam_flight_index=None):
    return CppController(load_common().enemy_id), "C++ otopilot"
```

Not: `eval.py` kırmızıyı kendi oturumunda `PilotController`'la sarar; hazır kontrolcülü aşama orada henüz desteklenmez.

### 8. PPO hiperparametreleri

Tüm aşamalar için `common.yaml` `training_defaults`, tek aşama için o aşamanın `train.yaml`'ı (aşama ezer). Sık oynananlar:
`learning_rate`, `n_steps` (güncelleme başına `n_envs × n_steps` karar), `ent_coef` (keşif), `fire_entropy_scale` (ateş
kararı çökmesin), `n_envs` (çekirdek sayısı), `total_timesteps`. Ağ boyutu `training/train.py` `POLICY_NET_ARCH`'tadır (`pi=[256,256]`, `vf=[256,256]`). Aşama erken bitmesin diye `early_stop_exams: 999`.

### 9. Self-play havuzu (8_self_play)

`training/train.py` `SELF_PLAY_POOL_STAGES = ("7_normal_dusman_genel", "8_self_play")`: bu aşamaların modelleri bittiğinde
`self_play_pool.json`'a eklenir (`after_stage_model`); yol `OTOPILOT_SELFPLAY_POOL` ortam değişkeniyle
`8_self_play/pilot.py`'ye geçer. Orada `SELF_PLAY_SHARE = 0.70`: bölümlerin %70'i havuzdaki donmuş bir modelle (`ModelPilot`),
kalanı 7. aşamanın doktrinli kırmızısıyla (çapa) uçulur. Oranı ve çapayı o dosyada, havuza girecek aşamaları `training/train.py`'de
değiştir. Havuz boşsa tümü çapadır.

### 10. Eğitilmiş modeli sime / C++'a karşı uçurmak

Sim komutları ([simulator/main.py](../../packages/bvr-sim/simulator/main.py) başlık notu: `tcp`, `operator`, `pilot:<ad|yol.yaml>`,
`model:<yol.zip>`, `python:<modül:fonksiyon>`):

```powershell
# mavi = model, kırmızı = C++ otopilot (iki terminal)
.venv\Scripts\python.exe packages\bvr-sim\simulator\main.py --controller blue=model:recordings\agent\<deney>\<aşama>\modeller\best_model.zip --controller red=tcp
projects\otopilot-cpp\main.exe --aircraft red

# model, kurallı kırmızıya karşı (pilots.yaml varsayılanı red = pilot_v4.1; başka sürüm: --controller red=pilot:pilot_v3)
.venv\Scripts\python.exe packages\bvr-sim\simulator\main.py --controller blue=model:<zip>

# model - model
.venv\Scripts\python.exe packages\bvr-sim\simulator\main.py --controller blue=model:<zip1> --controller red=model:<zip2>
```

Model, kendi `model_bilgisi.json`'ındaki gözlem sürümü ve eylem biçimiyle açılır; zamana bağlı gözlem payı için `stage`
verilmezse `target_exam.yaml`'daki süre sınırı kullanılır. Kayıt `recordings/<ad>`'a düşer (`--name ad`), görüntüleyicide açılır.

## Çıktıları okumak

- `rapor.html` (aşamada ve deney klasöründe): tarayıcıda; sınav başarısı, ödül kalemleri, atış istatistikleri.
- `rapor.txt` / `degerlendirme.csv`: sınav özeti / uçuş uçuş sonuç (Excel).
- TensorBoard: `.venv\Scripts\tensorboard --logdir recordings\agent`
- `ucuslar/`: görüntüleyicide klasör olarak aç; kayıtta ajanın kararları ve içgörü sütunları görünür.
- Modeli seçmek: `best_model.zip` aşama sınavında en iyi, `final_model.zip` son; `NEXT_STAGE_MODEL` hangisinin devam edeceğini belirler.

## Değiştirdikten sonra doğrulama

```powershell
.venv\Scripts\python.exe -m pytest tests\karakterizasyon -q     # birkaç dakika; C++ koşusu ve RL bölümleri birebir aynı mı
```

Bilerek yapılan ödül/gözlem/eylem değişikliği bu testi **kırar**; bu beklenir. Farkı gözle, doğruysa başvuruyu yenile:
`tests/karakterizasyon/altin/` klasörünü taşı/yeniden adlandır (`kaydet.py` var olan `altin/`'ın üzerine yazmaz), sonra
`.venv\Scripts\python.exe tests\karakterizasyon\kaydet.py`. Tasarım gereği değişmemesi gereken bir değişiklikte (yeniden
düzenleme) test kırılıyorsa bu bir hatadır.

Hızlı duman testi: `STAGES = ["1_atis"]` yap, aşamanın `train.yaml`'ında `total_timesteps: 5000`, `n_envs: 2`,
`eval_interval_steps: 2500` ile `run.py duman` koş; `recordings/agent/duman/1_atis/` altında rapor ve model oluşmalı.
Sonra denemeyi sil ya da ayarları geri al. Ayar kopyası `ayarlar/` altında kaldığı için hangi ayarla koştuğun bellidir.

## Dikkat

- **Politika yolu sabit:** `otopilot_agent.training.policy.MaskedActorCriticPolicy` modelin içine yazılır; modülü/sınıfı
  taşımak ya da adını değiştirmek kayıtlı tüm modelleri açılmaz yapar.
- **Gözlem sürümü:** gözlem anlamı ya da boyu değişince `OBSERVATION_VERSION` yükselir ve eski sürüm
  `observation_versions/`'a kaydedilir (tarif 5). Aynı sürüm adıyla farklı gözlem üretme.
- **`if __name__ == "__main__":`** koruması `run.py`'de durmalı: Windows'ta paralel ortamlar bu dosyayı yeniden içe aktarır,
  korumasız her alt işlem yeni eğitim başlatır. Başka bir giriş betiği yazarsan aynı korumayı koy.
- **Sayısal verinin kaynağı:** uçak, füze ve radar değerlerinin kaynakları
  [KAYNAKLAR.md](../../packages/bvr-sim/simulator/KAYNAKLAR.md)'dedir; yeni değer eklerken kaynağını yorumda belirt.
  Pilot bantları (atış oranı, uyarı gecikmesi) tasarım seçimidir; öyle olduğu yorumda belirtilmeli.
- **Kapsam:** RL tarafı yalnız bu klasördedir; geometri/`calculations` ve C++ karar mantığı RL için değiştirilmez.
- Ödül ve `action_set` eski modellerle karşılaştırmayı bozar; karşılaştırma yapacaksan hedef sınavı (`target_exam.yaml`) aynı kalsın.
