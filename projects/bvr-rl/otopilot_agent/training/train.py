"""Eğitim: müfredatın aşamalarını sırayla PPO (Stable-Baselines3) ile eğitir. Giriş: run.py.

Akış (run_curriculum):
  1. Deney klasörü açılır: recordings/agent/<deney>/ (aynı ad varsa durur, üzerine yazmaz); terminal çıktısı konsol.txt'ye
     de yazılır (eğitim yarıda kesilse de kalır, hata da yazılır).
  2. Sınav ortamları kurulur (bütün aşamalarda ortak); karşılaştırma pilotu hedef sınavını bir kez uçar.
  3. Her aşama (train_stage): eğitim ortamları kurulur, model sıfırdan kurulur ya da önceki aşamanın modeli yüklenir,
     model.learn() ile eğitilir, final_model kaydedilir, best_model bağımsız testten geçer. Sonraki aşama bu aşamanın
     modelinden başlar (run.py → NEXT_STAGE_MODEL). Sınavlar, en iyi model ve raporlar: training/monitor.py.
  4. Self-play aşamalarının (SELF_PLAY_POOL_STAGES) modeli bitince havuza girer; 8. aşamanın rakipleri havuzdan gelir.

Aşama klasörü recordings/agent/<deney>/<aşama>/:
  ayarlar/            bu aşamanın 4 dosyası + common.yaml'ın kopyası (aynı ayarla tekrar edilebilsin)
  rapor.txt           her sınavın özeti (Not Defteri)
  rapor.html          grafikli rapor (tarayıcı; açıkken dakikada bir yenilenir). Deney klasöründeki rapor.html aşamaları bağlar
  degerlendirme.csv   sınav uçuşları tek tek (Excel)
  ucuslar/            kaydedilen sınav uçuşları (görüntüleyicide bu klasör seçilir)
  modeller/           best_model.zip (aşama sınavında en iyi), final_model.zip (son), ara/ (ara kopyalar), model_bilgisi.json
  tensorboard/        öğrenme eğrileri. İzlemek için: .venv/Scripts/tensorboard --logdir recordings/agent"""
import datetime
import math
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

from otopilot_agent.env.actions import ACTION_COUNT, FIRE_LOGIT_INDEX, THROTTLE_COUNT
from otopilot_agent.env.combat_env import CombatEnv
from otopilot_agent.model_info import write_model_info
from otopilot_agent.recording.episode_recorder import RECORDINGS_DIRECTORY
from otopilot_agent.settings import (COMMON_PATH, STAGE_FILES, TARGET_EXAM_PATH, load_common, load_stage, load_target_exam,
                                     stage_pilot_file)
from otopilot_agent.training.monitor import (ExamCallback, ProgressCallback, StageTimer, TrainingStatsCallback,
                                             append_self_play_pool, count_text, duration_text, exam_summary, percent_text,
                                             run_exam, run_independent_test, target_exam_flights)
from otopilot_agent.training.policy import MaskedActorCriticPolicy

EXPERIMENTS_DIRECTORY = RECORDINGS_DIRECTORY / "agent"
CONSOLE_LOG_NAME = "konsol.txt"       # deney klasöründe terminal çıktısının kopyası
SELF_PLAY_POOL_ENV = "OTOPILOT_SELFPLAY_POOL"   # 8. aşamanın pilot.py'si self-play havuzunu bu ortam değişkeninden okur
FIRE_START_PROBABILITY = 0.45   # tetik açıkken başlangıç "at" olasılığı: 0. karar sınavında kör atışla erken bitirmez (< %50),
                                # eğitimde 2'li onayla ortalama ~7 kararda (~14 s) atıp vuruş ödülünü ilk güncellemede görür
MILITARY_THROTTLE_START_PROBABILITY = 0.75   # 3 kademeli itkide başlangıç "askeri" gaz olasılığı (%75 askeri, %12.5 orta, %12.5 rölanti)
POLICY_NET_ARCH = dict(pi=[256, 256], vf=[256, 256])
EXAM_SEED = 0
SELF_PLAY_POOL_STAGES = ("7_normal_dusman_genel", "8_self_play")   # havuza yalnız bunların modelleri girer (erkenler zayıf rakip)
TORCH_THREADS = 1                   # ana işlemde torch iş parçacığı: ağ küçük, çok iş parçacığı hızlandırmıyor,
                                    # çekirdekleri simülasyon işçilerinden çalıyor (14'te adım başı 11.8 ms, 1'de 0.8 ms)


class ConsoleTee:
    """Terminale yazılanı bir dosyaya da yazar. Her yazışta diske aktarır: eğitim yarıda kesilse de o ana kadarki kayıt kalır.
    Hata mesajları (stderr) da aynı dosyaya gider: çöken eğitimin sebebi kayıtta görünür."""

    def __init__(self, stream, file):
        self.stream = stream
        self.file = file

    def write(self, text):
        self.stream.write(text)
        self.file.write(text)
        self.file.flush()
        return len(text)

    def flush(self):
        self.stream.flush()
        self.file.flush()

    # Diğer özellikler (encoding, isatty...) asıl akıştan okunur.
    def __getattr__(self, name):
        return getattr(self.stream, name)


# Müfredatın tamamı: aşamalar sırayla, her biri bir öncekinin modelinden başlar.
# start_model_path: ilk aşamanın başlangıç modeli (None: sıfırdan). next_stage_model: "final_model" ya da "best_model".
# Ortamlar ayrı işlemlerde koştuğu için iş bitince (hata olsa da) kapatılır.
def run_curriculum(experiment_name, stage_names, start_model_path, next_stage_model):
    torch.set_num_threads(TORCH_THREADS)
    common = load_common()
    experiment_directory = EXPERIMENTS_DIRECTORY / experiment_name
    experiment_directory.mkdir(parents=True, exist_ok=False)
    console_file = (experiment_directory / CONSOLE_LOG_NAME).open("w", encoding="utf-8")
    original_stdout, original_stderr = sys.stdout, sys.stderr
    sys.stdout = ConsoleTee(original_stdout, console_file)
    sys.stderr = ConsoleTee(original_stderr, console_file)
    print(f"Komut: {' '.join(sys.argv)}  |  başlangıç {datetime.datetime.now():%Y-%m-%d %H:%M:%S}")
    self_play_pool_path = experiment_directory / "self_play_pool.json"
    os.environ[SELF_PLAY_POOL_ENV] = str(self_play_pool_path.resolve())
    experiment_start_time = time.perf_counter()
    exam_envs = None
    try:
        exam_envs = make_exam_envs(common, stage_names)
        baseline_summary = exam_summary(run_exam(exam_envs, target_exam_flights(is_baseline=True), common)[0])
        print(f"Karşılaştırma pilotu hedef sınavında: başarı {percent_text(baseline_summary['success_rate'])}")
        model_path = start_model_path
        for stage_name in stage_names:
            if (stage_name == "8_self_play" and model_path is not None and not self_play_pool_path.exists()):
                append_self_play_pool(self_play_pool_path, model_path)   # 8'e doğrudan başlanırsa havuz başlangıç modeliyle başlasın
            model_directory = train_stage(stage_name, common, experiment_directory, model_path, exam_envs,
                                          baseline_summary, self_play_pool_path)
            model_path = model_directory / f"{next_stage_model}.zip"
            if (stage_name in SELF_PLAY_POOL_STAGES):
                append_self_play_pool(self_play_pool_path, model_path)
        print(f"Deney {experiment_name} bitti: {duration_text(time.perf_counter() - experiment_start_time)}")
    except BaseException:
        console_file.write(traceback.format_exc())   # hata ekrana Python'dan bir kez basılır; sebebi konsol.txt'de de kalsın
        raise
    finally:
        if (exam_envs is not None):
            exam_envs.close()
        sys.stdout, sys.stderr = original_stdout, original_stderr
        console_file.close()


# Bir aşamanın eğitimi. Dönüş: aşamanın modeller/ klasörü.
def train_stage(stage_name, common, experiment_directory, start_model_path, exam_envs, baseline_summary,
                self_play_pool_path=None):
    timer = StageTimer()
    stage = load_stage(stage_name)
    training = stage.training
    stage_directory = create_stage_directory(experiment_directory, stage)
    training_envs = make_parallel_envs(common, stage_name, training.n_envs, training.seed)
    try:
        model = create_model(training_envs, common, training, stage_directory, start_model_path)
        write_model_info(stage_directory / "modeller")      # model kontrolcüsü gözlem sürümünü ve eylem biçimini buradan okur
        exam_callback = ExamCallback(exam_envs, common, stage, stage_directory, baseline_summary, timer, self_play_pool_path)
        callbacks = [ProgressCallback(timer, stage_name, training.total_timesteps),   # ExamCallback'ten önce (süre dökümü)
                     exam_callback,
                     TrainingStatsCallback(),
                     checkpoint_callback(training, stage_directory)]
        start_text = "sıfırdan" if (start_model_path is None) else str(start_model_path)
        print(f"Aşama {stage_name}: {count_text(training.total_timesteps)} karar, {training.n_envs} paralel ortam,"
              f" başlangıç {start_text}", flush=True)
        model.learn(total_timesteps=training.total_timesteps, callback=callbacks, tb_log_name="ppo")
        model.save(stage_directory / "modeller" / "final_model")
        if (stage_name == "8_self_play"):
            test_model_zip = stage_directory / "modeller" / "final_model.zip"   # havuz sürekli güçlendiği için son model test edilir
            test_timestep = model.num_timesteps
            test_label = "son model"
        else:
            test_model_zip = stage_directory / "modeller" / "best_model.zip"
            test_timestep = exam_callback.best_model_timestep or 0
            test_label = "en iyi model"
        if (test_model_zip.exists() and common.test_exam_flights > 0):
            test_start_time = time.perf_counter()
            tested_model = PPO.load(test_model_zip, device="cpu")
            run_independent_test(exam_envs, common, stage, stage_directory, tested_model, test_timestep, test_label)
            timer.exam_s += time.perf_counter() - test_start_time
        write_stage_time(stage_directory, stage_name, timer)
    finally:
        training_envs.close()
    model_directory = stage_directory / "modeller"
    return model_directory


# Aşama sonu süre dökümü: terminale ve rapor.txt'nin sonuna (terminal kapandıktan sonra da görülsün).
def write_stage_time(stage_directory, stage_name, timer):
    line = f"Aşama {stage_name} bitti: {timer.summary_text()}"
    print(line, flush=True)
    with (stage_directory / "rapor.txt").open("a", encoding="utf-8") as file:
        file.write(f"\n{line}\n")


# recordings/agent/<deney>/<aşama>/ klasörünü açar, aşamanın dosyalarını, kırmızının pilot dosyasını (ya da pilot.py'sini),
# common.yaml'ı ve target_exam.yaml'ı ayarlar/ altına kopyalar: hangi kırmızıyla eğitildiği kayıtta kalır.
def create_stage_directory(experiment_directory, stage):
    stage_directory = experiment_directory / stage.name
    settings_copy_directory = stage_directory / "ayarlar"
    settings_copy_directory.mkdir(parents=True, exist_ok=False)
    for file_name in STAGE_FILES:
        shutil.copy(stage.directory / file_name, settings_copy_directory / file_name)
    pilot_file = stage_pilot_file(stage)
    shutil.copy(pilot_file, settings_copy_directory / pilot_file.name)
    shutil.copy(COMMON_PATH, settings_copy_directory / COMMON_PATH.name)
    shutil.copy(TARGET_EXAM_PATH, settings_copy_directory / TARGET_EXAM_PATH.name)
    return stage_directory


# env_count tane ortam, her biri ayrı işlemde (SubprocVecEnv): çekirdekler aynı anda uçuş koşar.
# make_vec_env her ortamı Monitor'la sarar: bölüm ödülü, uzunluğu ve başarı oranı TensorBoard'a buradan gider.
def make_parallel_envs(common, stage_name, env_count, seed):
    envs = make_vec_env(CombatEnv, n_envs=env_count, seed=seed, vec_env_cls=SubprocVecEnv,
                        env_kwargs=dict(common=common, stage_name=stage_name))
    return envs


# Sınav ortamları: en kalabalık sınav kadar (aşama sınavları ve hedef sınavı), en çok eğitimdeki paralel ortam sayısı kadar.
# Her sınav uçuşu ayrı ortamda koşar; uçuş ortamdan fazlaysa partiler hâlinde (run_exam).
def make_exam_envs(common, stage_names):
    target_exam = load_target_exam()
    flight_count = max([len(target_exam.flights)] + [load_stage(stage_name).episode.exam_flights for stage_name in stage_names])
    env_count = min(flight_count, common.training_defaults["n_envs"])   # fazla uçuş partiler hâlinde koşar (run_exam)
    envs = make_parallel_envs(common, target_exam.enemy_stage, env_count, EXAM_SEED)
    return envs


# PPO, çok katmanlı (MLP) ağla. MLP politikalarında CPU, GPU'dan hızlıdır (SB3 belgesi).
# start_model_path None: sıfırdan kurulur, ateş çıkışı düşük olasılıkla başlatılır.
# Verilirse model yüklenir: ağın ağırlıkları korunur, PPO ayarları bu aşamanın train.yaml'ından gelir.
def create_model(envs, common, training, stage_directory, start_model_path):
    ppo_settings = dict(learning_rate=training.learning_rate, n_steps=training.n_steps, batch_size=training.batch_size,
                        n_epochs=training.n_epochs, gamma=common.gamma, ent_coef=training.ent_coef)
    tensorboard_directory = str(stage_directory / "tensorboard")
    if (start_model_path is None):
        net_arch = dict(pi=list(common.net_arch), vf=list(common.net_arch))
        model = PPO(MaskedActorCriticPolicy, envs, seed=training.seed, device="cpu",
                    policy_kwargs=dict(net_arch=net_arch), tensorboard_log=tensorboard_directory, verbose=0,
                    **ppo_settings)
        lower_fire_start_probability(model)
        raise_military_throttle_start_probability(model)
    else:
        model = PPO.load(Path(start_model_path), env=envs, device="cpu", custom_objects=ppo_settings,
                         tensorboard_log=tensorboard_directory, verbose=0)   # SB3 tablosu kapalı: ilerleme ProgressCallback'te
        model.set_random_seed(training.seed)
    model.policy.throttle_entropy_scale = training.throttle_entropy_scale
    model.policy.fire_entropy_scale = training.fire_entropy_scale
    return model


# Ağın ateş çıkışını düşük olasılıkla başlatır: SB3 son katmanı sıfıra yakın kurduğu için başta P(at) = %50 olur.
# "At" puanına ln(p / (1 − p)) eklenince P(at) = p. Çıkış sırası: manevra puanları, sonra [atma, at].
# Yalnız başlangıçtır, ağ eğitimde değiştirir.
def lower_fire_start_probability(model):
    fire_bias = math.log(FIRE_START_PROBABILITY / (1.0 - FIRE_START_PROBABILITY))
    with torch.no_grad():
        model.policy.action_net.bias[FIRE_LOGIT_INDEX] += fire_bias


# 3 kademeli itkide (rölanti, orta, askeri) "askeri" gaz çıkışını yüksek olasılıkla başlatır; uçak baştan enerji kaybetmez.
def raise_military_throttle_start_probability(model):
    if (THROTTLE_COUNT <= 1):
        return
    military_logit_index = ACTION_COUNT + THROTTLE_COUNT - 1
    p = MILITARY_THROTTLE_START_PROBABILITY
    military_bias = math.log((THROTTLE_COUNT - 1) * p / (1.0 - p))
    with torch.no_grad():
        model.policy.action_net.bias[military_logit_index] += military_bias


# Her checkpoint_interval_steps kararda bir modeli modeller/ara/ altına kaydeder: gelişim adım adım saklanır,
# uzun eğitim yarıda kalırsa da kaybolmaz.
def checkpoint_callback(training, stage_directory):
    callback = CheckpointCallback(save_freq=max(training.checkpoint_interval_steps // training.n_envs, 1),
                                  save_path=str(stage_directory / "modeller" / "ara"),
                                  name_prefix="ppo")
    return callback
