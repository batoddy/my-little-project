# bvr-protocol

Değiştirme ve yapılandırma: [GELISTIRME.md](GELISTIRME.md)

Simülatör, kontrolcüler (C++ otopilot, Python pilotları, RL ajanı) ve görüntüleyici arasındaki **sözleşme**.
Mantık içermez: JSON Schema dosyaları, manevra kataloğu ve ince bir Python doğrulayıcısı. Şemalar dilden bağımsızdır;
C++ ya da başka bir dildeki kontrolcü aynı dosyalara uyar.

## İçerik

```
bvr_protocol/
  __init__.py                            mesaj doğrulayıcı: message_errors, validate_message
  message.py                             mesaj zarfı: Message (kind, tick, data), MAX_MESSAGE_BYTES
  controller.py                          Python kontrolcü arayüzü + hello_ack / command kabul kuralları
  recording.py                           kayıt spesifikasyonu v1: klasör düzeni, dosya adları, manifest doğrulama
  channels.py                            bildirilmemiş kanalın türünü değerinden çıkarma (yalnız yedek)
  schemas/v3/message.schema.json         protokol v3 mesajları
  schemas/recording-v1/                  manifest ve kanal şemaları
  catalogs/bvr-maneuvers-1.json          manevra adları
tests/test_uyum_v3.py                    gerçek sime bağlanan Python istemcisi; her mesaj şemayla doğrulanır
tests/test_kontrolcu_sozlesmesi.py       zarf ve kabul kuralları (sim'siz birim testleri)
KAYIT_SPESIFIKASYONU_V1.md               kayıt klasörü ve kanal türleri
```

## Protokol v3

TCP üzerinden satır başına bir JSON: `{"kind", "tick", "data"}`. Simülatör sunucu, kontrolcü istemcidir.
Bir istemci bir ya da birkaç uçak yönetir; iki uçağı iki ayrı istemci de yönetebilir (ör. iki C++ süreci).

```
sim → istemci   hello      bir kez: protokol, zamanlama, uçaklar, silah slotları, boştaki uçaklar (available)
istemci → sim   hello_ack  bir kez: kontrolcü adı/türü, yönetilecek uçaklar, karar sıklığı, truth (all/own), kanal bildirimi
sim → istemci   state      karar anında: uçak paketleri (own, weapons, contacts, warnings, rwr, events)
istemci → sim   command    her state'e bir tane, aynı tick: uçak başına flight, launch, annotations
sim → istemci   end        bir kez: sonuç (hangi uçak sağ) ve sebep (time / team_down)
```

- **Karar sıklığı:** `decision_every_ticks` (varsayılan 1). Aradaki tick'lerde son uçuş komutu sürer, istemci beklenmez.
- **truth:** `all` ise istemci bütün uçakların paketini alır (bugünkü C++ düşmanın gerçek paketini okur); `own` yalnız kendi uçaklarını.
- **annotations:** kontrolcünün kayda yazdırdığı bilgiler (karar sebebi, manevra, olasılıklar, WEZ halkası...). Kanallar
  `hello_ack`'te bir kez bildirilir; sim uygulamaz, kayda yazar. Görüntüleyici neyi nasıl göstereceğini buradan bilir.
- Alanların tamamı ve kuralları şemadadır (`description` alanları Türkçe açıklar).

Aynı sözleşme Python'da süreç içinde de kullanılır: `bvr_protocol.controller.Controller` arayüzü (`start`, `decide`,
`observe`, `finish`) aynı girdiyi alır, aynı çıktıyı verir; yalnız taşıma yolu farklıdır (TCP yerine fonksiyon çağrısı).
`hello_ack` ve `command`'ın kabul kuralları (`read_hello_ack`, `read_command`) da burada: TCP geçidi ve süreç içi
kontrolcüler (ör. C++ köprüsü) aynı kurallardan geçer.

## Python'dan kullanım

```python
from bvr_protocol import message_errors
from bvr_protocol.recording import manifest_errors

message_errors(message)        # [(yol, açıklama)], boşsa uyumlu
manifest_errors(manifest)      # kayıt manifest'i için aynısı
```

## Testler

```
.venv/Scripts/python.exe -m pytest packages/bvr-protocol/tests -q
```
