# Pilot dosyaları

Her dosya bir kurallı pilotun ayarlarıdır. Sim de RL eğitimi de pilotu buradan adıyla alır: `pilot_v4.1`
→ `pilotlar/pilot_v4.1.yaml`. Kurucu: `bvr_pilots/pilot_file.py`.

| Dosya | Pilot | Kullanan |
|---|---|---|
| `pilot_v4.1.yaml` | sabırlı / baskıcı profil, doktrinler (`wez/dor/nez`), atış disiplini (`AIM120C_KILL_COLD`) | 6., 7. aşama ve 8. aşama çapa, sim varsayılanı |
| `pilot_temel.yaml` | orta seviye köprü düşmanı (`0.50–0.75 Rmax`, geç savunma) | 4. aşama (`4_bvr_temel`) |

## Biçim (`type: normal`, NormalPilot)

```yaml
type: normal
fire:
  doctrines: {wez: [..], dor: [..], nez: [..]}   # doktrinli pilot; YA DA
  band: [en az, en çok]                          # bantlı pilot: Rmax'ın bu oranında atar
  ata_limit_deg, double_shot, mar_nm (null: dinamik), hold_fire_on_cold, reserve_last_missile,
  no_escape_fit (AIM120C_KILL_COLD | AIM120C_R_COLD)
press_share: 0.5
profiles:
  <ad>: {share, press_share, doctrines: [..]}
defense:
  notch_share, out_share
  time_band_s
  warning: {maw_share, mlw_delay_band_s, maw_delay_band_s} | null
abort_on_winchester: true
```
