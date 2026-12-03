# 44.1 kHz English Training Data (`sr441`)

Native 44,100 Hz WAV (`PCM_16`, 16-bit, mono) English speech datasets transferred from `lrspeech/vault8` to Orange under `az://orngwus2cresco/data/boren/data/Training/sr441/`.

All five datasets were selected from the 44.1 kHz catalog audit (`english_catalog_44100hz_report.md`) after excluding CORAAL itself (`CORAAL-en-US-AAVE-FY21`), non-English corpora (`King-ASR-061` Indonesian, `LDC2012S04` Malto), and transcript-less audio (`ENTvmorph`).

## Prepared Datasets

| YAML / `data_source` | Source Catalog Corpus | Utterances | Est. Hours | Avg Dur (s) | Words | Audio Format | Text Style & Scope |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `dai_nmn_en_us_scripted_technical_fy24q2` | `DAI_NMN_en-us_single-scripted_technical_dataset_FY24Q2` | 2,982 | 8.48 | 10.24 | 68,528 | 44,100 Hz WAV `PCM_16`, mono | Scripted technical read speech (punctuated, cased); mobile recordings (Android/iOS) with speaker/accent metadata. |
| `dai_adr_en_us_aaa_scripted_generic_fy24q2` | `DAI_ADR_en-us;acc=aaa_single-scripted_generic_B1_v01_Dataset_FY24Q2` | 19,160 | 23.28 | 4.37 | 90,124 | 44,100 Hz WAV `PCM_16`, mono | Scripted generic read speech (punctuated, cased) with `acc=aaa` accent tag; semicolon sanitized to `_` in Orange path. |
| `king_asr_215_ch0` | `King-ASR-215` (`DATA/CHANNEL0` only) | 60,238 | 112.12 | 6.70 | 829,824 | 44,100 Hz WAV `PCM_16`, mono | Scripted indoor US English desktop-mic read speech (SpeechOcean); display line (cased, unpunctuated) from dual-line `.TXT`. Only `CHANNEL0` is included to avoid 4x duplicate transcripts across simultaneous mic channels. |
| `apy161101039_en_us_children_dt` | `APY161101039-en-US-Children-DT` (`data/category1`, `data/category2`) | 65,713 | 44.11 | 2.42 | 306,126 | 44,100 Hz WAV `PCM_16`, mono | US English children's short phrase/command read speech (unpunctuated, DataTang). `BTEST/` and `DTEST/` are strictly excluded per corpus instructions. |
| `apy161101023_en_gb_children_dt` | `APY161101023-en-GB-Children-DT` (`data/category`) | 59,140 | 47.62 | 2.90 | 275,697 | 44,100 Hz WAV `PCM_16`, mono | UK English children's short phrase/command read speech (unpunctuated, DataTang). `BTEST/` and `DTEST/` are strictly excluded per corpus instructions. |

**Total across all 5 prepared training sets:** 207,233 utterances, 235.61 hours, 1,570,299 words, 0 empty or missing transcripts.

## Excluded Catalog Records (Reference)

| Catalog Corpus | Total WAV Files | Est. Hours | Reason Excluded |
| --- | ---: | ---: | --- |
| `CORAAL-en-US-AAVE-FY21` | 202 (165 `TRAIN`, 18 `BTEST`, 19 `DTEST`) | 100.18 | Is CORAAL itself (`DCA`, `ROC`, `ATL`); excluded to prevent OpenLong CORAAL leakage. |
| `ENTvmorph` | 1,684 | 3.34 | No transcript files observed. |
| `King-ASR-061` | 238,424 | 459.50 | Indonesian speech (200 speakers), not English. |
| `LDC2012S04` | 57 | 8.30 | Malto field recordings with English gloss/translation, not English ASR audio. |

## Storage & Manifest Layout

- **Orange audio root:** `az://orngwus2cresco/data/boren/data/Training/sr441/`
- **Orange JSONL manifests:** `az://orngwus2cresco/data/boren/data/Training/sr441/manifests/`
  - `dai_nmn_en_us_scripted_technical_fy24q2.jsonl.gz`
  - `dai_adr_en_us_aaa_scripted_generic_fy24q2.jsonl.gz`
  - `king_asr_215_ch0.jsonl.gz`
  - `apy161101039_en_us_children_dt.jsonl.gz`
  - `apy161101023_en_gb_children_dt.jsonl.gz`
  - `summary.json`
- **Source storage:** `https://lrspeech.blob.core.windows.net/vault8/` (transferred via two-stage `azcopy` through `orngtransfer/data/speech/sr441/`).
- **JSONL schema:** `id`, `audio_path`, `transcription`, `language` (`English`), `audio_length`, `sampling_rate` (`44100`), plus `speaker_id` and `accent` on the two DAI sets.

## Transfer & Verification Status (2026-12-03)

- All 5 JSONL manifests and `summary.json` are published on Orange.
- `dai_nmn_en_us_scripted_technical_fy24q2` and `dai_adr_en_us_aaa_scripted_generic_fy24q2` completed two-stage transfer and passed end-to-end Orange 44,100 Hz WAV decode verification.
- `apy161101039_en_us_children_dt`, `apy161101023_en_gb_children_dt`, and `king_asr_215_ch0` audio transfers are running via `/tmp/transfer_sr441_chunked.py` (log: `/tmp/transfer_sr441_chunked.log`).
