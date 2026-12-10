# zh-CN audio-verified regeneration v2

100,000 unique parent rows; 25,000 per locale is retained in `training_25k.yaml` (8 locales, 200,000 total). The zh-CN JSONL URI changes, and Korean uses the character-based `train_aishell1_char` reward. RS23, SNR [-5,+5], text targets, source labels and other locale data remain as before.

All 51 referenced audio chunks were parsed through EOF with sequential record IDs and payload bounds checked. Three files contain 1,997 / 1,994 / 1,998 records while the original metadata declares 2,000. Full SHA256 and MD5 hashes of original Corp audio match the Orange cached copies: this mismatch was already present upstream, not introduced by the transfer. See `source_transfer_proof.json` and `receipt.json`.

Retained 99,989 original rows and their order. Corrected count fields on 5,963 retained rows. Replaced 11 references to absent tail records by deterministic eligible unused records from already transferred chunks, using the original filtering and ranking rules. Validated every new selector against its actual chunk count and exercised the indexed loader at corrected-chunk boundaries and on replacement records. No transcript changes to retained rows. This checks structural integrity, not listening-based label accuracy.

The gzip JSONL and verification receipt are published at `az://orngwus2cresco/data/boren/data/verl/tier1_training_100k_20261208/versions/zh_cn_audio_verified_v2/`. The compressed JSONL SHA256 is `2335b6b4434ee1335069e4b1e530150b5c25cbde172dc287f2d0937550e41254`.

This independent version does not overwrite the old JSONL, change the running experiment, or trigger a restart. The current running job still uses the original pinned dataset.
