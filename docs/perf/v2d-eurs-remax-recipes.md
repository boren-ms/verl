# ReMax 配方影响清单

Last updated: 12/17/2026

时间均为西雅图时间（PST）。PR #23 按主人 2026-12-17 的要求，将 ASRWorker 的 ReMax 训练 greedy 基线改为默认与 n 条 sampled 并发，没有配置开关和生产串行分支；只影响更新代码后新启动的 run，在跑的训练不变。验证轨迹和非 ReMax estimator 保留框架原路径。

扫描 `plugins/phimm/src/recipe/phimm/config/v2611_dev` 下全部 266 个非 data YAML，以每个文件自身目录为 Hydra config_dir、文件名为 config_name 逐个 compose，读取最终 algorithm.adv_estimator 与 trainer.val_only：265 个解析为 remax，1 个 SFT 配置没有该字段，0 个解析失败。这里包括可复用 base；224 个默认 val_only=false 的配置/配方会在训练时采用默认并发，41 个默认 val_only=true 的配置仍只走验证路径，只有显式切换到 ReMax 训练才会采用默认并发。

| 目录 | 默认训练/复用 base | 默认 val_only |
|---|---:|---:|
| `.` | 1 | 0 |
| `2611s3a` | 9 | 0 |
| `async` | 8 | 0 |
| `ctx_display` | 7 | 0 |
| `earnings` | 45 | 0 |
| `earnings/long` | 3 | 0 |
| `earnings/prompt_ctx` | 86 | 0 |
| `earnings/prompt_ctx/fisher` | 7 | 0 |
| `eval` | 0 | 37 |
| `foreign` | 7 | 1 |
| `long` | 7 | 0 |
| `main` | 8 | 0 |
| `merge` | 5 | 0 |
| `pname` | 1 | 0 |
| `rand_segment` | 9 | 0 |
| `sft` | 0 | 2 |
| `urgent` | 5 | 1 |
| `v2_release` | 16 | 0 |

完整路径相对于上述 v2611_dev 目录；清单对应本次代码快照，后续新配方只要使用 ASRWorker 且 adv_estimator=remax，同样默认并发。

| 配置/配方 | 默认用途 |
|---|---|
| `2611s3a/2611s3a_gspo_base.yaml` | 训练/复用 base |
| `2611s3a/remax_2611s3a_base4a.yaml` | 训练/复用 base |
| `2611s3a/remax_2611s3a_base4b.yaml` | 训练/复用 base |
| `2611s3a/remax_2611s3a_base4c.yaml` | 训练/复用 base |
| `2611s3a/remax_2611s3a_base5a.yaml` | 训练/复用 base |
| `2611s3a/remax_2611s3a_base5b.yaml` | 训练/复用 base |
| `2611s3a/remax_2611s3b_fix_urgent_aishell.yaml` | 训练/复用 base |
| `2611s3a/remax_main_base3a_2611s3a_gspo_openlong_lr2_continue3600.yaml` | 训练/复用 base |
| `2611s3a/remax_main_base3a_2611s3a_gspo_openlong_lr2_steps2.yaml` | 训练/复用 base |
| `async/remax_main_base3a_2611r2_async.yaml` | 训练/复用 base |
| `async/remax_main_base3a_2611r2_async_delay16.yaml` | 训练/复用 base |
| `async/remax_main_base3a_2611r2_async_sc1a.yaml` | 训练/复用 base |
| `async/remax_main_base3a_2611r2_async_sc1a_bs64_e1.yaml` | 训练/复用 base |
| `async/remax_main_base3a_2611r2_async_sc1a_bs64_e1_ppo4.yaml` | 训练/复用 base |
| `async/remax_main_base3a_2611r2_async_sc1a_ppo2.yaml` | 训练/复用 base |
| `async/remax_main_base3a_2611r2_async_sc_bs64_ppo4.yaml` | 训练/复用 base |
| `async/remax_main_base3a_2611r2_sync_no_ngram.yaml` | 训练/复用 base |
| `base.yaml` | 训练/复用 base |
| `ctx_display/remax_2611s3a_enhc_1k_rs23.yaml` | 训练/复用 base |
| `ctx_display/remax_2611s3a_enhc_1k_rs23_hard.yaml` | 训练/复用 base |
| `ctx_display/remax_2611s3a_enhc_1k_rs23_hard_identity.yaml` | 训练/复用 base |
| `ctx_display/remax_2611s3a_tier1_100k_rs23_snrn5p5.yaml` | 训练/复用 base |
| `ctx_display/remax_2611s3a_tier1_25k_rs23_snrn5p5_meetings.yaml` | 训练/复用 base |
| `ctx_display/remax_2611s3a_tier1_5k_rs23_snrn5p5.yaml` | 训练/复用 base |
| `ctx_display/remax_2611s3a_tier1_5k_rs23_snrn5p5_meetings.yaml` | 训练/复用 base |
| `earnings/base_earning.yaml` | 训练/复用 base |
| `earnings/long/remax_earnings_long_svad30_text_h4.yaml` | 训练/复用 base |
| `earnings/long/remax_earnings_short_contiguous10m_text_h4.yaml` | 训练/复用 base |
| `earnings/long/remax_earnings_short_contiguous_full_text_h4.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/eur_changed_base.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/fisher/remax_fisher_sc23_v0.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/fisher/remax_fisher_sc23_v0_sr441.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/fisher/remax_fisher_sc23_v0_sr441_hard.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/fisher/remax_fisher_sc23_v0_sr441_hard_v2.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/fisher/remax_fisher_sc23_v0_sr441_snrn5p10.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/fisher/remax_moe_fisher_contiguous23_reference_text_history2_gspo_coraal.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/fisher/remax_sr441_v0.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/gspo_base.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_2611s3a_b2_2nd33_lf_only.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_2611s3a_b2_2nd33_only.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_2611s3a_earnings_original_sc23_fisher_original_sc23_genh2_gspo_lr2p4e6_bs256.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_2611s3a_eur_changed_euros.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_2611s3a_eur_changed_original.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_2611s3a_org_cm23_v1.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_2611s3a_org_rm23_cm23_sc23_v1.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_2611s3a_org_rm23_sc23_v0.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_2611s3a_org_rm23_sc23_v0a.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_2611s3a_org_rm23_v1.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_2611s3a_org_sc23_v0.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_2611s3a_org_sc23_v0_bs64.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_2611s3a_org_sc23_v0_clip10x.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_2611s3a_org_sc23_v0_cos.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_2611s3a_org_sc23_v0_dsp.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_2611s3a_org_sc23_v0_lr2x.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_2611s3a_org_sc23_v0a.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_2611s3a_org_sc23_v0b.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_2611s3a_org_sc23_v0c.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_2611s3a_org_sc23_v1.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_2611s3a_org_sc23_v1a.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_2611s3a_org_sc23_v2.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_2611s3a_org_sc23_v2a.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_2611s3a_org_sc23_v2a1.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_2611s3a_org_sc23_v2a_earnings_fixenc_s100.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_2611s3a_org_sc23_v2a_enhc_1k_rs23.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_2611s3a_org_sc23_v2b.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_2611s3a_org_sc23_v2c.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_2611s3a_org_sc23_v2c_snrn5p5.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_2611s3a_org_sc23_v2d.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_2611s3a_org_sc23_v2d_eurs.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_2611s3a_org_sc23_v2d_eurs_fast.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_2611s3a_org_sc23_v2d_eurs_segcf.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_2611s3a_org_sc23_v2d_eurs_segcf_noctx.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_2611s3a_org_sc23_v3.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_2611s3a_org_sc23_v4.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_2611s3a_org_sc23_v4a.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_2611s3a_sc23_v0d.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_2611s3a_v0d_rs2_2x.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_2611s3a_v0d_sc2_2x.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_2611s3a_v0d_sc3_2x.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_2611s3a_v0d_sc4_2x.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_2611s3a_v0d_sc5_2x.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_aal_region_fy21_contiguous23_reference_text_history2_gspo_coraal.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_aal_region_fy21_contiguous23_reference_text_history2_gspo_coraal_prompt5120_resume.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_aal_region_fy21_contiguous23_reference_text_history2_gspo_coraal_prompt5632_resume.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_contig23_no_context.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_contig5_bias_h4.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_contig5_text_h2.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_contig5_text_h2_chain3.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_contig5_text_h4_lr2x_context_schedule_openlong_reference.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_earnings_short_contiguous23_bias_history2.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_earnings_short_contiguous23_fisher_1to1_reference_text_history2_gspo.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_earnings_short_contiguous23_fisher_1to1_reference_text_history2_gspo_lr4.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_earnings_short_contiguous23_fisher_1to2_reference_text_history2_gspo.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_earnings_short_contiguous23_full_bias.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_earnings_short_contiguous23_reference_text_history2_gspo.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_earnings_short_contiguous23_reference_text_history2_gspo_lora640.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_earnings_short_contiguous23_reference_text_history2_openlong_generated.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_earnings_short_contiguous23_text_history1.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_earnings_short_contiguous23_text_history2.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_earnings_short_contiguous23_text_history2_gspo.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_earnings_short_contiguous5_text_history4.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_earnings_short_random_merge23_full_bias.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_earnings_short_random_merge23_prev_bias.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_earnings_short_random_merge23_prev_bias_unfiltered.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_fl_earnings_rm23_x4_fisher_1to1_reference_text_history2_gspo_lr2p4e6.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_fl_earnings_rm23_x4_fisher_1to1_reference_text_history2_gspo_lr2p4e6_bs512_ppo2.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_mix10_text_h4.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_mix10_text_h4_lr2x_ppo2.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_mix4_noctx_bs256_n4.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_mix4_reference_text_h2_bs128_ppo128_n4_gspo.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_mix4_reference_text_h4_bs128_ppo512_n4_gspo.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_mix4_text_h4_bs128_ppo512_n4_gspo.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_mix4_text_h4_bs256_n4.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_moe_ami_icsi_contiguous23_reference_text_history2_gspo_coraal.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_moe_apptek_contiguous23_reference_text_history2_gspo_coraal.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_moe_definedai_contiguous23_reference_text_history2_gspo_coraal.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_moe_fisher_contiguous23_reference_text_history2_gspo_openlong_refbest_lr24.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_moe_podcast_contiguous23_reference_text_history2_gspo_coraal.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_moe_vox_contiguous23_reference_text_history2_gspo_coraal.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_rm23_no_context.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_rm23_text_h1.yaml` | 训练/复用 base |
| `earnings/prompt_ctx/remax_short_flrm23x4_contig5_text_h4_equal.yaml` | 训练/复用 base |
| `earnings/remax_earnings_long_bs4_sl1.yaml` | 训练/复用 base |
| `earnings/remax_earnings_long_sl1.yaml` | 训练/复用 base |
| `earnings/remax_earnings_short_baseline.yaml` | 训练/复用 base |
| `earnings/remax_earnings_short_context_aware.yaml` | 训练/复用 base |
| `earnings/remax_earnings_short_context_aware_u2_context.yaml` | 训练/复用 base |
| `earnings/remax_earnings_short_contiguous23_context.yaml` | 训练/复用 base |
| `earnings/remax_earnings_short_contiguous23_mix_context.yaml` | 训练/复用 base |
| `earnings/remax_earnings_short_contiguous23_mix_no_context.yaml` | 训练/复用 base |
| `earnings/remax_earnings_short_contiguous23_no_context.yaml` | 训练/复用 base |
| `earnings/remax_earnings_short_contiguous23_sc_fl_mix_no_context.yaml` | 训练/复用 base |
| `earnings/remax_earnings_short_contiguous23_sc_mix_context.yaml` | 训练/复用 base |
| `earnings/remax_earnings_short_contiguous23_sc_mix_no_context.yaml` | 训练/复用 base |
| `earnings/remax_earnings_short_fl5.yaml` | 训练/复用 base |
| `earnings/remax_earnings_short_random_merge15_x4_context.yaml` | 训练/复用 base |
| `earnings/remax_earnings_short_random_merge15_x4_no_context.yaml` | 训练/复用 base |
| `earnings/remax_earnings_short_random_merge23_context.yaml` | 训练/复用 base |
| `earnings/remax_earnings_short_random_merge23_no_context.yaml` | 训练/复用 base |
| `earnings/remax_earnings_short_random_merge23_no_train_context.yaml` | 训练/复用 base |
| `earnings/remax_earnings_short_random_merge23_x4_context.yaml` | 训练/复用 base |
| `earnings/remax_earnings_short_random_merge23_x4_no_context.yaml` | 训练/复用 base |
| `earnings/remax_earnings_short_sc.yaml` | 训练/复用 base |
| `earnings/remax_earnings_short_sc1.yaml` | 训练/复用 base |
| `earnings/remax_earnings_short_sc1_context_continue800.yaml` | 训练/复用 base |
| `earnings/remax_earnings_short_sc1_no_context_continue800.yaml` | 训练/复用 base |
| `earnings/remax_earnings_short_sc1a.yaml` | 训练/复用 base |
| `earnings/remax_earnings_short_sc2.yaml` | 训练/复用 base |
| `earnings/remax_earnings_short_sc2a.yaml` | 训练/复用 base |
| `earnings/remax_earnings_short_sl1.yaml` | 训练/复用 base |
| `earnings/remax_earnings_short_sl2.yaml` | 训练/复用 base |
| `earnings/remax_earnings_short_sl3.yaml` | 训练/复用 base |
| `earnings/remax_earnings_short_sl4.yaml` | 训练/复用 base |
| `earnings/remax_fl_earnings_short_random_merge23_x4_context.yaml` | 训练/复用 base |
| `earnings/remax_fl_earnings_short_random_merge23_x4_context_schedule_history2_1epoch.yaml` | 训练/复用 base |
| `earnings/remax_fl_earnings_short_random_merge23_x4_no_context.yaml` | 训练/复用 base |
| `earnings/remax_fl_earnings_short_random_merge23_x4_no_context_2epochs.yaml` | 训练/复用 base |
| `earnings/remax_fl_earnings_short_random_merge23_x4_no_context_a.yaml` | 训练/复用 base |
| `earnings/remax_fl_earnings_short_random_merge23_x4_no_context_b.yaml` | 训练/复用 base |
| `earnings/remax_fl_earnings_short_random_merge23_x4_no_context_c.yaml` | 训练/复用 base |
| `earnings/remax_fl_earnings_short_random_merge23_x4_no_context_d.yaml` | 训练/复用 base |
| `earnings/remax_fl_earnings_short_random_merge23_x4_no_context_e.yaml` | 训练/复用 base |
| `earnings/remax_fl_earnings_short_random_merge23_x4_reference_context.yaml` | 训练/复用 base |
| `earnings/remax_fl_earnings_short_random_merge23_x4_reference_context_openlong.yaml` | 训练/复用 base |
| `earnings/remax_fl_earnings_short_random_merge23_x4_reference_context_openlong_gspo_lr2.yaml` | 训练/复用 base |
| `earnings/remax_fl_earnings_short_random_merge23_x4_text_history2.yaml` | 训练/复用 base |
| `eval/eval_2611r2_s900_earnings22_voxpopuli_clean_zip.yaml` | val_only |
| `eval/eval_2611s3a_gspo1800_openfull_zip.yaml` | val_only |
| `eval/eval_2611s3a_openfull_zip.yaml` | val_only |
| `eval/eval_agent_dtest_hint.yaml` | val_only |
| `eval/eval_agent_dtest_moe.yaml` | val_only |
| `eval/eval_base.yaml` | val_only |
| `eval/eval_digitsymbol_hint.yaml` | val_only |
| `eval/eval_earnings22_clean_context_zip.yaml` | val_only |
| `eval/eval_enus_dtest.yaml` | val_only |
| `eval/eval_enus_eer.yaml` | val_only |
| `eval/eval_enus_eer_prompt_h1.yaml` | val_only |
| `eval/eval_enus_eer_prompt_off.yaml` | val_only |
| `eval/eval_enus_ter.yaml` | val_only |
| `eval/eval_enus_ter_missing.yaml` | val_only |
| `eval/eval_nonspeech_fsd.yaml` | val_only |
| `eval/eval_openfull_dsp_zip.yaml` | val_only |
| `eval/eval_openfull_zip.yaml` | val_only |
| `eval/eval_openlong_context_zip.yaml` | val_only |
| `eval/eval_openlong_hard_chunk_2s_zip.yaml` | val_only |
| `eval/eval_openlong_hard_chunk_30s_zip.yaml` | val_only |
| `eval/eval_openlong_hard_chunk_4s_zip.yaml` | val_only |
| `eval/eval_openlong_hard_chunk_60s_zip.yaml` | val_only |
| `eval/eval_openlong_hard_chunk_8s_zip.yaml` | val_only |
| `eval/eval_openlong_reference_context_zip.yaml` | val_only |
| `eval/eval_openlong_zip.yaml` | val_only |
| `eval/eval_openml_svad30_zip.yaml` | val_only |
| `eval/eval_script_hint_dtest.yaml` | val_only |
| `eval/eval_short_audio.yaml` | val_only |
| `eval/eval_tier1_dtest.yaml` | val_only |
| `eval/eval_tier1_eof_parent_recovery.yaml` | val_only |
| `eval/eval_tier2_dtest.yaml` | val_only |
| `eval/eval_tier3_dtest.yaml` | val_only |
| `eval/eval_tier4_dtest.yaml` | val_only |
| `eval/eval_tier4_zero_token_recovery.yaml` | val_only |
| `eval/eval_u2_context.yaml` | val_only |
| `eval/eval_voice_code_bench.yaml` | val_only |
| `eval/eval_voice_code_bench_canonical_basic.yaml` | val_only |
| `foreign/base.yaml` | 训练/复用 base |
| `foreign/eval_openlong.yaml` | val_only |
| `foreign/remax_foreign_base1_2611r2.yaml` | 训练/复用 base |
| `foreign/remax_foreign_quartr_fl.yaml` | 训练/复用 base |
| `foreign/remax_foreign_quartr_fl_earnings.yaml` | 训练/复用 base |
| `foreign/remax_foreign_quartr_fl_earnings_ppo2.yaml` | 训练/复用 base |
| `foreign/remax_foreign_quartr_fl_ppo2.yaml` | 训练/复用 base |
| `foreign/remax_foreign_quartr_fl_sc2.yaml` | 训练/复用 base |
| `long/hc_fy24q3_1_reference_context.yaml` | 训练/复用 base |
| `long/hc_fy24q3_1_reference_context_consecutive_max3.yaml` | 训练/复用 base |
| `long/hc_fy24q3_1_reference_context_word_0_5_max1.yaml` | 训练/复用 base |
| `long/remax_main_base3a_2611r2_sl_long5.yaml` | 训练/复用 base |
| `long/remax_main_base3a_2611r2_sl_long5_bs64.yaml` | 训练/复用 base |
| `long/remax_main_base3a_2611r2_sl_long5_bs64_sl1to10.yaml` | 训练/复用 base |
| `long/remax_main_base3a_2611r2_sl_long5_continue868.yaml` | 训练/复用 base |
| `main/remax_hc_fy24q3_1_v3_contig23_reference_context_gspo_openlong_lr4.yaml` | 训练/复用 base |
| `main/remax_hc_fy24q3_1_v3_originals_gspo_openlong_lr4.yaml` | 训练/复用 base |
| `main/remax_main_base3a_2611r2.yaml` | 训练/复用 base |
| `main/remax_main_base3a_2611r2_gspo_openlong.yaml` | 训练/复用 base |
| `main/remax_main_base3a_2611r2_gspo_openlong_lr2_steps2.yaml` | 训练/复用 base |
| `main/remax_main_base3a_2611r2_gspo_openlong_lr4_steps2.yaml` | 训练/复用 base |
| `main/remax_main_base3a_2611r2_ppo2.yaml` | 训练/复用 base |
| `main/remax_main_base3a_2611r2_ppo3.yaml` | 训练/复用 base |
| `merge/remax_main_base3a_2611r2_sl_merge3m_sl1to10.yaml` | 训练/复用 base |
| `merge/remax_main_base3a_2611r2_sl_merge3m_sl1to10_bs8.yaml` | 训练/复用 base |
| `merge/remax_main_base3a_2611r2_sl_merge3m_sl5to30_bs16.yaml` | 训练/复用 base |
| `merge/remax_main_base3a_2611r2_sl_merge3m_sl5to30_bs8.yaml` | 训练/复用 base |
| `merge/remax_main_base3a_2611r2_sl_offline_merge3m.yaml` | 训练/复用 base |
| `pname/remax_hc_clean_v0.yaml` | 训练/复用 base |
| `rand_segment/remax_main_base3a_2611r2_sc.yaml` | 训练/复用 base |
| `rand_segment/remax_main_base3a_2611r2_sc1.yaml` | 训练/复用 base |
| `rand_segment/remax_main_base3a_2611r2_sc1a.yaml` | 训练/复用 base |
| `rand_segment/remax_main_base3a_2611r2_sc2.yaml` | 训练/复用 base |
| `rand_segment/remax_main_base3a_2611r2_sl.yaml` | 训练/复用 base |
| `rand_segment/remax_main_base3a_2611r2_sl1.yaml` | 训练/复用 base |
| `rand_segment/remax_main_base3a_2611r2_sl2.yaml` | 训练/复用 base |
| `rand_segment/remax_main_base3a_2611r2_sl3.yaml` | 训练/复用 base |
| `rand_segment/remax_main_base3a_2611r2_sl4.yaml` | 训练/复用 base |
| `sft/eval_sft_base3a_2611r2.yaml` | val_only |
| `sft/eval_sft_checkpoints_base3a_2611r2.yaml` | val_only |
| `urgent/eval_urgent_gspo_e4_full.yaml` | val_only |
| `urgent/remax_urgent_base0b_v0_e4.yaml` | 训练/复用 base |
| `urgent/remax_urgent_base0b_v0_e4_gspo.yaml` | 训练/复用 base |
| `urgent/remax_urgent_gspo_e4.yaml` | 训练/复用 base |
| `urgent/remax_urgent_gspo_e4_echo.yaml` | 训练/复用 base |
| `urgent/remax_urgent_gspo_e4_snrn5p5.yaml` | 训练/复用 base |
| `v2_release/remax_v2s3a_v4.yaml` | 训练/复用 base |
| `v2_release/remax_v2s3a_v4_ab_ctrl.yaml` | 训练/复用 base |
| `v2_release/remax_v2s3a_v4_ab_eur.yaml` | 训练/复用 base |
| `v2_release/remax_v2s3a_v4_ab_eur_fisher.yaml` | 训练/复用 base |
| `v2_release/remax_v2s3a_v4_ab_eur_fisher_mixed.yaml` | 训练/复用 base |
| `v2_release/remax_v2s3a_v4_ab_eur_fisher_mixed_b2.yaml` | 训练/复用 base |
| `v2_release/remax_v2s3a_v4_ab_eur_fisher_mixed_ft_b2_2nd33.yaml` | 训练/复用 base |
| `v2_release/remax_v2s3a_v4_ab_eur_fisher_mixed_ft_fisher_numbers_written.yaml` | 训练/复用 base |
| `v2_release/remax_v2s3a_v4_ab_eur_fisher_mixed_org.yaml` | 训练/复用 base |
| `v2_release/remax_v2s3a_v4_ab_eur_fisher_simple.yaml` | 训练/复用 base |
| `v2_release/remax_v2s3a_v4_ab_eur_identity.yaml` | 训练/复用 base |
| `v2_release/remax_v2s3a_v4_ab_fisher.yaml` | 训练/复用 base |
| `v2_release/remax_v2s3a_v4_ab_identity.yaml` | 训练/复用 base |
| `v2_release/remax_v2s3a_v4a.yaml` | 训练/复用 base |
| `v2_release/remax_v2s3a_v4a_mixed.yaml` | 训练/复用 base |
| `v2_release/v2s3a_base.yaml` | 训练/复用 base |

未列入：`sft/sft_base3a_2611r2.yaml`，其解析结果没有 algorithm.adv_estimator；data 片段不作为训练入口清单枚举。
