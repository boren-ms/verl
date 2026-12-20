"""MOSS multi-window R-win training with the shared long-audio ASR input path.

Each JSONL row contains adjacent audio slices and fine-grained references.
The first window starts without exemplars; subsequent windows may use only
this trajectory's earlier outputs. All windows share the configurable mean
R-win reward, with a greedy trajectory as the ReMax baseline. No precomputed
memory state or CAM++ embedding checkpoint is loaded.
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from dataclasses import replace
from functools import lru_cache

import numpy as np
import torch

from recipe.phimm.agentic.agent_loop import ASRAgentLoop
from recipe.phimm.agentic.dataset import ASRDataset
from recipe.phimm.agentic.trainer import ASRTrainerSync
from recipe.phimm.utils.audio import load_audio, set_chunk_load_mode
from verl.experimental.agent_loop.agent_loop import AgentLoopOutput
from verl.utils.profiler import simple_timer

from .memory import MemoryConfig, SessionMemory
from .rl_adv import AdvantageConfig, inject_faults, valid_group_advantages
from .rl_score import RewardConfig, WindowOutput, score_trajectory
from .rl_traj import local_window_segments, window_validity
from .rl_vote import field_configs, reward_config, vote_reward, window_accuracies

SR = 16000
DEFAULT_PROMPT = (
    "请将音频转写为文本，每一段需以起始时间戳和说话人编号"
    "（[S01]、[S02]、[S03]…）开头，正文为对应的语音内容，"
    "并在段末标注结束时间戳，以清晰标明该段语音范围。"
)


def transcription_messages():
    return [
        {
            "role": "user",
            "content": [{"type": "audio", "audio": "window"}, {"type": "text", "text": DEFAULT_PROMPT}],
        }
    ]


@lru_cache(maxsize=2)
def moss_processor(model_path: str):
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True, fix_mistral_regex=True)
    try:  # keep the official prompt text when the official package is importable
        import moss_transcribe_diarize.inference_utils as iu

        if iu.DEFAULT_PROMPT != DEFAULT_PROMPT:
            raise ValueError("MOSS default prompt changed upstream")
    except ImportError:
        pass
    text = processor.apply_chat_template(transcription_messages(), tokenize=False, add_generation_prompt=True)
    return processor, text, processor.tokenizer.encode(text, add_special_tokens=False)


class MossTrajectoryAgentLoop(ASRAgentLoop):
    def _moss(self):
        return self.config.asr.moss

    async def rollout(self, traj: dict, sampling_params: dict, *, greedy: bool, segments):
        cfg = self._moss()
        processor, _, vllm_prompt_ids = await asyncio.to_thread(
            moss_processor, self.config.actor_rollout_ref.model.path
        )
        chunks, plan, offset = [], [], 0.0
        for segment in segments:
            audio, rate = await asyncio.to_thread(load_audio, segment)
            if rate != SR:
                raise ValueError(f"Shared ASR loader returned {rate} Hz, expected {SR}")
            length = len(audio) / SR
            plan.append((offset, length))
            chunks.append(audio)
            offset += length
        wav = np.concatenate(chunks)
        if abs(offset - float(traj["audio_length"])) > len(chunks) / SR + 1e-6:
            raise ValueError("Loaded audio duration differs from audio_length")
        mem = SessionMemory(
            wav,
            SR,
            plan,
            use_memory=bool(cfg.get("enable_prefix", True)),
            config=replace(MemoryConfig.m3b(), campplus_fallback=False),
        )
        params = dict(sampling_params)
        params["max_tokens"] = self.rollout_config.response_length
        params["stop_token_ids"] = list(cfg.get("stop_token_ids", [processor.tokenizer.eos_token_id]))
        if greedy:
            params.update(temperature=0.0, top_p=1.0, top_k=-1, logprobs=False)
        eos = processor.tokenizer.eos_token_id
        outputs, windows, records = [], [], []
        for k in range(len(plan)):
            audio = mem.next_input()
            inputs = await asyncio.to_thread(processor, text=self._prompt_text(), audio=[audio], return_tensors="pt")
            prompt_ids = inputs["input_ids"][0].tolist()
            if len(prompt_ids) > self.rollout_config.prompt_length:
                raise ValueError(
                    f"MOSS window prompt has {len(prompt_ids)} tokens > {self.rollout_config.prompt_length}"
                )
            mm = {
                "input_features": inputs["input_features"].to(torch.bfloat16),
                "audio_feature_lengths": inputs["audio_feature_lengths"],
            }
            metrics = {}
            with simple_timer("generate_sequences", metrics):
                out = await self.server_manager.generate(
                    request_id=uuid.uuid4().hex,
                    prompt_ids=vllm_prompt_ids,
                    sampling_params=params,
                    audio_data=[(audio, SR)],
                )
            if not out.token_ids:
                raise ValueError("MOSS rollout returned an empty token sequence")
            if params.get("logprobs") and (out.log_probs is None or len(out.log_probs) != len(out.token_ids)):
                raise ValueError("MOSS rollout must return one logprob per sampled token")
            truncated = out.token_ids[-1] != eos
            raw = processor.tokenizer.decode(out.token_ids, skip_special_tokens=True).strip()
            input_s = len(audio) / SR
            valid, why = window_validity(raw, truncated=truncated, input_s=input_s)
            n_before = len(mem.segments)
            rec = await asyncio.to_thread(
                mem.consume, raw, generated_tokens=len(out.token_ids), truncated=truncated, input_s=round(input_s, 3)
            )
            lo, hi = plan[k][0], plan[k][0] + plan[k][1]
            windows.append(WindowOutput(k, lo, hi, local_window_segments(mem, n_before, rec), valid))
            records.append(
                {
                    "k": k,
                    "prefix_len": rec["prefix_len"],
                    "n_exemplars": len(rec["exemplars"]),
                    "tokens": len(out.token_ids),
                    "prompt_len": len(prompt_ids),
                    "invalid": why,
                    "raw": raw,
                    "gen_s": metrics.get("generate_sequences"),
                }
            )
            outputs.append(
                AgentLoopOutput(
                    prompt_ids=prompt_ids,
                    response_ids=list(out.token_ids),
                    response_mask=[1] * len(out.token_ids),
                    response_logprobs=out.log_probs,
                    multi_modal_data={"multi_modal_inputs": mm},
                    metrics=metrics,
                    num_turns=2,
                    extra_fields={**out.extra_fields, "asr_previous_context": ""},
                )
            )
        return outputs, windows, records, wav

    def _prompt_text(self):
        return moss_processor(self.config.actor_rollout_ref.model.path)[1]

    async def inval_decode(self, row: dict):
        """In-training M2 validation of one recording (``inval``): ``moss.window_decode`` M1 windows.

        The recording is loaded with the official loader and cut by ``window_plan``; all windows are
        decoded greedily and concurrently. Returns one placeholder output (the first window's tokens)
        whose ``reward_extra_info["moss_inval_record"]`` is the ``details.raw.jsonl`` row.
        """
        import moss_transcribe_diarize.inference_utils as iu

        from .inval import inval_config, session_record, window_entry, window_slices

        cfg = inval_config(self.config)
        processor, _, vllm_prompt_ids = await asyncio.to_thread(
            moss_processor, self.config.actor_rollout_ref.model.path
        )
        sr = processor.feature_extractor.sampling_rate
        wav = await asyncio.to_thread(iu.load_audio_item, row["audio_path"], sampling_rate=sr)
        max_tokens = int(cfg.max_tokens or self.rollout_config.response_length)
        eos = processor.tokenizer.eos_token_id
        params = {
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": -1,
            "logprobs": False,
            "max_tokens": max_tokens,
            "stop_token_ids": list(self._moss().get("stop_token_ids", [eos])),
        }
        t0 = asyncio.get_running_loop().time()

        async def decode(index, offset, start, stop):
            audio = wav[start:stop].astype(np.float32)
            metrics = {}
            with simple_timer("generate_sequences", metrics):
                out = await self.server_manager.generate(
                    request_id=uuid.uuid4().hex,
                    prompt_ids=vllm_prompt_ids,
                    sampling_params=params,
                    audio_data=[(audio, sr)],
                )
            ids = list(out.token_ids)
            raw = processor.tokenizer.decode(ids, skip_special_tokens=True).strip()
            entry = window_entry(
                index,
                offset,
                len(audio),
                sr,
                raw,
                prompt_len=None,
                generated_tokens=len(ids),
                eos_stop=bool(ids) and ids[-1] == eos,
                max_tokens=max_tokens,
                gen_s=metrics.get("generate_sequences", 0.0),
            )
            return entry, audio, ids, metrics

        slices = window_slices(len(wav), sr, cfg.window_seconds, cfg.min_tail_seconds)
        tasks = [asyncio.create_task(decode(i, *s)) for i, s in enumerate(slices)]
        try:
            results = await asyncio.gather(*tasks)
        except BaseException:
            # One window failed: cancel and drain the sibling windows before the failure propagates, so
            # no request of this recording is still running when the validation call is marked failed.
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
        windows = [r[0] for r in results]
        record = session_record(row, len(wav), sr, cfg, windows, asyncio.get_running_loop().time() - t0)
        _, audio, ids, metrics = results[0]
        inputs = await asyncio.to_thread(processor, text=self._prompt_text(), audio=[audio], return_tensors="pt")
        info = {
            "moss_inval_record": json.dumps(record, ensure_ascii=False),
            "asr_data_source": row["dataset"],
            "inval_windows": float(len(windows)),
        }
        return AgentLoopOutput(
            prompt_ids=inputs["input_ids"][0].tolist(),
            response_ids=ids or [eos],
            response_mask=[1] * max(len(ids), 1),
            multi_modal_data={
                "multi_modal_inputs": {
                    "input_features": inputs["input_features"].to(torch.bfloat16),
                    "audio_feature_lengths": inputs["audio_feature_lengths"],
                }
            },
            reward_score=0.0,
            metrics=metrics,
            num_turns=2,
            extra_fields={"reward_extra_info": info, "asr_previous_context": ""},
        )

    def score(self, traj, windows, wav, baseline=None):
        cfg = self._moss()
        if cfg.reward_mode == "vote":
            return self._score_vote(traj, windows, baseline)
        if cfg.reward_mode != "win":
            raise ValueError("Data format v2 supports R-win or vote only; R_linked is unavailable without CAM++")
        config = RewardConfig(**dict(cfg.get("reward", {})))
        effective = {
            **config.effective(traj["source"]),
            "source": traj["source"],
            "language": traj["language"],
            "r_linked": "unavailable",
        }
        self._log_effective(effective)
        return score_trajectory(traj, windows, config=config)

    def _log_effective(self, effective):
        serialized = json.dumps(effective, sort_keys=True)
        logged = getattr(self, "_logged_reward_configs", set())
        if serialized not in logged:
            logging.getLogger(__name__).warning("MOSS effective reward config: %s", serialized)
            self._logged_reward_configs = logged | {serialized}

    def _score_vote(self, traj, windows, baseline):
        """Single-window field votes against the greedy window (``rl_vote``)."""
        if len(windows) != 1:
            raise ValueError(f"The window vote reward needs single-window rows, got {len(windows)} windows")
        from omegaconf import OmegaConf

        cfg = self._moss()
        plain = lambda node: OmegaConf.to_container(node, resolve=True) if OmegaConf.is_config(node) else node  # noqa: E731
        config = reward_config(plain(cfg.get("reward")))
        vote = plain(cfg.get("vote")) or {}
        fields = field_configs(vote.get("fields"))
        reduce = vote.get("reduce", "average")
        self._log_effective(
            {
                **config.effective(traj["source"]),
                "source": traj["source"],
                "language": traj["language"],
                "reward_mode": "vote",
                "fields": fields,
                "reduce": reduce,
            }
        )
        window = windows[0]
        accs = window_accuracies(traj, window.lo, window.hi, window.segments, valid=window.valid, config=config)
        result = vote_reward(accs, baseline, fields=fields, reduce=reduce)
        result.update({k: float(accs[k]) for k in ("ref_s", "miss_s", "fa_s", "conf_s")})
        result.update({k: float(accs[k]) for k in ("word_err", "word_len", "char_err", "char_len")})
        result["invalid"] = int(not window.valid)
        result["n_windows"] = 1
        return result

    @staticmethod
    def _traj(row):
        return json.loads(row["moss_traj_json"])

    async def greedy_baseline(self, row):
        traj = self._traj(row)
        _, windows, records, wav = await self.rollout(
            traj, {"temperature": 0.0}, greedy=True, segments=row["asr_segments"]
        )
        result = await asyncio.to_thread(self.score, traj, windows, wav)
        return "\n".join(r["raw"] for r in records), result

    async def run(self, sampling_params, **kwargs):
        if kwargs["asr_validate"]:
            if "moss_inval_json" not in kwargs:
                raise NotImplementedError(
                    "MOSS RL validation is the in-training M2 validation (asr.moss.inval.enable=true) "
                    "or the offline PX/M2 pipeline (test_freq=-1)"
                )
            return await self.inval_decode(json.loads(kwargs["moss_inval_json"]))
        traj = self._traj(kwargs)
        outputs, windows, records, wav = await self.rollout(
            traj, sampling_params, greedy=False, segments=kwargs["asr_segments"]
        )
        resolve_greedy = kwargs.pop("asr_resolve_greedy", None)
        if resolve_greedy is not None:
            # Concurrent ReMax: wait for the greedy baseline only now, before scoring reads it.
            kwargs.update(await resolve_greedy())
        greedy = (kwargs.get("extra_info") or {}).get("greedy_reward") or {}
        baseline = None
        if self._moss().reward_mode == "vote":
            if not greedy:
                raise ValueError("The window vote reward needs the concurrent greedy baseline (adv_estimator=remax)")
            baseline = {k.removeprefix("acc_"): v for k, v in greedy.items() if k.startswith("acc_")}
        result = await asyncio.to_thread(self.score, traj, windows, wav, baseline)
        info = {
            **{k: v for k, v in result.items() if isinstance(v, int | float)},
            "greedy_score": float(greedy.get("score", float("nan"))),
            "greedy_r_win": float(greedy.get("r_win", float("nan"))),
            # 1 when the greedy window did not parse; NaN without a greedy baseline.
            "greedy_invalid": float(greedy.get("invalid", float("nan"))),
            "adv_raw": float(result["score"]) - float(greedy.get("score", float("nan"))),
            "n_exemplars": float(np.mean([r["n_exemplars"] for r in records])),
            "prefix_s": float(np.mean([r["prefix_len"] for r in records])),
            "resp_tokens": float(np.mean([r["tokens"] for r in records])),
            "gen_s": float(np.mean([r["gen_s"] or 0.0 for r in records])),
            # Share of the window covered by the output; early stop = last end < 80% of the window.
            "last_end_frac": float(np.mean([_last_end_frac(w) for w in windows])),
            "early_stop": float(np.mean([_last_end_frac(w) < 0.8 for w in windows])),
            "truncated": float(np.mean([r["invalid"] == "truncated" for r in records])),
            "asr_data_source": kwargs["data_source"],
            "traj_uid": str(kwargs["uid"]),
            "traj_sample": f"{kwargs['uid']}_{kwargs.get('session_id', 0)}",
        }
        dump_dir = self._moss().get("sample_dump_dir")
        if dump_dir:
            # Smoke diagnostics: one JSON line per sample with its and the greedy raw outputs.
            record = {
                "id": traj["id"],
                "uid": str(kwargs["uid"]),
                "sample": info["traj_sample"],
                "raw": [r["raw"] for r in records],
                "greedy_raw": (kwargs.get("extra_info") or {}).get("greedy_hyp"),
                "result": result,
                "greedy": greedy,
                "tokens": [r["tokens"] for r in records],
                "invalid": [r["invalid"] for r in records],
                "generate_s": [r["gen_s"] for r in records],
            }
            await asyncio.to_thread(_append_jsonl, dump_dir, record)
        for index, output in enumerate(outputs):
            output.reward_score = float(result["score"])
            output.extra_fields["reward_extra_info"] = info
            output.extra_fields["asr_segment_index"] = index
            output.extra_fields["asr_num_segments"] = len(outputs)
        return outputs


def _last_end_frac(window) -> float:
    last = max((segment.end for segment in window.segments), default=window.lo)
    return (last - window.lo) / max(window.hi - window.lo, 1e-9)


def _append_jsonl(directory, record):
    import os

    os.makedirs(directory, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False, default=float) + "\n"
    with open(os.path.join(directory, f"samples.{os.getpid()}.jsonl"), "a", encoding="utf-8") as stream:
        stream.write(line)


class MossTrajectoryDataset(ASRDataset):
    """V2 trajectory JSONL in the shared ASR dataset's audio-list contract."""

    def __init__(self, data_files, tokenizer, config, processor=None, max_samples=-1):
        files = [data_files] if isinstance(data_files, str) else list(data_files)
        # Same rule as phimm's ASR dataset: the training set is the one built from train_files.
        # (P3v3 sets val_files == train_files with test_freq=-1; validation is the offline PX pipeline.)
        train = config.get("train_files")
        self.validate = files != ([train] if isinstance(train, str) else list(train or []))
        # In-training M2 validation (asr.moss.inval, data.moss_inval): val_files are the recording
        # manifests, one validation row per recording (vibevoice_asr.moss.inval).
        self.inval = bool(self.validate and config.get("moss_inval", False))
        self.rows = []
        if self.inval:
            from .inval import manifest_rows

            self.rows = manifest_rows(files)
        else:
            for path in files:
                from verl.utils.fs import copy_to_local

                with open(copy_to_local(path)) as f:
                    self.rows.extend(json.loads(line) for line in f if line.strip())
        if max_samples > 0:
            self.rows = self.rows[:max_samples]
        set_chunk_load_mode(config.get("chunk_load_mode") or "indexed")
        self.prompt_key = "prompt"
        self.groups = None
        self.ds = [self._asr_row(index) for index in range(len(self.rows))]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return super().__getitem__(index) | {"asr_validate": self.validate}

    def _asr_row(self, index):
        r = self.rows[index]
        if self.inval:
            prompt = [{"role": "user", "content": DEFAULT_PROMPT}]
            return {
                "data_source": r["dataset"],
                "prompt": prompt,
                "raw_prompt": prompt,
                "reward_model": {"ground_truth": "", "style": "rule"},
                "extra_info": {"inval_id": r["id"], "index": index},
                "moss_inval_json": json.dumps(r, ensure_ascii=False),
                "audio_path": r["audio_path"],
                "index": index,
                "asr_validate": True,
                "agent_name": "asr",
            }
        from .rl_data import validate_row

        validate_row(r)
        prompt = [{"role": "user", "content": DEFAULT_PROMPT}]
        row = {
            "data_source": r["source"],
            "prompt": prompt,
            "raw_prompt": prompt,
            "reward_model": {"ground_truth": "", "style": "rule"},
            "extra_info": {"traj_id": r["id"], "index": index},
            "moss_traj_json": json.dumps(r, ensure_ascii=False),
            "audio_path": r["audio_path"],
            "index": index,
            "asr_validate": self.validate,
            "agent_name": "asr",
        }
        return row


def group_metrics(records: list[tuple[str, str, float]]) -> dict:
    """Within-group reward variance and the share of groups whose sampled rewards are all equal.

    ``records``: (trajectory uid, sample id, reward) per actor row; the K windows of a sample repeat it.
    """
    groups = {}
    for uid, sample, score in records:
        groups.setdefault(uid, {})[sample] = score
    var = [float(np.var(list(v.values()))) for v in groups.values() if len(v) > 1]
    same = [float(np.ptp(list(v.values())) < 1e-9) for v in groups.values() if len(v) > 1]
    return {
        "moss/group_reward_var/mean": float(np.mean(var)) if var else float("nan"),
        "moss/group_reward_std/mean": float(np.mean(np.sqrt(var))) if var else float("nan"),
        "moss/group_all_equal_frac": float(np.mean(same)) if same else float("nan"),
        "moss/groups": float(len(var)),
    }


def vote_metrics(infos: list[dict]) -> dict:
    """Per-source means of the window vote fields and the share of samples whose delta is nonzero.

    ``infos``: one ``reward_extra_info`` per actor row. Keys ``acc_/g_/d_/v_<field>``; NaN
    (fields undefined for a window) is skipped.
    """
    by_source = {}
    for info in infos:
        for source in ("all", info.get("asr_data_source", "unknown")):
            bucket = by_source.setdefault(source, {})
            for key, value in info.items():
                if key.startswith(("acc_", "g_", "d_", "v_")) and isinstance(value, int | float):
                    bucket.setdefault(key, []).append(float(value))
    metrics = {}
    for source, bucket in by_source.items():
        for key, values in bucket.items():
            values = np.asarray(values, dtype=np.float64)
            values = values[np.isfinite(values)]
            if not values.size:
                continue
            metrics[f"moss_vote/{source}/{key}/mean"] = float(values.mean())
            if key.startswith("d_"):
                metrics[f"moss_vote/{source}/{key}/nonzero_frac"] = float(np.mean(np.abs(values) > 1e-12))
                metrics[f"moss_vote/{source}/{key}/std"] = float(values.std())
    return metrics


class MossTrainerSync(ASRTrainerSync):
    def _compute_advantage(self, batch, metrics):
        """``asr.moss.advantage.mode=valid_group``: replace the ReMax advantage (``rl_adv``).

        Before the base step, invalid samples and skipped groups get an all-zero ``response_mask``
        and ``loss_mask``, so rollout-correction weights, PG, KL and the token-mean denominator see
        only kept tokens. After it, advantages become the per-sample valid-group value on kept tokens.
        When no token is kept, the base step is not run and the actor update is skipped.
        The ReMax greedy decode still runs (adv_estimator stays remax); its score is unused here.
        """
        config = advantage_config(self.config)
        if config.mode is None:
            return super()._compute_advantage(batch, metrics)
        import transfer_queue as tq
        from tensordict import TensorDict

        data = tq.kv_batch_get(
            keys=batch.keys, partition_id=batch.partition_id, select_fields=["extra_fields", "response_mask"]
        )
        rows, uids, scores, valid, greedy_valid = [], [], [], [], []
        for i, (tag, record) in enumerate(zip(batch.tags, list(data["extra_fields"]), strict=True)):
            if tag.get("is_padding", False):
                continue
            info = record.get("reward_extra_info", {})
            if "traj_uid" not in info or not np.isfinite(info.get("greedy_invalid", float("nan"))):
                raise ValueError("valid_group advantages need the vote reward with its concurrent greedy")
            rows.append(i)
            uids.append(info["traj_uid"])
            scores.append(float(info["score"]))
            valid.append(not info["invalid"])
            greedy_valid.append(not info["greedy_invalid"])
        injected = set()
        if config.debug_invalid_groups or config.debug_zero_std_groups or config.debug_invalid_samples:
            scores, valid, injected = inject_faults(uids, scores, valid, config)
        adv_rows, keep_rows, stats = valid_group_advantages(uids, scores, valid, greedy_valid, config)
        stats["moss_v2/debug_injected_rows"] = float(len(injected))
        adv = np.zeros(len(batch), dtype=np.float64)
        keep = np.ones(len(batch), dtype=bool)  # padding rows keep their (no-op) masks
        adv[rows], keep[rows] = adv_rows, keep_rows
        all_skipped = not keep_rows.any()
        stats["moss_v2/all_skipped"] = float(all_skipped)
        masks = list(data["response_mask"].unbind())
        masked = [m * int(k) for m, k in zip(masks, keep, strict=True)]
        stats["moss_v2/kept_token_frac"] = float(sum(int(m.sum()) for m in masked)) / max(
            sum(int(m.sum()) for m in masks), 1
        )
        nested = lambda xs: torch.nested.as_nested_tensor(xs, layout=torch.jagged)  # noqa: E731
        tq.kv_batch_put(
            keys=batch.keys,
            partition_id=batch.partition_id,
            fields=TensorDict(
                {"response_mask": nested(masked), "loss_mask": nested([m.clone() for m in masked])},
                batch_size=len(batch),
            ),
        )
        if all_skipped:
            # No kept token: the base step would divide by zero (rollout correction asserts on an
            # all-zero mask, token-mean gets 0/0), so write zero advantages and skip the actor update.
            self._moss_skip_update = True
        else:
            batch = super()._compute_advantage(batch, metrics)
        values = nested([m.to(torch.float32) * float(a) for m, a in zip(masked, adv, strict=True)])
        tq.kv_batch_put(
            keys=batch.keys,
            partition_id=batch.partition_id,
            fields=TensorDict({"advantages": values, "returns": values.clone()}, batch_size=len(batch)),
        )
        metrics.update(stats)
        if config.debug_dump_dir and not all_skipped:
            threshold = float(self.config.algorithm.rollout_correction.rollout_is_threshold)
            _dump_advantage_check(
                batch,
                config.debug_dump_dir,
                self.global_steps,
                uids,
                rows,
                valid,
                keep,
                adv,
                threshold,
                scores,
                injected,
            )
        return batch

    def _validate(self):
        """``asr.moss.inval.enable``: in-training M2 validation (``vibevoice_asr.moss.inval``).

        Decodes every validation recording on the rollout servers (``MossTrajectoryAgentLoop.inval_decode``),
        then links with CAM++ and scores with the frozen protocol scorer. Returns ``val/<set>/*`` metrics.
        Disabled: the base validation (unchanged).
        """
        from .inval import evaluate, inval_config

        cfg = inval_config(self.config)
        if not cfg.enable:
            return super()._validate()
        if not self.config.data.get("moss_inval", False):
            raise ValueError("asr.moss.inval.enable needs data.moss_inval=true and data.val_files = the manifests")
        import time
        import uuid as uuid_lib
        from pathlib import Path

        import transfer_queue as tq

        from verl.utils import tensordict_utils as tu

        if cfg.run_prefix is None:
            cfg.run_prefix = f"inval-{self.config.trainer.experiment_name}"
        t0 = time.monotonic()
        records = []
        for batch_dict in self.val_dataloader:
            batch_dict["uid"] = np.array(
                [str(uuid_lib.uuid4()) for _ in range(len(batch_dict["raw_prompt"]))], dtype=object
            )
            batch = tu.get_tensordict(batch_dict)
            tu.assign_non_tensor_data(batch, "global_steps", self.global_steps)
            tu.assign_non_tensor_data(batch, "validate", True)
            tags = [
                {"is_prompt": True, "status": "pending", "global_steps": self.global_steps} for _ in range(len(batch))
            ]
            tq.kv_batch_put(keys=list(batch["uid"]), partition_id="val", tags=tags)
            self.agent_loop_manager.generate_sequences(batch)
            batch, _ = self.replay_buffer.sample(
                global_steps=self.global_steps, partition_id="val", batch_size=len(batch)
            )
            data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=["extra_fields"])
            for tag, record in zip(batch.tags, list(data["extra_fields"]), strict=True):
                info = (record or {}).get("reward_extra_info", {})
                if tag.get("is_padding", False) or "moss_inval_record" not in info:
                    continue
                records.append(json.loads(info["moss_inval_record"]))
            tq.kv_clear(keys=batch.keys, partition_id=batch.partition_id)
        decode_s = time.monotonic() - t0
        expected = {}
        for row in self.val_dataset.rows:
            expected.setdefault(row["dataset"], set()).add(row["id"])
        code_dir = Path(cfg.code_dir) if cfg.code_dir else Path(__file__).resolve().parents[5]
        metrics = evaluate(cfg, self.global_steps, records, expected, code_dir, decode_s)
        logging.getLogger(__name__).warning("MOSS in-training validation step %d: %s", self.global_steps, metrics)
        return metrics

    def _update_actor(self, batch, metrics):
        if getattr(self, "_moss_skip_update", False):
            self._moss_skip_update = False
            metrics["moss_v2/update_skipped"] = 1.0
            return batch
        metrics["moss_v2/update_skipped"] = 0.0
        return super()._update_actor(batch, metrics)

    def _compute_metrics(self, batch, metrics, timing_raw, global_steps, epoch):
        super()._compute_metrics(batch, metrics, timing_raw, global_steps, epoch)
        import transfer_queue as tq

        data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=["extra_fields"])
        records, infos = [], []
        for tag, record in zip(batch.tags, list(data["extra_fields"]), strict=True):
            if tag.get("is_padding", False):
                continue
            info = record.get("reward_extra_info", {})
            if "traj_uid" in info:
                records.append((info["traj_uid"], info["traj_sample"], float(info["score"])))
                infos.append(info)
        metrics.update(group_metrics(records))
        metrics.update(vote_metrics(infos))
        # Generated length of every non-padding sample (as response_length/*, which uses the response
        # offsets, not the v2 masks), averaged over rows that carry the vote info.
        tokens = [float(info["resp_tokens"]) for info in infos if "resp_tokens" in info]
        if tokens:
            metrics["moss/resp_tokens/mean"] = float(np.mean(tokens))
            metrics["moss/resp_tokens/max"] = float(np.max(tokens))


def advantage_config(config) -> AdvantageConfig:
    from omegaconf import OmegaConf

    node = config.asr.moss.get("advantage")
    if node is None:
        return AdvantageConfig()
    return AdvantageConfig(**(OmegaConf.to_container(node, resolve=True) if OmegaConf.is_config(node) else node))


def _dump_advantage_check(batch, directory, step, uids, rows, valid, keep, adv, threshold, scores, injected):
    """Smoke diagnostics: per-row mask/advantage/IS alignment as one JSON line per row."""
    import transfer_queue as tq

    fields = ["response_mask", "loss_mask", "advantages", "old_log_probs", "rollout_log_probs", "rollout_is_weights"]
    fields.append("responses")
    data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=fields)
    columns = {k: list(data[k].unbind()) for k in fields}
    for j, i in enumerate(rows):
        row = {k: columns[k][i] for k in fields}
        mask = row["response_mask"].bool()
        expect = torch.exp(row["old_log_probs"].float() - row["rollout_log_probs"].float()).clamp(max=threshold)
        weights = row["rollout_is_weights"].float()
        record = {
            "step": int(step),
            "uid": uids[j],
            "valid": bool(valid[j]),
            "score": float(scores[j]),
            "injected": j in injected,
            "keep": bool(keep[i]),
            "adv": float(adv[i]),
            "lengths": {k: int(v.numel()) for k, v in row.items()},
            "mask_sum": int(mask.sum()),
            "loss_mask_sum": int(row["loss_mask"].sum()),
            "adv_nonzero_outside_mask": int((row["advantages"][~mask] != 0).sum()),
            "adv_unique_on_mask": sorted({round(float(x), 6) for x in row["advantages"][mask].tolist()}),
            "is_weight_max_abs_err": float((weights - expect)[mask].abs().max()) if mask.any() else 0.0,
            "is_weight_nonzero_outside_mask": int((weights[~mask] != 0).sum()),
            "is_weight_mean": float(weights[mask].mean()) if mask.any() else float("nan"),
            "is_trunc_frac": float((expect[mask] >= threshold).float().mean()) if mask.any() else float("nan"),
        }
        _append_jsonl(directory, record)
