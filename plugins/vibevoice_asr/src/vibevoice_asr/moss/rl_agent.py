"""P3 v3 RL on verl: MOSS 0.9B multi-window trajectories with the M3b prefix and linked rewards.

One dataset row = one trajectory (K adjacent 90 s windows of one recording,
``rl_traj``). Every rollout sample decodes the K windows in order on verl's
vLLM rollout; each window input is the M3b exemplar prefix + the window, built
with ``moss.memory`` exactly as in M3b decoding (the initial state comes from
the frozen model's M3b decode before the trajectory start). Each window is one
actor sample (its own prompt and audio features); all K windows share the
trajectory reward (``rl_score.trajectory_reward``), computed in the agent-loop
worker after the K windows, including the CAM++ linking. ReMax: the greedy
trajectory of the same row is the baseline (``ASRWorker._run_prompt``).
"""

from __future__ import annotations

import asyncio
import json
import threading
import uuid
from functools import lru_cache

import numpy as np
import torch
from torch.utils.data import Dataset

from recipe.phimm.agentic.agent_loop import ASRAgentLoop
from recipe.phimm.agentic.trainer import ASRTrainerSync
from verl.experimental.agent_loop.agent_loop import AgentLoopOutput
from verl.utils.profiler import simple_timer

from .rl_score import WindowOutput, trajectory_reward
from .rl_traj import FileWav, local_window_segments, restore, window_validity

SR = 16000
DEFAULT_PROMPT = (
    "请将音频转写为文本，每一段需以起始时间戳和说话人编号"
    "（[S01]、[S02]、[S03]…）开头，正文为对应的语音内容，"
    "并在段末标注结束时间戳，以清晰标明该段语音范围。"
)
_LOCK = threading.Lock()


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


@lru_cache(maxsize=1)
def campplus(ckpt: str, threads: int):
    from .speaker_link import CamPP

    torch.set_num_threads(threads)
    return CamPP(ckpt, "cpu")


class MossTrajectoryAgentLoop(ASRAgentLoop):
    def _moss(self):
        return self.config.asr.moss

    def _embed(self):
        cfg = self._moss()
        return campplus(cfg.campplus, int(cfg.get("campplus_threads", 2))).embed

    async def rollout(self, traj: dict, sampling_params: dict, *, greedy: bool):
        cfg = self._moss()
        processor, _, vllm_prompt_ids = await asyncio.to_thread(moss_processor, self.config.actor_rollout_ref.model.path)
        plan = [tuple(w) for w in traj["windows"]]
        span = (plan[0][0], plan[-1][0] + plan[-1][1])
        wav = await asyncio.to_thread(FileWav, traj["audio_path"], SR, span)
        embed = self._embed()
        mem = restore(traj["state"], wav, SR, plan, embed)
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
                raise ValueError(f"MOSS window prompt has {len(prompt_ids)} tokens > {self.rollout_config.prompt_length}")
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

    def score(self, traj, windows, wav):
        cfg = self._moss()

        def wav_slice(a, b):
            return wav[int(round(a * SR)) : int(round(b * SR))]

        return trajectory_reward(
            windows,
            traj["ref_segments"],
            traj["ref_words"],
            mode=cfg.reward_mode,
            wav_slice=wav_slice,
            embed=self._embed(),
            linked_weight_win=float(cfg.get("win_weight", 0.5)),
            threshold=float(cfg.get("link_threshold", 0.4)),
            purity_weight=float(cfg.get("purity_weight", 0.0)),
        )

    @staticmethod
    def _traj(row):
        return json.loads(row["moss_traj_json"])

    async def greedy_baseline(self, row):
        traj = self._traj(row)
        _, windows, records, wav = await self.rollout(traj, {"temperature": 0.0}, greedy=True)
        result = await asyncio.to_thread(self.score, traj, windows, wav)
        return "\n".join(r["raw"] for r in records), result

    async def run(self, sampling_params, **kwargs):
        if kwargs["asr_validate"]:
            raise NotImplementedError("P3v3 evaluates checkpoints offline with the PX pipeline (test_freq=-1)")
        traj = self._traj(kwargs)
        outputs, windows, records, wav = await self.rollout(traj, sampling_params, greedy=False)
        result = await asyncio.to_thread(self.score, traj, windows, wav)
        greedy = (kwargs.get("extra_info") or {}).get("greedy_reward") or {}
        info = {
            **{k: v for k, v in result.items() if isinstance(v, (int, float))},
            "greedy_score": float(greedy.get("score", float("nan"))),
            "greedy_r_win": float(greedy.get("r_win", float("nan"))),
            "greedy_r_linked": float(greedy.get("r_linked", float("nan"))),
            "adv_raw": float(result["score"]) - float(greedy.get("score", float("nan"))),
            "n_exemplars": float(np.mean([r["n_exemplars"] for r in records])),
            "prefix_s": float(np.mean([r["prefix_len"] for r in records])),
            "resp_tokens": float(np.mean([r["tokens"] for r in records])),
            "truncated": float(np.mean([r["invalid"] == "truncated" for r in records])),
            "asr_data_source": kwargs["data_source"],
            "traj_uid": str(kwargs["uid"]),
            "traj_sample": f"{kwargs['uid']}_{kwargs.get('session_id', 0)}",
        }
        for index, output in enumerate(outputs):
            output.reward_score = float(result["score"])
            output.extra_fields["reward_extra_info"] = info
            output.extra_fields["asr_segment_index"] = index
            output.extra_fields["asr_num_segments"] = len(outputs)
        return outputs


class MossTrajectoryDataset(Dataset):
    """Trajectory rows (``rl_prep`` output, one JSON object per line) in the ASR agent's row contract."""

    def __init__(self, data_files, tokenizer, config, processor=None, max_samples=-1):
        files = [data_files] if isinstance(data_files, str) else list(data_files)
        self.rows = []
        for path in files:
            from verl.utils.fs import copy_to_local

            with open(copy_to_local(path)) as f:
                self.rows.extend(json.loads(line) for line in f if line.strip())
        if max_samples > 0:
            self.rows = self.rows[:max_samples]
        # Same rule as phimm's ASR dataset: the training set is the one built from train_files.
        # (P3v3 sets val_files == train_files with test_freq=-1; validation is the offline PX pipeline.)
        train = config.get("train_files")
        self.validate = files != ([train] if isinstance(train, str) else list(train or []))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        r = self.rows[index]
        prompt = [{"role": "user", "content": DEFAULT_PROMPT}]
        return {
            "data_source": r["data_source"],
            "prompt": prompt,
            "raw_prompt": prompt,
            "reward_model": {"ground_truth": "", "style": "rule"},
            "extra_info": {"traj_id": r["traj_id"], "index": index},
            "moss_traj_json": json.dumps(r, ensure_ascii=False),
            "index": index,
            "asr_segments": [{}],
            "asr_validate": self.validate,
            "agent_name": "asr",
        }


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


class MossTrainerSync(ASRTrainerSync):
    def _compute_metrics(self, batch, metrics, timing_raw, global_steps, epoch):
        super()._compute_metrics(batch, metrics, timing_raw, global_steps, epoch)
        import transfer_queue as tq

        data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=["extra_fields"])
        records = []
        for tag, record in zip(batch.tags, list(data["extra_fields"]), strict=True):
            if tag.get("is_padding", False):
                continue
            info = record.get("reward_extra_info", {})
            if "traj_uid" in info:
                records.append((info["traj_uid"], info["traj_sample"], float(info["score"])))
        metrics.update(group_metrics(records))
