"""Run standalone ASR evaluation into resumable, atomically published JSONL shards."""

import asyncio
import fcntl
import hashlib
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import hydra
from omegaconf import OmegaConf


def atomic_jsonl(path, rows):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(
                json.dumps(row, ensure_ascii=False, allow_nan=False, default=lambda value: value.tolist()) + "\n"
            )
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def shard_ranges(size, chunk_size):
    if chunk_size < 1:
        raise ValueError("batch.shard_size must be positive")
    return [(start, min(start + chunk_size, size)) for start in range(0, size, chunk_size)]


def complete_shard(path, start, end):
    try:
        with path.open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream]
        return len(rows) == end - start and all(
            row.get("sample_id") == index and {"raw", "cleaned", "ref", "scores"} <= row.keys()
            for index, row in zip(range(start, end), rows, strict=True)
        )
    except (OSError, ValueError, TypeError, AttributeError):
        return False


def check_manifest(directory, manifest):
    path = directory / "manifest.json"
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            raise ValueError("Manifest mismatch: use a new output directory for changed configuration/data/code")
    else:
        if any(directory.glob("part-*.jsonl")):
            raise ValueError("Existing shards have no manifest")
        atomic_jsonl(path, [manifest])


def load_rows(config):
    from datasets import load_dataset

    from recipe.phimm.agentic.dataset import ASRDataset, group_validation_rows

    if config.batch.parquet_files and config.batch.dataset_yaml:
        raise ValueError("Choose either batch.parquet_files or batch.dataset_yaml")
    if config.batch.parquet_files:
        files = config.batch.parquet_files
        physical = load_dataset("parquet", data_files=files if isinstance(files, str) else list(files), split="train")
        if config.batch.limit > 0:
            physical = physical.select(range(min(len(physical), config.batch.limit)))
        rows = ASRDataset.__new__(ASRDataset)
        rows.ds, rows.prompt_key = physical, config.data.prompt_key
        rows.groups = group_validation_rows(physical)
    else:
        if config.batch.dataset_yaml:
            config.data.val_data = OmegaConf.load(config.batch.dataset_yaml)
        rows = ASRDataset(config.data.val_files, None, config.data, max_samples=config.batch.limit)
    return rows


def input_digest(rows):
    digest = hashlib.sha256()
    digest.update(json.dumps(rows.groups).encode())
    for row in rows.ds:
        digest.update(
            json.dumps(
                [row["data_source"], row["audio_path"], row["reward_model"]["ground_truth"]],
                ensure_ascii=False,
                sort_keys=True,
            ).encode()
        )
        digest.update(b"\n")
    return digest.hexdigest()


def code_revision():
    command = ["git", "-C", str(Path(__file__).resolve().parent)]
    if subprocess.check_output([*command, "status", "--porcelain"], text=True).strip():
        raise ValueError("Dirty code worktree: commit or remove changes before running")
    return subprocess.check_output([*command, "rev-parse", "HEAD"], text=True).strip()


class ServerAdapter:
    def __init__(self, replica):
        self.replica, self.seconds = replica, 0.0

    async def generate(self, request_id, prompt_ids, sampling_params, audio_data):
        self.seconds += sum(len(waveform) / rate for waveform, rate in audio_data)
        return await self.replica.server_handle.generate.remote(
            request_id=request_id, prompt_ids=prompt_ids, sampling_params=sampling_params, audio_data=audio_data
        )


async def generate_sample(config, row, replica, model, index):
    from recipe.phimm.agentic.agent_loop import ASRAgentLoop, DictConfigWrap
    from recipe.phimm.agentic.dataset import ASRDataset
    from recipe.phimm.agentic.details import expand_segments
    from recipe.phimm.agentic.scoring import score_response
    from recipe.phimm.reward.asr_response import get_hyp_text

    paths = row["audio_path"]
    try:
        segments = expand_segments(row)
        paths = [segment["audio_path"] for segment in segments]
        adapter = ServerAdapter(replica)
        agent = ASRAgentLoop(
            DictConfigWrap(config),
            adapter,
            model.tokenizer,
            model.processor,
            ASRDataset,
            DictConfigWrap(config.data),
            hf_model_type=model.hf_config.model_type,
        )
        params = dict(
            temperature=config.actor_rollout_ref.rollout.val_kwargs.temperature,
            top_p=config.actor_rollout_ref.rollout.val_kwargs.top_p,
            top_k=config.actor_rollout_ref.rollout.val_kwargs.top_k,
            repetition_penalty=1.0,
            logprobs=config.actor_rollout_ref.rollout.calculate_log_probs,
        )
        _, texts = await agent.generate_segments(segments, params, validate=True)
        scores = await asyncio.to_thread(
            score_response,
            config,
            {**segments[0], "reward_model": row["reward_model"]},
            texts,
            extra_info={**(segments[0].get("extra_info") or {}), "n_segments": len(segments)},
        )
        return dict(
            sample_id=index,
            source_id=(row.get("extra_info") or {}).get("id"),
            data_source=row["data_source"],
            audio_path=paths if len(paths) > 1 or isinstance(row["audio_path"], list) else paths[0],
            audio_duration=adapter.seconds,
            ref=row["reward_model"]["ground_truth"],
            raw=texts if len(texts) > 1 or isinstance(row["audio_path"], list) else texts[0],
            cleaned=get_hyp_text(texts, version=config.data.version),
            scores=scores,
        )
    except Exception as error:
        raise RuntimeError(f"Sample {index} audio_path={paths!r}: {error}") from error


async def publish_shards(config, rows, pending, replicas, model):
    async def worker(rank, replica):
        semaphore = asyncio.Semaphore(max(1, config.batch.concurrency // len(replicas)))

        async def generate(index):
            async with semaphore:
                return await generate_sample(config, rows[index], replica, model, index)

        for shard, start, end, path in pending:
            if shard % len(replicas) == rank:
                results = await asyncio.gather(*(generate(index) for index in range(start, end)))
                atomic_jsonl(path, results)
                print(f"published {path.name} rows={len(results)}", flush=True)

    await asyncio.gather(*(worker(rank, replica) for rank, replica in enumerate(replicas)))


async def infer(config, rows, pending):
    import ray

    from recipe.phimm.utils.env import prepare_ray_env
    from verl.utils.config import omega_conf_to_dataclass
    from verl.workers.rollout.replica import get_rollout_replica_class

    asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=2))
    rollout = config.actor_rollout_ref.rollout
    if config.actor_rollout_ref.model.lora_rank:
        raise ValueError("Set model.lora_rank=0 and use a merged checkpoint")
    gpu_count, tensor_parallel = config.trainer.n_gpus_per_node, rollout.tensor_model_parallel_size
    if config.trainer.nnodes != 1 or tensor_parallel < 1 or gpu_count < 1 or gpu_count % tensor_parallel:
        raise ValueError("Single-node GPU count must be a positive multiple of TP")
    if rollout.data_parallel_size != 1 or rollout.pipeline_model_parallel_size != 1 or rollout.n != 1:
        raise ValueError("Use replica × TP with rollout DP=PP=n=1")
    if config.asr.context_aware.enable or config.asr.context_aware.validation_source:
        raise ValueError("Context-aware generation is not supported by this physical-row batch tool")
    prepare_ray_env(config)
    os.environ.update(OmegaConf.to_container(config.ray_kwargs.ray_init.runtime_env.env_vars, resolve=True))
    ray.init(**OmegaConf.to_container(config.ray_kwargs.ray_init, resolve=True))
    try:
        model = omega_conf_to_dataclass(config.actor_rollout_ref.model)
        replica_class = get_rollout_replica_class(rollout.name)
        replicas = [
            replica_class(rank, rollout, model, gpus_per_node=gpu_count) for rank in range(gpu_count // tensor_parallel)
        ]
        await asyncio.gather(*(replica.init_standalone() for replica in replicas))
        await publish_shards(config, rows, pending, replicas, model)
    finally:
        ray.shutdown()


@hydra.main(config_path="../config", config_name="batch_infer_score", version_base=None)
def main(config):
    # Import only to register the evaluation config's process-local eval resolver.
    __import__("recipe.phimm.main_asr_remax")

    directory = Path(config.batch.output_dir).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if config.batch.concurrency < 1:
            raise ValueError("batch.concurrency must be positive")
        rows = load_rows(config)
        resolved = OmegaConf.to_container(config, resolve=True)
        resolved["batch"].pop("output_dir")
        check_manifest(
            directory,
            dict(
                config=resolved,
                commit=code_revision(),
                dirty=False,
                dataset_size=len(rows),
                data_sha256=input_digest(rows),
            ),
        )
        pending = [
            (shard, start, end, directory / f"part-{shard:06d}.jsonl")
            for shard, (start, end) in enumerate(shard_ranges(len(rows), config.batch.shard_size))
            if not complete_shard(directory / f"part-{shard:06d}.jsonl", start, end)
        ]
        print(f"samples={len(rows)} pending_shards={len(pending)}", flush=True)
        if pending:
            asyncio.run(infer(config, rows, pending))


if __name__ == "__main__":
    main()
