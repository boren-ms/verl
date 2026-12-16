"""Run standalone ASR evaluation into resumable, atomically published JSONL shards."""

import asyncio
import fcntl
import json
import os
import subprocess
import sysconfig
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

    from recipe.phimm.agentic.dataset import ASRDataset

    if config.batch.parquet_files and config.batch.dataset_yaml:
        raise ValueError("Choose either batch.parquet_files or batch.dataset_yaml")
    if config.batch.parquet_files:
        files = config.batch.parquet_files
        rows = load_dataset("parquet", data_files=files if isinstance(files, str) else list(files), split="train")
    else:
        if config.batch.dataset_yaml:
            config.data.val_data = OmegaConf.load(config.batch.dataset_yaml)
        rows = ASRDataset(config.data.val_files, None, config.data, max_samples=config.batch.limit).ds
    if config.batch.limit > 0:
        rows = rows.select(range(min(len(rows), config.batch.limit)))
    return rows


async def infer(config, rows, pending):
    import ray
    import torch

    from recipe.phimm.agentic.sampling import sampling_params_for_row
    from recipe.phimm.agentic.scoring import score_response
    from recipe.phimm.reward.asr_response import get_hyp_text
    from recipe.phimm.utils.audio import load_audio
    from recipe.phimm.utils.env import EnvMgr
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
    environment = OmegaConf.to_container(config.ray_kwargs.ray_init.runtime_env.env_vars, resolve=True)
    environment.update(EnvMgr().envs())
    environment["VLLM_CUDART_SO_PATH"] = os.environ.get("VLLM_CUDART_SO_PATH") or str(
        next(
            (Path(sysconfig.get_path("purelib")) / "nvidia").glob(
                f"*/lib/libcudart.so.{torch.version.cuda.split('.')[0]}"
            )
        )
    )
    os.environ.update(environment)
    init = OmegaConf.to_container(config.ray_kwargs.ray_init, resolve=True)
    init["runtime_env"]["env_vars"] = environment
    ray.init(**init)
    try:
        model = omega_conf_to_dataclass(config.actor_rollout_ref.model)
        tokenizer, processor = model.tokenizer, model.processor
        replica_class = get_rollout_replica_class(rollout.name)
        replicas = [
            replica_class(rank, rollout, model, gpus_per_node=gpu_count) for rank in range(gpu_count // tensor_parallel)
        ]
        await asyncio.gather(*(replica.init_standalone() for replica in replicas))
        sampling = sampling_params_for_row(
            rollout,
            dict(
                temperature=rollout.val_kwargs.temperature,
                top_p=rollout.val_kwargs.top_p,
                top_k=rollout.val_kwargs.top_k,
                repetition_penalty=1.0,
                logprobs=False,
            ),
            validate=True,
        )

        async def generate(row, replica, index):
            paths = row["audio_path"]
            segments = paths if isinstance(paths, list) else [paths]
            if not segments:
                raise ValueError(f"Empty audio_path for sample {index}")
            texts, seconds = [], 0.0
            for segment_index, path in enumerate(segments):
                segment = {**row, "audio_path": path}
                if isinstance(paths, list):
                    segment.pop("audio", None)
                audio = await asyncio.to_thread(load_audio, segment, config.data.max_audio_dur)
                seconds += len(audio[0]) / audio[1]
                chat = processor if getattr(processor, "chat_template", None) else tokenizer
                text = chat.apply_chat_template(
                    row[config.data.prompt_key],
                    add_generation_prompt=True,
                    tokenize=False,
                    **dict(config.data.get("apply_chat_template_kwargs", {})),
                )
                inputs = await asyncio.to_thread(processor, text=[text], audios=[audio], return_tensors="pt")
                if len(inputs["input_ids"][0]) > rollout.prompt_length:
                    raise ValueError(f"Audio prompt exceeds prompt_length for sample {index}")
                output = await replica.server_handle.generate.remote(
                    prompt_ids=tokenizer.encode(text, add_special_tokens=False),
                    sampling_params={**sampling, "seed": rollout.seed + index + segment_index},
                    request_id=f"batch-{index}-{segment_index}",
                    audio_data=[audio],
                    mm_processor_kwargs={"sampling_rate": 16000},
                )
                if not output.token_ids or output.stop_reason == "aborted":
                    raise ValueError(f"Incomplete generation for sample {index}")
                texts.append(tokenizer.decode(output.token_ids, skip_special_tokens=True))
            info = {**(row.get("extra_info") or {}), "n_segments": len(segments)}
            scores = await asyncio.to_thread(score_response, config, row, texts, extra_info=info)
            return dict(
                sample_id=index,
                source_id=info.get("id"),
                data_source=row["data_source"],
                audio_path=paths,
                audio_duration=seconds,
                ref=row["reward_model"]["ground_truth"],
                raw=texts if isinstance(paths, list) else texts[0],
                cleaned=get_hyp_text(texts, version=config.data.version),
                scores=scores,
            )

        semaphore = asyncio.Semaphore(config.batch.concurrency)

        async def bounded_generate(row, replica, index, replica_semaphore):
            async with replica_semaphore, semaphore:
                return await generate(row, replica, index)

        async def worker(rank, replica):
            replica_semaphore = asyncio.Semaphore(max(1, config.batch.concurrency // len(replicas)))
            for shard, start, end, path in pending:
                if shard % len(replicas) != rank:
                    continue
                results = await asyncio.gather(
                    *(bounded_generate(rows[index], replica, index, replica_semaphore) for index in range(start, end))
                )
                atomic_jsonl(path, results)
                print(f"published {path.name} rows={len(results)}", flush=True)

        await asyncio.gather(*(worker(rank, replica) for rank, replica in enumerate(replicas)))
    finally:
        ray.shutdown()


@hydra.main(config_path="../config", config_name="batch_infer_score", version_base=None)
def main(config):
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
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        check_manifest(directory, dict(config=resolved, commit=revision, dataset_size=len(rows)))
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
