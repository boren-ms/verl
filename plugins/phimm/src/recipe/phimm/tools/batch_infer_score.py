"""Run standalone ASR evaluation into resumable, atomically published JSONL shards."""

import asyncio
import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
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


class LocalStorage:
    """Expose the small Blob storage interface for atomic POSIX publication."""

    def glob(self, pattern):
        path = Path(pattern)
        return [str(entry) for entry in path.parent.glob(path.name)]

    def exists(self, path):
        return Path(path).exists()

    def remove(self, path):
        Path(path).unlink()

    def copy(self, source, destination, overwrite=False):
        shutil.copyfile(source, destination)

    def upload(self, source, destination):
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        with Path(source).open("rb") as reader, temporary.open("wb") as writer:
            shutil.copyfileobj(reader, writer)
            writer.flush()
            os.fsync(writer.fileno())
        os.replace(temporary, destination)


class OutputStore:
    """Use one manifest and completion protocol for local and Azure output."""

    def __init__(self, destination, directory):
        if destination.startswith("az://"):
            import blobfile as bf

            from verl.utils.azure_io import upload_path

            self.storage, self.upload = bf, upload_path
        else:
            self.storage = LocalStorage()
            self.upload = self.storage.upload
        self.destination, self.directory = destination.rstrip("/"), directory
        self.files = {entry.rsplit("/", 1)[-1] for entry in self.storage.glob(f"{self.destination}/generations/*")}
        if self.storage.exists(f"{self.destination}/manifest.json"):
            self.files.add("manifest.json")

    def path(self, name):
        prefix = self.destination if name == "manifest.json" else f"{self.destination}/generations"
        return f"{prefix}/{name}"

    def check_manifest(self, manifest):
        path = self.directory / "manifest.json"
        if any(self.storage.glob(f"{self.destination}/part-*.jsonl")):
            raise ValueError("Legacy output layout remains readable: use a new output directory to resume")
        if path.name in self.files:
            self.storage.copy(self.path(path.name), str(path), overwrite=True)
            check_manifest(self.directory, manifest)
        else:
            if any(name.startswith("part-") for name in self.files):
                raise ValueError("Existing shards have no manifest")
            check_manifest(self.directory, manifest)
            self.upload(path, self.path(path.name))
            self.files.add(path.name)

    def complete_shard(self, path, start, end):
        marker = path.with_suffix(".complete.json")
        if not {path.name, marker.name} <= self.files:
            return False
        try:
            self.storage.copy(self.path(marker.name), str(marker), overwrite=True)
            self.storage.copy(self.path(path.name), str(path), overwrite=True)
            return complete_shard(path, start, end) and json.loads(marker.read_text()) == self.record(path, start, end)
        except (FileNotFoundError, ValueError, TypeError):
            return False
        finally:
            path.unlink(missing_ok=True)
            marker.unlink(missing_ok=True)

    def record(self, path, start, end):
        return dict(start=start, end=end, rows=end - start, sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    def publish(self, path, start, end):
        if not complete_shard(path, start, end):
            raise ValueError(f"Invalid local shard: {path.name}")
        marker = path.with_suffix(".complete.json")
        remote_marker = self.path(marker.name)
        if self.storage.exists(remote_marker):
            self.storage.remove(remote_marker)
        self.upload(path, self.path(path.name))
        atomic_jsonl(marker, [self.record(path, start, end)])
        self.upload(marker, remote_marker)
        self.files.update((path.name, marker.name))
        path.unlink()
        marker.unlink()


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


def reference_response(raw, reference, language):
    """Keep the greedy response's original leading language and style lines."""
    line_pattern = re.compile(
        r"[ \t]*(?:<(?:src|tgt)=[^>\r\n]+>[ \t]*(?:\r?\n)?"
        rf"|<(?:src|tgt)=(?:{re.escape(language)}[ \t]*(?:\r?\n|$)|[ \t]*\r?\n)?"
        r"|<(?:VERBAT[^>\r\n]*|LEXICAL|READABLE|TXT)>+[ \t]*(?:\r?\n)?)",
        re.IGNORECASE,
    )
    end = 0
    while match := line_pattern.match(raw, end):
        end = match.end()
    header = raw[:end]
    language_headers = re.findall(r"<src=([^>\r\n]+)><tgt=([^>\r\n]+)>", header, re.IGNORECASE)
    issues = []
    if not language_headers:
        issues.append("missing_language_header")
    elif any(src != language or tgt != language for src, tgt in language_headers):
        issues.append("unexpected_language_header")
    if len(language_headers) > 1:
        issues.append("repeated_language_header")
    if any(header.lower().count(f"<{tag}=") != len(language_headers) for tag in ("src", "tgt")):
        issues.append("malformed_language_header")
    style = re.sub(r"[ \t]*<src=[^>\r\n]+><tgt=[^>\r\n]+>[ \t]*\r?\n", "", header, flags=re.IGNORECASE)
    if style != "<VERBATIM>\n":
        issues.append("nonstandard_verbatim_header")
    return header + reference, header, issues


async def generate_sample(config, row, replica, model, index):
    from recipe.phimm.agentic.agent_loop import ASRAgentLoop, DictConfigWrap
    from recipe.phimm.agentic.dataset import ASRDataset
    from recipe.phimm.agentic.details import expand_segments
    from recipe.phimm.agentic.scoring import score_response
    from recipe.phimm.reward.asr_response import get_hyp_text

    paths = row["audio_path"]
    try:
        segments = expand_segments(row)
        score_reference = config.get("batch", {}).get("score_reference", False)
        if score_reference and len(segments) != 1:
            raise ValueError("Reference scoring requires a single-segment row")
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
        result = dict(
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
        if score_reference:
            info = {**(segments[0].get("extra_info") or {}), "n_segments": 1}
            reference_raw, header, issues = reference_response(
                texts[0], row["reward_model"]["ground_truth"], info.get("language", "English")
            )
            reference_scores = await asyncio.to_thread(
                score_response,
                config,
                {**segments[0], "reward_model": row["reward_model"]},
                [reference_raw],
                extra_info={**info, "greedy_reward": scores},
            )
            result.update(
                reference_raw=reference_raw,
                reference_header=header,
                reference_header_issues=issues,
                reference_scores=reference_scores,
                reference_advantage=float(reference_scores["score"]) - float(scores["score"]),
            )
        return result
    except Exception as error:
        raise RuntimeError(f"Sample {index} audio_path={paths!r}: {error}") from error


def rescore_reference(config, row, result):
    """Score a saved response's reference through the training reward map on CPU."""
    from recipe.phimm.agentic.details import expand_segments
    from recipe.phimm.agentic.scoring import score_response

    segments = expand_segments(row)
    if len(segments) != 1:
        raise ValueError("Reference scoring requires a single-segment row")
    if result["ref"] != row["reward_model"]["ground_truth"] or result["data_source"] != row["data_source"]:
        raise ValueError("Saved response does not match the scoring dataset")
    raw = result["raw"]
    if isinstance(raw, list):
        if len(raw) != 1:
            raise ValueError("Reference scoring requires one saved response")
        raw = raw[0]
    info = {**(segments[0].get("extra_info") or {}), "n_segments": 1}
    response, header, issues = reference_response(raw, result["ref"], info.get("language", "English"))
    scores = score_response(
        config,
        {**segments[0], "reward_model": row["reward_model"]},
        [response],
        extra_info={**info, "greedy_reward": result["scores"]},
    )
    return dict(
        result,
        reference_raw=response,
        reference_header=header,
        reference_header_issues=issues,
        reference_scores=scores,
        reference_advantage=float(scores["score"]) - float(result["scores"]["score"]),
    )


def reference_source(config, rows, resolved, directory):
    """Verify the immutable source manifest before CPU-only reference rescoring."""
    source = OutputStore(str(config.batch.reference_only_from), directory)
    path = directory / "source-manifest.json"
    source.storage.copy(source.path("manifest.json"), str(path), overwrite=True)
    manifest = json.loads(path.read_text())
    if manifest["dataset_size"] != len(rows) or manifest["data_sha256"] != input_digest(rows):
        raise ValueError("Reference source data mismatch")
    if {k: v for k, v in manifest["config"].items() if k != "batch"} != {
        k: v for k, v in resolved.items() if k != "batch"
    } or manifest["config"]["batch"]["shard_size"] != config.batch.shard_size:
        raise ValueError("Reference-only mode requires the original configuration and shard size")
    return source, dict(
        path=source.destination,
        commit=manifest["commit"],
        manifest_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


async def rescore_shards(config, rows, pending, source, output):
    """Republish validated source shards, optionally rescoring only abnormal headers."""
    asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=config.batch.concurrency))
    semaphore = asyncio.Semaphore(config.batch.concurrency)

    async def score(row, result):
        if config.batch.get("reference_only_nonstandard", False) and not result.get("reference_header_issues"):
            return result
        async with semaphore:
            return await asyncio.to_thread(rescore_reference, config, row, result)

    for _, start, end, path in pending:
        marker = path.with_suffix(".complete.json")
        source.storage.copy(source.path(path.name), str(path), overwrite=True)
        source.storage.copy(source.path(marker.name), str(marker), overwrite=True)
        if not complete_shard(path, start, end) or json.loads(marker.read_text()) != source.record(path, start, end):
            raise ValueError(f"Invalid reference source shard: {path.name}")
        saved = [json.loads(line) for line in path.read_text().splitlines()]
        results = await asyncio.gather(
            *(score(rows[index], result) for index, result in zip(range(start, end), saved, strict=False))
        )
        atomic_jsonl(path, results)
        await asyncio.to_thread(output.publish, path, start, end)
        print(f"reference-only published {path.name} rows={len(results)}", flush=True)


async def publish_shards(config, rows, pending, replicas, model, output=None):
    async def worker(rank, replica):
        semaphore = asyncio.Semaphore(max(1, config.batch.concurrency // len(replicas)))

        async def generate(index):
            async with semaphore:
                return await generate_sample(config, rows[index], replica, model, index)

        for shard, start, end, path in pending:
            if shard % len(replicas) == rank:
                results = await asyncio.gather(*(generate(index) for index in range(start, end)))
                atomic_jsonl(path, results)
                if output is not None:
                    await asyncio.to_thread(output.publish, path, start, end)
                print(f"published {path.name} rows={len(results)}", flush=True)

    await asyncio.gather(*(worker(rank, replica) for rank, replica in enumerate(replicas)))


async def infer(config, rows, pending, output=None):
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
        await publish_shards(config, rows, pending, replicas, model, output)
    finally:
        ray.shutdown()


@hydra.main(config_path="../config", config_name="batch_infer_score", version_base=None)
def main(config):
    # Import only to register the evaluation config's process-local eval resolver.
    __import__("recipe.phimm.main_asr_remax")

    destination = str(config.batch.output_dir)
    with ExitStack() as stack:
        if destination.startswith("az://"):
            directory = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="batch-infer-score-")))
            identity = hashlib.sha256(destination.rstrip("/").encode()).hexdigest()
            lock_path = Path(tempfile.gettempdir()) / f"batch-infer-score-{identity}.lock"
        else:
            if "://" in destination:
                raise ValueError("batch.output_dir supports POSIX paths and az:// destinations")
            root = Path(destination).resolve()
            root.mkdir(parents=True, exist_ok=True)
            destination = str(root)
            directory = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix=".staging-", dir=root)))
            lock_path = root / ".lock"
        lock = stack.enter_context(lock_path.open("w"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        output = OutputStore(destination, directory)
        if config.batch.concurrency < 1:
            raise ValueError("batch.concurrency must be positive")
        rows = load_rows(config)
        resolved = OmegaConf.to_container(config, resolve=True)
        resolved["batch"].pop("output_dir")
        manifest = dict(
            config=resolved,
            commit=code_revision(),
            dirty=False,
            dataset_size=len(rows),
            data_sha256=input_digest(rows),
        )
        source = None
        if config.batch.get("reference_only_from"):
            if str(config.batch.reference_only_from).rstrip("/") == destination.rstrip("/"):
                raise ValueError("Reference-only output must differ from its source")
            source, manifest["reference_source"] = reference_source(config, rows, resolved, directory)
        output.check_manifest(manifest)
        pending = [
            (shard, start, end, directory / f"part-{shard:06d}.jsonl")
            for shard, (start, end) in enumerate(shard_ranges(len(rows), config.batch.shard_size))
            if not output.complete_shard(directory / f"part-{shard:06d}.jsonl", start, end)
        ]
        print(f"samples={len(rows)} pending_shards={len(pending)}", flush=True)
        if pending:
            if source is not None:
                asyncio.run(rescore_shards(config, rows, pending, source, output))
            else:
                asyncio.run(infer(config, rows, pending, output))


if __name__ == "__main__":
    main()
