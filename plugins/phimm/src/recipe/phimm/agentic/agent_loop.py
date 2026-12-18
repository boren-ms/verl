"""Qwen ASR rollout using main's agent/LLM-client and TransferQueue interfaces."""

import asyncio
import copy
import json
from uuid import uuid4

import ray
import torch

from recipe.phimm.agentic.clean_teacher import (
    TEACHER_FIELD,
    clean_audio_row,
    oracle_summary,
    paired_audio_keys,
    reference_response_ids,
    response_prompt_logprobs,
    teacher_options,
    teacher_prompt_ids,
)
from recipe.phimm.agentic.context_prompt import (
    DEFAULT_CONTEXT_MODE,
    DEFAULT_MAX_BIAS_TERMS,
    ContextPrompt,
    context_options,
    context_source,
)
from recipe.phimm.agentic.details import expand_segments, validation_detail
from recipe.phimm.agentic.sampling import sampling_params_for_row
from recipe.phimm.agentic.scoring import score_response
from recipe.phimm.agentic.segment_cf import cf_alpha, cf_beta, counterfactual_scores
from recipe.phimm.reward.asr_response import get_hyp_text
from recipe.phimm.utils.audio import load_audio
from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput, DictConfigWrap, register
from verl.trainer.ppo.v1.agent_loop_tq import AgentLoopManagerTQ, AgentLoopWorkerTQBase
from verl.utils.profiler import simple_timer


@register("asr")
class ASRAgentLoop(AgentLoopBase):
    async def generate_row(self, row, sampling_params, *, validate, previous_context=""):
        """Preserve the source recipe's chat template and audio processor."""
        audio = await asyncio.to_thread(load_audio, row, self.config.data.max_audio_dur)
        chat, messages, text = self._prompt_text(row, previous_context)
        inputs = await asyncio.to_thread(self.processor, text=[text], audios=[audio], return_tensors="pt")
        prompt_ids = inputs["input_ids"][0].tolist()
        if len(prompt_ids) > self.rollout_config.prompt_length:
            raise ValueError(f"Audio prompt has {len(prompt_ids)} tokens; limit={self.rollout_config.prompt_length}")
        # Retain the acoustic features for actor postprocessing instead of
        # extracting them again after generation. vLLM still receives waveform.
        inputs.pop("input_ids")
        inputs.pop("attention_mask", None)
        # vLLM V1 replaces the text's <audio> marker itself, just as in the
        # source rollout's raw_prompt_ids. Keep HF-expanded IDs for training.
        inference_prompt_ids = self.tokenizer.encode(text, add_special_tokens=False)
        if not validate and teacher_options(self.config)["mode"] == "sft":
            # Teacher-forced reference: no sampling; the actor scores the formatted target.
            response_ids = reference_response_ids(
                chat,
                self.tokenizer,
                messages,
                text,
                (row.get("reward_model") or {}).get("gt_output"),
                self.config.data.get("apply_chat_template_kwargs", {}),
            )
            if len(response_ids) > self.rollout_config.response_length:
                raise ValueError(
                    f"Reference has {len(response_ids)} tokens; limit={self.rollout_config.response_length}"
                )
            paired = paired_audio_keys(self.config)
            if paired:
                # Feature-consistency target: the same processor on the paired clean recording.
                clean = clean_audio_row(row, teacher_options(self.config)["clean_audio_key"])
                clean_audio = await asyncio.to_thread(load_audio, clean, self.config.data.max_audio_dur)
                clean_inputs = await asyncio.to_thread(
                    self.processor, text=[text], audios=[clean_audio], return_tensors="pt"
                )
                for key, source in paired:
                    inputs[key] = clean_inputs[source]
            return AgentLoopOutput(
                prompt_ids=prompt_ids,
                response_ids=response_ids,
                response_mask=[1] * len(response_ids),
                response_logprobs=None,
                multi_modal_data={"multi_modal_inputs": dict(inputs)},
                metrics={"generate_sequences": 0.0},
                num_turns=2,
                extra_fields={"asr_previous_context": previous_context, "asr_sft_reference": True},
            )
        params = sampling_params_for_row(self.rollout_config, sampling_params, validate=validate)
        metrics = {}
        with simple_timer("generate_sequences", metrics):
            output = await self.server_manager.generate(
                request_id=uuid4().hex,
                prompt_ids=inference_prompt_ids,
                sampling_params=params,
                audio_data=[audio],
            )
        if not output.token_ids:
            raise ValueError("ASR generation returned an empty response")
        if sampling_params.get("logprobs") and (
            output.log_probs is None or len(output.log_probs) != len(output.token_ids)
        ):
            raise ValueError("ASR generation must return one rollout logprob per sampled token")
        return AgentLoopOutput(
            prompt_ids=prompt_ids,
            response_ids=output.token_ids,
            response_mask=[1] * len(output.token_ids),
            response_logprobs=output.log_probs,
            multi_modal_data={"multi_modal_inputs": dict(inputs)},
            metrics=metrics,
            num_turns=2,
            extra_fields={**output.extra_fields, "asr_previous_context": previous_context},
        )

    def _prompt_text(self, row, previous_context=""):
        chat = self.processor if getattr(self.processor, "chat_template", None) else self.tokenizer
        messages = row[self.config.data.prompt_key]
        if previous_context:
            messages = copy.deepcopy(messages)
            for message in reversed(messages):
                if message["role"] == "user":
                    message["content"] += f"\n{previous_context}"
                    break
            else:
                raise ValueError("ASR previous context requires a user prompt")
        text = chat.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
            **dict(self.config.data.get("apply_chat_template_kwargs", {})),
        )
        return chat, messages, text

    async def generate_segments(self, rows, sampling_params, *, validate, training_context=None, global_steps=None):
        """Decode with no context, fixed reference context, or generated history."""
        if not rows:
            raise ValueError("ASR requires at least one segment")
        # Greedy baselines use validation decoding limits but remain training trajectories.
        training = not validate if training_context is None else training_context
        config = context_options(getattr(self.config, "asr", {}))
        source = context_source(config, training=training, global_steps=global_steps)

        if source == "generated":
            chain_size = config.get("chain_size", -1)
            if not isinstance(chain_size, int) or isinstance(chain_size, bool) or (chain_size != -1 and chain_size < 1):
                raise ValueError("asr.context_aware.chain_size must be -1 or a positive integer")

            async def decode_chain(chain):
                outputs, texts = [], []
                context = self._context_prompt(config)
                for row in chain:
                    output = await self.generate_row(
                        row, sampling_params, validate=validate, previous_context=context.prompt
                    )
                    text = self.tokenizer.decode(output.response_ids, skip_special_tokens=True)
                    outputs.append(output)
                    texts.append(text)
                    context.observe(text)
                return outputs, texts

            if chain_size == -1 or chain_size >= len(rows):
                return await decode_chain(rows)
            # Each chain owns its history. Gather preserves source order even
            # when later chains finish first, keeping scoring and actor rows aligned.
            tasks = [
                asyncio.create_task(decode_chain(rows[i : i + chain_size])) for i in range(0, len(rows), chain_size)
            ]
            try:
                chains = await asyncio.gather(*tasks)
            except BaseException:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                raise
            return [output for outputs, _ in chains for output in outputs], [
                text for _, texts in chains for text in texts
            ]

        if source == "reference":
            prompts = self._reference_prompts(config, rows)
        else:
            prompts = [""] * len(rows)
        outputs = await asyncio.gather(
            *[
                self.generate_row(row, sampling_params, validate=validate, previous_context=prompt)
                for row, prompt in zip(rows, prompts, strict=True)
            ]
        )
        texts = [self.tokenizer.decode(output.response_ids, skip_special_tokens=True) for output in outputs]
        return outputs, texts

    @staticmethod
    def _context_prompt(config):
        return ContextPrompt(
            config.get("mode", DEFAULT_CONTEXT_MODE),
            prefix=config.get("prefix"),
            max_history=config.get("max_history", 1),
            max_terms=config.get("max_terms", DEFAULT_MAX_BIAS_TERMS),
            filter_common=config.get("filter_common", True),
            filter_numbers=config.get("filter_numbers", True),
            filter_fillers=config.get("filter_fillers", True),
            extra_common_words=config.get("common_words", ()),
        )

    def _reference_prompts(self, config, rows):
        # A single original clip has no preceding segment to supply context.
        if len(rows) == 1:
            return [""]
        if any(not isinstance(row.get("asr_reference_text"), str) for row in rows):
            raise ValueError(
                "Reference context requires one string segment_reference_texts entry per segment; "
                "prepare the dataset with recipe.phimm.tools.offline_reference_context"
            )
        context = self._context_prompt(config)
        prompts = []
        for row in rows:
            # Observe only after constructing this segment's prompt: no current/future label leakage.
            prompts.append(context.prompt)
            context.observe(row["asr_reference_text"])
        return prompts

    async def clean_teacher_logprobs(self, row, response_ids, previous_context=""):
        """Score a sampled response with the frozen base model given the paired clean audio.

        The text prompt (including any generated context) is identical to the
        student's; only the audio is replaced by the paired clean recording.
        """
        options = teacher_options(self.config)
        clean = clean_audio_row(row, options["clean_audio_key"])
        audio = await asyncio.to_thread(load_audio, clean, self.config.data.max_audio_dur)
        _, _, text = self._prompt_text(row, previous_context)
        prompt_ids = teacher_prompt_ids(self.tokenizer, text, response_ids)
        output = await self.server_manager.generate(
            request_id=uuid4().hex,
            prompt_ids=prompt_ids,
            sampling_params=dict(temperature=1.0, top_p=1.0, top_k=-1, max_tokens=1, prompt_logprobs=0, logprobs=False),
            audio_data=[audio],
            disable_lora=True,
        )
        return response_prompt_logprobs(
            output.extra_fields["prompt_ids"], output.extra_fields["prompt_logprobs"], response_ids
        )

    async def oracle_samples(self, rows, count, score_row, info):
        """Diagnostic best-of-K: K temperature-1 samples per utterance, each scored independently."""
        params = dict(temperature=1.0, top_p=1.0, top_k=-1, logprobs=False)

        async def one():
            _, texts = await self.generate_segments(rows, params, validate=True)
            result = await asyncio.to_thread(score_response, self.config, score_row, texts, extra_info=info)
            return texts, result

        samples = await asyncio.gather(*[one() for _ in range(count)])
        counts = [(float(result["n_err"]), float(result["n_ref"])) for _, result in samples]
        return {
            **oracle_summary(counts),
            "oracle_samples": json.dumps(
                [
                    {"texts": texts, "n_err": err, "n_ref": ref}
                    for (texts, _), (err, ref) in zip(samples, counts, strict=True)
                ],
                ensure_ascii=False,
            ),
        }

    async def greedy_baseline(self, row):
        beta = cf_beta(self.config)
        params = dict(temperature=0.0, top_p=1.0, top_k=-1, logprobs=False)
        rows = expand_segments(row)
        # validate=True selects greedy decoding limits. This is still a
        # training trajectory: it shares fixed reference inputs with sampled
        # training, or builds its own generated history under the default policy.
        _, texts = await self.generate_segments(
            rows, params, validate=True, training_context=True, global_steps=row.get("global_steps")
        )
        text = "\n".join(texts)
        info = copy.deepcopy(row.get("extra_info") or {})
        info.pop("greedy_reward", None)
        info["greedy_hyp"] = text
        result = await asyncio.to_thread(score_response, self.config, row, texts, extra_info=info)
        if beta is not None and len(rows) > 1:
            result["segcf_greedy_texts"] = texts
        return text, result

    async def run(self, sampling_params, **kwargs):
        beta = cf_beta(self.config)
        validate = kwargs["asr_validate"]
        rows = expand_segments(kwargs, kwargs["asr_segments"])
        outputs, texts = await self.generate_segments(
            rows, sampling_params, validate=validate, global_steps=kwargs.get("global_steps")
        )
        output = outputs[0]
        if not validate and teacher_options(self.config)["mode"] == "sft":
            # No vLLM request was made; record the weights version like LLMServerClient does.
            for item in outputs:
                item.extra_fields.update(
                    global_steps=kwargs["global_steps"],
                    min_global_steps=kwargs["global_steps"],
                    max_global_steps=kwargs["global_steps"],
                )
        if validate:
            info = copy.deepcopy(rows[0].get("extra_info") or {})
            info["n_segments"] = len(rows)
        else:
            info = kwargs["extra_info"]
        score_row = dict(rows[0])
        if "reward_model" in kwargs:
            score_row["reward_model"] = kwargs["reward_model"]
        # Train and validation both score raw newly generated responses against
        # the parent reference, preserving boundaries for language/format checks.
        result = await asyncio.to_thread(score_response, self.config, score_row, texts, extra_info=info)
        oracle_count = int((getattr(self.config, "asr", {}) or {}).get("oracle_samples", 0) or 0)
        if validate and oracle_count > 0:
            result = {**result, **(await self.oracle_samples(rows, oracle_count, score_row, info))}
        reward_info = {
            **result,
            "asr_data_source": rows[0]["data_source"],
            "asr_detail": json.dumps(
                validation_detail(
                    kwargs,
                    texts,
                    [o.extra_fields.get("asr_previous_context", "") for o in outputs],
                ),
                ensure_ascii=False,
            ),
        }
        if validate:
            # Aggregate text is only for validation display, after raw scoring.
            response = get_hyp_text(texts, version=self.config.data.version)
            output.response_ids = self.tokenizer.encode(response, add_special_tokens=False)
            if not output.response_ids:
                # TransferQueue attaches the precomputed reward to the last token.
                # Keep empty hypotheses in validation; EOS decodes to the same
                # empty display text without changing their raw scoring inputs.
                output.response_ids = [self.tokenizer.eos_token_id]
            output.response_mask = [1] * len(output.response_ids)
            output.response_logprobs = None
            output.reward_score = float(result["score"])
            output.extra_fields["reward_extra_info"] = reward_info
            output.metrics.generate_sequences = sum(o.metrics.generate_sequences for o in outputs)
            return output
        # Main's multi-output contract keeps independent prompts/features under
        # uid_session_segment, and applies the same outcome reward to every segment.
        counterfactual = None
        if beta is not None and len(outputs) > 1:
            alpha = cf_alpha(self.config)
            greedy = info.get("greedy_reward") or {}
            if "segcf_greedy_texts" not in greedy:
                raise ValueError("Counterfactual credit requires the greedy baseline's raw segment responses")

            def score(texts):
                return score_response(self.config, score_row, texts, extra_info=info)["score"]

            counterfactual = await asyncio.to_thread(
                counterfactual_scores,
                score,
                texts,
                greedy["segcf_greedy_texts"],
                reward=result["score"],
                timeout_seconds=float(self.config.asr.segment_cf.get("timeout_seconds", 60.0)),
                uid=kwargs.get("uid"),
            )
        if teacher_options(self.config)["mode"] == "distill":
            if len(outputs) != 1:
                raise ValueError("Clean-teacher distillation supports single-segment rows only")
            outputs[0].extra_fields[TEACHER_FIELD] = await self.clean_teacher_logprobs(
                rows[0], outputs[0].response_ids, outputs[0].extra_fields.get("asr_previous_context", "")
            )
        for index, output in enumerate(outputs):
            output.reward_score = float(result["score"])
            output.extra_fields["reward_extra_info"] = reward_info
            if counterfactual is not None:
                delta = counterfactual["d"][index]
                output.reward_score *= alpha
                output.reward_score += beta * delta
                extra = {
                    **reward_info,
                    "segcf_d": delta,
                    "segcf_reward": output.reward_score,
                    "segcf_alpha": alpha,
                    "segcf_adv_global": alpha * (float(result["score"]) - float(greedy["score"])),
                    "segcf_adv_segment": beta * delta,
                }
                if index == 0:
                    extra.update(
                        segcf_K=len(outputs),
                        segcf_R_greedy=counterfactual["R_greedy"],
                        segcf_gap=counterfactual["gap"],
                        segcf_sum_d=counterfactual["sum_d"],
                        segcf_interaction=counterfactual["interaction"],
                        segcf_abs_interaction=abs(counterfactual["interaction"]),
                        segcf_extra_score_calls=counterfactual["score_calls"],
                        segcf_extra_seconds=counterfactual["seconds"],
                    )
                output.extra_fields["reward_extra_info"] = extra
            output.extra_fields["asr_segment_index"] = index
            output.extra_fields["asr_num_segments"] = len(outputs)
        return outputs if len(outputs) > 1 else outputs[0]


@ray.remote
class ASRWorker(AgentLoopWorkerTQBase):
    def _compute_multi_modal_inputs(self, output, input_ids):
        return (output.multi_modal_data or {}).get("multi_modal_inputs")

    def make_agent(self):
        return ASRAgentLoop(
            trainer_config=DictConfigWrap(self.config),
            server_manager=self.llm_client,
            tokenizer=self.tokenizer,
            processor=self.processor,
            dataset_cls=self.dataset_cls,
            data_config=DictConfigWrap(self.config.data),
            hf_model_type=self.hf_model_type,
        )

    async def _run_prompt(self, prompt, sampling_params, trajectory, trace=False):
        sft = teacher_options(self.config)["mode"] == "sft"
        if not trajectory["validate"] and self.config.algorithm.adv_estimator == "remax" and not sft:
            try:
                text, result = await self.make_agent().greedy_baseline(prompt)
                prompt = dict(prompt)
                prompt["extra_info"] = copy.deepcopy(prompt.get("extra_info") or {})
                prompt["extra_info"].update(greedy_hyp=text, greedy_reward=result)
                baseline = float(result["score"])
                if cf_beta(self.config) is not None and len(expand_segments(prompt)) > 1:
                    baseline *= cf_alpha(self.config)
                prompt["reward_baselines"] = torch.tensor(baseline, dtype=torch.float32)
            except Exception:
                # Settle the prompt even if baseline generation fails before sampled tasks start.
                import transfer_queue as tq

                await tq.async_kv_put(key=prompt["uid"], partition_id="train", tag={"status": "failure"})
                raise
        return await super()._run_prompt(prompt, sampling_params, trajectory, trace)


class ASRManager(AgentLoopManagerTQ):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.agent_loop_workers_class = ASRWorker
