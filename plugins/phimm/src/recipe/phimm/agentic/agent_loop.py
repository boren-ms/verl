"""Qwen ASR rollout using main's agent/LLM-client and TransferQueue interfaces."""

import asyncio
import copy
import json
from uuid import uuid4

import ray
import torch

from recipe.phimm.agentic.context_prompt import (
    DEFAULT_CONTEXT_MODE,
    DEFAULT_MAX_BIAS_TERMS,
    ContextPrompt,
    context_options,
    context_source,
)
from recipe.phimm.agentic.details import expand_segments, validation_detail
from recipe.phimm.agentic.sampling import sampling_params_for_row
from recipe.phimm.agentic.scoring import reward_spec, score_response
from recipe.phimm.agentic.segment_cf import cf_beta, cf_single_segment, counterfactual_scores
from recipe.phimm.agentic.segment_credit import (
    SUPPORTED_SCORER,
    credit_beta,
    credit_junction,
    credit_reward,
    junction_credit,
    junction_measures,
    local_credit,
    segment_measures,
    segment_targets,
)
from recipe.phimm.reward.asr_response import get_hyp_text
from recipe.phimm.utils.audio import load_audio
from verl.experimental.agent_loop.agent_loop import AgentLoopBase, AgentLoopOutput, DictConfigWrap, register
from verl.trainer.ppo.v1.agent_loop_tq import (
    OUTPUT_REWARD_BASELINE_KEY,
    AgentLoopManagerTQ,
    AgentLoopWorkerTQBase,
)
from verl.utils.profiler import simple_timer


@register("asr")
class ASRAgentLoop(AgentLoopBase):
    async def generate_row(self, row, sampling_params, *, validate, previous_context=""):
        """Preserve the source recipe's chat template and audio processor."""
        audio = await asyncio.to_thread(load_audio, row, self.config.data.max_audio_dur)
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

    async def greedy_baseline(self, row):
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
        if cf_beta(self.config):
            # Raw greedy segment responses for counterfactual replacements; asr_vote ignores this key.
            result = {**result, "segcf_greedy_texts": list(texts)}
        segments = await asyncio.to_thread(self._segment_measures, row, texts, info)
        if segments is not None:
            # Per-segment greedy measures g_i for local credit; asr_vote ignores this key.
            result = {**result, "segment_credit_greedy": segments}
            junctions = await asyncio.to_thread(self._junction_measures, row, texts, info)
            if junctions is not None:
                # Greedy junction-window measures g_c, one per cut (None without boundary words).
                result["segment_credit_greedy_junction"] = junctions
        return text, result

    def _junction_measures(self, row, texts, extra_info):
        """Per-cut junction-window measures, or None without junction credit."""
        if not credit_junction(self.config):
            return None
        targets = segment_targets(row.get("extra_info"), len(texts))
        if targets is None:
            return None
        kwargs = dict(reward_spec(self.config, row["data_source"]).get("reward_kwargs", {}))
        return junction_measures(texts, targets, kwargs, extra_info)

    def _segment_measures(self, row, texts, extra_info):
        """Per-segment measures against stored segment references, or None without local credit."""
        if not credit_beta(self.config):
            return None
        targets = segment_targets(row.get("extra_info"), len(texts))
        if targets is None:
            return None
        spec = reward_spec(self.config, row["data_source"])
        if spec["path"] != SUPPORTED_SCORER:
            return None
        kwargs = dict(spec.get("reward_kwargs", {}))
        return [segment_measures(text, target, kwargs, extra_info) for text, target in zip(texts, targets, strict=True)]

    def _segment_credit(self, row, texts, extra_info):
        """Return per-segment local credits and their diagnostics, or None."""
        greedy = (extra_info.get("greedy_reward") or {}).get("segment_credit_greedy")
        if greedy is None or len(greedy) != len(texts):
            return None
        sampled = self._segment_measures(row, texts, extra_info)
        if sampled is None:
            return None
        kwargs = dict(reward_spec(self.config, row["data_source"]).get("reward_kwargs", {}))
        targets = segment_targets(row.get("extra_info"), len(texts))
        credits = []
        for r, g, target in zip(sampled, greedy, targets, strict=True):
            credits.append(
                {
                    "sc_local": local_credit(r, g, kwargs),
                    "sc_boundary_words": sum(target["mask"]),
                    **{f"sc_r_{name}": value for name, value in r.items()},
                    **{f"sc_g_{name}": value for name, value in g.items()},
                }
            )
        if not credit_junction(self.config):
            return credits
        greedy_junctions = (extra_info.get("greedy_reward") or {}).get("segment_credit_greedy_junction")
        if greedy_junctions is None or len(greedy_junctions) != len(texts) - 1:
            raise ValueError("Junction credit requires one greedy junction measurement per cut")
        sampled_junctions = self._junction_measures(row, texts, extra_info)
        for credit in credits:
            credit["sc_junction"] = 0.0
        for index, (r, g) in enumerate(zip(sampled_junctions, greedy_junctions, strict=True)):
            # Diagnostics on the left segment of each cut: whether it has a window, and j_c.
            credits[index]["sc_cut_junction"] = int(r is not None)
            if r is None:
                continue
            value = junction_credit(r, g, kwargs)
            credits[index]["sc_jc"] = value
            credits[index]["sc_junction"] += 0.5 * value
            credits[index + 1]["sc_junction"] += 0.5 * value
        return credits

    def _counterfactual(self, row, texts, extra_info, reward):
        """Return segcf d_i and diagnostics against the stored greedy segment responses."""
        greedy = (extra_info.get("greedy_reward") or {}).get("segcf_greedy_texts")
        if greedy is None or len(greedy) != len(texts):
            raise ValueError("segcf requires the greedy baseline's raw segment responses, one per sampled segment")

        def score(candidate):
            # Same scorer, parent reference and fixed greedy measurements as the shared R.
            return float(score_response(self.config, row, candidate, extra_info=extra_info)["score"])

        return counterfactual_scores(score, texts, greedy, reward=reward)

    async def run(self, sampling_params, **kwargs):
        validate = kwargs["asr_validate"]
        rows = expand_segments(kwargs, kwargs["asr_segments"])
        outputs, texts = await self.generate_segments(
            rows, sampling_params, validate=validate, global_steps=kwargs.get("global_steps")
        )
        output = outputs[0]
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
        # uid_session_segment, and applies the same outcome reward R to every segment.
        # With segment credit, segment i instead receives R + beta * local_i, or with
        # reward=local only beta * local_i against a zero baseline. Rows without segment
        # references keep the shared reward R.
        beta = credit_beta(self.config)
        local_only = credit_reward(self.config) == "local"
        cf = cf_beta(self.config)
        if cf and beta:
            raise ValueError("asr.segment_cf and asr.segment_credit are mutually exclusive")
        counterfactual = None
        if cf and (len(outputs) > 1 or cf_single_segment(self.config)):
            # Segment i receives R + cf * d_i, d_i = R(greedy with segment i sampled) - R(greedy).
            counterfactual = await asyncio.to_thread(self._counterfactual, score_row, texts, info, result["score"])
        credits = None
        if beta and len(outputs) > 1:
            credits = await asyncio.to_thread(self._segment_credit, rows[0], texts, info)
        for index, output in enumerate(outputs):
            output.reward_score = float(result["score"])
            output.extra_fields["reward_extra_info"] = reward_info
            if credits is not None:
                if local_only:
                    output.reward_score = beta * (credits[index]["sc_local"] + credits[index].get("sc_junction", 0.0))
                    output.extra_fields[OUTPUT_REWARD_BASELINE_KEY] = 0.0
                else:
                    output.reward_score += beta * (credits[index]["sc_local"] + credits[index].get("sc_junction", 0.0))
                output.extra_fields["reward_extra_info"] = {
                    **reward_info,
                    **credits[index],
                    "sc_reward": output.reward_score,
                }
                if local_only:
                    output.extra_fields["reward_extra_info"]["sc_credited"] = 1
            elif counterfactual is not None:
                d = counterfactual["d"][index]
                output.reward_score += cf * d
                extra = {**reward_info, "segcf_d": d, "segcf_reward": output.reward_score}
                if index == 0:
                    # Row-level diagnostics once per trajectory, not once per segment.
                    extra.update(
                        segcf_K=len(outputs),
                        segcf_R_greedy=counterfactual["R_greedy"],
                        segcf_gap=counterfactual["gap"],
                        segcf_sum_d=counterfactual["sum_d"],
                        segcf_interaction=counterfactual["interaction"],
                        segcf_abs_interaction=abs(counterfactual["interaction"]),
                        segcf_extra_seconds=counterfactual["seconds"],
                    )
                output.extra_fields["reward_extra_info"] = extra
            elif local_only and beta and len(outputs) > 1:
                # Multi-segment row without segment references: falls back to the shared R.
                output.extra_fields["reward_extra_info"] = {**reward_info, "sc_credited": 0}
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
        if not trajectory["validate"] and self.config.algorithm.adv_estimator == "remax":
            try:
                text, result = await self.make_agent().greedy_baseline(prompt)
                prompt = dict(prompt)
                prompt["extra_info"] = copy.deepcopy(prompt.get("extra_info") or {})
                prompt["extra_info"].update(greedy_hyp=text, greedy_reward=result)
                prompt["reward_baselines"] = torch.tensor(float(result["score"]), dtype=torch.float32)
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
