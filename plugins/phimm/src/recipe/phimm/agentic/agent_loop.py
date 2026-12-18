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
from recipe.phimm.agentic.reference_traj import (
    EXCLUSION_REASONS,
    PLAN_FIELD,
    REFERENCE_FIELD,
    clip_advantage,
    exclusion_reasons,
    load_exclusion_list,
    reference_options,
    reference_response,
)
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
    async def prepare_row(self, row, *, previous_context=""):
        """Build training prompt IDs, acoustic features and vLLM inputs for one segment."""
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
        return audio, prompt_ids, inference_prompt_ids, inputs

    async def generate_row(self, row, sampling_params, *, validate, previous_context=""):
        """Preserve the source recipe's chat template and audio processor."""
        audio, prompt_ids, inference_prompt_ids, inputs = await self.prepare_row(row, previous_context=previous_context)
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
        beta = cf_beta(self.config)
        params = dict(temperature=0.0, top_p=1.0, top_k=-1, logprobs=False)
        rows = expand_segments(row)
        # validate=True selects greedy decoding limits. This is still a
        # training trajectory: it shares fixed reference inputs with sampled
        # training, or builds its own generated history under the default policy.
        outputs, texts = await self.generate_segments(
            rows, params, validate=True, training_context=True, global_steps=row.get("global_steps")
        )
        # Reference trajectories reuse the greedy response's header and ending.
        self.greedy_outputs, self.greedy_texts = outputs, texts
        text = "\n".join(texts)
        info = copy.deepcopy(row.get("extra_info") or {})
        info.pop("greedy_reward", None)
        info["greedy_hyp"] = text
        result = await asyncio.to_thread(score_response, self.config, row, texts, extra_info=info)
        if beta is not None and len(rows) > 1:
            result["segcf_greedy_texts"] = texts
        return text, result

    async def reference_output(self, rows, plan, global_steps=None):
        """Teacher-force the prepared reference response on the training prompt."""
        if len(rows) != 1:
            raise ValueError("Reference trajectories require single-segment rows")
        config = context_options(getattr(self.config, "asr", {}))
        source = context_source(config, training=True, global_steps=global_steps)
        if source == "generated":
            previous_context = self._context_prompt(config).prompt
        elif source == "reference":
            previous_context = self._reference_prompts(config, rows)[0]
        else:
            previous_context = ""
        _, prompt_ids, _, inputs = await self.prepare_row(rows[0], previous_context=previous_context)
        response_ids = list(plan["response_ids"])
        return AgentLoopOutput(
            prompt_ids=prompt_ids,
            response_ids=response_ids,
            response_mask=[1] * len(response_ids),
            # Placeholder log pi_phi = 0 (pi_phi = 1, as in LUFFY). The trainer
            # replaces it with the actor's own log-probability before rollout
            # correction, and the shaped loss ignores importance weights.
            response_logprobs=[0.0] * len(response_ids),
            multi_modal_data={"multi_modal_inputs": dict(inputs)},
            reward_score=float(plan["reward"]),
            metrics={},
            num_turns=2,
            extra_fields={
                **plan["greedy_extra_fields"],
                "asr_previous_context": previous_context,
                "reward_extra_info": plan["reward_extra_info"],
                REFERENCE_FIELD: True,
                "asr_segment_index": 0,
                "asr_num_segments": 1,
            },
        )

    async def run(self, sampling_params, **kwargs):
        beta = cf_beta(self.config)
        validate = kwargs["asr_validate"]
        rows = expand_segments(kwargs, kwargs["asr_segments"])
        plan = json.loads(kwargs[PLAN_FIELD]) if not validate and PLAN_FIELD in kwargs else None
        if plan is not None and plan["session_id"] == kwargs["session_id"]:
            return await self.reference_output(rows, plan, global_steps=kwargs.get("global_steps"))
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
        if plan is not None:
            reward_info.update(plan["prompt_info"])
            reward_info["luffy_onpolicy_adv"] = float(result["score"]) - float(kwargs["reward_baselines"])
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


def _json_safe(fields):
    safe = {}
    for key, value in fields.items():
        try:
            json.dumps(value)
        except TypeError:
            continue
        safe[key] = value
    return safe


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
                agent = self.make_agent()
                text, result = await agent.greedy_baseline(prompt)
                prompt = dict(prompt)
                prompt["extra_info"] = copy.deepcopy(prompt.get("extra_info") or {})
                prompt["extra_info"].update(greedy_hyp=text, greedy_reward=result)
                baseline = float(result["score"])
                if cf_beta(self.config) is not None and len(expand_segments(prompt)) > 1:
                    baseline *= cf_alpha(self.config)
                prompt["reward_baselines"] = torch.tensor(baseline, dtype=torch.float32)
                options = reference_options(self.config)
                if options:
                    plan = await self._reference_plan(agent, prompt, result, options)
                    prompt[PLAN_FIELD] = json.dumps(plan, ensure_ascii=False)
                    # Keep seven on-policy samples whether or not the reference is injected.
                    prompt["__rollout_n__"] = plan["session_id"] + 1 if plan["session_id"] >= 0 else plan["n_on_policy"]
            except Exception:
                # Settle the prompt even if baseline generation fails before sampled tasks start.
                import transfer_queue as tq

                await tq.async_kv_put(key=prompt["uid"], partition_id="train", tag={"status": "failure"})
                raise
        return await super()._run_prompt(prompt, sampling_params, trajectory, trace)

    async def _reference_plan(self, agent, prompt, greedy, options):
        """Score the reference against the greedy baseline and decide whether to inject it."""
        rollout = self.config.actor_rollout_ref.rollout
        n_on_policy = rollout.n - 1
        if n_on_policy < 1:
            raise ValueError("Reference trajectories require actor_rollout_ref.rollout.n >= 2")
        if cf_beta(self.config) is not None:
            raise ValueError("Reference trajectories do not support segment counterfactual credit")
        if getattr(self, "reference_exclusions", None) is None:
            self.reference_exclusions = load_exclusion_list(
                options.get("exclude_list"), options.get("exclude_list_sha256"), options.get("exclude_list_rows")
            )
        rows = expand_segments(prompt)
        if len(rows) != 1 or len(agent.greedy_texts) != 1:
            raise ValueError("Reference trajectories require single-segment rows")
        score_row = dict(rows[0])
        score_row["reward_model"] = prompt["reward_model"]
        reference = score_row["reward_model"]["ground_truth"]
        info = prompt["extra_info"]
        language = (rows[0].get("extra_info") or {}).get("language", "English")
        response, _, header_issues = reference_response(agent.greedy_texts[0], reference, language)
        # Score exactly as sampled responses are scored: same row, same greedy-bearing extra_info.
        scores = await asyncio.to_thread(score_response, self.config, score_row, [response], extra_info=info)
        greedy_cleaned = get_hyp_text(agent.greedy_texts, version=self.config.data.version)
        reasons = exclusion_reasons(reference, greedy, greedy_cleaned, header_issues, scores)
        row_id = str((rows[0].get("extra_info") or {}).get("id"))
        offline = (rows[0]["data_source"], row_id) in self.reference_exclusions
        response_ids = self.tokenizer.encode(response, add_special_tokens=False)
        greedy_output = agent.greedy_outputs[0]
        # Always end the reference with a stop token: the one the greedy response stopped on, or the first
        # configured stop token when the greedy response ran out of length (it then has no stop token).
        stop_ids = list(rollout.custom.get("stop_token_ids", []) or [])
        if not stop_ids:
            raise ValueError("Reference trajectories require actor_rollout_ref.rollout.custom.stop_token_ids")
        greedy_stopped = bool(greedy_output.response_ids) and greedy_output.response_ids[-1] in stop_ids
        response_ids.append(greedy_output.response_ids[-1] if greedy_stopped else stop_ids[0])
        too_long = len(response_ids) > rollout.response_length
        inject = not reasons and not offline and not too_long

        baseline = float(prompt["reward_baselines"])
        raw_advantage = float(scores["score"]) - baseline
        advantage, capped, zeroed = clip_advantage(
            raw_advantage, options.get("adv_cap"), options.get("clamp_negative", True)
        )
        online = bool(reasons)
        prompt_info = {
            "luffy_inject": float(inject),
            "luffy_excluded_offline": float(offline),
            "luffy_excluded_online": float(online),
            "luffy_excluded_both": float(offline and online),
            "luffy_too_long": float(too_long),
            # Greedy response hit the length limit without a stop token; the reference gets stop_ids[0].
            "luffy_greedy_truncated": float(not greedy_stopped),
            "luffy_ref_stop_appended": float(inject and not greedy_stopped),
            **{f"luffy_excl_{reason}": float(reason in reasons) for reason in EXCLUSION_REASONS},
        }
        reference_info = {
            **{key: value for key, value in scores.items() if isinstance(value, bool | int | float)},
            "asr_data_source": rows[0]["data_source"],
            "luffy_reference": 1.0,
            "luffy_ref_adv_raw": raw_advantage,
            "luffy_ref_adv": advantage,
            "luffy_ref_capped": float(capped),
            "luffy_ref_zeroed": float(zeroed),
            "luffy_ref_response_length": float(len(response_ids)),
            "luffy_ref_header_issues": ",".join(header_issues),
        }
        if options.get("debug_print", False):
            print(
                "LUFFY_PLAN="
                + json.dumps(
                    {
                        "id": row_id,
                        "data_source": rows[0]["data_source"],
                        "inject": inject,
                        "offline": offline,
                        "reasons": reasons,
                        "too_long": too_long,
                        "baseline": baseline,
                        "ref_score": float(scores["score"]),
                        "adv_raw": raw_advantage,
                        "adv": advantage,
                        "capped": capped,
                        "zeroed": zeroed,
                        "ref_tokens": len(response_ids),
                    }
                ),
                flush=True,
            )
        return {
            "session_id": n_on_policy if inject else -1,
            "n_on_policy": n_on_policy,
            "response_ids": response_ids if inject else [],
            # ReMax advantage = reward - baseline, so this places the capped advantage on the row.
            "reward": baseline + advantage,
            "reward_extra_info": reference_info,
            "prompt_info": prompt_info,
            "greedy_extra_fields": _json_safe(
                {k: v for k, v in greedy_output.extra_fields.items() if k != "asr_previous_context"}
            ),
        }

    async def _agent_loop_postprocess(self, output, validate, **kwargs):
        if not validate and PLAN_FIELD in kwargs:
            # Per-row marker for the trainer and the shaped actor loss.
            final = output[-1] if isinstance(output, list) else output
            flag = int(bool(final.extra_fields.pop(REFERENCE_FIELD, False)))
            kwargs[REFERENCE_FIELD] = torch.tensor(flag, dtype=torch.int64)
        return await super()._agent_loop_postprocess(output, validate, **kwargs)


class ASRManager(AgentLoopManagerTQ):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.agent_loop_workers_class = ASRWorker
