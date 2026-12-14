# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import asyncio

from verl.trainer.ppo.v1.agent_loop_tq import _settle_session_tasks


def test_settle_session_tasks_waits_for_siblings_after_failure():
    async def run():
        settled = asyncio.Event()

        async def fail():
            raise RuntimeError("session failed")

        async def finish_later():
            await asyncio.sleep(0.01)
            settled.set()

        tasks = [asyncio.create_task(fail()), asyncio.create_task(finish_later())]
        errors = await _settle_session_tasks(tasks)

        assert settled.is_set()
        assert all(task.done() for task in tasks)
        assert len(errors) == 1
        assert isinstance(errors[0], RuntimeError)

    asyncio.run(run())


def test_postprocess_applies_per_output_reward_baseline(monkeypatch):
    import torch

    from verl.experimental.agent_loop import AgentLoopOutput
    from verl.experimental.agent_loop.agent_loop import AgentLoopMetrics
    from verl.trainer.ppo.v1 import agent_loop_tq

    captured = {}

    async def put(keys, fields, tags, partition_id):
        captured.update(keys=keys, fields=fields)

    monkeypatch.setattr(agent_loop_tq, "async_kv_batch_put_verified", put)

    class Worker:
        _agent_loop_postprocess = agent_loop_tq.AgentLoopWorkerTQBase._agent_loop_postprocess

        async def _compute_score(self, outputs, kwargs):
            pass

        async def _compute_teacher_logprobs(self, *args, **kwargs):
            pass

        def _compute_multi_modal_inputs(self, output, input_ids):
            return {}

        def _compute_position_ids(self, input_ids, attention_mask, multi_modal_inputs):
            return torch.arange(input_ids.size(1)).unsqueeze(0)

    def output(score, extra):
        return AgentLoopOutput(
            prompt_ids=[1, 2],
            response_ids=[3, 4],
            response_mask=[1, 1],
            reward_score=score,
            metrics=AgentLoopMetrics(),
            extra_fields={"reward_extra_info": {}, **extra},
        )

    outputs = [
        output(0.3, {agent_loop_tq.OUTPUT_REWARD_BASELINE_KEY: 0.0}),
        output(0.7, {}),
    ]
    kwargs = {"uid": "u", "session_id": 0, "global_steps": 1, "reward_baselines": torch.tensor(0.25)}
    asyncio.run(Worker()._agent_loop_postprocess(outputs, validate=False, **kwargs))

    baselines = captured["fields"]["reward_baselines"]
    assert baselines.tolist() == [0.0, 0.25]
    assert agent_loop_tq.OUTPUT_REWARD_BASELINE_KEY not in captured["fields"][0]["extra_fields"]
