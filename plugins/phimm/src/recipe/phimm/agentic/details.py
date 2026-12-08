# Copyright 2026 Individual Contributor: Bo Ren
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

"""Shared-row metadata for compact ASR segment records."""

RUNTIME_FIELDS = frozenset(
    "asr_segments asr_validate raw_prompt index agent_name uid global_steps session_id "
    "trajectory trace reward_baselines segment_outputs previous_contexts".split()
)


def expand_segments(row, segments=None):
    """Merge shared row metadata with each compact segment override."""
    shared = {key: value for key, value in row.items() if key not in RUNTIME_FIELDS}
    shared_info = row.get("extra_info") or {}
    items = row.get("asr_segments", [{}]) if segments is None else segments
    return [
        {**shared, **segment, "extra_info": {**shared_info, **(segment.get("extra_info") or {})}} for segment in items
    ]


def validation_detail(row, texts, previous_contexts):
    """Serialize metadata and segment outputs without waveform or runtime payloads."""
    return {
        **{key: value for key, value in row.items() if key not in RUNTIME_FIELDS and key != "audio"},
        "asr_segments": [{key: value for key, value in s.items() if key != "audio"} for s in row["asr_segments"]],
        "segment_outputs": texts,
        "previous_contexts": previous_contexts,
    }
