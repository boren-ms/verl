# Copyright 2026 Bo Ren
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
"""Concurrent recordings must not overwrite TER's per-utterance state."""

import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from types import ModuleType

import pytest

from recipe.phimm.reward import asr_inhouse_measure as measure


@pytest.fixture
def backend_class(monkeypatch):
    class Backend:
        def __init__(self, locale, ter_type):
            self.locale = locale
            assert ter_type == "disfluencytolerant"

    package = ModuleType("dfmetrics")
    module = ModuleType("dfmetrics.ter")
    module.TER = Backend
    package.ter = module
    monkeypatch.setitem(sys.modules, "dfmetrics", package)
    monkeypatch.setitem(sys.modules, "dfmetrics.ter", module)
    monkeypatch.setattr(measure, "_TER_BACKENDS", type(measure._TER_BACKENDS)())
    return Backend


def test_backend_reuses_same_thread_and_locale_but_separates_locales(backend_class):
    english = measure._get_ter_backend("EN-US")
    assert english is measure._get_ter_backend("en-us")
    assert english is measure._get_ter_backend(None)
    french = measure._get_ter_backend("fr-fr")
    assert french is measure._get_ter_backend("FR-FR")
    assert french is not english
    assert french.locale == "fr-fr"


def test_concurrent_recordings_keep_disfluency_state(backend_class, monkeypatch):
    barrier = threading.Barrier(2)

    def compute(self, transcription, recognition):
        # Model TER.get_aligner_output resetting its mutable range map while
        # another recording is still using the same backend.
        self.ranges = {transcription: (2, 5)}
        barrier.wait(timeout=10)
        errors, tokens = self.ranges.get(transcription, (13, 17))
        return {"summary": {"ter_info": {"number_of_edits": errors, "number_of_tokens": tokens}}}

    monkeypatch.setattr(backend_class, "compute_ter_from_strings", compute, raising=False)
    # Prime the old process-global cache so concurrent construction cannot
    # accidentally hide the original shared-instance race.
    main_backend = measure._get_ter_backend()

    def score(reference):
        backend = measure._get_ter_backend()
        result = measure._compute_dter(reference, "recognized")
        assert backend is measure._get_ter_backend()
        return backend, result[:3]

    with ThreadPoolExecutor(max_workers=2) as pool:
        for _ in range(2):
            results = list(pool.map(score, ["recording A", "recording B"]))
            assert [counts for _, counts in results] == [(2, 5, 0.4), (2, 5, 0.4)]
            assert results[0][0] is not results[1][0]
            assert all(backend is not main_backend for backend, _ in results)
