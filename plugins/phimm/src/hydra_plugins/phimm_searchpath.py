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

"""Make ASR and verl configs available to inheritable recipe YAML files."""

from importlib.util import find_spec
from pathlib import Path

from hydra.core.config_search_path import ConfigSearchPath
from hydra.plugins.search_path_plugin import SearchPathPlugin


class PhimmSearchPathPlugin(SearchPathPlugin):
    def manipulate_search_path(self, search_path: ConfigSearchPath) -> None:
        """Register package roots independently of the selected primary config."""
        search_path.append(provider="phimm", path="pkg://recipe.phimm.config")
        spec = find_spec("verl")
        if spec is None or not spec.submodule_search_locations:
            raise RuntimeError("Install verl before composing the ASR recipe")
        config_root = Path(next(iter(spec.submodule_search_locations))) / "trainer/config"
        search_path.append(provider="phimm", path=config_root.as_uri())
