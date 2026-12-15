import hashlib
import atexit
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

REVISION = "bbd5f52d382db91b521a79b665b41bbcfa49efed"
SOURCE_ROOT = "plugins/phimm/src/recipe/phimm/utils/open_asr_normalizer/"
SOURCE_FILES = ("english_abbreviations.py", "normalizer.py", "hf_english_normalizer.py")
_temporary = None
_normalizer = None
_provenance = None


def load_normalizer():
    global _temporary, _normalizer, _provenance
    if _normalizer is not None:
        return _normalizer
    snapshot = json.loads(Path(__file__).with_name("e7-normalizer-snapshot.json").read_text())
    assert snapshot["revision"] == REVISION and snapshot["source_root"] == SOURCE_ROOT
    _temporary = tempfile.TemporaryDirectory(prefix="e22-e7-normalizer-")
    atexit.register(_temporary.cleanup)
    destination = Path(_temporary.name)
    hashes = {}
    for name in SOURCE_FILES:
        content = snapshot["sources"][name].encode()
        assert hashlib.sha256(content).hexdigest() == snapshot["sha256"][name]
        (destination / name).write_bytes(content)
        hashes[SOURCE_ROOT + name] = hashlib.sha256(content).hexdigest()
    (destination / "__init__.py").write_text("")
    package_name = "e22_frozen_e7_normalizer"
    specification = importlib.util.spec_from_file_location(
        package_name, destination / "__init__.py", submodule_search_locations=[str(destination)])
    package = importlib.util.module_from_spec(specification)
    sys.modules[package_name] = package
    specification.loader.exec_module(package)
    module = importlib.import_module(package_name + ".hf_english_normalizer")
    _normalizer = module._HFEnglishTextNormalizer()
    _provenance = {"revision": REVISION, "source_sha256": hashes,
                   "original_asr_eval_sha256": "0be3541498bda8c7bbf2196e7323f5d583150271ef4c4a100ae07d13fe493015",
                   "offline_adapter_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   "alignment": "kaldialign.batch_error_rate, merge_compounds=True",
                   "reference_denominator": "max(ref_len, 1)"}
    return _normalizer


def provenance():
    load_normalizer()
    return json.loads(json.dumps(_provenance))


def measure_frozen_wer(hypothesis, reference):
    from kaldialign import batch_error_rate

    normalize = load_normalizer()
    reference_words = tuple(normalize(reference.strip()).split())
    hypothesis_words = tuple(normalize(hypothesis.strip()).split())
    result = batch_error_rate([reference_words], [hypothesis_words], merge_compounds=True)
    return {"n_err": result["total"], "n_ref": max(result["ref_len"], 1),
            "n_sub": result["sub"], "n_del": result["del"], "n_ins": result["ins"]}
