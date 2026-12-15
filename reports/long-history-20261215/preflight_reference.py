"""CPU-only preflight; run on a remote pool, never on the orchestration host."""
import collections
import gzip
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import blobfile as bf
import kaldialign
from rapidfuzz.distance import Levenshtein

from recipe.phimm.agentic.context_prompt import COMMON_WORDS, FILLER_WORD_KEYS, ContextPrompt
try:
    from recipe.phimm.reward.asr_eval import _hf_english_normalizer as normalize
except ImportError:
    from recipe.phimm.reward.asr_eval import _english_eval_normalizer as normalize
from recipe.phimm.reward.asr_response import get_hyp_text

ROOT = "az://orngwus2cresco/data/boren"
BASE = ROOT + "/outputs/v2611/remax_2611s3a_org_sc23_v2d_eurs"
WORK = Path(sys.argv[1])
WORK.mkdir(exist_ok=True, parents=True)
STOP = (set(normalize(" ".join(COMMON_WORDS)).split()) | set(FILLER_WORD_KEYS)
        | {"s", "t", "d", "ll", "m", "re", "ve"})
EPS = "<eps>"
AUDIT = collections.Counter()
EXAMPLES = []
SOURCES = []


def rows(uri, name):
    dest = WORK / name
    if not dest.exists():
        bf.copy(uri, str(dest), overwrite=True)
    SOURCES.append(dict(uri=uri, bytes=dest.stat().st_size,
                        sha256=hashlib.sha256(dest.read_bytes()).hexdigest()))
    with (gzip.open(dest, "rt") if name.endswith("gz") else open(dest)) as f:
        return [json.loads(line) for line in f]


def words(text):
    return normalize(text.strip()).split() if text.strip() else []


def permitted(w, scope):
    return scope == "all" or w not in STOP


def context_texts(outputs):
    ctx = ContextPrompt("text", max_history=2)
    result = []
    for output in outputs:
        result.append(ctx.prompt)
        ctx.observe(output)
    return result


def clean_context(s):
    assert not s or s.startswith("Previous context: "), repr(s[:80])
    return s.removeprefix("Previous context: ")


def reference_indices(ref, segment_refs):
    flat = [w for ws in segment_refs for w in ws]
    owners = [k for k, ws in enumerate(segment_refs) for _ in ws]
    if flat == ref:
        return owners
    AUDIT["normalization_across_reference_boundaries"] += 1
    mapped = [0] * len(ref)
    for tag, a, b, c, d in Levenshtein.opcodes(flat, ref):
        for j in range(c, d):
            mapped[j] = owners[min(a + min(j-c, max(b-a-1, 0)), len(owners)-1)]
    return mapped


def alignment(ref, hyp, expected=None):
    # Compound matches are zero-cost even when their space-joined strings differ.
    # Cut only well inside long exact matches. Validate the archived global
    # total (and D/S/I when present); fall back to full DP for any mismatch.
    cuts=[(0,0)]
    for tag,i,j,k,l in Levenshtein.opcodes(ref,hyp):
        if tag=="equal" and j-i>=32:
            cuts.extend((i+x,k+x) for x in range(16,j-i-15,256))
    cuts.append((len(ref),len(hyp)))
    a=[]
    for (i,k),(j,l) in zip(cuts,cuts[1:]):
        a.extend(kaldialign.align(ref[i:j],hyp[k:l],EPS,merge_compounds=True))
    counts=collections.Counter("I" if r==EPS else "D" if h==EPS else "S"
        for r,h in a if r==EPS or h==EPS or r.replace(" ","")!=h.replace(" ",""))
    mismatch = expected is not None and (
        (sum(counts.values()) != expected["total"]) or
        any(counts[op]!=expected[op] for op in "DSI" if op in expected))
    if mismatch:
        AUDIT["full_alignment_fallback_recordings"]+=1
        a=kaldialign.align(ref,hyp,EPS,merge_compounds=True)
    else:
        AUDIT["anchored_alignment_verified_recordings"]+=1
    out = []
    ri = hi = 0
    for r, h in a:
        rw, hw = ([] if r == EPS else r.split()), ([] if h == EPS else h.split())
        op = "I" if not rw else "D" if not hw else "M" if "".join(rw) == "".join(hw) else "S"
        out.append((op, ri, hi, rw, hw))
        ri += len(rw)
        hi += len(hw)
    assert ri == len(ref) and hi == len(hyp)
    return out


def segment_statistics(refs, hyps, contexts, scope):
    c = collections.Counter()
    for ref, hyp, context in zip(refs, hyps, contexts, strict=True):
        cr = collections.Counter(w for w in ref if permitted(w, scope))
        ch = collections.Counter(w for w in hyp if permitted(w, scope))
        candidates = set(w for w in context if permitted(w, scope))
        k = set(cr) & candidates
        tp = sum((cr & ch)[w] for w in k)
        c.update(segments=1, empty_k=int(not k), empty_context=int(not candidates),
                 ref_eligible=sum(cr.values()), ref_all=len(ref), k_ref=sum(cr[w] for w in k),
                 tp=tp, hyp_k=sum(ch[w] for w in k), hyp_context=sum(ch[w] for w in candidates),
                 context_absent_ref=sum(ch[w] for w in candidates-set(cr)),
                 k_types=len(k))
    return c


def global_statistics(ref, refs, hyps, contexts, ali, scope, owners):
    c = segment_statistics(refs, hyps, contexts, scope)
    candidates = [set(w for w in ctx if permitted(w, scope)) for ctx in contexts]
    ks = [set(rs) & ctx for rs, ctx in zip(refs, candidates, strict=True)]
    rsets = [set(rs) for rs in refs]
    howners = [k for k, ws in enumerate(hyps) for _ in ws]
    for op, ri, hi, rw, hw in ali:
        if op == "M":
            continue
        c["total_"+op] += 1
        rs = owners[min(ri, len(owners)-1)] if owners else 0
        hs = howners[min(hi, len(howners)-1)] if howners else rs
        in_k = any(w in ks[rs] for w in rw) if rw else any(w in ks[hs] for w in hw)
        if in_k:
            c["k_"+op] += 1
        # A noncausal marker: erroneous hypothesis word appears in the actual context,
        # but nowhere in the current segment reference.
        if op in ("I", "S") and any(w in candidates[hs] and w not in rsets[hs] for w in hw):
            c["copy_"+op] += 1
        if op in ("D", "S") and rw and any(w in candidates[rs] for w in rw):
            c["recover_DS"] += 1
        if rs != hs:
            c["cross_segment_"+op] += 1
    return c


def summarize(c):
    d = dict(c)
    ratio = lambda a, b: c[a]/c[b] if c[b] else None
    d.update(coverage_all_ref=ratio("k_ref", "ref_all"),
             coverage_eligible_ref=ratio("k_ref", "ref_eligible"),
             recall=ratio("tp", "k_ref"), precision_k_multiset=ratio("tp", "hyp_k"),
             precision_context=ratio("tp", "hyp_context"),
             empty_k_fraction=ratio("empty_k", "segments"))
    d["f1_context"] = 2*c["tp"]/(c["k_ref"]+c["hyp_context"]) if c["k_ref"]+c["hyp_context"] else None
    d["k_errors"] = sum(c["k_"+op] for op in "DSI")
    d["copy_errors"] = c["copy_I"]+c["copy_S"]
    d["total_errors"] = sum(c["total_"+op] for op in "DSI")
    if d["total_errors"]:
        d["error_share"] = d["k_errors"]/d["total_errors"]
        d["upper_wer"] = (d["total_errors"]-d["k_errors"])/c["ref_all"]
        d["upper_pp"] = 100*d["k_errors"]/c["ref_all"]
        d["copy_pp"] = 100*d["copy_errors"]/c["ref_all"]
    return d


def eval_corpus(corpus):
    raw = rows(BASE + f"/val_data_gen/{corpus}/1400.jsonl", corpus+".jsonl")
    independent = rows(ROOT+f"/data/Evaluation/OpenLong_reference_text_consensus_v2/{corpus}.jsonl.gz",
                       corpus+"_refs.jsonl.gz")
    ref_by = {r["parent_audio_path"]: r for r in independent}
    counters = {(history, scope): collections.Counter() for history in ("generated", "oracle")
                for scope in ("content", "all")}
    projected = collections.Counter()
    official = collections.Counter()
    recording_results = []
    for index, row in enumerate(raw):
        detail = json.loads(row["asr_detail"])
        parent = detail["extra_info"]["parent_audio_path"]
        rr = ref_by[parent]
        assert rr["text"] == detail["reward_model"]["ground_truth"]
        assert rr["audio_path"] == [s["audio_path"] for s in detail["asr_segments"]]
        ref = words(rr["text"])
        refs = [words(t) for t in rr["segment_reference_texts"]]
        owners = reference_indices(ref, refs)
        refs = [[w for w, owner in zip(ref, owners) if owner == k] for k in range(len(refs))]
        outputs = detail["segment_outputs"]
        clean_hyps = [get_hyp_text(o, version=2609) for o in outputs]
        hyp = words(" ".join(clean_hyps))
        hyps = [words(t) for t in clean_hyps]
        howners = reference_indices(hyp, hyps)
        hyps = [[w for w, owner in zip(hyp, howners) if owner == k] for k in range(len(hyps))]
        generated = detail["previous_contexts"]
        assert generated == context_texts(outputs)
        AUDIT["contexts_exact_match_segments"] += len(outputs)
        assert len(refs) == len(hyps)
        for metadata in rr["source_metadata_json"]:
            m = json.loads(metadata)
            AUDIT["reference_status_"+str(m.get("alignment_status"))] += 1
            for flag in m.get("alignment_flags", []):
                AUDIT["reference_flag_"+flag] += 1
        oracle = context_texts(rr["segment_reference_texts"])
        contexts = {"generated": [words(clean_context(s)) for s in generated],
                    "oracle": [words(clean_context(s)) for s in oracle]}
        expected={op:int(row[name]) for op,name in (("D","n_del"),("S","n_sub"),("I","n_ins"))
                  if row.get(name) is not None}
        expected["total"]=int(row["n_err"])
        ali = alignment(ref, hyp, expected)
        ds = collections.Counter(op for op, *_ in ali if op != "M")
        assert all(ds[op]==expected[op] for op in "DSI" if op in expected),(corpus,index,ds,expected)
        assert sum(ds.values()) == int(row["n_err"]), (corpus, index, ds, row["n_err"])
        assert len(ref) == int(row["n_ref"])
        official.update(n_ref=len(ref), n_err=sum(ds.values()), **ds)
        local = {}
        for (history, scope), counter in counters.items():
            c = global_statistics(ref, refs, hyps, contexts[history], ali, scope, owners)
            counter.update(c)
            local[history+"_"+scope] = {k:c[k] for k in ("k_D", "k_S", "k_I", "copy_I", "copy_S")}
        # Boundary sensitivity: project reference segmentation from the same global
        # alignment, then recompute generated/content coverage and error budget.
        p_refs = [[] for _ in refs]
        howners = [k for k, ws in enumerate(hyps) for _ in ws]
        for op, ri, hi, rw, hw in ali:
            segment = howners[min(hi, len(howners)-1)] if howners else 0
            p_refs[segment].extend(rw)
        p_owners = reference_indices(ref, p_refs)
        projected.update(global_statistics(ref, p_refs, hyps, contexts["generated"], ali, "content", p_owners))
        recording_results.append(dict(id=rr["id"], n_ref=len(ref), n_err=sum(ds.values()), **local))
        if corpus == "earnings21" and index == 0:
            for k in (1, 2):
                EXAMPLES.append(dict(kind="eval", corpus=corpus, parent=parent, segment=k,
                    prompt=detail["prompt"], context=generated[k], reference=rr["segment_reference_texts"][k],
                    hypothesis=get_hyp_text(outputs[k], version=2609),
                    content_K=sorted(set(refs[k]) & set(contexts["generated"][k]) - STOP)))
        if index % 20 == 0:
            print(corpus, index, "done", flush=True)
    output = dict(recordings=len(raw), official=dict(official),
                  metrics={h:{s:summarize(counters[h,s]) for s in ("content", "all")}
                           for h in ("generated", "oracle")},
                  projected_boundary_sensitivity=summarize(projected),
                  per_recording=recording_results)
    (WORK / (corpus+"_summary.json")).write_text(json.dumps(output, ensure_ascii=False, indent=2))
    return output


def train():
    uri = BASE+"_segqc_s1400hf/val_data_gen/0.jsonl"
    raw = rows(uri, "sc23_diag.jsonl")
    groups = collections.defaultdict(list)
    for row in raw:
        detail = json.loads(row["asr_detail"])
        groups[detail["extra_info"]["segqc_source"]].append(detail)
    budgets = dict(earnings_sc23=22481, fisher_sc23=25994, fl_sc23=1928,
                   ml1k_sc23=11000, quartr_b2_1st74_sc23=9219)
    # Rename the diagnostic's short Quartr name if needed.
    print("training diagnostic groups", {k:len(v) for k,v in groups.items()}, flush=True)
    n_total = sum(budgets.values())
    quotas = {s:round(2000*b/n_total) for s,b in budgets.items()}
    quotas["earnings_sc23"] += 2000-sum(quotas.values())
    rng = random.Random(20261214)
    bysource = {}
    aggregate = {(h,s):collections.Counter() for h in ("generated","oracle") for s in ("content","all")}
    uids = []
    for source, quota in quotas.items():
        candidates = groups[source]
        selected = rng.sample(sorted(candidates,key=lambda d:d["extra_info"]["segqc_uid"]),quota)
        cs = {(h,s):collections.Counter() for h in ("generated","oracle") for s in ("content","all")}
        langs = collections.Counter()
        empty_parent = collections.Counter()
        for di, detail in enumerate(selected):
            info = detail["extra_info"]
            uids.append(info["segqc_uid"])
            langs[info["language"]] += 1
            outputs = detail["segment_outputs"]
            refs = [words(t) for t in info["segment_reference_texts"]]
            hyps = [words(get_hyp_text(o,version=2609)) for o in outputs]
            assert detail["previous_contexts"] == context_texts(outputs)
            contexts = {"generated":[words(clean_context(s)) for s in detail["previous_contexts"]],
                        "oracle":[words(clean_context(s)) for s in context_texts(info["segment_reference_texts"])]}
            for h,s in cs:
                c = segment_statistics(refs,hyps,contexts[h],s)
                cs[h,s].update(c)
                empty_parent[h+"_"+s] += int(c["empty_k"]==c["segments"])
            if source=="earnings_sc23" and di<2:
                EXAMPLES.append(dict(kind="training",source=source,uid=info["segqc_uid"],
                    prompt=detail["prompt"],contexts=detail["previous_contexts"],
                    references=info["segment_reference_texts"],
                    hypotheses=[get_hyp_text(o,version=2609) for o in outputs]))
        for k,c in cs.items(): aggregate[k].update(c)
        bysource[source]=dict(parents=quota,budget=budgets[source],language_counts=dict(langs),
             empty_parent=dict(empty_parent),metrics={h:{s:summarize(cs[h,s]) for s in ("content","all")}
                       for h in ("generated","oracle")})
    result=dict(parents=2000,seed=20261214,singleton_parents=175056-n_total,
                sc23_training_parents=n_total,training_parents=175056,
                sample_uids=uids,by_source=bysource,
                metrics={h:{s:summarize(aggregate[h,s]) for s in ("content","all")}
                         for h in ("generated","oracle")})
    (WORK/"training_summary.json").write_text(json.dumps(result,ensure_ascii=False,indent=2))
    return result


def main():
    start = time.time()
    result = {}
    for corpus in ("earnings21","earnings22","coraal"):
        cached = WORK / (corpus+"_summary.json")
        if not cached.exists() or "--force" in sys.argv:
            result[corpus] = eval_corpus(corpus)
            continue
        result[corpus] = json.loads(cached.read_text())
        raw = rows(BASE+f"/val_data_gen/{corpus}/1400.jsonl",corpus+".jsonl")
        independent = rows(ROOT+f"/data/Evaluation/OpenLong_reference_text_consensus_v2/{corpus}.jsonl.gz",
                           corpus+"_refs.jsonl.gz")
        refs_by={r["parent_audio_path"]:r for r in independent}
        for rr in independent:
            for metadata in rr["source_metadata_json"]:
                m=json.loads(metadata)
                AUDIT["reference_status_"+str(m.get("alignment_status"))]+=1
                for flag in m.get("alignment_flags",[]): AUDIT["reference_flag_"+flag]+=1
        for ix,row in enumerate(raw):
            detail=json.loads(row["asr_detail"])
            assert detail["previous_contexts"]==context_texts(detail["segment_outputs"])
            AUDIT["contexts_exact_match_segments"]+=len(detail["segment_outputs"])
            if corpus=="earnings21" and ix==0:
                rr=refs_by[detail["extra_info"]["parent_audio_path"]]
                for k in (1,2):
                    EXAMPLES.append(dict(kind="eval",corpus=corpus,parent=rr["parent_audio_path"],segment=k,
                        prompt=detail["prompt"],context=detail["previous_contexts"][k],
                        reference=rr["segment_reference_texts"][k],
                        hypothesis=get_hyp_text(detail["segment_outputs"][k],version=2609)))
    result["training"] = train()
    result["audit"] = dict(AUDIT)
    result["sources"] = SOURCES
    result["examples"] = EXAMPLES
    result["stopwords"] = sorted(STOP)
    result["elapsed_seconds"] = time.time()-start
    result["host"] = os.uname().nodename
    result["nice"] = os.nice(0)
    result["package_versions"] = {p:__import__("importlib.metadata").metadata.version(p)
                                  for p in ("kaldialign","rapidfuzz","blobfile")}
    (WORK/"summary.json").write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print("COMPLETE",time.time()-start,flush=True)


if __name__ == "__main__":
    main()
