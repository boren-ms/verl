"""Build opd2b mixed_v1 training manifests: the mixed recipe's 18 sources with x4's (train_data/v1) eval dedup.

EUR earnings/quartr (org, sc23, display variants): keep only ids kept in v1 earnings_org / quartr_org.
Fisher (org, sc23, display variants): keep only ids kept in v1 fisher_org (dedup + seed WER>100% removal).
FL (quartr batch1 FL segments): drop events listed in data_stats dedup drop_recordings and flagged rows.
noisy_ls, aishell, ml1k: unchanged (no OpenLong / EN-LB7 overlap; see report).
"""
import json, sys, collections, hashlib, time
import blobfile as bf

R = "az://orngwus2cresco/data/boren/data/Training/"
V1 = "az://orngwus2cresco/data/boren/outputs/opd_2b/train_data/v1/"
OUT = "az://orngwus2cresco/data/boren/outputs/opd_2b/train_data/mixed_v1/"
SRC = {  # data_source: (path, kept-id group)
 "earnings_org": (R+"2611v2s3a_eur_full_verb_v1/earnings_org.jsonl", "earnings"),
 "earnings_sc23": (R+"2611v2s3a_eur_full_verb_v1/earnings_sc23.jsonl", "earnings"),
 "quartr_b2_1st74_org": (R+"2611v2s3a_eur_full_verb_v1/quartr_b2_1st74_org.jsonl", "quartr"),
 "quartr_b2_1st74_sc23": (R+"2611v2s3a_eur_full_verb_v1/quartr_b2_1st74_sc23.jsonl", "quartr"),
 "earnings_org_display": (R+"earnings_fl_fisher_split_20261130_v1/earnings_org.jsonl", "earnings"),
 "earnings_sc23_display": (R+"earnings_fl_fisher_split_20261130_v1/earnings_sc23.jsonl", "earnings"),
 "quartr_b2_1st74_org_display": (R+"quartr_b2_1st74_split_20261201_v1/quartr_b2_1st74_org.jsonl", "quartr"),
 "quartr_b2_1st74_sc23_display": (R+"quartr_b2_1st74_split_20261201_v1/quartr_b2_1st74_sc23.jsonl", "quartr"),
 "fisher_org": (R+"earnings_fl_fisher_split_20261130_v1/fisher_org.jsonl", "fisher"),
 "fisher_sc23": (R+"earnings_fl_fisher_split_20261130_v1/fisher_sc23.jsonl", "fisher"),
 "fisher_org_display": (R+"earnings_fl_fisher_split_20261130_v1/fisher_org.jsonl", "fisher"),
 "fisher_sc23_display": (R+"earnings_fl_fisher_split_20261130_v1/fisher_sc23.jsonl", "fisher"),
 "fl_org": (R+"earnings_fl_fisher_split_20261130_v1/fl_org.jsonl", "fl"),
 "fl_sc23": (R+"earnings_fl_fisher_split_20261130_v1/fl_sc23.jsonl", "fl"),
}
OTHER = {  # unchanged
 "noisy_ls": "az://orngwus2cresco/data/boren/data/verl/gen_cached/ls_raw_rp_edge_nodigits_aug_audio_rir_but_v1/data.jsonl",
 "aishell1_train_top10k": "az://orngwus2cresco/data/boren/data/aishell1_refine_2611r2_20261110/train_top20000.jsonl",
 "ml1k_org": "az://orngwus2cresco/data/speech/users/boren/foreign_language_1k_09e24427354c1064/train_1k.jsonl",
 "ml1k_sc23": "az://orngwus2cresco/data/boren/data/Training/multilingual_1k_sc23_20261201_v1/multilingual_1k_sc23.jsonl",
}

def rows(path):
    t = time.time()
    data = bf.read_bytes(path)
    out = [(line + b"\n", json.loads(line)) for line in data.split(b"\n") if line.strip()]
    print(f"  read {path.rsplit('/', 2)[-2:]} {len(data)/1e6:.0f}MB {len(out)} rows {time.time()-t:.0f}s", flush=True)
    return out

def nseg(r):
    try: return int(r.get("random_segment_count") or 1)
    except ValueError: return 1

def main(write=False):
    kept = {g: {r["id"] for _, r in rows(V1 + f"{g}_org.jsonl")} for g in ("earnings", "quartr", "fisher")}
    drop = json.loads(bf.read_text("az://orngwus2cresco/data/boren/outputs/opd_2b/data_stats/dedup_extra_drop_ids.json"))
    # FL rows are Quartr batch1 FL segments ("event_<n>_seg..."); drop every FL row whose event has
    # any dropped recording or flagged row (ids carry a "quartr_1st23/" style prefix).
    def event(x):
        return x.rsplit("/", 1)[-1].split("_seg")[0]
    drop_events = {event(x) for x in drop["drop_recordings"]} | {event(x) for x in drop["flagged_rows"]}
    drop_rec = set(drop["drop_recordings"])
    report = {"kept_ids": {g: len(v) for g, v in kept.items()}, "drop_recordings": len(drop_rec), "fl_drop_events": len(drop_events), "sources": {}}
    cache = {}
    for name, (path, group) in SRC.items():
        if path not in cache:
            cache[path] = rows(path)
        n_in = len(cache[path]); out = []; segs = collections.Counter(); langs = collections.Counter()
        for line, r in cache[path]:
            rid = r["id"]
            if group == "fl":
                ok = event(rid) not in drop_events
            else:
                ok = rid in kept[group]
            if ok:
                out.append(line); segs[nseg(r)] += 1; langs[r.get("language")] += 1
        report["sources"][name] = {"path": path, "rows_in": n_in, "rows_kept": len(out), "dropped": n_in - len(out),
                                   "segments_hist": dict(segs), "languages": dict(langs)}
        if write:
            dst = OUT + f"{name}.jsonl"
            data = b"".join(out)
            digest = hashlib.sha256(data).hexdigest()
            if bf.exists(dst):
                old = hashlib.sha256(bf.read_bytes(dst)).hexdigest()
                if old != digest:
                    raise SystemExit(f"{dst} exists with different content ({old} != {digest}); not overwriting")
                print(f"  {name}: existing file identical, kept", flush=True)
            else:
                bf.write_bytes(dst, data)
            report["sources"][name].update(out=dst, sha256=hashlib.sha256(data).hexdigest())
        print(name, report["sources"][name]["rows_in"], "->", len(out), dict(segs), dict(langs), flush=True)
    for name, path in OTHER.items():
        segs = collections.Counter(); langs = collections.Counter(); src = collections.Counter(); n = 0
        for _, r in rows(path):
            n += 1; segs[nseg(r)] += 1; langs[r.get("language")] += 1; src[r.get("source_corpus") or r.get("source_split")] += 1
        report["sources"][name] = {"path": path, "rows_in": n, "rows_kept": n, "unchanged": True,
                                   "segments_hist": dict(segs), "languages": dict(langs), "corpus": dict(src)}
        print(name, n, dict(segs), dict(langs), dict(src), flush=True)
    js = json.dumps(report, indent=1, ensure_ascii=False)
    open("/tmp/opdmix/build/build_report.json", "w").write(js)
    if write:
        bf.write_bytes(OUT + "build_report.json", js.encode())
        for name, info in report["sources"].items():
            if "out" in info:  # read back: rows and hash of what is stored
                stored = bf.read_bytes(info["out"])
                rows_stored = sum(1 for l in stored.split(b"\n") if l.strip())
                ok = rows_stored == info["rows_kept"] and hashlib.sha256(stored).hexdigest() == info["sha256"]
                print(f"VERIFY {name} rows={rows_stored} sha256={info['sha256']} ok={ok}", flush=True)

if __name__ == "__main__":
    main(write="--write" in sys.argv)
