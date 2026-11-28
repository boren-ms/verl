"""Seeded random Fisher 2/3 merges matched to audited contiguous23 manifests.

Permute clip identities globally within equal-use-count buckets. This preserves
exact per-clip exposure, total audio hours, window counts and pair/triple quotas.
Audio and reference text always move together; no audio is synthesized.
"""
import argparse
import gzip
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path


def read_rows(paths):
    for path in paths:
        with gzip.open(path, 'rt') as stream:
            for line in stream:
                yield json.loads(line)


def prepare(source, baseline, output, seed):
    paths = sorted(baseline.glob('part-*.jsonl.gz'))
    clips = {x['id']: x for x in read_rows(sorted(source.glob('part-*.jsonl.gz')))}
    uses = Counter(i for x in read_rows(paths) for i in x['source_ids'])
    buckets = defaultdict(list)
    for clip_id in sorted(uses):
        assert clip_id in clips
        buckets[uses[clip_id]].append(clip_id)
    rng = random.Random(seed)
    mapping = {}
    for frequency in sorted(buckets):
        original = buckets[frequency]
        shuffled = original.copy()
        rng.shuffle(shuffled)
        mapping.update(zip(original, shuffled, strict=True))
    output.mkdir(parents=True, exist_ok=False)
    counts, actual_uses = Counter(), Counter()
    hours, baseline_hours, mixed = 0., 0., 0
    shards = []
    for path in paths:
        dst = output / path.name
        digest = hashlib.sha256()
        n = 0
        with dst.open('wb') as raw, gzip.GzipFile(filename='', fileobj=raw, mode='wb', mtime=0) as stream:
            for row in read_rows([path]):
                baseline_hours += row['audio_length'] / 3600
                members = [clips[mapping[i]] for i in row['source_ids']]
                ids = [x['id'] for x in members]
                assert len(set(ids)) == len(ids) and len(ids) in (2, 3)
                texts = [x['text'] for x in members]
                duration = round(math.fsum(x['duration_s'] for x in members), 6)
                identity = hashlib.sha256(json.dumps([seed, ids]).encode()).hexdigest()[:24]
                row.update(id='randommerge23:'+identity, recording_id='randommerge23:'+identity,
                           merge_parent_audio_path='randommerge23:'+identity,
                           audio_path=[x['audio_path'] for x in members], text=' '.join(texts),
                           segment_reference_texts=texts, audio_length=duration, duration_s=duration,
                           source_ids=ids, source_audio_lengths=[x['duration_s'] for x in members],
                           source_start_seconds=[x['source_start_s'] for x in members],
                           source_end_seconds=[x['source_end_s'] for x in members],
                           source_recording_ids=[x['recording_id'] for x in members],
                           merge_method='randommerge23_equal_exposure', source_order_by='seeded_random', merge_seed=seed)
                b=(json.dumps(row,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n').encode()
                stream.write(b);digest.update(b);n+=1;counts[len(ids)]+=1;actual_uses.update(ids)
                hours+=duration/3600;mixed+=len({x['recording_id'] for x in members})>1
        shards.append({'shard':path.name,'output_rows':n,'uncompressed_sha256':digest.hexdigest(),
                       'compressed_sha256':hashlib.sha256(dst.read_bytes()).hexdigest()})
        print(path.name,n,flush=True)
    assert actual_uses==uses and sum(counts.values())==266458
    assert counts==Counter({2:141843,3:124615}) and abs(hours-baseline_hours)<1e-5
    summary={'method':'randommerge23_equal_exposure','seed':seed,'output_rows':sum(counts.values()),
             'merge_count_distribution':dict(counts),'unique_source_clips':len(uses),
             'per_clip_exposure_matches_baseline':True,'output_audio_hours':hours,
             'baseline_audio_hours':baseline_hours,'cross_recording_rows':mixed,
             'baseline_dir':str(baseline),'source_dir':str(source),'shards':shards}
    (output/'preparation.json').write_text(json.dumps(summary,indent=2))
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--seed',type=int,default=42)
    a=p.parse_args();print(json.dumps(prepare(a.source,a.baseline,a.output,a.seed)))
