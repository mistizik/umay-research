#!/usr/bin/env python3
"""Record Hub LFS hashes for the pinned FineWeb2 Parquet source files."""
import argparse, hashlib, json, os, re, urllib.request
from pathlib import Path

DATASET = 'moganai/turkishfineweb2-cleaned'
REVISION = '7c5bd76fa456f1748ceb603d8e57acf24a173339'
SHARDS = 203
TOTAL_BYTES = 70_466_784_085
API = f'https://huggingface.co/api/datasets/{DATASET}'


def get_json(url):
    request = urllib.request.Request(url, headers={'User-Agent': 'MistizikUmayResearch/0.1'})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def pin(path, fetch=get_json):
    path = Path(path)
    manifest = json.loads(path.read_text(encoding='utf-8'))
    if manifest.get('dataset') != DATASET or manifest.get('hub_revision_before') != REVISION:
        raise ValueError('manifest does not match the pinned dataset revision')
    files = manifest.get('files')
    expected_names = {f'{index:04d}.parquet' for index in range(SHARDS)}
    if (not isinstance(files, list) or len(files) != SHARDS
            or any(not isinstance(item, dict) for item in files)):
        raise ValueError('manifest file list is invalid')
    names = [item.get('filename') for item in files]
    if set(names) != expected_names or len(set(names)) != len(names):
        raise ValueError('manifest file list does not match the pinned shard set')
    if any(type(item.get('size_bytes')) is not int or item['size_bytes'] <= 0 for item in files):
        raise ValueError('manifest file sizes are invalid')
    if sum(item['size_bytes'] for item in files) != TOTAL_BYTES:
        raise ValueError('manifest total bytes do not match the pinned dataset')

    refs = fetch(API + '/refs')
    convert_revision = next((ref['targetCommit'] for ref in refs.get('converts', [])
                             if ref.get('name') == 'parquet'), None)
    if not convert_revision or not re.fullmatch(r'[0-9a-f]{40}', convert_revision):
        raise ValueError('Hub does not expose a valid Parquet conversion revision')
    main_tree = fetch(f'{API}/tree/{REVISION}?recursive=true')
    convert_tree = fetch(f'{API}/tree/{convert_revision}?recursive=true')
    main_files = {item['path'].rsplit('/', 1)[-1]: item for item in main_tree
                  if item.get('path', '').startswith('data/train-') and item.get('path', '').endswith('.parquet')}
    converted_files = {item['path'].rsplit('/', 1)[-1]: item for item in convert_tree
                       if item.get('path', '').startswith('default/train/') and item.get('path', '').endswith('.parquet')}
    manifest_files = {item['filename']: item for item in files}
    if len(main_files) != SHARDS or len(converted_files) != SHARDS:
        raise ValueError('Hub tree does not contain the expected number of Parquet shards')

    for index in range(SHARDS):
        name = f'{index:04d}.parquet'
        source = main_files.get(f'train-{index:05d}-of-{SHARDS:05d}.parquet')
        converted = converted_files.get(name)
        item = manifest_files[name]
        if source is None or converted is None:
            raise ValueError(f'missing Hub source shard: {name}')
        source_hash = source.get('lfs', {}).get('oid')
        if not isinstance(source_hash, str) or not re.fullmatch(r'[0-9a-f]{64}', source_hash):
            raise ValueError(f'missing SHA-256 LFS oid for {name}')
        if (source.get('size') != item.get('size_bytes') or converted.get('size') != item.get('size_bytes')
                or converted.get('lfs', {}).get('oid') != source_hash):
            raise ValueError(f'Hub Parquet shard differs from pinned source: {name}')
        item['sha256'] = source_hash

    manifest['parquet_conversion_revision'] = convert_revision
    manifest['sha256_source'] = 'Hub LFS oid on pinned dataset revision; conversion shard hashes matched'
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    return {'dataset': DATASET, 'revision': REVISION, 'conversion_revision': convert_revision,
            'shards_with_sha256': SHARDS, 'expected_total_bytes': TOTAL_BYTES}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    args = parser.parse_args()
    print(json.dumps(pin(args.manifest), ensure_ascii=False))


if __name__ == '__main__': main()
