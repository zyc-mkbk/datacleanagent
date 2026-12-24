"""Inspect or restore only the large per-round CSVs from a verified historical experiment.

No access to the application, API configuration or original experiment is needed.
"""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tarfile
import tempfile


def require(ok, why):
    if not ok:
        raise ValueError(why)


def regular(path):
    require(path.is_file() and path.resolve() == path, '文件不存在或路径包含链接')
    return path


def select(receipt, number=None):
    rc = regular(Path(receipt).absolute())
    key = rc.parent.name
    require(rc.name == 'receipt.json' and rc.parents[1].name == 'historical-retention'
            and (key == 'n18-4p7.r2' or re.fullmatch(r'(i48|n18|k29|icu5000)-(1p6|4p7)\.r1', key)),
            '不属于本批九次历史归档')
    r = json.loads(rc.read_bytes())
    plan = json.loads(regular(rc.with_name('plan.json')).read_bytes())
    folder = rc.parents[2]/'archives'
    index = regular(folder/(key + '.manifest.json')).read_bytes()
    bundle = regular(folder/(key + '.tar.gz'))
    require(r['verified'] is True and r['manifest_sha256'] == plan['manifest_sha256']
            == hashlib.sha256(index).hexdigest(), '回执或清单不符')
    m = json.loads(index)
    require(r['key'] == plan['key'] == m['key'] == key and m['name'] == bundle.name
            and r['archive_sha256'] == plan['archive_sha256'] == m['sha256']
            and bundle.stat().st_size == m['compressed_bytes'] == r['archive_bytes'], '压缩包与回执不符')
    expected = {n for n, e in m['entries'].items() if e['kind'] == 'file'
                and n.startswith('run/val/host/rounds/') and n.endswith('.csv') and e['size'] >= (1 << 20)}
    items = plan['files']
    require(expected == set(items) and len(items) == r['retired_csv_count']
            and sum(x['size'] for x in items.values()) == r['retired_bytes'], '轮次文件记录不完整')
    selected = {}
    for name, item in items.items():
        path = PurePosixPath(name)
        match = re.fullmatch(r'run/val/host/rounds/round_([0-9]{4})/.+\.csv', name)
        require(match and str(path) == name and '..' not in path.parts
                and all(m['entries'][name][k] == item[k] for k in ('size', 'sha256')), '归档内路径或摘要不匹配')
        if number is None or int(match[1]) == number:
            selected[name] = item
    require(selected, '该轮无移走的 CSV 或轮次不存在')
    return bundle, r['archive_sha256'], selected


def transfer(bundle, checksum, items, scratch):
    # File names are read from the verified selection. No general extract/extractall.
    found = set()
    with bundle.open('rb') as raw:
        require(hashlib.file_digest(raw, 'sha256').hexdigest() == checksum, '压缩包摘要不匹配')
        raw.seek(0)
        with gzip.GzipFile(fileobj=raw) as stream:
            with tarfile.open(fileobj=stream, mode='r|', bufsize=1 << 20) as tar:
                for member in tar:
                    name = member.name
                    if name not in items:
                        continue
                    e = items[name]
                    require(name not in found and member.isreg() and not member.issparse()
                            and member.size == e['size'], '重复项或文件类型、长度错误')
                    found.add(name)
                    dest = None
                    if scratch is not None:
                        dest = scratch/name
                        dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                    h = hashlib.sha256()
                    with tar.extractfile(member) as src:
                        out = dest.open('xb') if dest else None
                        try:
                            while buf := src.read(1 << 20):
                                h.update(buf)
                                if out:
                                    out.write(buf)
                        finally:
                            if out:
                                out.close()
                    require(e['sha256'] == h.hexdigest(), '解压后文件摘要不匹配')
                    if dest:
                        dest.chmod(0o600)
                        with dest.open('rb') as f:
                            require(hashlib.file_digest(f, 'sha256').hexdigest() == e['sha256'], '写入后复核失败')
            while stream.read(1 << 20):
                pass
    require(found == set(items), '压缩包缺少所选轮次文件')


def read_rounds(receipt, number=None, *, output=None, verify=False):
    bundle, checksum, items = select(receipt, number)
    size = sum(x['size'] for x in items.values())
    if output is not None:
        dest = Path(output).absolute()
        require(dest.parent.resolve(strict=True) == dest.parent and not os.path.lexists(dest),
                '还原目录须为已有父目录下的新名称')
        require(shutil.disk_usage(dest.parent).free > size + (1 << 30), '空间不足')
        with tempfile.TemporaryDirectory(dir=dest.parent, prefix='.restore-rounds-') as tmp:
            scratch = Path(tmp)
            transfer(bundle, checksum, items, scratch)
            dest.mkdir(mode=0o700, exist_ok=False)
            (scratch/'run').rename(dest/'run')
    elif verify:
        transfer(bundle, checksum, items, None)
    return len(items), size


if __name__ == '__main__':
    os.umask(0o077)
    cli = argparse.ArgumentParser(description='默认只核对回执与清单并显示文件数、体积。')
    cli.add_argument('receipt', type=Path)
    cli.add_argument('--round', type=int, help='只选一个轮次，省略时涵盖该次实验全部已移走 CSV')
    action = cli.add_mutually_exclusive_group()
    action.add_argument('--verify', action='store_true', help='核验整包摘要与所选 CSV，不写入')
    action.add_argument('--output', type=Path, help='校验后写入全新私有目录')
    args = cli.parse_args()
    count, size = read_rounds(args.receipt, args.round, output=args.output, verify=args.verify)
    print(args.receipt.parent.name, count, '个 CSV，%.3f GiB' % (size / 2**30),
          '已还原' if args.output else ('校验通过，未写出' if args.verify else '仅预览清单'))
