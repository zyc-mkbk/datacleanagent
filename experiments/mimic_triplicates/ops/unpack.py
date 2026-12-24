"""Read or restore a complete archive. No key, model or running server needed."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import tempfile

def require(ok,message):
    if not ok:
        raise ValueError(message)

def restore(index,output=None):
    index=Path(index).absolute()
    require(index.resolve()==index and index.is_file(),'无效的校验清单')
    data=json.loads(index.read_bytes())
    name=data['name']
    require(Path(name).name==name and name==data['key']+'.tar.gz' and
            index.name==data['key']+'.manifest.json','文件名与清单不符')
    archive=index.parent/name
    require(archive.is_file() and archive.resolve()==archive,'找不到对应归档')
    with archive.open('rb') as f:
        require(hashlib.file_digest(f,'sha256').hexdigest()==data['sha256'],'归档校验失败')
    checks=data['entries']
    seen=set()
    if output:
        output=Path(output).absolute()
        require(output.parent.resolve(strict=True)==output.parent and not os.path.lexists(output),
                '请指定已存在的父目录和一个未使用的还原目录名')
        require(shutil.disk_usage(output.parent).free>data['original_bytes']+2**30,'剩余空间不足')
    with tempfile.TemporaryDirectory(dir=output.parent if output else None,prefix='.restore-') as tmp:
        work=Path(tmp)/'data'
        work.mkdir(mode=0o700)
        with gzip.open(archive,'rb') as stream:
            with tarfile.open(fileobj=stream,mode='r|',bufsize=2**20) as tar:
                for member in tar:
                    n=member.name
                    p=PurePosixPath(n)
                    require(not p.is_absolute() and str(p)==n and p.parts and '..' not in p.parts
                            and n in checks and n not in seen,'归档内有异常路径')
                    seen.add(n)
                    entry=checks[n]
                    dest=work/p
                    if member.isdir():
                        require(entry['kind']=='dir','目录与清单不符')
                        if output:
                            dest.mkdir(mode=0o700,parents=True,exist_ok=True)
                        continue
                    require(entry['kind']=='file' and member.isreg() and not member.issparse()
                            and member.size==entry['size'],'不支持的成员类型或文件长度')
                    h=hashlib.sha256()
                    if output:
                        dest.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
                    with tar.extractfile(member) as f:
                        out=dest.open('xb') if output else None
                        try:
                            while buf:=f.read(2**20):
                                h.update(buf)
                                if out:
                                    out.write(buf)
                        finally:
                            if out:
                                out.close()
                    require(h.hexdigest()==entry['sha256'],'文件内容与清单不符')
                    if output:
                        dest.chmod(0o600 | (member.mode & 0o100))
            while stream.read(2**20):
                pass
        require(seen==set(checks),'归档缺项')
        if output:
            require(not os.path.lexists(output),'还原位置已被占用')
            # mkdir(exist_ok=False) avoids replacing even an empty destination.
            output.mkdir(mode=0o700)
            for f in list(work.iterdir()):
                f.rename(output/f.name)
    return data['key'],data['files']

if __name__=='__main__':
    os.umask(0o077)
    parser=argparse.ArgumentParser(description='核验整包和逐文件 SHA-256，按需还原到全新目录。')
    parser.add_argument('manifest',type=Path)
    parser.add_argument('--output',type=Path,help='指定后才还原，目录必须不存在')
    args=parser.parse_args()
    key,count=restore(args.manifest,args.output)
    print(key,f'{count} 个文件校验通过',args.output or '未写出实验数据')

