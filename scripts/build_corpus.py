#!/usr/bin/env python3
"""Extract publisher tar.gz and build disk-backed random access by Lucene docid."""
import argparse
import array
import json
import os
import tarfile
from pathlib import Path

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    out=args.output
    offsets=out.with_suffix(out.suffix+'.offsets.u64')
    if out.exists() and offsets.exists():
        print('corpus already built',out,flush=True)
        return
    out.parent.mkdir(parents=True,exist_ok=True)
    part=out.with_suffix(out.suffix+'.part')
    offpart=offsets.with_suffix(offsets.suffix+'.part')
    n=0
    pos=0
    buf=array.array('Q')
    with tarfile.open(args.archive,'r:gz') as arc, open(part,'wb') as dst, open(offpart,'wb') as oi:
        member=arc.next()
        if member is None or not member.name.endswith('.jsonl'):
            raise RuntimeError('unexpected archive member')
        stream=arc.extractfile(member)
        assert stream is not None
        for line in stream:
            buf.append(pos)
            dst.write(line)
            pos+=len(line)
            n+=1
            if len(buf)>=131072:
                buf.tofile(oi)
                buf=array.array('Q')
            if n%2000000==0:
                print('lines',n,'bytes',pos,flush=True)
        if buf:
            buf.tofile(oi)
        dst.flush();os.fsync(dst.fileno())
        oi.flush();os.fsync(oi.fileno())
    if pos!=member.size or n!=21015324:
        raise RuntimeError(f'corpus mismatch: {n=} {pos=} expected_size={member.size}')
    with open(part,'rb') as f:
        first=json.loads(f.readline())
    if int(first['id'])!=0:
        raise RuntimeError(f'first id mismatch: {first["id"]}')
    os.replace(part,out)
    os.replace(offpart,offsets)
    print('complete',n,pos,out,offsets,flush=True)
if __name__=='__main__':
    main()
