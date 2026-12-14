"""Shared paths and safeguards for the Route-A1 baseline."""
import json,os,time,hashlib,uuid
from pathlib import Path
ROOT=Path(os.environ.get("WORK_ROOT", str(Path(__file__).resolve().parents[2])))
B=Path(os.environ.get("SEARCH_ROOT", str(Path(__file__).resolve().parents[1])));SOURCE=B/'vendor/Search-R1-route-a1'
OUT=B/'results/route_a1_preparation';LOG=B/'logs/route_a1_preparation'
GIB=1024**3
def atomic(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.parent/(path.name+'.tmp.'+uuid.uuid4().hex)
    temp.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n');temp.replace(path)
def read(path):
    try:return json.loads(Path(path).read_text())
    except (FileNotFoundError,json.JSONDecodeError):return {}
def cgroup_paths():
    p=Path('/sys/fs/cgroup')
    return (p/'memory.current',p/'memory.max') if (p/'memory.max').exists() else (p/'memory/memory.usage_in_bytes',p/'memory/memory.limit_in_bytes')
def memory():
    cur,cap=cgroup_paths();return int(cur.read_text()),int(cap.read_text())
def sha(path):
    with Path(path).open('rb') as f:result=hashlib.file_digest(f,'sha256').hexdigest()
    return result
