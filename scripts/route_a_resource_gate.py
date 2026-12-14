#!/usr/bin/env python3
"""Check the current instance's assigned vGPU quota through platform-wrapped NVML."""
import ctypes as C,hashlib,json,os,time,subprocess,sys
from pathlib import Path
ROOT=Path(os.environ.get("WORK_ROOT", str(Path(__file__).resolve().parents[2])))
B=Path(os.environ.get("SEARCH_ROOT", str(Path(__file__).resolve().parents[1])))
def instance_id():
    cache=os.environ.get('CUDA_DEVICE_MEMORY_SHARED_CACHE')
    if not cache:raise RuntimeError('Platform vGPU instance cache identity missing')
    return hashlib.sha256(cache.encode()).hexdigest()[:16]
class Mem(C.Structure):
    _fields_=[('total',C.c_ulonglong),('free',C.c_ulonglong),('used',C.c_ulonglong)]
class Proc(C.Structure):
    _fields_=[('pid',C.c_uint),('usedGpuMemory',C.c_ulonglong),('gpuInstanceId',C.c_uint),('computeInstanceId',C.c_uint)]
class Probe:
    def __init__(self,strict_platform=True):
        self.instance=instance_id() if strict_platform or os.environ.get('CUDA_DEVICE_MEMORY_SHARED_CACHE') else hashlib.sha256(os.uname().nodename.encode()).hexdigest()[:16]
        self.lib=C.CDLL('libnvidia-ml.so.1')
        def fn(name,*args):
            function=getattr(self.lib,name);function.argtypes=list(args);function.restype=C.c_int
            return function
        self.init=fn('nvmlInit_v2')
        if self.init()!=0:raise RuntimeError('Platform NVML initialization failed')
        self.get=fn('nvmlDeviceGetHandleByIndex_v2',C.c_uint,C.POINTER(C.c_void_p))
        self.mem=fn('nvmlDeviceGetMemoryInfo',C.c_void_p,C.POINTER(Mem))
        self.uuid=fn('nvmlDeviceGetUUID',C.c_void_p,C.c_void_p,C.c_uint)
        self.proc=fn('nvmlDeviceGetComputeRunningProcesses_v3',C.c_void_p,C.POINTER(C.c_uint),C.POINTER(Proc))
class CurrentProbe(Probe):
    """Current assigned devices only; no historical eight-GPU UUID assumptions."""
    def __init__(self):
        super().__init__(strict_platform=False)
    def snapshot(self,ids):
        assert ids and len(ids)==len(set(ids)) and all(i>=0 for i in ids),ids
        result=[]
        for index in ids:
            handle=C.c_void_p()
            rc=self.get(index,C.byref(handle))
            if rc:raise RuntimeError(f'Current GPU index{index} not available (NVML code{rc})')
            mem=Mem();assert self.mem(handle,C.byref(mem))==0
            uuid=C.create_string_buffer(100);assert self.uuid(handle,uuid,100)==0
            count=C.c_uint(512);processes=(Proc*512)()
            assert self.proc(handle,C.byref(count),processes)==0
            visible=[{'pid':int(p.pid),'used_bytes':int(p.usedGpuMemory)} for p in processes[:count.value]]
            result.append(dict(index=index,uuid=uuid.value.decode(),quota_total_bytes=mem.total,
                quota_used_bytes=mem.used,quota_free_bytes=mem.free,visible_compute_processes=visible,
                idle=(mem.used<=64*1024**2 and not visible)))
        return {'timestamp_unix':time.time(),'instance_id':self.instance,'hostname':os.uname().nodename,
            'telemetry':'Current NVML with inherited platform preload; assigned quota when platform-wrapped.',
            'historical_training_gpu_map_reused':False,'gpus':result}
def require_idle_current_gpus(ids,consecutive=5):
    """Fresh read-only NVML child avoids torch/vLLM dlsym side effects."""
    assert ids and all(i>=0 for i in ids)
    env=os.environ.copy();env.pop('CUDA_VISIBLE_DEVICES',None)
    for n in range(consecutive):
        report=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--current','--ids',','.join(map(str,ids))],
            env=env,capture_output=True,text=True,check=True,timeout=30)
        snapshot=json.loads(report.stdout)
        assert {g['index'] for g in snapshot['gpus']}==set(ids)
        bad=[]
        for g in snapshot['gpus']:
            if g['idle']:continue
            own_context_only=(g['visible_compute_processes']
                and all(p['pid']==os.getpid() for p in g['visible_compute_processes'])
                and g['quota_used_bytes']<=512*1024**2)
            if not own_context_only:bad.append(g)
        if bad:raise RuntimeError('Current selected GPUs not idle: '+json.dumps(bad))
        if n+1<consecutive:time.sleep(2)
    return snapshot
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--current',action='store_true');parser.add_argument('--ids',default='0')
    args=parser.parse_args()
    print(json.dumps(CurrentProbe().snapshot([int(i) for i in args.ids.split(",")]), indent=2))
