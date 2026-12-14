#!/usr/bin/env python3
"""Official E5-HNSW index with CPU-only encoder and bounded corpus access."""
import json,mmap,os,struct,threading,time
from pathlib import Path
ROOT=Path(os.environ.get("WORK_ROOT", str(Path(__file__).resolve().parents[2])))
B=Path(os.environ.get("SEARCH_ROOT", str(Path(__file__).resolve().parents[1])))
OUT=B/'results/route_a_preparation'
INDEX=ROOT/'shared/datasets/search_r1/index/e5_hnsw64/e5_HNSW64.index'
CORPUS=ROOT/'shared/datasets/search_r1/corpus/wiki-18.jsonl'
MODEL=ROOT/'shared/models/e5-base-v2'
GIB=1024**3
def cgpaths():
    base=Path('/sys/fs/cgroup')
    if (base/'memory.max').exists():return base/'memory.current',base/'memory.max'
    return base/'memory/memory.usage_in_bytes',base/'memory/memory.limit_in_bytes'
CUR,LIMIT=cgpaths()
def memory():return int(CUR.read_text()),int(LIMIT.read_text())
def save(name,obj):
    p=OUT/name;t=p.with_suffix('.tmp');t.write_text(json.dumps(obj,indent=2)+'\n');t.replace(p)
class Corpus:
    def __init__(self):
        self.file=CORPUS.open('rb');self.offset_file=Path(str(CORPUS)+'.offsets.u64').open('rb')
        self.offsets=mmap.mmap(self.offset_file.fileno(),0,access=mmap.ACCESS_READ)
        self.count=len(self.offsets)//8
    def get(self,idx):
        if not 0<=idx<self.count:raise IndexError(idx)
        off=struct.unpack_from('<Q',self.offsets,idx*8)[0];self.file.seek(off)
        row=json.loads(self.file.readline())
        assert int(row['id'])==idx,(idx,row.get('id'))
        return row
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    assert os.getenv('CUDA_VISIBLE_DEVICES')=='','CPU retriever must hide all GPUs'
    for p in [INDEX.parent/'download_manifest.json',MODEL/'download_manifest.json']:
        m=json.loads(p.read_text());assert m.get('status')=='done',(str(p),m.get('status'))
    # Refuse loading if the current working set plus index and reserve cannot fit.
    with INDEX.open('rb') as f:os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED)
    current,limit=memory();estimated=INDEX.stat().st_size*1.10+3*GIB
    assert current+estimated+32*GIB<limit,{'current':current,'index_estimate':estimated,'limit':limit,'reserve':32*GIB}
    threshold=limit-32*GIB;stop=threading.Event();peak=[current]
    def watch():
        with INDEX.open('rb') as f:
            while not stop.wait(2):
                cur,_=memory();peak[0]=max(peak[0],cur)
                os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED)
                if cur>threshold:
                    save('dense_cpu_failure.json',{'reason':'cgroup reserve guard','current_bytes':cur,'threshold_bytes':threshold})
                    os._exit(75)
    threading.Thread(target=watch,daemon=True).start()
    import faiss,numpy as np,torch
    from transformers import AutoTokenizer,AutoModel
    from fastapi import FastAPI,HTTPException
    from pydantic import BaseModel
    from typing import Optional,List
    import uvicorn
    torch.set_num_threads(8);torch.set_num_interop_threads(2);faiss.omp_set_num_threads(8)
    loaded=time.monotonic();print('DENSE_INDEX_LOADING',INDEX,flush=True)
    index=faiss.read_index(str(INDEX))
    corpus=Corpus()
    assert index.d==768 and index.ntotal==corpus.count
    assert hasattr(index,'hnsw') and index.hnsw.nb_neighbors(1)==64
    assert index.metric_type==faiss.METRIC_INNER_PRODUCT
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    model=AutoModel.from_pretrained(MODEL,local_files_only=True).to('cpu').eval()
    assert all(p.device.type=='cpu' for p in model.parameters())
    ready={'status':'ready','pid':os.getpid(),'model':str(MODEL),'index':str(INDEX),
        'index_type':type(index).__name__,'dimension':index.d,'documents':index.ntotal,
        'hnsw_upper_layer_neighbors':index.hnsw.nb_neighbors(1),
        'hnsw_base_layer_neighbors':index.hnsw.nb_neighbors(0),'ef_search':index.hnsw.efSearch,
        'metric':'inner_product','encoder_device':'cpu','encoder_dtype':'float32',
        'query_prefix':'query: ','pooling':'attention-mask mean, L2 normalized','query_max_length':256,
        'torch_threads':8,'faiss_threads':8,'load_seconds':time.monotonic()-loaded,
        'cgroup_limit_bytes':limit,'reserve_bytes':32*GIB,'peak_cgroup_bytes_during_load':peak[0],
        'endpoint':'http://127.0.0.1:8001/retrieve'}
    save('dense_cpu_ready.json',ready);print('DENSE_CPU_READY',json.dumps(ready),flush=True)
    lock=threading.Lock();app=FastAPI()
    class Request(BaseModel):
        queries:List[str]
        topk:Optional[int]=3
        return_scores:bool=True
    @app.get('/health')
    def health():return ready
    @app.post('/retrieve')
    def retrieve(req:Request):
        k=req.topk or 3
        if not 1<=k<=10 or len(req.queries)>512:raise HTTPException(400,'topk must be 1..10; at most 512 queries')
        result=[];started=time.monotonic()
        with lock,torch.inference_mode():
            for start in range(0,len(req.queries),16):
                batch=tok(['query: '+q for q in req.queries[start:start+16]],padding=True,truncation=True,max_length=256,return_tensors='pt')
                hidden=model(**batch).last_hidden_state;mask=batch['attention_mask'].unsqueeze(-1)
                emb=(hidden*mask).sum(1)/mask.sum(1).clamp(min=1)
                emb=torch.nn.functional.normalize(emb,p=2,dim=1).float().numpy()
                scores,indices=index.search(emb,k)
                for ss,ii in zip(scores,indices):
                    docs=[corpus.get(int(i)) for i in ii if i>=0]
                    result.append([{'document':d,'score':float(s)} for d,s in zip(docs,ss)] if req.return_scores else docs)
        return {'result':result,'elapsed_seconds':time.monotonic()-started,'encoder_device':'cpu'}
    uvicorn.run(app,host='127.0.0.1',port=8001,log_level='warning')
if __name__=='__main__':main()
