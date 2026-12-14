#!/usr/bin/env python3
"""Single-GPU greedy evaluation; no actor/reference/optimizer initialization."""
import argparse,collections,json,os,time
from pathlib import Path
import numpy as np,torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
from verl import DataProto
from verl.utils.dataset.rl_dataset import RLHFDataset,collate_fn
from verl.trainer.main_ppo import RewardManager
from search_r1.llm_agent.generation import GenerationConfig,LLMGenerationManager
ROOT=Path(os.environ.get("WORK_ROOT", str(Path(__file__).resolve().parents[2])))
B=Path(os.environ.get("SEARCH_ROOT", str(Path(__file__).resolve().parents[1])))
def integer_prompt_tokens(input_ids, attention_mask):
    """Reject floating token IDs before vLLM's integer-array boundary."""
    assert input_ids.dtype == torch.long, 'vLLM prompt token IDs must be torch.long'
    return input_ids[attention_mask.bool()].tolist()

def dataset(tokenizer,max_prompt):
    fixed=json.loads((B/'configs/evaluation_ids.json').read_text())['common_ids_in_dataset_order']
    d=RLHFDataset(str(ROOT/'shared/datasets/search_r1/nq_search/test_500.parquet'),
        tokenizer,max_prompt_length=max_prompt,filter_prompts=True,
        cache_dir=str(ROOT/'shared/cache/search_r1/deterministic_dataset'),truncation='error')
    ids=[d[i]['extra_info']['source_id'] for i in range(len(d))]
    selected=[i for i,sid in enumerate(ids) if sid in set(fixed)]
    from torch.utils.data import Subset
    result=Subset(d,selected)
    actual=[ids[i] for i in selected]
    assert actual==fixed,(len(actual),len(fixed))
    return result,fixed
class GreedyRollout:
    def __init__(self,model,tokenizer,max_model_len,memory):
        from vllm import LLM,SamplingParams
        from route_a_vllm_cache import fixed_single_gpu_kv
        with fixed_single_gpu_kv(2*1024**3):
            self.engine=LLM(model=str(model),tokenizer=str(tokenizer),
                dtype='bfloat16',tensor_parallel_size=1,seed=42,
                gpu_memory_utilization=memory,max_model_len=max_model_len,
                max_num_seqs=32,max_num_batched_tokens=max(4096,max_model_len),
                enforce_eager=True,disable_log_stats=True,swap_space=2,
                enable_prefix_caching=False)
        self.cache_report=self.engine.llm_engine.model_executor._route_a_cache_report
        self.params=SamplingParams(temperature=0,top_p=1,top_k=-1,min_p=0,
            n=1,best_of=1,max_tokens=500,seed=42,detokenize=False)
        self.pad=self.engine.get_tokenizer().pad_token_id
        self.invocations=0
        __import__('route_a1_gpu').trace('greedy_after_init')
    def generate_sequences(self,b):
        assert b.meta_info.get('do_sample') is False,'non-greedy evaluation request'
        assert self.params.temperature==0 and self.params.n==1
        prompts=[{'prompt_token_ids':integer_prompt_tokens(ids,mask)} for ids,mask in zip(b.batch['input_ids'],b.batch['attention_mask'])]
        generated=self.engine.generate(prompts,self.params,use_tqdm=False)
        ids=[x.outputs[0].token_ids for x in generated]
        width=max(1,max(len(x) for x in ids))
        tensor=torch.full((len(ids),width),self.pad,dtype=torch.long)
        for i,x in enumerate(ids):tensor[i,:len(x)]=torch.tensor(x,dtype=torch.long)
        self.invocations+=1
        __import__('route_a1_gpu').trace('greedy_after_generation')
        return DataProto.from_dict({'responses':tensor},meta_info={'do_sample':False,'temperature':0,'validate':True})
def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',type=Path);p.add_argument('--budget',type=int,choices=[0,1,2,4],default=2)
    p.add_argument('--step',type=int,default=1005);p.add_argument('--phase',choices=['e3','a1','phase_i_baseline','phase_i_cost'],default='a1')
    p.add_argument('--preflight',action='store_true');p.add_argument('--tag',default='local')
    p.add_argument('--obs',type=int,choices=[256,512],default=None)
    args=p.parse_args()
    from route_a1_common import OUT,read
    max_prompt,start,obs=(4096,2048,args.obs or read(OUT/'chosen_smoke.json').get('obs',512)) if args.phase=='a1' else (2048,512,256)
    model_name='Qwen2.5-3B' if args.phase=='a1' else 'Qwen2.5-1.5B-Instruct' if args.phase.startswith('phase_i_') else 'Qwen2.5-1.5B'
    model_tokenizer=ROOT/'shared/models'/model_name
    tok=AutoTokenizer.from_pretrained(model_tokenizer,local_files_only=True)
    data,fixed=dataset(tok,max_prompt)
    if args.preflight:
        print(json.dumps({'status':'passed','rows':len(data),'ids_match_historical_order':True,'max_prompt':max_prompt,'tokenizer':str(model_tokenizer)}));return
    if not args.checkpoint or not (args.checkpoint/'config.json').is_file():p.error('completed HF checkpoint required')
    run=f'search_{args.phase}_deterministic_step{args.step}_budget{args.budget}_{args.tag}'
    from route_a_resource_gate import require_idle_current_gpus
    chosen=[int(x) for x in os.environ.get('CUDA_VISIBLE_DEVICES','').split(',') if x]
    assert len(chosen)==1 and chosen[0]>=0, 'Set one current logical GPU index in CUDA_VISIBLE_DEVICES'
    require_idle_current_gpus(chosen,consecutive=5)
    out=B/'results/route_a1_deterministic'/args.phase/run
    if out.exists():raise RuntimeError(f'refusing overwrite {out}')
    out.mkdir(parents=True);trajectory=out/'trajectories.jsonl'
    weights=[*args.checkpoint.glob('*.safetensors'),args.checkpoint/'config.json']
    before={str(x):(x.stat().st_size,x.stat().st_mtime_ns) for x in weights}
    manifest={'run':run,'status':'running','checkpoint':str(args.checkpoint),'budget':args.budget,'seed':42,
        'generation':{'do_sample':False,'temperature':0,'top_p':1,'top_k':-1,'n':1,'best_of':1,'max_tokens':500},
        'same_480_source_ids':fixed,'batch_size':32,'gpu':os.getenv('CUDA_VISIBLE_DEVICES'),
        'policy_note':'Budget 0 executes the same final generation/parser path, with no retriever calls; prompt format is identical.',
        'source':str(B/'vendor/Search-R1-route-a1'),'max_prompt_length':max_prompt,'max_start_length':start,'max_obs_length':obs,'weight_file_snapshot_before':before}
    def save(): (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    save();started=time.monotonic()
    try:
        actor=GreedyRollout(args.checkpoint,model_tokenizer,max_prompt+500,.60)
        manifest['vllm_cache_allocation']=actor.cache_report;save()
        cfg=GenerationConfig(max_turns=args.budget,max_start_length=start,max_prompt_length=max_prompt,
            max_response_length=500,max_obs_length=obs,num_gpus=1,
            search_url='http://127.0.0.1:8001/retrieve' if args.phase=='a1' else 'http://127.0.0.1:8000/retrieve',topk=3)
        manager=LLMGenerationManager(tok,actor,cfg,is_validation=True)
        from record_eval_retrieval import RetrievalAudit
        retrieval_audit=RetrievalAudit(manager,tok,obs,out/'retrieval_events.jsonl')
        reward=RewardManager(tok,0,search_cost_lambda=0,trajectory_file=trajectory)
        for i,d in enumerate(DataLoader(data,batch_size=32,shuffle=False,collate_fn=collate_fn)):
            batch=DataProto.from_single_dict(d);retrieval_audit.set_batch(batch);gen=batch.pop(batch_keys=['input_ids','attention_mask','position_ids'])
            gen.meta_info={'eos_token_id':tok.eos_token_id,'pad_token_id':tok.pad_token_id,'do_sample':False,'validate':True,'recompute_log_prob':False}
            result=manager.run_llm_loop(gen,gen.batch['input_ids'][:,-start:].clone())
            result.batch=result.batch.apply(lambda x:x.long())
            merged=batch.union(result);reward(merged)
            print('EVAL_PROGRESS',min((i+1)*32,480),'/480',flush=True)
        rows=[json.loads(l) for l in trajectory.open()]
        assert [r['source_id'] for r in rows]==fixed
        assert all(0<=r['search_calls']<=args.budget for r in rows)
        after={str(x):(x.stat().st_size,x.stat().st_mtime_ns) for x in weights};assert before==after,'checkpoint metadata changed'
        calls=collections.Counter(r['search_calls'] for r in rows)
        metrics={'correct_count':int(sum(r['answer_score'] for r in rows)),'answer_em':sum(r['answer_score'] for r in rows)/480,
            'avg_search_calls':sum(r['search_calls'] for r in rows)/480,'avg_turns':sum(r['turns'] for r in rows)/480,
            'zero_search_rate':calls[0]/480,'one_search_rate':calls[1]/480,
            'two_or_more_search_rate':sum(v for k,v in calls.items() if k>=2)/480,
            'search_distribution':dict(calls),'rows':480,'elapsed_seconds':time.monotonic()-started,'generation_invocations':actor.invocations}
        metrics['retrieval']=retrieval_audit.metrics(rows)
        (out/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
        manifest.update(status='done',metrics=metrics,checkpoint_metadata_unchanged=True)
        print('DETERMINISTIC_EVAL_DONE',json.dumps(metrics),flush=True)
    except BaseException as e:manifest.update(status='failed',error=f'{type(e).__name__}: {e}');raise
    finally:save()
if __name__=='__main__':main()
