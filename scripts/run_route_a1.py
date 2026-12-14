#!/usr/bin/env python3
"""Prepare or launch the 3B E5 baseline on a dedicated Linux node."""
import argparse,json,os,re,subprocess,sys,threading,time,urllib.request
from datetime import datetime,timezone
from pathlib import Path

from route_a1_resource_monitor import monitor
from route_a1_common import ROOT,B,SOURCE,OUT,LOG,GIB,atomic,read
def now():return datetime.now(timezone.utc).isoformat()
def base_configuration(batch,mode,micro,memory,tp,run):
    steps=2 if mode=='smoke' else 1006
    assert batch in [8,16,32,64] and (batch*5)%8==0
    assert (batch*5//8)%micro==0
    r=ROOT/'shared/datasets/search_r1/nq_search';mini=batch*5
    return [
        f'data.train_files={r/"train.parquet"}',f'data.val_files={r/"test_500.parquet"}',
        'data.train_data_num=null','data.val_data_num=null',
        f'data.train_batch_size={batch}','data.val_batch_size=32',
        'data.max_prompt_length=4096','data.max_start_length=2048',
        'data.max_obs_length=500','data.max_response_length=500','data.shuffle_train_dataloader=True',
        'algorithm.adv_estimator=grpo','algorithm.no_think_rl=false',
        f'actor_rollout_ref.model.path={ROOT/"shared/models/Qwen2.5-3B"}',
        'actor_rollout_ref.model.enable_gradient_checkpointing=true','actor_rollout_ref.model.use_remove_padding=true',
        'actor_rollout_ref.actor.optim.lr=1e-6','actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.285',
        'actor_rollout_ref.actor.use_kl_loss=true','actor_rollout_ref.actor.kl_loss_coef=0.001',
        'actor_rollout_ref.actor.kl_loss_type=low_var_kl','actor_rollout_ref.actor.state_masking=true',
        f'actor_rollout_ref.actor.ppo_mini_batch_size={mini}',
        f'actor_rollout_ref.actor.ppo_micro_batch_size={micro*8}',
        'actor_rollout_ref.actor.ppo_epochs=1',
        'actor_rollout_ref.actor.fsdp_config.param_offload=true',
        'actor_rollout_ref.actor.fsdp_config.grad_offload=true',
        'actor_rollout_ref.actor.fsdp_config.optimizer_offload=true',
        'actor_rollout_ref.ref.fsdp_config.param_offload=true',
        f'actor_rollout_ref.ref.log_prob_micro_batch_size={micro*8}',
        f'actor_rollout_ref.rollout.log_prob_micro_batch_size={micro*8}',
        f'actor_rollout_ref.rollout.tensor_model_parallel_size={tp}',
        'actor_rollout_ref.rollout.name=vllm',
        f'actor_rollout_ref.rollout.gpu_memory_utilization={memory}',
        'actor_rollout_ref.rollout.max_num_batched_tokens=8192','actor_rollout_ref.rollout.max_num_seqs=128',
        'actor_rollout_ref.rollout.n_agent=5','actor_rollout_ref.rollout.n=1','actor_rollout_ref.rollout.temperature=1',
        "trainer.logger=['console','wandb']",'+trainer.val_only=false',
        f'+trainer.val_before_train={str(mode=="formal").lower()}',
        f'+trainer.val_after_train={str(mode=="formal").lower()}',
        'trainer.default_hdfs_dir=null','trainer.n_gpus_per_node=8','trainer.nnodes=1',
        f'trainer.save_freq={1 if mode=="smoke" else 335}',
        f'trainer.test_freq={-1 if mode=="smoke" else 335}',
        'trainer.project_name=search_r1_e4_3b_official_closer','+trainer.seed=42',
        f'trainer.experiment_name={run}','trainer.total_epochs=15',f'trainer.total_training_steps={steps}',
        f'trainer.default_local_dir={B/"checkpoints"/run}',
        f'+trainer.trajectory_dir={B/"logs"/run}',
        'max_turns=2','do_search=true','retriever.url=http://127.0.0.1:8001/retrieve',
        'retriever.topk=3','+reward_model.search_cost_lambda=0.0',
        f'hydra.run.dir={B/"logs"/run/"hydra_run"}']
def configuration(batch,mode,micro,memory,tp,obs,run,smoke_updates=1):
    cfg=base_configuration(batch,'formal' if mode=='plan' else mode,micro,memory,tp,run)
    replacements={'data.max_obs_length':str(obs),'trainer.project_name':'search_route_a1_official_closer',
        'data.train_data_num':str(batch) if mode=='smoke' else 'null'}
    if mode=='smoke':replacements['trainer.total_training_steps']=str(smoke_updates+1)
    cfg=[f'{x.split("=",1)[0]}={replacements[x.split("=",1)[0]]}' if x.split('=',1)[0] in replacements else x for x in cfg]
    cfg+=['+actor_rollout_ref.rollout.engine_seed=42']
    return cfg
def run_name(mode,batch,obs,tag):return f'search_route_a1_3b_dense_official_closer_{mode}_b{batch}_obs{obs}_{tag}'
def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['plan','smoke','formal'])
    p.add_argument('--batch',type=int,choices=[8,16,32,64],default=32)
    p.add_argument('--obs',type=int,choices=[256,512],default=512)
    p.add_argument('--micro-per-gpu',type=int,default=1);p.add_argument('--memory',type=float,default=.60)
    p.add_argument('--tp',type=int,choices=[1,2],default=1);p.add_argument('--kv-cap-gib',type=float,default=0)
    p.add_argument('--updates',type=int,choices=[1,2],default=1,help='Actual optimizer updates for a smoke; formal remains 1005')
    p.add_argument('--tag',default='local');a=p.parse_args()
    run=run_name(a.mode,a.batch,a.obs,a.tag)
    command=[sys.executable,'-m','verl.trainer.main_ppo',*configuration(a.batch,a.mode,a.micro_per_gpu,a.memory,a.tp,a.obs,run,a.updates)]
    if a.mode=='plan':
        print(json.dumps({'run':run,'source':str(SOURCE),'command':command,'rank_mini_batch':a.batch*5//8,
            'rank_micro_batch':a.micro_per_gpu,'actual_optimizer_steps_per_update':1,'kv_cap_gib':a.kv_cap_gib},indent=2));return
    from route_a_resource_gate import require_idle_current_gpus
    require_idle_current_gpus(list(range(8)),consecutive=5)
    model=ROOT/'shared/models/Qwen2.5-3B'
    verified=read(model/'download_manifest.json')
    if verified.get('status')!='done' or verified.get('model_type')!='base' or not verified.get('files'):
        raise ValueError('Missing or incomplete model download_manifest.json')
    from route_a1_common import sha
    for name, asset in verified['files'].items():
        if not (model/name).resolve().is_relative_to(model.resolve()) or sha(model/name)!=asset['sha256']:
            raise ValueError(f'Model file verification failed for {name}')
    with urllib.request.urlopen('http://127.0.0.1:8001/health',timeout=5) as f:health=json.load(f)
    assert health['status']=='ready' and health['encoder_device']=='cpu'
    if a.mode=='formal':
        # Require a matching, successful smoke run on this machine.
        smoke=run_name('smoke',a.batch,a.obs,a.tag)
        passed=read(B/'results/manifests'/f'{smoke}.json')
        if passed.get('status')!='done' or passed.get('model_file_sha256')!={k:v['sha256'] for k,v in verified['files'].items()}:
            raise RuntimeError('Complete a smoke run for this model and tag before formal training')
        for key,value in [('batch',a.batch),('obs',a.obs),('micro_per_gpu',a.micro_per_gpu),('memory',a.memory),('tp',a.tp),('kv_cap_gib',a.kv_cap_gib)]:
            if passed.get(key)!=value:raise ValueError(f'Smoke setting mismatch: {key}')
    manifest=B/'results/manifests'/f'{run}.json';logs=B/'logs'/run;checkpoint=B/'checkpoints'/run
    assert not any(x.exists() for x in [manifest,logs,checkpoint]),'Refuse overwrite'
    logs.mkdir(parents=True);checkpoint.mkdir(parents=True)
    expected=a.updates if a.mode=='smoke' else 1005
    record={'run':run,'status':'running','mode':a.mode,'start_time':now(),'batch':a.batch,'n_agent':5,
        'rollouts_per_update':a.batch*5,'intended_actual_updates':expected,'trainer_total_training_steps':expected+1,
        'obs':a.obs,'max_prompt_length':4096,'max_start_length':2048,'response_length':500,'max_turns':2,'seed':42,
        'micro_per_gpu':a.micro_per_gpu,'memory':a.memory,'tp':a.tp,'kv_cap_gib':a.kv_cap_gib,
        'full_parameter':True,'fsdp':'FULL_SHARD','reward':'Answer EM','search_cost_lambda':0,
        'communication_env':{'NCCL_SHM_DISABLE':'1','reason':'Disable SHM for the original low shared-memory container profile.'},
        'model_revision':verified['revision'],'model_file_sha256':{k:v['sha256'] for k,v in verified['files'].items()},
        'source':str(SOURCE),'script_sha256':{name:__import__('hashlib').sha256((B/'scripts'/name).read_bytes()).hexdigest() for name in ['run_route_a1.py','route_a1_agent_audit.py','route_a1_gpu.py','summarize_route_a1_audit.py']},'command':command,'retriever':health}
    atomic(manifest,record)
    stop=threading.Event();watcher=threading.Thread(target=monitor,args=(stop,logs/'resource_samples.csv',logs/'resource_summary.json',2),daemon=True);watcher.start()
    # Use the job-local Ray and Python temporary directories supplied by the caller.
    env=os.environ.copy();env.update(WANDB_MODE='offline',PYTHONPATH=str(SOURCE)+':'+str(B/'scripts')+':'+str(B/'.deps/flash-attention-runtime'),
        CUDA_VISIBLE_DEVICES='0,1,2,3,4,5,6,7',SEARCH_E4_VALIDATE='1',SEARCH_A1_RUN_NAME=run,
        SEARCH_A1_GPU_TRACE_DIR=str(logs/'cuda_workers'),SEARCH_A1_KV_CAP_BYTES=str(int(a.kv_cap_gib*GIB)),

        MASTER_PORT='29641',VLLM_ATTENTION_BACKEND='XFORMERS',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
        RAY_DEDUP_LOGS='0',NCCL_SHM_DISABLE='1',CC=os.environ.get('CC',str(B/'.deps/cpu-toolchain/bin/gcc') if (B/'.deps/cpu-toolchain/bin/gcc').exists() else 'gcc'),CXX=os.environ.get('CXX',str(B/'.deps/cpu-toolchain/bin/g++') if (B/'.deps/cpu-toolchain/bin/g++').exists() else 'g++'),TORCHINDUCTOR_COMPILE_THREADS='1')
    try:
        with (logs/'train.log').open('x') as f:rc=subprocess.run(command,cwd=SOURCE,env=env,stdout=f,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL).returncode
        record['exit_code']=rc;assert rc==0,f'Training exit {rc}'
        text=(logs/'train.log').read_text(errors='replace');updates=[];timings=[]
        for line in text.splitlines():
            if 'actor/grad_norm:' not in line:continue
            step=re.search(r'step:(\d+)\s+-',line);count=re.search(r'actor/optimizer_steps_this_batch:([0-9.eE+-]+)',line)
            adam=re.search(r'actor/adam_state_entries:([0-9.eE+-]+)',line)
            assert step and count and adam and float(count.group(1))==1 and float(adam.group(1))>0
            updates.append(int(step.group(1)))
            timings.append({'step':int(step.group(1)),**{k:float(v) for k,v in re.findall(r'(timing_s/[A-Za-z_]+):([0-9.eE+-]+)',line)}})
        assert updates==list(range(1,expected+1)),updates
        final=checkpoint/'actor'/f'global_step_{expected}'
        assert (final/'config.json').is_file() and list(final.glob('*.safetensors'))
        assert 'E4_PARAM_GRAD_OPTIMIZER_OFFLOAD_VERIFIED' in text and 'E4_FSDP_FULL_SHARD_VERIFIED' in text
        trajectories=sum(1 for _ in (logs/'train_trajectories.jsonl').open())
        assert trajectories==expected*a.batch*5
        agent_rows=[json.loads(line) for line in (logs/'agent_audit/step_agent_metrics.jsonl').open()]
        assert [x['step'] for x in agent_rows]==updates
        record.update(status='done',observed_actual_optimizer_updates=len(updates),trajectory_count=trajectories,
            final_checkpoint=str(final),timing_by_update=timings,agent_audit_directory=str(logs/'agent_audit'),
            elapsed_seconds=(datetime.now(timezone.utc)-datetime.fromisoformat(record['start_time'])).total_seconds())
        if expected%100:
            from summarize_route_a1_audit import finalize_last_window
            finalize_last_window(logs/'agent_audit')
        print('ROUTE_A1_COMPLETED',run,flush=True)
    except BaseException as e:record.update(status='failed',error=f'{type(e).__name__}: {e}');raise
    finally:
        stop.set();watcher.join(timeout=30);record['end_time']=now();atomic(manifest,record)
if __name__=='__main__':main()
