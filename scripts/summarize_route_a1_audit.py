"""Summarize hardware-independent live agent diagnostics and pre-launch quality gates."""
import collections,json,time
from pathlib import Path
from route_a1_common import B,OUT,atomic,read
def rows(path):
    return [json.loads(x) for x in Path(path).open()] if Path(path).exists() else []
def finalize_last_window(directory):
    directory=Path(directory);steps=rows(directory/'step_agent_metrics.jsonl')
    complete=rows(directory/'hundred_step_windows.jsonl')
    last=complete[-1]['step_end'] if complete else 0;pending=[x for x in steps if x['step']>last]
    if not pending:return
    n=sum(x['rows'] for x in pending);q=sum(x['query_count'] for x in pending)
    result={'step_start':pending[0]['step'],'step_end':pending[-1]['step'],'rows':n,
        'search_rate':sum(x['searched_trajectories'] for x in pending)/n,
        'zero_search_rate':sum(x['zero_search_rate']*x['rows'] for x in pending)/n,
        'one_search_rate':sum(x['one_search_rate']*x['rows'] for x in pending)/n,
        'two_search_rate':sum(x['two_search_rate']*x['rows'] for x in pending)/n,
        'train_em':sum(x['correct_count'] for x in pending)/n,'avg_turns':sum(x['avg_turns']*x['rows'] for x in pending)/n,
        'query_count':q,'avg_query_tokens':sum(x['query_token_sum'] for x in pending)/q if q else None,
        'placeholder_or_empty_rate':sum(x['placeholder_or_empty_count'] for x in pending)/q if q else None,
        'invalid_action_count':sum(x['action_counts'].get('invalid',0) for x in pending),
        'invalid_action_rate':sum(x['action_counts'].get('invalid',0) for x in pending)/max(1,sum(sum(x['action_counts'].values()) for x in pending))}
    with (directory/'hundred_step_windows.jsonl').open('a') as f:f.write(json.dumps(result)+'\n')
def quality_gate(reports):
    # These are operational pre-launch criteria, not a new reward.
    metrics=[];events=[];samples=[]
    for report in reports:
        directory=B/'logs'/report['run']/'agent_audit'
        metrics+=rows(directory/'step_agent_metrics.jsonl')
        for e in rows(directory/'retrieval_events.jsonl'):
            events.append(e)
            if len(samples)<16:samples.append({k:e.get(k) for k in ['source_id','query','full_top3_answer_string_hit','visible_answer_string_hit']})
    n=sum(x['rows'] for x in metrics);q=len(events)
    placeholders=sum(e['literal_query'] or e['literal_and'] or e['empty_query'] for e in events)
    substantive={e['query'] for e in events if not(e['literal_query'] or e['literal_and'] or e['empty_query']) and len(e['query'].split())>=3}
    full=sum(x['full_top3_hit_calls'] for x in metrics);visible=sum(x['visible_hit_calls'] for x in metrics)
    full_rows=sum(x['full_hit_trajectories'] for x in metrics);full_correct=sum(x['full_hit_correct_trajectories'] for x in metrics)
    visible_rows=sum(x['visible_hit_trajectories'] for x in metrics);visible_correct=sum(x['visible_hit_model_answer_correct_trajectories'] for x in metrics)
    checks={'at_least_10_original_executed_queries':q>=10,
        'placeholder_or_empty_rate_at_most_20_percent':q>=10 and placeholders/q<=.20,
        'at_least_5_distinct_substantive_queries':len(substantive)>=5,
        'at_least_one_top3_answer_string_hit':full>0,'at_least_one_visible_hit':visible>0,
        'at_least_one_correct_answer_on_visible_hit_trajectory':visible_correct>0}
    result={'status':'passed' if all(checks.values()) else 'needs_report','timestamp_unix':time.time(),'checks':checks,
        'criteria_note':'Conservative operational launch checks; 20% defines large placeholder output for this preparation. No reward/prompt change. Limited samples can yield inconclusive checks.',
        'rows':n,'query_count':q,'placeholder_or_empty_count':placeholders,'placeholder_or_empty_rate':placeholders/q if q else None,
        'literal_query_count':sum(e['literal_query'] for e in events),'literal_and_count':sum(e['literal_and'] for e in events),
        'empty_query_count':sum(e['empty_query'] for e in events),'short_query_count':sum(e['short_query'] for e in events),
        'avg_query_tokens':sum(e['query_tokens'] for e in events)/q if q else None,
        'agent_query_top3_answer_string_hit_rate':full/q if q else None,
        'agent_query_visible_hit_rate':visible/q if q else None,
        'answer_em_given_full_hit':full_correct/full_rows if full_rows else None,
        'model_action_answer_em_given_visible_hit':visible_correct/visible_rows if visible_rows else None,
        'full_hit_trajectory_count':full_rows,'visible_hit_trajectory_count':visible_rows,
        'visible_hit_correct_trajectory_count':visible_correct,'query_samples':samples,
        'limitations':['Lexical accepted-answer coverage is not verified evidence Recall@3.',
                       'Smokes restart the same base model and overlap sampled questions; pooled examples are not independent benchmark observations.']}
    atomic(OUT/'agent_quality_gate.json',result);return result
