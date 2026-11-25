"""One ephemeral WebShop skill per task, inferred from its four Base rollouts."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import numpy as np
from verl import DataProto
from verl.utils.dataset.rl_dataset import collate_fn

from .metadata import normalize_metadata
from .deepseek import RejectedSkillTask

ROLLOUTS_PER_ARM = 4
SKILL_SLOTS = 6


def synthesize(backend, tokenizer, budget, episodes):
    evidence = [{
        'success': bool(episode['success']),
        'stop_reason': episode['stop_reason'],
        'initial_observation': episode['initial_observation'],
        'turns': [{key: turn[key] for key in (
            'turn', 'raw_output', 'action', 'format_valid', 'state_before', 'feedback', 'reward', 'done',
        )} for turn in episode['turns']],
    } for episode in episodes]
    prompt = (
        'Extract exactly six short rules for a fresh WebShop attempt at this task. '
        'Use the four complete Base trajectories and their environment-judged outcomes. '
        'Use successes to identify useful decisions and failures to identify pitfalls. '
        'Describe actions that can be taken from observations at execution time. '
        'Keep product details only when verified by the evidence. Do not invent facts, '
        'give an unverified solution, or copy an entire action sequence. '
        'Return only a JSON object with a skills array of exactly six distinct non-empty strings. '
        'Each rule should be concise and the entire list should fit under 250 tokens.\n'
        + json.dumps({'task': episodes[0]['task'], 'base_trajectories': evidence}, ensure_ascii=False)
    )
    for attempt in range(3):
        request = prompt if attempt == 0 else prompt + '\nUse exactly six shorter, distinct rules in a JSON skills array.'
        obj, _ = backend.structured(request, max_tokens=512)
        rules = obj.get('skills')
        if not isinstance(rules, list) or len(rules) != SKILL_SLOTS or not all(
            isinstance(rule, str) and rule.strip() for rule in rules
        ):
            continue
        rules = [rule.strip() for rule in rules]
        hint = '\n'.join(f'- {rule}' for rule in rules)
        prefix = '[Training-only privileged information]\n' + hint + '\n\n'
        if len({rule.casefold() for rule in rules}) == SKILL_SLOTS and len(
            tokenizer.encode(prefix, add_special_tokens=False)
        ) <= budget:
            return rules, hint
    raise ValueError('DeepSeek did not supply six distinct rules within the PI budget')



def opsd_gate(base_successes, guided_successes, hint, tie_weight):
    if not hint or guided_successes < base_successes:
        return 0.0
    if guided_successes == base_successes:
        return tie_weight
    return (guided_successes-base_successes)/ROLLOUTS_PER_ARM


def mixed_advantage(reward, arm_mean, task_mean, cross_weight):
    return (1 - cross_weight) * (reward - arm_mean) + cross_weight * (reward - task_mean)


def collect_online(collector, gen_batch, rollout_worker):
    cfg = collector.settings
    step = collector.trainer.global_steps
    task_count = len(gen_batch)
    if task_count != int(collector.config.data.train_batch_size):
        raise ValueError(f'Online WebShop PROPS received unexpected task count {task_count}')
    root = Path(collector.config.trainer.default_local_dir)
    exclusion_path = root.parent / 'excluded_train_tasks.json'
    exclusions = json.loads(exclusion_path.read_text()) if exclusion_path.exists() else {'task_ids': []}
    excluded = set(exclusions['task_ids']) | set(cfg.get('excluded_task_ids', ()))
    available = [task for task in collector.pool.games if task not in excluded]
    task_ids = collector.task_rng.choice(available, size=task_count, replace=False).tolist()
    task_names = [f'i{step:04d}_t{j:02d}' for j in range(task_count)]
    collector.cursor += task_count
    rollouts = root/'props_rollouts'/f'iteration_{step:04d}'
    skills = root/'props'/'online_skills'/f'iteration_{step:04d}'
    all_slots = list(range(task_count))

    def sample(arm, hints, indices):
        specs = []
        for i, hint in zip(indices, hints, strict=True):
            task_id, name = task_ids[i], task_names[i]
            for lane in range(ROLLOUTS_PER_ARM):
                specs.append(dict(game=int(task_id), prefix=[], branch=arm, hint=hint,
                                  fork_id=name, id=f'{name}_{arm}_{lane}', slot=len(specs),
                                  worker_seed=int(collector.config.env.seed) + i))
        expanded = gen_batch[indices].repeat(repeat_times=ROLLOUTS_PER_ARM, interleave=True)
        episodes = collector.run_batch(expanded, specs, rollout_worker)
        for episode in episodes:
            collector.save(rollouts/episode['fork_id']/(episode['id']+'.json'),
                           {k: v for k, v in episode.items() if k != 'rows'})
        return [episodes[i:i+ROLLOUTS_PER_ARM] for i in range(0,len(episodes),ROLLOUTS_PER_ARM)]

    base = sample('base', [''] * task_count, all_slots)
    hints = [''] * task_count
    pending = all_slots
    rejected_count = 0
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=int(cfg.api_workers)) as executor:
        while pending:
            collector.save(root/'sampling_progress.json', {
                'global_step': step, 'phase': 'skill_synthesis', 'tasks': len(pending),
                'rejected_tasks': rejected_count, 'updated_unix': time.time(),
            })
            futures = {i: executor.submit(synthesize, collector.trainer.skill_backend,
                         collector.tokenizer, int(cfg.max_hint_tokens), base[i]) for i in pending}
            rejected = []
            for i, future in futures.items():
                name, task_id = task_names[i], task_ids[i]
                try:
                    rules, hints[i] = future.result()
                except RejectedSkillTask:
                    excluded.add(task_id)
                    rejected.append(i)
                    rejected_count += 1
                    exclusions['task_ids'] = sorted(excluded)
                    exclusions.setdefault('api_400', []).append({'step': step, 'task_id': task_id})
                    collector.save(exclusion_path, exclusions)
                    archive = root/'rejected_rollouts'/f'iteration_{step:04d}'
                    archive.mkdir(parents=True, exist_ok=True)
                    (rollouts/name).rename(archive/f'{name}_task{task_id}')
                    print(f'WebShop step {step}: excluded task {task_id} after DeepSeek HTTP 400', flush=True)
                else:
                    collector.save(skills/(name+'.json'), {'step': step, 'task_id': task_id, 'skills': rules})
            pending = rejected
            if pending:
                unavailable = excluded | set(task_ids)
                candidates = [task for task in available if task not in unavailable]
                if len(candidates) < len(pending):
                    raise RuntimeError('Insufficient remaining WebShop tasks for replacement')
                replacements = collector.task_rng.choice(candidates, size=len(pending), replace=False).tolist()
                for i, task_id in zip(pending, replacements, strict=True):
                    task_ids[i] = task_id
                for i, group in zip(pending, sample('base', ['']*len(pending), pending), strict=True):
                    base[i] = group
    synthesis_seconds = time.perf_counter()-started
    guided = sample('guided', hints, all_slots)

    rows = []
    success_counts = []
    gates = []
    constant = [0, 0]
    penalty = float(collector.config.actor_rollout_ref.actor.invalid_action_penalty_coef)/10
    arm_coefs = [1.0, float(cfg.guided_coef)]
    mix = float(cfg.group_mix)
    tie_weight = float(cfg.get('opsd_tie_weight', 0.0))
    for b, g, hint in zip(base, guided, hints, strict=True):
        counts = [sum(bool(episode['success']) for episode in group) for group in (b, g)]
        success_counts.append(counts)
        gate = opsd_gate(*counts, hint, tie_weight)
        gates.append(gate)
        rewards = [[float(episode['success']) - penalty * sum(not t['format_valid'] for t in episode['turns'])
                    for episode in group] for group in (b, g)]
        pooled_mean = float(np.mean(rewards))
        for arm, (group, arm_rewards) in enumerate(zip((b, g), rewards, strict=True)):
            group_mean = float(np.mean(arm_rewards))
            constant[arm] += int(len(set(arm_rewards)) == 1)
            for episode, reward in zip(group, arm_rewards, strict=True):
                valid = [(turn, row) for turn, row in zip(episode['turns'],episode['rows'],strict=True)
                         if turn['response_ids']]
                factor = 1.0/(task_count*ROLLOUTS_PER_ARM*max(1,len(valid)))
                adv = mixed_advantage(reward, group_mean, pooled_mean, mix)
                for turn, row in valid:
                    row.update(props_adv=adv, props_factor=factor*arm_coefs[arm]/sum(arm_coefs),
                               props_gate=factor*gate if arm == 0 else 0.0, props_branch=episode['branch'],
                               props_hint=hint if arm == 0 and gate > 0 else '',
                               uid=episode['fork_id'], traj_uid=episode['id'], turn_step=turn['turn']-1,
                               active_masks=True, rewards=turn['reward'], episode_rewards=reward,
                               episode_lengths=len(episode['turns']), tool_callings=0.,
                               es_episode_success=bool(episode['success']),
                               is_action_valid=np.bool_(turn['format_valid']))
                    rows.append(row)
    counts = np.asarray(success_counts)
    collector.trainer.props_sampling = {
        'base_trajectories':task_count*ROLLOUTS_PER_ARM, 'guided_trajectories':task_count*ROLLOUTS_PER_ARM,
        'base_success_rate':float(counts[:,0].mean()/ROLLOUTS_PER_ARM),
        'guided_success_rate':float(counts[:,1].mean()/ROLLOUTS_PER_ARM),
        'mean_success_gain':float((counts[:,1]-counts[:,0]).mean()/ROLLOUTS_PER_ARM),
        'skill_files':task_count, 'skill_synthesis_seconds':synthesis_seconds,
        'skill_rules_mean':float(np.mean([SKILL_SLOTS for _ in hints])),
        'api_400_replacements':rejected_count,
        'empty_skill_rate':sum(not hint for hint in hints)/task_count,
        'positive_gain_tasks':sum(gate>0 and b<g for (b,g),gate in zip(success_counts,gates,strict=True)),
        'tie_opsd_tasks':sum(gate>0 and b==g for (b,g),gate in zip(success_counts,gates,strict=True)),
        'opsd_active_tasks':sum(gate>0 for gate in gates), 'mean_opsd_gate':float(np.mean(gates)),
        'opsd_tie_weight':tie_weight,
        'base_flat_reward_tasks':constant[0], 'guided_flat_reward_tasks':constant[1],
        'training_turns':len(rows), **collector.sampling_times,
    }
    for row in rows:
        row['success_rate'] = collector.trainer.props_sampling['base_success_rate']
        row['props_real'] = True
    return normalize_metadata(DataProto.from_single_dict(data=collate_fn(rows)))
