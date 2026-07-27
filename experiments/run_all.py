import argparse
import csv
import datetime
import json
import subprocess
import sys
import time
from pathlib import Path


PIPELINE_VERSION = 'reviewer-complete-one-pass-v40.1'
EXPECTED_TRAIN_PROTOCOL = 'reviewer-complete-eft-v40'
CORE_SEEDS = [11, 23, 37, 41, 53]
SECONDARY_SEEDS = [11, 23, 37]
DEADLINE_FACTORS = [1.5, 2.0, 2.5, 3.0]
MC_SAMPLE_SIZES = [100, 500, 2000, 5000]
SCRIPT_DIR = Path(__file__).resolve().parent


TRAINING_CASES = [
    {
        'case_id': 'sota_proposed_maddpg_full_sup',
        'mode': 'full',
        'algo': 'MADDPG',
        'scheduler': 'SUP',
        'seed_policy': 'core',
        'description':
            'Proposed MADDPG + Forecast-MC + SUP',
    },
    {
        'case_id': 'sota_mappo_pure_sup',
        'mode': 'pure',
        'algo': 'MAPPO',
        'scheduler': 'SUP',
        'seed_policy': 'core',
        'description':
            'MAPPO-based fixed-capacity baseline',
    },
    {
        'case_id': 'sota_pred_maddpg_pure_sup',
        'mode': 'pure',
        'algo': 'PRED_MADDPG',
        'scheduler': 'SUP',
        'seed_policy': 'core',
        'description':
            'Prediction-augmented MADDPG baseline',
    },
    {
        'case_id': 'sota_mappo_full_sup',
        'mode': 'full',
        'algo': 'MAPPO',
        'scheduler': 'SUP',
        'seed_policy': 'core',
        'description':
            'MAPPO + the same Forecast-MC capacity plan',
    },
    {
        'case_id': 'ablation_maddpg_pure_sup',
        'mode': 'pure',
        'algo': 'MADDPG',
        'scheduler': 'SUP',
        'seed_policy': 'core',
        'description':
            'Fixed-capacity MADDPG',
    },
    {
        'case_id': 'ablation_maddpg_forecast_sup',
        'mode': 'forecast',
        'algo': 'MADDPG',
        'scheduler': 'SUP',
        'seed_policy': 'core',
        'description':
            'Deterministic forecast-only capacity bound',
    },
    {
        'case_id': 'ablation_maddpg_full_sup_no_borrowing',
        'mode': 'full',
        'algo': 'MADDPG',
        'scheduler': 'SUP',
        'seed_policy': 'core',
        'disable_resource_borrowing': True,
        'description':
            'Forecast-visible full arm without standby-resource borrowing',
    },
    {
        'case_id': 'ablation_random_full_sup',
        'mode': 'full',
        'algo': 'RANDOMOFFLOAD',
        'scheduler': 'SUP',
        'seed_policy': 'core',
        'description':
            'Policy-free random offloading + Forecast-MC',
    },
    {
        'case_id': 'engine_saddpg_full_sup',
        'mode': 'full',
        'algo': 'SADDPG',
        'scheduler': 'SUP',
        'seed_policy': 'core',
        'description':
            'SADDPG + Forecast-MC',
    },
    {
        'case_id': 'engine_madqn_full_sup',
        'mode': 'full',
        'algo': 'MADQN',
        'scheduler': 'SUP',
        'seed_policy': 'core',
        'description':
            'MADQN + Forecast-MC',
    },
    {
        'case_id': 'control_maddpg_full_sup_no_fallback',
        'mode': 'full',
        'algo': 'MADDPG',
        'scheduler': 'SUP',
        'seed_policy': 'secondary',
        'disable_fallback': True,
        'description':
            'Supplementary no-reactive-fallback diagnostic',
    },
]

DDPG_FAMILY = {
    'MADDPG', 'PRED_MADDPG', 'SADDPG'}
CHECK_CASE_ID = 'sota_proposed_maddpg_full_sup'


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            'One-pass reviewer experiment pipeline. With no arguments it '
            'runs all required training, checkpoint-based sensitivity '
            'evaluations and the SUP/HEFT/EDF scheduler benchmark.'))
    parser.add_argument(
        '--profile',
        choices=['check', 'core', 'reviewer'],
        default='reviewer')
    parser.add_argument(
        '--seeds',
        default=None,
        help=(
            'Optional override for all training and sensitivity seeds. '
            'Default core seeds: 11,23,37,41,53.'))
    parser.add_argument(
        '--num-episodes',
        type=int,
        default=None)
    parser.add_argument(
        '--plots-dir',
        default='./learning_curves/')
    parser.add_argument(
        '--forecast-input',
        default=None)
    parser.add_argument(
        '--trace-input',
        default=None)
    parser.add_argument(
        '--train-script',
        default='train.py')
    parser.add_argument(
        '--scheduler-script',
        default='scheduler_benchmark.py')
    parser.add_argument(
        '--repro-audit-script',
        default='reproducibility_audit.py')
    parser.add_argument(
        '--workflow-manifest-script',
        default='generate_workflow_manifest.py')
    parser.add_argument(
        '--skip-reproducibility-audit',
        action='store_true',
        default=False)

    parser.add_argument(
        '--num-units', type=int, default=256)
    parser.add_argument(
        '--num-cpu', type=int, default=4)
    parser.add_argument(
        '--save-rate', type=int, default=100)
    parser.add_argument(
        '--checkpoint-rate',
        type=int, default=None)
    parser.add_argument(
        '--provisioning-horizon',
        type=int, default=2)
    parser.add_argument(
        '--fixed-edge-capacity',
        type=float, default=800.0)
    parser.add_argument(
        '--edge-capacity-ceiling',
        type=float, default=1500.0)
    parser.add_argument(
        '--cloud-capacity',
        type=float, default=6000.0)

    parser.add_argument(
        '--batch-size', type=int, default=256)
    parser.add_argument(
        '--warmup-steps', type=int, default=2000)
    parser.add_argument(
        '--update-every',
        type=int, default=None)
    parser.add_argument(
        '--actor-lr',
        type=float, default=1e-4)
    parser.add_argument(
        '--critic-lr',
        type=float, default=3e-4)
    parser.add_argument(
        '--policy-delay',
        type=int, default=2)

    parser.add_argument(
        '--epsilon', type=float, default=0.25)
    parser.add_argument(
        '--min-epsilon',
        type=float, default=0.02)
    parser.add_argument(
        '--exploration-fraction',
        type=float, default=0.15)

    parser.add_argument(
        '--ppo-batch-size',
        type=int, default=2000)
    parser.add_argument(
        '--ppo-minibatch-size',
        type=int, default=256)
    parser.add_argument(
        '--ppo-epochs',
        type=int, default=None)

    parser.add_argument(
        '--only',
        default=None,
        help='Optional comma-separated training case IDs.')
    parser.add_argument(
        '--rerun-completed',
        action='store_true',
        default=False)
    parser.add_argument(
        '--stop-on-error',
        action='store_true',
        default=False)
    parser.add_argument(
        '--skip-sensitivity',
        action='store_true',
        default=False)
    parser.add_argument(
        '--skip-scheduler-benchmark',
        action='store_true',
        default=False)
    parser.add_argument(
        '--dry-run',
        action='store_true',
        default=False)
    return parser.parse_args()


def _parse_seeds(text):
    values = [
        int(item.strip())
        for item in text.split(',')
        if item.strip()]
    if not values:
        raise ValueError(
            'At least one seed is required')
    if len(values) != len(set(values)):
        raise ValueError(
            'Duplicate seeds are not allowed')
    return values


def _resolved(args):
    check = args.profile == 'check'
    seeds = (
        _parse_seeds(args.seeds)
        if args.seeds
        else (
            [CORE_SEEDS[0]]
            if check else list(CORE_SEEDS)))
    episodes = (
        args.num_episodes
        if args.num_episodes is not None
        else (300 if check else 8000))
    update_every = (
        args.update_every
        if args.update_every is not None
        else (20 if check else 10))
    ppo_epochs = (
        args.ppo_epochs
        if args.ppo_epochs is not None
        else (2 if check else 4))
    checkpoint_rate = (
        args.checkpoint_rate
        if args.checkpoint_rate is not None
        else (0 if check else 1000))
    return {
        'seeds': seeds,
        'episodes': int(episodes),
        'update_every': int(update_every),
        'ppo_epochs': int(ppo_epochs),
        'checkpoint_rate':
            int(checkpoint_rate),
    }


def _selected_training_cases(args):
    if args.profile == 'check':
        selected = [
            case for case in TRAINING_CASES
            if case['case_id'] == CHECK_CASE_ID]
    elif args.profile == 'core':
        selected = [
            case for case in TRAINING_CASES
            if case['seed_policy'] == 'core']
    else:
        selected = list(TRAINING_CASES)

    if args.only:
        allowed = {
            item.strip()
            for item in args.only.split(',')
            if item.strip()}
        known = {
            case['case_id']
            for case in TRAINING_CASES}
        missing = allowed.difference(known)
        if missing:
            raise ValueError(
                'Unknown case IDs: %s'
                % sorted(missing))
        selected = [
            case for case in selected
            if case['case_id'] in allowed]
    return selected


def _seeds_for_case(case, args, resolved):
    if args.seeds:
        return list(resolved['seeds'])
    if args.profile == 'check':
        return [CORE_SEEDS[0]]
    if case['seed_policy'] == 'secondary':
        return list(SECONDARY_SEEDS)
    return list(resolved['seeds'])


def _suffix(case, evaluation_only=False):
    parts = []
    if case.get('disable_fallback'):
        parts.append('no_fallback')
    if case.get(
            'disable_resource_borrowing'):
        parts.append('no_borrowing')
    if evaluation_only:
        parts.append('eval_only')
    return (
        '_' + '_'.join(parts)
        if parts else '')


def _run_dir(
        root, case_id, algo, mode,
        scheduler, seed, suffix=''):
    name = '%s_%s_%s%s_seed_%d' % (
        algo.lower(),
        mode,
        scheduler.lower(),
        suffix,
        seed)
    return (
        Path(root).resolve()
        / case_id
        / name)


def _read_json(path):
    try:
        return json.loads(
            path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def _is_completed_matching(
        run_dir, expected):
    completed = _read_json(
        run_dir / 'COMPLETED.json')
    manifest = _read_json(
        run_dir / 'manifest.json')
    if (
            not completed
            or not manifest
            or completed.get('status')
            != 'completed'):
        return False
    return all(
        manifest.get(key) == value
        for key, value in expected.items())


def _common_expected(
        args, resolved, case, seed):
    expected = {
        'experiment_protocol_version':
            EXPECTED_TRAIN_PROTOCOL,
        'algo': case['algo'],
        'mode': case['mode'],
        'scheduler': case['scheduler'],
        'seed': int(seed),
        'num_episodes':
            int(resolved['episodes']),
        'num_units': int(args.num_units),
        'save_rate': int(args.save_rate),
        'fixed_edge_capacity_budget':
            float(args.fixed_edge_capacity),
        'edge_capacity_ceiling':
            float(args.edge_capacity_ceiling),
        'cloud_capacity':
            float(args.cloud_capacity),
        'epsilon': float(args.epsilon),
        'min_epsilon':
            float(args.min_epsilon),
        'exploration_fraction':
            float(args.exploration_fraction),
        'provisioning_horizon_slots':
            int(args.provisioning_horizon),
        'evaluation_only': False,
        'deadline_model': 'eft-factor',
        'deadline_factor': 2.5,
        'mc_samples': 2000,
        'disable_resource_borrowing': bool(
            case.get(
                'disable_resource_borrowing',
                False)),
    }
    if case.get(
            'disable_resource_borrowing'):
        expected[
            'disable_resource_borrowing'] = True
    if case.get('disable_fallback'):
        expected[
            'disable_reactive_fallback'] = True

    algo = case['algo'].upper()
    if algo in DDPG_FAMILY:
        expected.update({
            'batch_size':
                int(args.batch_size),
            'warmup_steps':
                int(args.warmup_steps),
            'update_every':
                int(resolved['update_every']),
            'actor_lr':
                float(args.actor_lr),
            'critic_lr':
                float(args.critic_lr),
            'policy_delay':
                int(args.policy_delay),
        })
    elif algo == 'MAPPO':
        expected.update({
            'ppo_batch_size':
                int(args.ppo_batch_size),
            'ppo_minibatch_size':
                int(args.ppo_minibatch_size),
            'ppo_epochs':
                int(resolved['ppo_epochs']),
        })
    elif algo == 'MADQN':
        expected.update({
            'batch_size':
                int(args.batch_size),
            'warmup_steps':
                int(args.warmup_steps),
            'update_every':
                int(resolved['update_every']),
        })
    return expected


def _base_command(
        args, resolved, case, seed,
        case_id=None):
    algo = case['algo'].upper()
    command = [
        sys.executable,
        args.train_script,
        '--mode', case['mode'],
        '--algo', case['algo'],
        '--scheduler', case['scheduler'],
        '--exp-name',
        case_id or case['case_id'],
        '--seed', str(seed),
        '--num-episodes',
        str(resolved['episodes']),
        '--plots-dir', args.plots_dir,
        '--num-units',
        str(args.num_units),
        '--num-cpu',
        str(
            1 if algo == 'RANDOMOFFLOAD'
            else args.num_cpu),
        '--save-rate',
        str(args.save_rate),
        '--checkpoint-rate',
        str(resolved['checkpoint_rate']),
        '--provisioning-horizon',
        str(args.provisioning_horizon),
        '--fixed-edge-capacity',
        str(args.fixed_edge_capacity),
        '--edge-capacity-ceiling',
        str(args.edge_capacity_ceiling),
        '--cloud-capacity',
        str(args.cloud_capacity),
        '--epsilon',
        str(args.epsilon),
        '--min-epsilon',
        str(args.min_epsilon),
        '--exploration-fraction',
        str(args.exploration_fraction),
        '--periodic-eval-episodes', '0',
        '--deadline-model', 'eft-factor',
        '--deep-debug-every', '0',
        '--skip-run-plot',
    ]

    if algo in DDPG_FAMILY:
        command.extend([
            '--batch-size',
            str(args.batch_size),
            '--warmup-steps',
            str(args.warmup_steps),
            '--update-every',
            str(resolved['update_every']),
            '--actor-lr',
            str(args.actor_lr),
            '--critic-lr',
            str(args.critic_lr),
            '--policy-delay',
            str(args.policy_delay),
        ])
    elif algo == 'MAPPO':
        command.extend([
            '--ppo-batch-size',
            str(args.ppo_batch_size),
            '--ppo-minibatch-size',
            str(args.ppo_minibatch_size),
            '--ppo-epochs',
            str(resolved['ppo_epochs']),
        ])
    elif algo == 'MADQN':
        command.extend([
            '--batch-size',
            str(args.batch_size),
            '--warmup-steps',
            str(args.warmup_steps),
            '--update-every',
            str(resolved['update_every']),
        ])

    if algo != 'RANDOMOFFLOAD':
        command.append(
            '--save-best-checkpoint')
    if case.get('disable_fallback'):
        command.append(
            '--disable-reactive-fallback')
    if case.get(
            'disable_resource_borrowing'):
        command.append(
            '--disable-resource-borrowing')
    if args.forecast_input:
        command.extend([
            '--forecast-input',
            args.forecast_input])
    return command


def _execute(command, dry_run):
    print('Command: %s' % ' '.join(command))
    if dry_run:
        return 'dry-run', 0.0
    start = time.time()
    result = subprocess.run(
        command,
        check=False,
        cwd=str(SCRIPT_DIR))
    duration = time.time() - start
    return (
        'completed'
        if result.returncode == 0
        else 'failed',
        duration)


def _run_training(
        args, resolved, case, seed):
    run_dir = _run_dir(
        args.plots_dir,
        case['case_id'],
        case['algo'],
        case['mode'],
        case['scheduler'],
        seed,
        _suffix(case))
    expected = _common_expected(
        args, resolved, case, seed)

    if (
            not args.rerun_completed
            and _is_completed_matching(
                run_dir, expected)):
        print(
            'SKIP matching completed training: '
            '%s seed=%d'
            % (case['case_id'], seed))
        return 'skipped', 0.0, run_dir

    print(
        '\nTRAIN [%s] seed=%d | %s'
        % (
            case['case_id'],
            seed,
            case['description']))
    command = _base_command(
        args, resolved, case, seed)
    status, duration = _execute(
        command, args.dry_run)
    print(
        '%s in %.2f minutes'
        % (
            status.upper(),
            duration / 60.0))
    return status, duration, run_dir


def _checkpoint_for_proposed(
        args, seed):
    run_dir = _run_dir(
        args.plots_dir,
        'sota_proposed_maddpg_full_sup',
        'MADDPG',
        'full',
        'SUP',
        seed)
    best = (
        run_dir
        / 'checkpoints'
        / 'best_model')
    final_prefix = (
        run_dir
        / 'checkpoints'
        / 'model')

    if best.exists():
        return best
    if (
            final_prefix.exists()
            or final_prefix.parent.exists()):
        return final_prefix
    raise FileNotFoundError(
        'No checkpoint found for proposed seed %d: %s'
        % (seed, run_dir))


def _sensitivity_case_id(kind, value):
    if kind == 'deadline':
        token = (
            ('%.1f' % float(value))
            .replace('.', 'p'))
        return (
            'sensitivity_deadline_factor_'
            + token)
    return (
        'sensitivity_mc_samples_%d'
        % int(value))


def _run_sensitivity(
        args, resolved, seed,
        kind, value):
    case_id = _sensitivity_case_id(
        kind, value)
    case = {
        'case_id': case_id,
        'mode': 'full',
        'algo': 'MADDPG',
        'scheduler': 'SUP',
    }
    run_dir = _run_dir(
        args.plots_dir,
        case_id,
        'MADDPG',
        'full',
        'SUP',
        seed,
        '_eval_only')

    expected = {
        'experiment_protocol_version':
            EXPECTED_TRAIN_PROTOCOL,
        'evaluation_only': True,
        'seed': int(seed),
        'algo': 'MADDPG',
        'mode': 'full',
        'scheduler': 'SUP',
        'deadline_model': 'eft-factor',
    }
    if kind == 'deadline':
        expected['deadline_factor'] = float(value)
        expected['mc_samples'] = 2000
    else:
        expected['deadline_factor'] = 2.5
        expected['mc_samples'] = int(value)

    if (
            not args.rerun_completed
            and _is_completed_matching(
                run_dir, expected)):
        print(
            'SKIP matching sensitivity: '
            '%s seed=%d'
            % (case_id, seed))
        return 'skipped', 0.0, run_dir

    checkpoint = (
        Path('<dry-run-checkpoint>')
        if args.dry_run
        else _checkpoint_for_proposed(
            args, seed))

    sensitivity_resolved = dict(resolved)
    sensitivity_resolved[
        'episodes'] = 1
    sensitivity_resolved[
        'checkpoint_rate'] = 0

    command = _base_command(
        args,
        sensitivity_resolved,
        case,
        seed,
        case_id=case_id)
    command.extend([
        '--restore',
        '--evaluation-only',
        '--load-dir',
        str(checkpoint),
        '--no-save-best-checkpoint',
        '--deadline-factor',
        str(
            float(value)
            if kind == 'deadline'
            else 2.5),
        '--mc-samples',
        str(
            int(value)
            if kind == 'mc'
            else 2000),
        '--sensitivity-tag',
        '%s=%s' % (kind, value),
    ])

    print(
        '\nEVAL [%s] seed=%d'
        % (case_id, seed))
    status, duration = _execute(
        command, args.dry_run)
    print(
        '%s in %.2f minutes'
        % (
            status.upper(),
            duration / 60.0))
    return status, duration, run_dir


def _run_scheduler(args, root):
    output_dir = (
        root / 'scheduler_benchmark')
    completed_path = (
        output_dir
        / 'scheduler_summary.csv')
    if (
            completed_path.is_file()
            and not args.rerun_completed):
        print(
            'SKIP completed scheduler benchmark: %s'
            % completed_path)
        return 'skipped', 0.0, output_dir

    command = [
        sys.executable,
        args.scheduler_script,
        '--output-dir',
        str(output_dir),
        '--seeds',
        ','.join(
            str(seed)
            for seed in CORE_SEEDS),
    ]
    if args.trace_input:
        command.extend([
            '--trace-input',
            args.trace_input])

    print(
        '\nSCHEDULER BENCHMARK: '
        'SUP vs HEFT vs EDF')
    status, duration = _execute(
        command, args.dry_run)
    print(
        '%s in %.2f minutes'
        % (
            status.upper(),
            duration / 60.0))
    return status, duration, output_dir



def _run_reproducibility_audit(args, root):
    if args.skip_reproducibility_audit:
        return 'skipped', 0.0, root / 'reproducibility'

    output_dir = root / 'reproducibility'
    command = [
        sys.executable,
        args.repro_audit_script,
        '--output-dir',
        str(output_dir),
    ]
    if args.trace_input:
        command.extend([
            '--trace-input',
            args.trace_input])
    if args.forecast_input:
        command.extend([
            '--forecast-input',
            args.forecast_input])

    print('\nREPRODUCIBILITY AUDIT')
    status, duration = _execute(
        command, args.dry_run)
    if status == 'failed':
        return status, duration, output_dir

    manifest_command = [
        sys.executable,
        args.workflow_manifest_script,
        '--output-dir',
        str(output_dir / 'workflow_manifest'),
    ]
    if args.trace_input:
        manifest_command.extend([
            '--input',
            args.trace_input])
    status2, duration2 = _execute(
        manifest_command,
        args.dry_run)
    final_status = (
        'completed'
        if status in ['completed', 'dry-run']
        and status2 in ['completed', 'dry-run']
        else 'failed')
    if args.dry_run:
        final_status = 'dry-run'
    return (
        final_status,
        duration + duration2,
        output_dir)



def _write_plan(
        root, args, resolved,
        training_cases):
    training_plan = []
    for case in training_cases:
        seeds = _seeds_for_case(
            case, args, resolved)
        training_plan.append({
            'case_id': case['case_id'],
            'description':
                case['description'],
            'algo': case['algo'],
            'mode': case['mode'],
            'scheduler':
                case['scheduler'],
            'seeds': seeds,
            'seed_policy':
                case['seed_policy'],
            'disable_resource_borrowing':
                bool(case.get(
                    'disable_resource_borrowing',
                    False)),
            'disable_reactive_fallback':
                bool(case.get(
                    'disable_fallback',
                    False)),
        })

    payload = {
        'pipeline_version':
            PIPELINE_VERSION,
        'expected_train_protocol':
            EXPECTED_TRAIN_PROTOCOL,
        'core_seeds': CORE_SEEDS,
        'secondary_seeds':
            SECONDARY_SEEDS,
        'training_cases':
            training_plan,
        'deadline_sensitivity_factors':
            DEADLINE_FACTORS,
        'mc_sample_sensitivity':
            MC_SAMPLE_SIZES,
        'scheduler_benchmark':
            ['SUP', 'HEFT', 'EDF'],
        'statistical_unit':
            'independent training seed',
        'core_training_runs':
            sum(
                len(item['seeds'])
                for item in training_plan),
        'sensitivity_evaluation_runs':
            (
                0 if args.skip_sensitivity
                else len(CORE_SEEDS)
                * (
                    len(DEADLINE_FACTORS)
                    + len(MC_SAMPLE_SIZES))),
    }
    (
        root / 'reviewer_run_plan.json'
    ).write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False),
        encoding='utf-8')


def _write_summary(root, records):
    (
        root / 'pipeline_summary.json'
    ).write_text(
        json.dumps(
            {
                'pipeline_version':
                    PIPELINE_VERSION,
                'finished_at':
                    datetime.datetime.now()
                    .isoformat(),
                'records': records,
            },
            indent=2,
            ensure_ascii=False),
        encoding='utf-8')

    with (
            root / 'pipeline_summary.csv'
            ).open(
                'w',
                newline='',
                encoding='utf-8') as stream:
        fields = [
            'stage', 'case_id',
            'seed', 'status',
            'duration_seconds',
            'output_dir']
        writer = csv.DictWriter(
            stream,
            fieldnames=fields)
        writer.writeheader()
        for row in records:
            writer.writerow({
                key: row.get(key)
                for key in fields})


def main():
    args = parse_args()
    resolved = _resolved(args)
    if args.provisioning_horizon != 2:
        raise ValueError(
            '--provisioning-horizon must be 2')
    if resolved['episodes'] <= 0:
        raise ValueError(
            '--num-episodes must be positive')
    if args.actor_lr <= 0:
        raise ValueError(
            '--actor-lr must be positive')
    if args.critic_lr <= 0:
        raise ValueError(
            '--critic-lr must be positive')

    root = Path(
        args.plots_dir).resolve()
    root.mkdir(
        parents=True, exist_ok=True)

    training_cases = (
        _selected_training_cases(args))
    _write_plan(
        root, args, resolved,
        training_cases)

    planned_training = sum(
        len(_seeds_for_case(
            case, args, resolved))
        for case in training_cases)
    planned_sensitivity = (
        0
        if (
            args.skip_sensitivity
            or args.profile != 'reviewer'
            or args.only)
        else len(resolved['seeds'])
        * (
            len(DEADLINE_FACTORS)
            + len(MC_SAMPLE_SIZES)))

    print(
        'Pipeline started at %s'
        % datetime.datetime.now()
        .strftime('%Y-%m-%d %H:%M:%S'))
    print(
        'Version: %s'
        % PIPELINE_VERSION)
    print(
        'Training runs: %d | '
        'checkpoint evaluations: %d'
        % (
            planned_training,
            planned_sensitivity))
    print(
        'Core seeds: %s'
        % resolved['seeds'])
    print(
        'Default execution order: training -> '
        'deadline sensitivity -> MC sensitivity -> '
        'SUP/HEFT/EDF benchmark')
    print(
        'Already completed matching runs are skipped. '
        'Do not use --rerun-completed unless intentional.')

    records = []
    failed = False
    interrupted = False
    fatal_error = False

    try:
        audit_status, audit_duration, audit_dir = (
            _run_reproducibility_audit(args, root))
        records.append({
            'stage': 'reproducibility_audit',
            'case_id': 'data_and_source_fingerprint',
            'seed': '',
            'status': audit_status,
            'duration_seconds': audit_duration,
            'output_dir': str(audit_dir),
        })
        if audit_status == 'failed':
            raise RuntimeError(
                'Reproducibility audit failed; training was not started.')

        for case in training_cases:
            for seed in _seeds_for_case(
                    case, args, resolved):
                status, duration, run_dir = (
                    _run_training(
                        args,
                        resolved,
                        case,
                        seed))
                records.append({
                    'stage': 'training',
                    'case_id':
                        case['case_id'],
                    'seed': seed,
                    'status': status,
                    'duration_seconds':
                        duration,
                    'output_dir':
                        str(run_dir),
                })
                if status == 'failed':
                    failed = True
                    if args.stop_on_error:
                        raise RuntimeError(
                            'Stopping after failed training run')

        run_sensitivity = (
            args.profile == 'reviewer'
            and not args.skip_sensitivity
            and not args.only)
        if run_sensitivity and not failed:
            for factor in DEADLINE_FACTORS:
                for seed in resolved['seeds']:
                    status, duration, run_dir = (
                        _run_sensitivity(
                            args, resolved,
                            seed,
                            'deadline',
                            factor))
                    records.append({
                        'stage':
                            'deadline_sensitivity',
                        'case_id':
                            _sensitivity_case_id(
                                'deadline',
                                factor),
                        'seed': seed,
                        'status': status,
                        'duration_seconds':
                            duration,
                        'output_dir':
                            str(run_dir),
                    })
                    if status == 'failed':
                        failed = True
                        if args.stop_on_error:
                            raise RuntimeError(
                                'Stopping after failed deadline evaluation')

            for samples in MC_SAMPLE_SIZES:
                for seed in resolved['seeds']:
                    status, duration, run_dir = (
                        _run_sensitivity(
                            args, resolved,
                            seed,
                            'mc',
                            samples))
                    records.append({
                        'stage':
                            'mc_sensitivity',
                        'case_id':
                            _sensitivity_case_id(
                                'mc',
                                samples),
                        'seed': seed,
                        'status': status,
                        'duration_seconds':
                            duration,
                        'output_dir':
                            str(run_dir),
                    })
                    if status == 'failed':
                        failed = True
                        if args.stop_on_error:
                            raise RuntimeError(
                                'Stopping after failed MC evaluation')

        run_scheduler = (
            args.profile == 'reviewer'
            and not args.skip_scheduler_benchmark
            and not args.only)
        if run_scheduler and not failed:
            status, duration, output_dir = (
                _run_scheduler(args, root))
            records.append({
                'stage':
                    'scheduler_benchmark',
                'case_id':
                    'scheduler_sup_heft_edf',
                'seed': '',
                'status': status,
                'duration_seconds':
                    duration,
                'output_dir':
                    str(output_dir),
            })
            if status == 'failed':
                failed = True

    except KeyboardInterrupt:
        interrupted = True
        print(
            '\nInterrupted. Completed runs remain resumable.')
    except RuntimeError as exc:
        fatal_error = True
        print(str(exc))

    _write_summary(root, records)

    counts = {}
    for row in records:
        counts[row['status']] = (
            counts.get(row['status'], 0)
            + 1)
    print(
        '\nPipeline summary: %s'
        % counts)
    print(
        'Saved: %s'
        % (
            root
            / 'pipeline_summary.json'))
    print(
        'After all stages complete, run exactly once:\n'
        '    python plot_new.py')

    any_failed_record = any(
        row.get('status') == 'failed'
        for row in records)
    if interrupted:
        return 130
    if fatal_error or failed or any_failed_record:
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
