import argparse
import ast
import csv
import datetime
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path


PIPELINE_VERSION = 'reviewer-complete-one-pass-v45.0'
EXPECTED_TRAIN_PROTOCOL = 'reviewer-complete-eft-v45'
CAPACITY_STRESS_DESIGN_VERSION = 'capacity-stress-v7'
CORE_SEEDS = [11, 23, 37, 41, 53]
SECONDARY_SEEDS = [11, 23, 37]
DEADLINE_FACTORS = [1.5, 2.0, 2.5, 3.0]
MC_SAMPLE_SIZES = [100, 500, 2000, 5000]
SCRIPT_DIR = Path(__file__).resolve().parent


TRAINING_CASES = [
    {
        'case_id': 'complete_maddpg_full_sup',
        'mode': 'full',
        'algo': 'MADDPG',
        'scheduler': 'SUP',
        'seed_policy': 'core',
        'description':
            'Proposed MADDPG + Forecast-MC + SUP',
    },
    {
        'case_id': 'baseline_mappo_fixed_sup',
        'mode': 'pure',
        'algo': 'MAPPO',
        'scheduler': 'SUP',
        'seed_policy': 'core',
        'description':
            'MAPPO-based fixed-capacity baseline',
    },
    {
        'case_id': 'control_prediction_maddpg_fixed_sup',
        'mode': 'pure',
        'algo': 'PRED_MADDPG',
        'scheduler': 'SUP',
        'seed_policy': 'core',
        'description':
            'Prediction-augmented MADDPG baseline',
    },
    {
        'case_id': 'engine_mappo_full_sup',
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
CHECK_CASE_ID = 'complete_maddpg_full_sup'
CAPACITY_STRESS_CASES = [
    {
        'case_id': 'stress_fixed_capacity_maddpg_sup',
        'mode': 'pure',
        'algo': 'PRED_MADDPG',
        'scheduler': 'SUP',
        'description':
            'Forecast-visible fixed capacity',
    },
    {
        'case_id': 'stress_forecast_mc_maddpg_sup',
        'mode': 'full',
        'algo': 'MADDPG',
        'scheduler': 'SUP',
        'description':
            'Forecast-MC temporal capacity redistribution',
    },
]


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
        '--max-episode-len',
        type=int, default=25,
        help=(
            'Decision slots per training episode. Every slot receives a new '
            '30-workflow batch and its aligned forecast/capacity entry.'))
    parser.add_argument(
        '--forecast-periods', type=int, default=288,
        help='Must be exactly 288 for the paper protocol.')
    parser.add_argument(
        '--plots-dir',
        default=None,
        help=(
            'Output root. Defaults to ./learning_curves_v45_check/ for '
            '--profile check and ./learning_curves_v45/ otherwise.'))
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
        '--plot-script',
        default='plot_new.py',
        help=(
            'Integrated paper-figure generator invoked after a complete '
            'reviewer pipeline.'))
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
        '--periodic-eval-episodes', type=int, default=0,
        help=(
            'Must be 0. Held-out data are evaluated once using the final '
            'checkpoint after training.'))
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
        '--stress-edge-capacity',
        type=float, default=520.0,
        help=(
            'Common mean edge-capacity budget used only by the '
            'capacity-stress stage.'))
    parser.add_argument(
        '--stress-capacity-target-cv',
        type=float, default=0.10,
        help=(
            'Disclosed target temporal coefficient of variation used only '
            'by the equal-budget capacity-stress stage.'))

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
        dest='stop_on_error',
        action='store_true',
        default=True,
        help=(
            'Stop immediately after the first failed stage (default).'))
    parser.add_argument(
        '--continue-on-error',
        dest='stop_on_error',
        action='store_false',
        help=(
            'Continue independent runs after a failure; not recommended '
            'for the formal one-pass rerun.'))
    parser.add_argument(
        '--skip-sensitivity',
        action='store_true',
        default=False)
    parser.add_argument(
        '--skip-scheduler-benchmark',
        action='store_true',
        default=False)
    parser.add_argument(
        '--skip-capacity-stress',
        action='store_true',
        default=False)
    parser.add_argument(
        '--capacity-stress-only',
        action='store_true',
        default=False,
        help=(
            'Run only the reproducibility audit and the two capacity-stress '
            'arms; skip nominal training, sensitivity and scheduling.'))
    parser.add_argument(
        '--skip-final-plots',
        action='store_true',
        default=False,
        help=(
            'Do not invoke plot_new.py after a complete reviewer run.'))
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


def _resolve_project_input(
        explicit, relative_candidates,
        label):
    if explicit:
        path = (
            Path(explicit)
            .expanduser()
            .resolve())
        if not path.is_file():
            raise FileNotFoundError(
                '%s input not found: %s'
                % (
                    label,
                    path))
        return str(path)

    roots = [
        SCRIPT_DIR,
        *SCRIPT_DIR.parents,
    ]
    checked = []
    for root in roots:
        for relative in (
                relative_candidates):
            candidate = (
                root / relative)
            checked.append(
                str(candidate))
            if candidate.is_file():
                return str(
                    candidate.resolve())
    raise FileNotFoundError(
        'Released %s input was not found. '
        'Pass its path explicitly. Searched:\n  %s'
        % (
            label,
            '\n  '.join(checked)))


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


def _validate_train_script_protocol(script_path):
    """Reject a stale train.py before launching any expensive experiment."""
    path = Path(script_path)
    if not path.is_absolute():
        path = (SCRIPT_DIR / path).resolve()
    if not path.is_file():
        raise FileNotFoundError(
            'Training script not found: %s' % path)
    try:
        tree = ast.parse(
            path.read_text(encoding='utf-8'),
            filename=str(path))
    except (OSError, SyntaxError) as exc:
        raise RuntimeError(
            'Cannot inspect training script %s: %s'
            % (path, exc))
    declared = None
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if not any(
                isinstance(target, ast.Name)
                and target.id == 'TRAINING_PROTOCOL'
                for target in node.targets):
            continue
        if isinstance(node.value, ast.Constant):
            declared = node.value.value
        break
    if declared != EXPECTED_TRAIN_PROTOCOL:
        raise RuntimeError(
            'Training script %s declares protocol %r; run_all.py requires '
            '%r. Replace the stale train.py before starting the rerun.'
            % (
                path,
                declared,
                EXPECTED_TRAIN_PROTOCOL))
    return path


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
            != 'completed'
            or completed.get(
                'experiment_protocol_version')
            != expected.get(
                'experiment_protocol_version')):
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
        'max_episode_len':
            int(args.max_episode_len),
        'forecast_periods': int(args.forecast_periods),
        'reported_checkpoint': 'final',
        'periodic_heldout_evaluation': False,
        'num_units': int(args.num_units),
        'num_cpu': (
            1
            if case['algo'].upper() == 'RANDOMOFFLOAD'
            else int(args.num_cpu)),
        'save_rate': int(args.save_rate),
        'checkpoint_rate':
            int(resolved['checkpoint_rate']),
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
        'periodic_eval_episodes': int(args.periodic_eval_episodes),
        'deep_debug_every': 0,
        'skip_run_plot': True,
        'save_best_checkpoint': False,
        'deadline_model': 'eft-factor',
        'deadline_factor': 2.5,
        'mc_samples': 2000,
        'stress_capacity_target_cv':
            0.0,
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
    else:
        expected[
            'disable_reactive_fallback'] = False

    expected[
        'capacity_input_requirement'] = {
            'pure': (
                'forecast'
                if case['algo'].upper()
                == 'PRED_MADDPG'
                else 'none'),
            'forecast': 'forecast',
            'full': (
                'forecast+mc-no-borrowing'
                if case.get(
                    'disable_resource_borrowing')
                else 'forecast+mc'),
        }[case['mode']]
    expected['trace_input'] = (
        args.trace_input)
    expected[
        'trace_input_sha256'] = (
            _sha256_file(
                args.trace_input)
            if args.trace_input
            else None)
    # The same demand series supplies the realized decision-period workload
    # intensity to every arm, including pure fixed-capacity controls.  Keep it
    # separate from forecast visibility so a stale or different demand trace
    # can never be silently reused.
    expected['demand_input'] = (
        args.forecast_input)
    expected[
        'demand_input_sha256'] = (
            _sha256_file(
                args.forecast_input)
            if args.forecast_input
            else None)
    uses_forecast = (
        expected[
            'capacity_input_requirement']
        != 'none')
    expected['forecast_input'] = (
        args.forecast_input
        if uses_forecast
        else None)
    expected[
        'forecast_input_sha256'] = (
            _sha256_file(
                args.forecast_input)
            if (
                uses_forecast
                and args.forecast_input)
            else None)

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
        case_id=None,
        fixed_edge_capacity=None,
        stress_capacity_target_cv=0.0):
    algo = case['algo'].upper()
    capacity_budget = (
        float(args.fixed_edge_capacity)
        if fixed_edge_capacity is None
        else float(fixed_edge_capacity))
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
        '--max-episode-len',
        str(args.max_episode_len),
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
        str(capacity_budget),
        '--stress-capacity-target-cv',
        str(float(stress_capacity_target_cv)),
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
        '--periodic-eval-episodes',
        str(args.periodic_eval_episodes),
        '--forecast-periods',
        str(args.forecast_periods),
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

    command.append(
        '--no-save-best-checkpoint')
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
    if args.trace_input:
        command.extend([
            '--trace-input',
            args.trace_input])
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


def _sha256_file(path):
    path = Path(path)
    if not path.is_absolute():
        path = (
            SCRIPT_DIR / path).resolve()
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(
                lambda: stream.read(
                    1024 * 1024),
                b''):
            digest.update(chunk)
    return digest.hexdigest()


def _capacity_stress_expected(
        args, resolved, case, seed):
    expected = {
        'experiment_protocol_version':
            EXPECTED_TRAIN_PROTOCOL,
        'algo': case['algo'],
        'mode': case['mode'],
        'scheduler': 'SUP',
        'seed': int(seed),
        'num_episodes':
            int(resolved['episodes']),
        'max_episode_len':
            int(args.max_episode_len),
        'num_units': int(args.num_units),
        'num_cpu': int(args.num_cpu),
        'save_rate': int(args.save_rate),
        'checkpoint_rate':
            int(resolved['checkpoint_rate']),
        'fixed_edge_capacity_budget':
            float(args.stress_edge_capacity),
        'stress_capacity_target_cv':
            float(
                args.stress_capacity_target_cv),
        'capacity_input_requirement': (
            'forecast'
            if case['mode'] == 'pure'
            else 'forecast+mc'),
        'offloading_learner_implementation':
            'MADDPGAgentTrainer',
        'edge_capacity_ceiling':
            float(args.edge_capacity_ceiling),
        'cloud_capacity':
            float(args.cloud_capacity),
        'provisioning_horizon_slots':
            int(args.provisioning_horizon),
        'mc_samples': 2000,
        'mc_seed': 20260719,
        'deadline_model': 'eft-factor',
        'deadline_factor': 2.5,
        'disable_resource_borrowing': False,
        'disable_reactive_fallback': False,
        'batch_size': int(args.batch_size),
        'warmup_steps':
            int(args.warmup_steps),
        'update_every':
            int(resolved['update_every']),
        'actor_lr': float(args.actor_lr),
        'critic_lr': float(args.critic_lr),
        'policy_delay':
            int(args.policy_delay),
        'epsilon': float(args.epsilon),
        'min_epsilon':
            float(args.min_epsilon),
        'exploration_fraction':
            float(args.exploration_fraction),
        'periodic_eval_episodes': int(args.periodic_eval_episodes),
        'forecast_periods': int(args.forecast_periods),
        'reported_checkpoint': 'final',
        'periodic_heldout_evaluation': False,
        'deep_debug_every': 0,
        'skip_run_plot': True,
        'save_best_checkpoint': False,
        'evaluation_only': False,
        'trace_input':
            args.trace_input,
        'trace_input_sha256': (
            _sha256_file(
                args.trace_input)
            if args.trace_input
            else None),
        'forecast_input':
            args.forecast_input,
        'forecast_input_sha256': (
            _sha256_file(
                args.forecast_input)
            if args.forecast_input
            else None),
        'demand_input':
            args.forecast_input,
        'demand_input_sha256': (
            _sha256_file(
                args.forecast_input)
            if args.forecast_input
            else None),
    }
    return expected


def _validate_capacity_stress_profile(
        profile, args):
    if not isinstance(profile, dict):
        raise RuntimeError(
            'Capacity preflight did not produce valid JSON.')
    expected = {
        'experiment_protocol_version':
            EXPECTED_TRAIN_PROTOCOL,
        'algo': 'MADDPG',
        'mode': 'full',
        'capacity_input_requirement':
            'forecast+mc',
    }
    mismatches = [
        key for key, value in expected.items()
        if profile.get(key) != value]
    if mismatches:
        raise RuntimeError(
            'Capacity preflight has unexpected fields: %s'
            % ', '.join(mismatches))
    expected_demand_sha = (
        _sha256_file(args.forecast_input)
        if args.forecast_input
        else None)
    if (
            profile.get('forecast_input_sha256')
            != expected_demand_sha
            or profile.get('demand_input_sha256')
            != expected_demand_sha):
        raise RuntimeError(
            'Capacity preflight did not use the requested aligned demand '
            'and forecast input.')

    budget = float(
        args.stress_edge_capacity)
    values = {
        'mean': float(
            profile.get(
                'mapped_mc_mean',
                float('nan'))),
        'std': float(
            profile.get(
                'mapped_mc_std',
                float('nan'))),
        'cv': float(
            profile.get(
                'mapped_mc_cv',
                float('nan'))),
        'min': float(
            profile.get(
                'mapped_mc_min',
                float('nan'))),
        'max': float(
            profile.get(
                'mapped_mc_max',
                float('nan'))),
    }
    if not all(
            math.isfinite(value)
            for value in values.values()):
        raise RuntimeError(
            'Capacity preflight contains non-finite profile statistics.')
    if not math.isclose(
            values['mean'],
            budget,
            rel_tol=1e-6,
            abs_tol=1e-4):
        raise RuntimeError(
            'Forecast-MC mean %.6f does not match the fixed budget %.6f.'
            % (
                values['mean'],
                budget))
    for field in (
            'mapped_mc_training_mean',
            'mapped_mc_heldout_mean'):
        split_mean = float(
            profile.get(field, float('nan')))
        if (
                not math.isfinite(split_mean)
                or not math.isclose(
                    split_mean,
                    budget,
                    rel_tol=1e-6,
                    abs_tol=1e-4)):
            raise RuntimeError(
                '%s %.6f does not match the common budget %.6f.'
                % (field, split_mean, budget))
    realized_std = float(
        profile.get(
            'realized_demand_std',
            float('nan')))
    forecast_mae = float(
        profile.get(
            'forecast_mae',
            float('nan')))
    if (
            not math.isfinite(realized_std)
            or realized_std <= 1e-12):
        raise RuntimeError(
            'The aligned realized-demand sequence is constant or invalid.')
    if not math.isfinite(forecast_mae):
        raise RuntimeError(
            'The aligned forecast error is missing or non-finite.')
    if (
            values['min'] < 1.0 - 1e-6
            or values['max']
            > float(
                args.edge_capacity_ceiling)
            + 1e-6):
        raise RuntimeError(
            'Forecast-MC profile violates the declared capacity bounds.')
    target_cv = float(
        args.stress_capacity_target_cv)
    if (
            target_cv > 0.0
            and (
                values['cv']
                < 0.90 * target_cv
                or values['cv']
                > 1.10 * target_cv)):
        raise RuntimeError(
            'Forecast-MC stress profile does not match the disclosed '
            'target: requested CV=%.4f, observed CV=%.4f.'
            % (
                target_cv,
                values['cv']))
    forecast_min = float(
        profile.get(
            'forecast_observation_train_min',
            float('nan')))
    forecast_max = float(
        profile.get(
            'forecast_observation_train_max',
            float('nan')))
    if (
            not math.isfinite(
                forecast_min)
            or not math.isfinite(
                forecast_max)
            or forecast_max
            - forecast_min
            <= 1e-12):
        raise RuntimeError(
            'The training forecast is constant or non-finite; '
            'the policy forecast feature would be uninformative.')
    print(
        'Capacity preflight passed: '
        'mean={mean:.3f}, std={std:.3f}, '
        'CV={cv:.4f}, min={min:.3f}, max={max:.3f}'
        .format(**values))


def _capacity_stress_design(
        args, resolved, profile):
    return {
        'runner_version':
            CAPACITY_STRESS_DESIGN_VERSION,
        'integrated_in_run_all': True,
        'pipeline_version':
            PIPELINE_VERSION,
        'case_ids': [
            case['case_id']
            for case in
            CAPACITY_STRESS_CASES],
        'cases': [
            {
                'case_id':
                    case['case_id'],
                'algo': case['algo'],
                'mode': case['mode'],
                'label':
                    case['description'],
            }
            for case in
            CAPACITY_STRESS_CASES
        ],
        'seeds': [
            int(seed)
            for seed in
            resolved['seeds']],
        'train_script':
            str(
                Path(
                    args.train_script)),
        'train_script_sha256':
            _sha256_file(
                args.train_script),
        'num_episodes':
            int(resolved['episodes']),
        'max_episode_len':
            int(args.max_episode_len),
        'forecast_periods': int(args.forecast_periods),
        'reported_checkpoint': 'final',
        'periodic_heldout_evaluation': False,
        'workflow_forecast_capacity_alignment': (
            'one new 30-workflow batch, one aggregate forecast entry, and '
            'one capacity entry per decision slot'),
        'common_mean_edge_capacity':
            float(
                args.stress_edge_capacity),
        'stress_capacity_target_cv':
            float(
                args.stress_capacity_target_cv),
        'edge_capacity_ceiling':
            float(
                args.edge_capacity_ceiling),
        'cloud_capacity':
            float(args.cloud_capacity),
        'provisioning_horizon':
            int(
                args.provisioning_horizon),
        'mc_samples': 2000,
        'mc_seed': 20260719,
        'deadline_factor': 2.5,
        'resource_borrowing': True,
        'reactive_fallback': True,
        'forecast_input_argument': (
            str(
                Path(
                    args.forecast_input)
                .expanduser()
                .resolve())
            if args.forecast_input
            else None),
        'forecast_input_sha256': (
            _sha256_file(
                args.forecast_input)
            if args.forecast_input
            else None),
        'demand_input_argument': (
            str(
                Path(
                    args.forecast_input)
                .expanduser()
                .resolve())
            if args.forecast_input
            else None),
        'demand_input_sha256': (
            _sha256_file(
                args.forecast_input)
            if args.forecast_input
            else None),
        'trace_input_argument': (
            args.trace_input),
        'trace_input_sha256': (
            _sha256_file(
                args.trace_input)
            if args.trace_input
            else None),
        'training_budget_and_hyperparameters': {
            'num_episodes':
                int(resolved['episodes']),
            'max_episode_len':
                int(args.max_episode_len),
            'total_environment_interactions':
                int(resolved['episodes'])
                * int(args.max_episode_len),
            'num_units':
                int(args.num_units),
            'num_cpu':
                int(args.num_cpu),
            'save_rate':
                int(args.save_rate),
            'checkpoint_rate':
                int(
                    resolved[
                        'checkpoint_rate']),
            'batch_size':
                int(args.batch_size),
            'warmup_steps':
                int(args.warmup_steps),
            'update_every':
                int(
                    resolved[
                        'update_every']),
            'actor_lr':
                float(args.actor_lr),
            'critic_lr':
                float(args.critic_lr),
            'policy_delay':
                int(args.policy_delay),
            'epsilon':
                float(args.epsilon),
            'min_epsilon':
                float(args.min_epsilon),
            'exploration_fraction':
                float(
                    args.exploration_fraction),
            'forecast_periods': int(args.forecast_periods),
            'periodic_eval_episodes': 0,
            'save_best_checkpoint': False,
        },
        'fairness_rule': (
            'Both arms use MADDPGAgentTrainer and receive the same cached '
            'forecast. The fixed arm holds the common mean capacity constant; '
            'the Forecast-MC arm only redistributes that mean over time. '
            'Workload, seeds, hard ceiling, cloud capacity, fallback, '
            'borrowing and optimization budget are identical.'),
        'capacity_profile_preflight':
            profile,
        'created_at':
            datetime.datetime.now()
            .isoformat(
                timespec='seconds'),
    }


def _write_capacity_stress_design(
        root, payload):
    path = (
        root
        / 'capacity_stress_design.json')
    immutable_keys = [
        'runner_version',
        'case_ids',
        'cases',
        'seeds',
        'train_script_sha256',
        'num_episodes',
        'max_episode_len',
        'forecast_periods',
        'reported_checkpoint',
        'periodic_heldout_evaluation',
        'workflow_forecast_capacity_alignment',
        'common_mean_edge_capacity',
        'stress_capacity_target_cv',
        'edge_capacity_ceiling',
        'cloud_capacity',
        'provisioning_horizon',
        'mc_samples',
        'mc_seed',
        'deadline_factor',
        'resource_borrowing',
        'reactive_fallback',
        'forecast_input_argument',
        'forecast_input_sha256',
        'demand_input_argument',
        'demand_input_sha256',
        'trace_input_argument',
        'trace_input_sha256',
        'training_budget_and_hyperparameters',
    ]
    if path.exists():
        existing = _read_json(path)
        mismatches = [
            key for key in
            immutable_keys
            if (
                not isinstance(
                    existing, dict)
                or existing.get(key)
                != payload.get(key))]
        if mismatches:
            raise RuntimeError(
                'Existing capacity-stress output uses a different design '
                '(%s). Use a new --plots-dir or archive the old directory.'
                % ', '.join(mismatches))
        return
    path.write_text(
        json.dumps(
            payload,
            indent=2,
            ensure_ascii=False),
        encoding='utf-8')


def _run_capacity_stress(
        args, resolved, root):
    """Run the integrated equal-budget two-arm capacity-stress experiment."""
    if args.skip_capacity_stress:
        return 'skipped', 0.0, root
    if args.only and not args.capacity_stress_only:
        return 'skipped', 0.0, root

    print(
        '\nCAPACITY STRESS: forecast-visible fixed capacity '
        'versus equal-mean Forecast-MC')
    profile_path = (
        root / 'capacity_profile_preflight.json')
    preflight = _base_command(
        args,
        resolved,
        CAPACITY_STRESS_CASES[1],
        resolved['seeds'][0],
        fixed_edge_capacity=
            args.stress_edge_capacity,
        stress_capacity_target_cv=
            args.stress_capacity_target_cv)
    preflight.extend([
        '--capacity-inputs-only',
        '--capacity-profile-output',
        str(profile_path),
    ])
    print(
        'Capacity-profile preflight')
    preflight_status, preflight_duration = (
        _execute(
            preflight,
            args.dry_run))
    if preflight_status == 'failed':
        return (
            'failed',
            preflight_duration,
            root)

    if not args.dry_run:
        profile = _read_json(
            profile_path)
        _validate_capacity_stress_profile(
            profile, args)
        _write_capacity_stress_design(
            root,
            _capacity_stress_design(
                args, resolved, profile))

    total_duration = preflight_duration
    failed = False
    completed_or_skipped = 0
    executed_runs = 0
    for case in CAPACITY_STRESS_CASES:
        for seed in resolved['seeds']:
            run_dir = _run_dir(
                root,
                case['case_id'],
                case['algo'],
                case['mode'],
                case['scheduler'],
                seed)
            expected = (
                _capacity_stress_expected(
                    args, resolved,
                    case, seed))
            if (
                    not args.rerun_completed
                    and _is_completed_matching(
                        run_dir, expected)):
                print(
                    'SKIP matching completed capacity-stress run: '
                    '%s seed=%d'
                    % (
                        case['case_id'],
                        seed))
                completed_or_skipped += 1
                continue

            print(
                '\nSTRESS [%s] seed=%d | %s'
                % (
                    case['case_id'],
                    seed,
                    case['description']))
            command = _base_command(
                args,
                resolved,
                case,
                seed,
                fixed_edge_capacity=
                    args.stress_edge_capacity,
                stress_capacity_target_cv=
                    args.stress_capacity_target_cv)
            status, duration = _execute(
                command, args.dry_run)
            executed_runs += 1
            total_duration += duration
            if status == 'failed':
                failed = True
                if args.stop_on_error:
                    return (
                        'failed',
                        total_duration,
                        root)
            else:
                completed_or_skipped += 1

    if failed:
        return (
            'failed',
            total_duration,
            root)
    return (
        'dry-run'
        if args.dry_run
        else (
            'skipped'
            if executed_runs == 0
            else 'completed'),
        total_duration,
        root)


def _checkpoint_prefix_exists(
        path):
    path = Path(path)
    if path.is_dir():
        return any(
            item.is_file()
            for item in path.glob('*'))
    return (
        path.is_file()
        or Path(
            str(path)
            + '.index').is_file()
        or Path(
            str(path)
            + '.meta').is_file())


def _checkpoint_for_proposed(
        args, seed):
    run_dir = _run_dir(
        args.plots_dir,
        'complete_maddpg_full_sup',
        'MADDPG',
        'full',
        'SUP',
        seed)
    final_prefix = (
        run_dir
        / 'checkpoints'
        / 'model')

    # Protocol-v45 pre-specifies the full-budget final checkpoint. Never fall
    # back to a validation/test-selected or training-window-selected model.
    if _checkpoint_prefix_exists(
            final_prefix):
        return final_prefix
    raise FileNotFoundError(
        'No final checkpoint found for proposed seed %d: %s'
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

    checkpoint = (
        Path('<dry-run-checkpoint>')
        if args.dry_run
        else _checkpoint_for_proposed(
            args, seed))

    expected = {
        'experiment_protocol_version':
            EXPECTED_TRAIN_PROTOCOL,
        'evaluation_only': True,
        'seed': int(seed),
        'algo': 'MADDPG',
        'mode': 'full',
        'scheduler': 'SUP',
        'deadline_model': 'eft-factor',
        'num_episodes': 1,
        'forecast_periods': int(args.forecast_periods),
        'periodic_eval_episodes': 0,
        'save_best_checkpoint': False,
        'reported_checkpoint': 'final',
        'periodic_heldout_evaluation': False,
        'load_dir': str(checkpoint),
        'capacity_input_requirement':
            'forecast+mc',
        'offloading_learner_implementation':
            'MADDPGAgentTrainer',
        'fixed_edge_capacity_budget':
            float(args.fixed_edge_capacity),
        'stress_capacity_target_cv':
            0.0,
        'disable_resource_borrowing':
            False,
        'disable_reactive_fallback':
            False,
        'mc_seed': 20260719,
        'trace_input':
            args.trace_input,
        'trace_input_sha256': (
            _sha256_file(
                args.trace_input)
            if args.trace_input
            else None),
        'forecast_input':
            args.forecast_input,
        'forecast_input_sha256': (
            _sha256_file(
                args.forecast_input)
            if args.forecast_input
            else None),
        'demand_input':
            args.forecast_input,
        'demand_input_sha256': (
            _sha256_file(
                args.forecast_input)
            if args.forecast_input
            else None),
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


def _run_final_plots(
        args, root):
    command = [
        sys.executable,
        args.plot_script,
        '--plots-dir',
        str(root),
    ]
    print(
        '\nFINAL FIGURES AND TABLES')
    status, duration = _execute(
        command,
        args.dry_run)
    print(
        '%s in %.2f minutes'
        % (
            status.upper(),
            duration / 60.0))
    return (
        status,
        duration,
        root / 'paper_figures')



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
        'capacity_stress': {
            'enabled':
                not bool(
                    args.skip_capacity_stress),
            'case_ids': [
                'stress_fixed_capacity_maddpg_sup',
                'stress_forecast_mc_maddpg_sup',
            ],
            'shared_forecast_access': True,
            'common_mean_edge_capacity':
                float(
                    args.stress_edge_capacity),
            'target_temporal_cv':
                float(
                    args.stress_capacity_target_cv),
            'seeds': [
                int(seed)
                for seed in resolved['seeds']],
            'interpretation': (
                'separate equal-budget binding-capacity diagnostic; '
                'not a replacement for nominal provisioning results'),
        },
        'statistical_unit':
            'independent training seed',
        'model_selection_protocol': {
            'reported_checkpoint': 'final',
            'training_budget_pre_specified': True,
            'periodic_heldout_evaluation': False,
            'best_checkpoint_selection': False,
            'heldout_access': (
                'one deterministic 144-period evaluation after training'),
        },
        'decision_period_protocol': {
            'forecast_periods': int(args.forecast_periods),
            'episode_horizon':
                int(args.max_episode_len),
            'workflows_per_slot': 30,
            'workflows_per_actor_per_slot': 5,
            'input_alignment': (
                'decision slot t jointly consumes workflow batch t, '
                'aggregate forecast t, and capacity t'),
            'held_out_periods_per_seed': 144,
            'held_out_repetition': False,
        },
        'core_training_runs':
            sum(
                len(item['seeds'])
                for item in training_plan),
        'sensitivity_evaluation_runs':
            (
                0
                if (
                    args.skip_sensitivity
                    or args.capacity_stress_only
                    or args.only)
                else len(resolved['seeds'])
                * (
                    len(DEADLINE_FACTORS)
                    + len(MC_SAMPLE_SIZES))),
        'capacity_stress_training_runs': (
            0
            if (
                args.skip_capacity_stress
                or (
                    args.only
                    and not args.capacity_stress_only))
            else 2 * len(
                resolved['seeds'])),
    }
    plan_path = (
        root / 'reviewer_run_plan.json')
    if plan_path.is_file():
        existing = _read_json(
            plan_path)
        existing_version = (
            existing.get('pipeline_version')
            if isinstance(existing, dict)
            else None)
        if existing_version != PIPELINE_VERSION:
            raise RuntimeError(
                'Existing output root belongs to pipeline %r, not %r. '
                'Use the new default learning_curves_v45 directory or '
                'choose another --plots-dir.'
                % (existing_version, PIPELINE_VERSION))
    plan_path.write_text(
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
    _validate_train_script_protocol(
        args.train_script)
    if args.plots_dir is None:
        args.plots_dir = (
            './learning_curves_v45_check/'
            if args.profile == 'check'
            else './learning_curves_v45/')
    if not args.dry_run:
        args.trace_input = (
            _resolve_project_input(
                args.trace_input,
                [
                    Path('data')
                    / 'MAjobinput.csv',
                    Path('MAjobinput.csv'),
                ],
                'aggregate MARL trace'))
        args.forecast_input = (
            _resolve_project_input(
                args.forecast_input,
                [
                    Path('data')
                    / 'lambda.csv',
                    Path('data')
                    / 'processed'
                    / 'lambda.csv',
                    Path('lambda.csv'),
                ],
                'forecast'))
    resolved = _resolved(args)
    if args.provisioning_horizon != 2:
        raise ValueError(
            '--provisioning-horizon must be 2')
    if resolved['episodes'] <= 0:
        raise ValueError(
            '--num-episodes must be positive')
    if args.max_episode_len != 25:
        raise ValueError(
            '--max-episode-len must be 25 for the paper protocol')
    if int(args.forecast_periods) != 288:
        raise ValueError(
            '--forecast-periods must be exactly 288 for the paper protocol')
    if int(args.periodic_eval_episodes) != 0:
        raise ValueError(
            '--periodic-eval-episodes must be 0: held-out data are evaluated '
            'once using the final checkpoint')
    if args.actor_lr <= 0:
        raise ValueError(
            '--actor-lr must be positive')
    if args.critic_lr <= 0:
        raise ValueError(
            '--critic-lr must be positive')
    if args.stress_edge_capacity <= 0.0:
        raise ValueError(
            '--stress-edge-capacity must be positive')
    if (
            args.stress_edge_capacity
            > args.edge_capacity_ceiling):
        raise ValueError(
            '--stress-edge-capacity must not exceed '
            '--edge-capacity-ceiling')
    if not 0.0 <= args.stress_capacity_target_cv <= 0.5:
        raise ValueError(
            '--stress-capacity-target-cv must be in [0, 0.5]')
    if (
            args.capacity_stress_only
            and args.skip_capacity_stress):
        raise ValueError(
            '--capacity-stress-only and --skip-capacity-stress '
            'cannot be used together')
    if args.capacity_stress_only and args.only:
        raise ValueError(
            '--capacity-stress-only cannot be combined with --only')

    root = Path(
        args.plots_dir).resolve()
    root.mkdir(
        parents=True, exist_ok=True)

    training_cases = (
        []
        if args.capacity_stress_only
        else _selected_training_cases(args))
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
            or args.only
            or args.capacity_stress_only)
        else len(resolved['seeds'])
        * (
            len(DEADLINE_FACTORS)
            + len(MC_SAMPLE_SIZES)))
    planned_capacity_stress = (
        0
        if (
            args.skip_capacity_stress
            or (
                args.only
                and not args.capacity_stress_only))
        else 2 * len(
            resolved['seeds']))

    print(
        'Pipeline started at %s'
        % datetime.datetime.now()
        .strftime('%Y-%m-%d %H:%M:%S'))
    print(
        'Version: %s'
        % PIPELINE_VERSION)
    print(
        'Nominal training runs: %d | '
        'capacity-stress runs: %d | '
        'checkpoint evaluations: %d'
        % (
            planned_training,
            planned_capacity_stress,
            planned_sensitivity))
    print(
        'Core seeds: %s'
        % resolved['seeds'])
    print(
        'Default execution order: training -> capacity stress -> '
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

        if not failed:
            status, duration, stress_dir = (
                _run_capacity_stress(
                    args, resolved, root))
            records.append({
                'stage': 'capacity_stress',
                'case_id':
                    'equal_budget_capacity_stress',
                'seed': (
                    ','.join(
                        str(seed)
                        for seed in
                        resolved['seeds'])),
                'status': status,
                'duration_seconds':
                    duration,
                'output_dir':
                    str(stress_dir),
            })
            if status == 'failed':
                failed = True
                if args.stop_on_error:
                    raise RuntimeError(
                        'Stopping after failed capacity-stress stage')

        run_sensitivity = (
            args.profile == 'reviewer'
            and not args.skip_sensitivity
            and not args.only
            and not args.capacity_stress_only)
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
            and not args.only
            and not args.capacity_stress_only)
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

        run_final_plots = (
            args.profile == 'reviewer'
            and not args.only
            and not args.capacity_stress_only
            and not args.skip_final_plots
            and not args.skip_sensitivity
            and not args.skip_scheduler_benchmark
            and not args.skip_capacity_stress)
        if run_final_plots and not failed:
            status, duration, output_dir = (
                _run_final_plots(
                    args, root))
            records.append({
                'stage':
                    'final_figures_and_tables',
                'case_id':
                    'integrated_plot_new',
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
    if (
            not failed
            and not interrupted
            and not fatal_error):
        print(
            'All requested experiment, figure and table stages completed.')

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
