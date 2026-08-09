import argparse
import inspect
import hashlib
import json
import os
import pickle
import platform
import random
import sys
import time
from pathlib import Path


# ============================================================
# TensorFlow GPU configuration
# These variables must be set before importing TensorFlow.
# ============================================================

# Use the first visible NVIDIA GPU.
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')

# Allocate GPU memory gradually instead of reserving all VRAM at startup.
os.environ.setdefault('TF_FORCE_GPU_ALLOW_GROWTH', 'true')

# Keep TensorFlow informational output while suppressing excessive debug logs.
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '1')


import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow.compat.v1 as tf
import tf_slim as layers
import maddpg.common.tf_util as U
import maddpg.trainer.maddpg as maddpg_runtime
import multiagent.utils as multiagent_utils
from maddpg.trainer.maddpg import MADDPGAgentTrainer
from MAPPO import MAPPOAgentTrainer

try:
    from MADQN import MADQNAgentTrainer
except ImportError:
    MADQNAgentTrainer = None

try:
    import psutil
except ImportError:
    psutil = None


tf.disable_v2_behavior()
def make_gpu_session(num_cpu=4, gpu_id=0):
    """Create a TensorFlow 1.x session with explicit GPU support.

    GPU-compatible TensorFlow operations, including dense-layer matrix
    multiplication, softmax, loss calculation, backpropagation and Adam
    updates, are placed on the selected GPU automatically.

    Python environment interaction, NumPy operations and replay-buffer
    management remain on the CPU.
    """
    num_cpu = max(int(num_cpu), 1)
    gpu_id = int(gpu_id)

    config = tf.ConfigProto(
        allow_soft_placement=True,
        log_device_placement=False,
        inter_op_parallelism_threads=num_cpu,
        intra_op_parallelism_threads=num_cpu,
    )

    # Use only the selected visible GPU.
    config.gpu_options.visible_device_list = str(gpu_id)

    # Avoid TensorFlow reserving all GPU memory at process startup.
    config.gpu_options.allow_growth = True

    # TensorFlow's BFC allocator is appropriate for repeated RL updates.
    config.gpu_options.allocator_type = 'BFC'

    return tf.Session(config=config)


def print_runtime_devices():
    """Print TensorFlow CUDA visibility without creating a separate session."""
    built_with_cuda = bool(tf.test.is_built_with_cuda())
    visible_gpus = tf.config.list_physical_devices('GPU')

    print('TensorFlow version: %s' % tf.__version__)
    print('TensorFlow built with CUDA: %s' % built_with_cuda)
    print('Visible physical GPUs: %s' % visible_gpus)

    if not built_with_cuda:
        raise RuntimeError(
            'This TensorFlow installation was not built with CUDA support.'
        )

    if not visible_gpus:
        raise RuntimeError(
            'No CUDA GPU is visible to TensorFlow.'
        )

TRAINING_PROTOCOL = 'reviewer-complete-eft-v45'
REVIEWER_EXTENSION = 'reviewer-interventions-v45'
NOMINAL_DEADLINE_FACTOR = 2.5


class TeeLogger(object):
    def __init__(self, filename):
        self.terminal = sys.__stdout__
        self.log = open(filename, 'w', encoding='utf-8', buffering=1)

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def close(self):
        self.log.close()


def parse_args():
    parser = argparse.ArgumentParser(
        'Fair and reproducible multi-agent offloading experiments')

    parser.add_argument('--scenario', type=str, default='simple_reference')
    parser.add_argument('--max-episode-len', type=int, default=25)
    parser.add_argument('--num-episodes', type=int, default=8000)
    parser.add_argument('--num-adversaries', type=int, default=0)
    parser.add_argument('--good-policy', type=str, default='maddpg')
    parser.add_argument('--adv-policy', type=str, default='maddpg')

    # MADQN/backward-compatible base learning rate.
    parser.add_argument('--lr', type=float, default=1e-3)

    # Stable DDPG-family optimization: critic learns faster than actor, and the
    # actor is updated less frequently through --policy-delay.
    parser.add_argument(
        '--actor-lr', type=float, default=1e-4,
        help='Initial MADDPG/PRED_MADDPG/SADDPG actor learning rate.')
    parser.add_argument(
        '--critic-lr', type=float, default=3e-4,
        help='Initial MADDPG/PRED_MADDPG/SADDPG critic learning rate.')
    parser.add_argument(
        '--policy-delay', type=int, default=2,
        help=('Update the DDPG-family actor once every this many critic '
              'updates. Default 2 stabilizes policy improvement.'))

    parser.add_argument('--gamma', type=float, default=0.95)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--num-units', type=int, default=256)
    parser.add_argument('--warmup-steps', type=int, default=2000)
    parser.add_argument('--update-every', type=int, default=10)
    parser.add_argument('--target-tau', type=float, default=0.01)
    parser.add_argument('--grad-clip', type=float, default=0.5)
    parser.add_argument('--epsilon', type=float, default=0.25)
    parser.add_argument('--min-epsilon', type=float, default=0.02)
    parser.add_argument(
        '--exploration-fraction', type=float, default=0.15,
        help=('After warmup, decay epsilon from --epsilon to --min-epsilon '
              'over this fraction of the remaining training steps. '
              'MADDPG-family behavior uses deterministic actor modes plus '
              'this single epsilon-greedy exploration process.'))

    parser.add_argument('--exp-name', type=str, default='MADDPG')
    parser.add_argument('--save-dir', type=str, default='/tmp/policy/')
    parser.add_argument('--save-rate', type=int, default=100,
                        help='Metric aggregation interval in episodes')
    parser.add_argument('--checkpoint-rate', type=int, default=1000,
                        help=('Checkpoint interval in episodes; 0 saves only '
                              'the final model. Metrics are still saved at '
                              '--save-rate.'))
    parser.add_argument(
        '--save-best-checkpoint',
        dest='save_best_checkpoint',
        action='store_true',
        default=False,
        help=(
            'Unsupported by the final-checkpoint-only paper protocol. '
            'Checkpoint selection requires a separate validation split.'))
    parser.add_argument(
        '--no-save-best-checkpoint',
        dest='save_best_checkpoint',
        action='store_false',
        help='Disable best-model checkpoint saving.')
    parser.add_argument('--skip-run-plot', action='store_true', default=False,
                        help=('Skip the per-run preview PNG; the formal '
                              'multi-seed figures are generated by plot_new.py'))
    parser.add_argument('--load-dir', type=str, default='')
    parser.add_argument('--plots-dir', type=str, default='./learning_curves_v45/')
    parser.add_argument('--restore', action='store_true', default=False)
    parser.add_argument('--display', action='store_true', default=False)
    parser.add_argument('--benchmark', action='store_true', default=False)
    parser.add_argument('--benchmark-iters', type=int, default=10000)
    parser.add_argument('--benchmark-dir', type=str,
                        default='./benchmark_files/')

    parser.add_argument('--mode', choices=['pure', 'forecast', 'full'],
                        default='pure')
    parser.add_argument('--algo', type=str, default='MADDPG',
                        help=('MADDPG, MAPPO, PRED_MADDPG, RANDOMOFFLOAD, '
                              'SADDPG, or MADQN'))
    parser.add_argument(
        '--scheduler', choices=['SUP'], default='SUP',
        help=('Aggregate MARL does not execute DAG ordering. SUP is kept '
              'as the fixed scheduling-interface label; the actual SUP '
              'algorithm is evaluated separately on reconstructed DAGs.'))
    parser.add_argument('--disable-reactive-fallback', action='store_true',
                        default=False)
    parser.add_argument(
        '--disable-resource-borrowing',
        action='store_true',
        default=False,
        help=(
            'Keep the forecast visible but prevent standby-resource borrowing. '
            'The active edge capacity remains at the nominal per-edge budget, '
            'so this arm has the same mean resource budget as the other arms.'))
    parser.add_argument(
        '--mc-samples',
        type=int,
        default=2000,
        help='Number of Poisson samples used for each MC capacity quantile.')
    parser.add_argument(
        '--mc-seed',
        type=int,
        default=20260719,
        help='Fixed RNG seed used only by the offline MC capacity sampler.')
    parser.add_argument(
        '--deadline-model',
        choices=['eft-factor', 'legacy-seeded'],
        default='eft-factor',
        help=(
            'eft-factor: D = deadline_factor * nominal single-workflow EFT '
            'under the common fixed-edge budget; legacy-seeded preserves the '
            'older seeded 1-3 ms construction only for backward diagnostics.'))
    parser.add_argument(
        '--deadline-factor',
        type=float,
        default=NOMINAL_DEADLINE_FACTOR,
        help=(
            'Synthetic soft-deadline factor k in D = k * EFT. '
            'Values below 2.5 are stricter and values above 2.5 are looser.'))
    parser.add_argument(
        '--evaluation-only',
        action='store_true',
        default=False,
        help=(
            'Restore --load-dir and run held-out deterministic evaluation only; '
            'no replay insertion or optimizer update is performed.'))
    parser.add_argument(
        '--sensitivity-tag',
        type=str,
        default='',
        help='Human-readable intervention tag saved in the manifest.')

    parser.add_argument('--seed', type=int, default=11)
    parser.add_argument('--reward-scale', type=float, default=10.0,
                        help='One common reward divisor for every algorithm')
    parser.add_argument('--edge-capacity-ceiling', type=float, default=1500.0)
    parser.add_argument('--cloud-capacity', type=float, default=6000.0)
    parser.add_argument('--fixed-edge-capacity', type=float, default=800.0,
                        help=('Fixed edge capacity used by pure/PRED_MADDPG '
                              'and as the mean capacity of forecast mode'))
    parser.add_argument(
        '--stress-capacity-target-cv',
        type=float,
        default=0.0,
        help=(
            'Optional, explicitly disclosed capacity-stress intervention. '
            'A value above zero preserves the standardized temporal shape '
            'of the Forecast-MC plan while setting its target coefficient '
            'of variation before box/mean projection. Zero retains the '
            'nominal multiplicative mean-normalization used by the main '
            'experiments.'))
    parser.add_argument(
        '--capacity-inputs-only',
        action='store_true',
        default=False,
        help=(
            'Prepare and validate forecast/provisioning inputs, write a '
            'capacity-profile JSON file, and exit before environment or '
            'learner construction.'))
    parser.add_argument(
        '--capacity-profile-output',
        type=str,
        default='',
        help=(
            'Output JSON used with --capacity-inputs-only. By default it is '
            'written below --plots-dir.'))

    # MAPPO consumes the same /reward-scale transitions; no extra 1e-5 factor.
    parser.add_argument('--ppo-batch-size', type=int, default=2000)
    parser.add_argument('--ppo-minibatch-size', type=int, default=256)
    parser.add_argument('--ppo-clip', type=float, default=0.2)
    parser.add_argument('--ppo-epochs', type=int, default=4)
    parser.add_argument('--ppo-entropy-coef', type=float, default=0.01)
    parser.add_argument('--ppo-actor-lr', type=float, default=3e-4)
    parser.add_argument('--ppo-critic-lr', type=float, default=1e-3)
    parser.add_argument('--ppo-grad-clip', type=float, default=0.5)
    parser.add_argument('--ppo-target-kl', type=float, default=0.03)
    parser.add_argument('--gae-lambda', type=float, default=0.95)

    parser.add_argument('--forecast-input', type=str, default=None)
    parser.add_argument(
        '--trace-input',
        type=str,
        default=None,
        help=(
            'Explicit aggregate MARL workflow input. Its resolved path is '
            'forwarded to simple_reference.py through MECC_TRACE_INPUT so '
            'training and reproducibility checks cannot select different '
            'trace files.'))
    parser.add_argument('--forecast-periods', type=int, default=288)
    parser.add_argument('--num-cpu', type=int, default=4,
                        help=('TensorFlow CPU threads. Use 4 or 8 for faster '
                              'CPU training; use 1 for strict legacy timing'))
    parser.add_argument(
        '--provisioning-horizon', type=int, default=2,
        help=('Number of consecutive decision-period forecast/MC entries '
              'prefetched at one macro update. The paper setting is 2: the '
              'two entries are cached together, while each decision slot '
              'consumes its own aligned entry and workflow batch.'))
    parser.add_argument(
        '--deep-debug-every', type=int, default=20,
        help=('Read-only greedy-policy diagnostic cadence. Default 20 for '
              'direct/check runs. Set 0 to disable; run_all.py automatically '
              'uses 0 for figures/formal runs. This does not alter actions, '
              'replay, rewards, or optimization.'))
    parser.add_argument(
        '--periodic-eval-episodes', type=int, default=0,
        help=(
            'Must be 0 for the final-checkpoint-only paper protocol. The '
            'held-out 144 periods are evaluated once after training.'))
    return parser.parse_args()


def start_logging(arglist):
    os.makedirs(arglist.plots_dir, exist_ok=True)
    logger = TeeLogger(os.path.join(arglist.plots_dir, 'run.log'))
    sys.stdout = logger
    print('Logging to %s' % os.path.join(arglist.plots_dir, 'run.log'))
    return logger


def resolve_forecast_path(file_path=None):
    if file_path:
        resolved = Path(file_path).expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError('Forecast input not found: %s' % resolved)
        return resolved

    here = Path(__file__).resolve()
    candidates = []
    for parent in here.parents:
        candidates.extend([
            parent / 'data' / 'lambda.csv',
            parent / 'data' / 'processed' / 'lambda.csv',
        ])
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        'Released forecast input not found; pass --forecast-input explicitly')


def _read_demand_series(file_path):
    """Read the timestamp/index and realized aggregate-demand series."""
    input_path = resolve_forecast_path(file_path)
    # Always read without inferring a header.  ``lambda.csv`` has existed in
    # both headered and headerless releases; pandas' default inference silently
    # discards the first numeric observation in the latter case.  Converting
    # the demand column to numeric and trimming only non-numeric boundary rows
    # supports both layouts without changing any valid observation.
    data = pd.read_csv(str(input_path), header=None)
    if data.shape[1] < 2:
        raise ValueError('lambda trace must contain an index and load column')

    values = pd.to_numeric(data.iloc[:, 1], errors='coerce')
    valid = values.notna()
    if not bool(valid.any()):
        raise ValueError('lambda trace contains no numeric demand values')
    first_valid = int(np.flatnonzero(valid.to_numpy())[0])
    last_valid = int(np.flatnonzero(valid.to_numpy())[-1])
    values = values.iloc[first_valid:last_valid + 1]
    values = values.interpolate(limit_direction='both')
    series = values.astype(float).to_numpy()
    if series.size == 0 or not np.all(np.isfinite(series)):
        raise ValueError('lambda trace contains non-finite demand values')
    return input_path, series


def get_realized_demand_data(file_path=None, periods=288):
    """Return the actual aggregate demand for the disclosed 288 periods."""
    _, series = _read_demand_series(file_path)
    periods = int(periods)
    if periods < 2 or len(series) < periods + 48:
        raise ValueError(
            'lambda trace needs at least periods+48 observations so the '
            'forecast model is trained strictly before the evaluation span')
    return np.asarray(series[-periods:], dtype=np.float64).tolist()


def get_forecast_data(file_path=None, periods=288, cache_path=None):
    """Create or load a forecast aligned to disclosed realized periods.

    Forecast-only experiments stop here and therefore never execute the
    Monte-Carlo provisioning sampler.
    """
    if cache_path and os.path.exists(cache_path):
        cached = np.load(cache_path)
        if not {'forecast', 'realized_demand'}.issubset(
                set(cached.files)):
            raise RuntimeError(
                'Stale forecast cache lacks aligned realized demand; remove '
                'the cache or use the protocol-v45 output directory.')
        return (
            cached['forecast'].tolist(),
            cached['realized_demand'].tolist())

    _, series = _read_demand_series(file_path)
    periods = int(periods)
    if periods < 2 or len(series) < periods + 48:
        raise ValueError(
            'lambda trace needs at least periods+48 observations so the '
            'forecast model is trained strictly before the aligned span')

    # The final `periods` observed values are the realized aggregate demand.
    # Fit only on earlier observations, then recursively forecast exactly that
    # span.  This prevents the previous error of forecasting beyond the data
    # while pairing the result with unrelated workflow decision periods.
    model_series = np.asarray(series[:-periods], dtype=np.float64)
    realized_demand = np.asarray(series[-periods:], dtype=np.float64)

    lag = min(24, max(4, len(model_series) // 10))
    design = []
    targets = []
    for index in range(lag, len(model_series)):
        design.append(np.r_[
            1.0, model_series[index - lag:index]])
        targets.append(model_series[index])
    design = np.asarray(design, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    ridge = 1e-3 * np.eye(design.shape[1])
    ridge[0, 0] = 0.0
    coefficients = np.linalg.solve(
        design.T.dot(design) + ridge, design.T.dot(targets))

    history = model_series.tolist()
    forecast_values = []
    upper = max(1.0, 2.0 * float(np.max(model_series)))
    for _ in range(int(periods)):
        features = np.r_[1.0, history[-lag:]]
        prediction = float(np.dot(features, coefficients))
        prediction = float(np.clip(prediction, 0.1, upper))
        forecast_values.append(prediction)
        history.append(prediction)
    forecast_load = np.asarray(forecast_values, dtype=np.float64)

    if cache_path:
        cache_dir = os.path.dirname(cache_path)
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
        temporary = cache_path + '.tmp.npz'
        np.savez(
            temporary,
            # Keep shared exogenous inputs in float64.  Writing float32 made
            # the first arm use the in-memory float64 values while later arms
            # reloaded rounded values, and could also trigger a false cache-
            # alignment failure for large demand magnitudes.
            forecast=forecast_load.astype(np.float64),
            realized_demand=realized_demand.astype(np.float64))
        os.replace(temporary, cache_path)
    return forecast_load.tolist(), realized_demand.tolist()


def get_mc_provisioning(
        forecast_load, samples=2000, random_seed=20260719,
        cache_path=None):
    """Create or load a reproducible MC provisioning sequence.

    ``samples`` is part of the cache identity, so sensitivity arms cannot
    silently reuse the nominal 2,000-sample plan.
    """
    samples = int(samples)
    if samples < 10:
        raise ValueError('--mc-samples must be at least 10')

    if cache_path and os.path.exists(cache_path):
        cached = np.load(cache_path)
        cached_samples = int(
            cached['samples'] if 'samples' in cached.files else samples)
        cached_seed = int(
            cached['random_seed']
            if 'random_seed' in cached.files else random_seed)
        if cached_samples == samples and cached_seed == int(random_seed):
            return cached['provisioning'].tolist()

    forecast_load = np.asarray(forecast_load, dtype=np.float64)
    rng = np.random.RandomState(int(random_seed))
    critical_fractile = 29.0 / 30.0
    provisioning = []
    for expected_load in forecast_load:
        demand_samples = rng.poisson(
            expected_load, size=samples)
        optimum = int(np.ceil(np.quantile(
            demand_samples, critical_fractile)))
        provisioning.append(max(1, optimum))
    provisioning = np.asarray(provisioning, dtype=np.float32)

    if cache_path:
        cache_dir = os.path.dirname(cache_path)
        if cache_dir:
            os.makedirs(cache_dir, exist_ok=True)
        temporary = cache_path + '.tmp.npz'
        np.savez(
            temporary,
            provisioning=provisioning,
            samples=np.asarray(samples, dtype=np.int64),
            random_seed=np.asarray(int(random_seed), dtype=np.int64))
        os.replace(temporary, cache_path)
    return provisioning.tolist()


def _capacity_input_requirements(arglist):
    """Return whether this experiment needs forecast and/or MC inputs."""
    algo = arglist.algo.upper()
    needs_forecast = (
        arglist.mode in ['forecast', 'full']
        or algo == 'PRED_MADDPG')
    needs_mc = arglist.mode == 'full'
    return needs_forecast, needs_mc


def _uses_dynamic_capacity_inputs(arglist):
    """Whether cached forecast/MC values advance once per environment slot."""
    needs_forecast, _ = _capacity_input_requirements(arglist)
    return bool(needs_forecast)


def _shared_input_cache_paths(
        results_root, input_path, periods, mc_samples, mc_seed):
    """Build experiment/seed-independent cache paths for one input trace."""
    stat = input_path.stat()
    identity = '|'.join([
        str(input_path),
        str(stat.st_size),
        str(stat.st_mtime_ns),
        str(int(periods)),
        'forecast-v4-float64-header-safe-aligned-realized-span',
        'mc-v2-samples-%d-seed-%d' % (
            int(mc_samples), int(mc_seed)),
        'two-slot-block-v2-workflow-demand-aligned',
    ])
    digest = hashlib.sha256(identity.encode('utf-8')).hexdigest()[:16]
    cache_root = os.path.join(results_root, '_shared_capacity_inputs')
    os.makedirs(cache_root, exist_ok=True)
    return (
        os.path.join(cache_root, 'forecast_%s.npz' % digest),
        os.path.join(cache_root, 'mc_provisioning_%s.npz' % digest),
    )



def _project_capacity_mean(values, target_mean, lower, upper):
    """Project a finite vector onto box constraints and an exact mean."""
    mapped = np.clip(
        np.asarray(values, dtype=np.float64),
        float(lower), float(upper))
    target_mean = float(target_mean)
    tolerance = 1e-10 * max(abs(target_mean), 1.0)
    for _ in range(64):
        error = target_mean - float(np.mean(mapped))
        if abs(error) <= tolerance:
            return mapped
        if error > 0.0:
            free = mapped < float(upper) - tolerance
        else:
            free = mapped > float(lower) + tolerance
        count = int(np.sum(free))
        if count == 0:
            break
        mapped[free] += error * mapped.size / float(count)
        mapped = np.clip(mapped, float(lower), float(upper))
    if not np.isclose(
            float(np.mean(mapped)), target_mean,
            rtol=1e-8, atol=1e-7):
        raise ValueError(
            'Cannot preserve target mean %.6f within capacity bounds '
            '[%.6f, %.6f]' % (
                target_mean, float(lower), float(upper)))
    return mapped


def _capacity_profile_stats(values):
    """Return deterministic summary statistics for one capacity profile."""
    values = np.asarray(values, dtype=np.float64)
    mean = float(np.mean(values))
    std = float(np.std(values, ddof=0))
    return {
        'mean': mean,
        'std': std,
        'cv': (
            std / abs(mean)
            if abs(mean) > 1e-12 else np.nan),
        'min': float(np.min(values)),
        'max': float(np.max(values)),
    }


def _finite_correlation(left, right):
    left = np.asarray(left, dtype=np.float64)
    right = np.asarray(right, dtype=np.float64)
    if (
            left.size != right.size
            or left.size < 2
            or np.std(left, ddof=0) <= 1e-12
            or np.std(right, ddof=0) <= 1e-12):
        return None
    value = float(np.corrcoef(left, right)[0, 1])
    return value if np.isfinite(value) else None


def _map_mc_plan_to_capacity_domain(
        raw_provisioning, target_mean, ceiling, target_cv=0.0):
    """Map the raw MC plan into the environment's edge-capacity domain.

    The MC sampler operates on the forecast-trace demand scale, whereas the
    offloading environment uses its own effective-capacity scale.  Using raw
    MC values directly therefore mixes units.  We preserve the relative
    temporal shape of the MC plan, but normalize its mean capacity to the same
    fixed-edge budget used by the pure/forecast baselines.  The nominal path
    (``target_cv == 0``) retains the original multiplicative mapping.

    A positive ``target_cv`` is reserved for the disclosed equal-budget stress
    intervention.  It preserves the standardized temporal shape of the raw
    plan, sets the requested temporal coefficient of variation, and then
    projects the profile onto the capacity bounds while restoring the common
    mean.  It does not give the Forecast-MC arm additional mean capacity.
    No random numbers are consumed here.
    """
    values = np.asarray(raw_provisioning, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError('MC provisioning sequence must be a non-empty 1-D array')
    if not np.all(np.isfinite(values)):
        raise ValueError('MC provisioning sequence contains non-finite values')

    target_mean = float(target_mean)
    ceiling = float(ceiling)
    if target_mean <= 0.0 or ceiling <= 0.0:
        raise ValueError('Capacity target mean and ceiling must be positive')
    if target_mean > ceiling:
        raise ValueError(
            'fixed edge capacity %.3f exceeds edge capacity ceiling %.3f'
            % (target_mean, ceiling))
    target_cv = float(target_cv)
    if not 0.0 <= target_cv <= 0.5:
        raise ValueError(
            '--stress-capacity-target-cv must be in [0, 0.5]')

    values = np.maximum(values, 1e-6)
    raw_mean = float(np.mean(values))
    if target_cv > 0.0:
        raw_std = float(np.std(values, ddof=0))
        if raw_std <= 1e-12:
            raise ValueError(
                'A positive stress target CV requires a non-constant '
                'Forecast-MC profile.')
        mapped = (
            target_mean
            + (values - raw_mean)
            / raw_std
            * (target_mean * target_cv))
    else:
        mapped = values * (
            target_mean / max(raw_mean, 1e-6))
    mapped = _project_capacity_mean(
        mapped, target_mean, 1.0, ceiling)

    return mapped.astype(np.float32)


def _map_forecast_to_capacity_domain(
        raw_forecast, target_mean, ceiling):
    """Map the forecast profile to the same exact-mean capacity domain.

    This is the deterministic forecast-only counterpart of the MC mapping.
    Clipping a multiplicatively normalized profile can silently change its
    mean resource budget.  The box-and-mean projection prevents that
    confounder while preserving the forecast's temporal ordering.
    """
    values = np.asarray(
        raw_forecast,
        dtype=np.float64)
    if (
            values.ndim != 1
            or values.size == 0
            or not np.all(
                np.isfinite(values))):
        raise ValueError(
            'Forecast sequence must be a finite non-empty 1-D array')
    target_mean = float(target_mean)
    ceiling = float(ceiling)
    if target_mean <= 0.0 or target_mean > ceiling:
        raise ValueError(
            'Forecast capacity target mean must lie in (0, ceiling]')
    values = np.maximum(
        values, 1e-6)
    mapped = values * (
        target_mean
        / float(np.mean(values)))
    mapped = _project_capacity_mean(
        mapped,
        target_mean,
        1.0,
        ceiling)
    return mapped.astype(np.float32)


def _map_mc_plan_by_protocol_split(
        raw_provisioning, target_mean, ceiling, target_cv=0.0):
    """Give training and held-out halves the same exact mean budget."""
    values = np.asarray(raw_provisioning, dtype=np.float64)
    split = values.size // 2
    if split < 1 or split >= values.size:
        raise ValueError('MC capacity profile needs two non-empty halves')
    return np.concatenate([
        _map_mc_plan_to_capacity_domain(
            values[:split], target_mean, ceiling, target_cv),
        _map_mc_plan_to_capacity_domain(
            values[split:], target_mean, ceiling, target_cv),
    ]).astype(np.float32)


def _map_forecast_by_protocol_split(
        raw_forecast, target_mean, ceiling):
    """Give forecast-only training and held-out halves equal mean budgets."""
    values = np.asarray(raw_forecast, dtype=np.float64)
    split = values.size // 2
    if split < 1 or split >= values.size:
        raise ValueError('Forecast capacity profile needs two non-empty halves')
    return np.concatenate([
        _map_forecast_to_capacity_domain(
            values[:split], target_mean, ceiling),
        _map_forecast_to_capacity_domain(
            values[split:], target_mean, ceiling),
    ]).astype(np.float32)


def _forecast_observation_bounds(
        raw_forecast):
    """Return train-only min/max bounds for the policy forecast feature."""
    values = np.asarray(
        raw_forecast,
        dtype=np.float64)
    if (
            values.ndim != 1
            or values.size < 2
            or not np.all(
                np.isfinite(values))):
        raise ValueError(
            'Forecast sequence must contain at least two finite values.')
    training = values[:values.size // 2]
    return (
        float(np.min(training)),
        float(np.max(training)))


def prepare_capacity_inputs(arglist, results_root):
    """Prepare aligned realized demand and arm-specific forecast/MC inputs.

    Every arm uses the same realized aggregate-demand sequence to scale the
    workflow batch offered in each decision period.  Pure MADDPG does not
    receive or use forecast values; forecast-visible arms use the causal
    forecast for those same periods, and full mode additionally applies MC.
    """
    needs_forecast, needs_mc = _capacity_input_requirements(arglist)
    periods = int(arglist.forecast_periods)
    if periods < 2:
        raise ValueError('--forecast-periods must be at least 2')

    fixed = float(arglist.fixed_edge_capacity)
    if fixed <= 0.0:
        raise ValueError('--fixed-edge-capacity must be positive')
    target_cv = float(
        getattr(arglist, 'stress_capacity_target_cv', 0.0))
    if not 0.0 <= target_cv <= 0.5:
        raise ValueError(
            '--stress-capacity-target-cv must be in [0, 0.5]')

    input_path = resolve_forecast_path(arglist.forecast_input)
    realized_demand = get_realized_demand_data(
        file_path=str(input_path), periods=periods)
    if needs_forecast:
        forecast_cache, provisioning_cache = _shared_input_cache_paths(
            results_root, input_path, periods,
            arglist.mc_samples, arglist.mc_seed)
        forecast, cached_realized = get_forecast_data(
            file_path=str(input_path), periods=periods,
            cache_path=forecast_cache)
        if not np.allclose(
                np.asarray(realized_demand, dtype=np.float64),
                np.asarray(cached_realized, dtype=np.float64),
                rtol=0.0, atol=1e-5):
            raise RuntimeError(
                'Forecast cache and realized-demand trace are not aligned.')
    else:
        forecast = [0.0] * periods
        forecast_cache = None
        provisioning_cache = None

    if needs_mc:
        raw_provisioning = get_mc_provisioning(
            forecast,
            samples=arglist.mc_samples,
            random_seed=arglist.mc_seed,
            cache_path=provisioning_cache)
        mapped_provisioning = _map_mc_plan_by_protocol_split(
            raw_provisioning,
            target_mean=fixed,
            ceiling=float(arglist.edge_capacity_ceiling),
            target_cv=target_cv)
        if arglist.disable_resource_borrowing:
            # Operational no-borrowing arm: every edge retains its nominal
            # quota. Forecast information remains available to the actor,
            # but the MC plan cannot draw from the standby-resource pool.
            provisioning = np.full(
                len(mapped_provisioning), fixed, dtype=np.float32)
        else:
            provisioning = mapped_provisioning
        raw_stats = _capacity_profile_stats(
            raw_provisioning)
        mapped_stats = _capacity_profile_stats(
            provisioning)
        requirement = (
            'forecast+mc-no-borrowing'
            if arglist.disable_resource_borrowing
            else 'forecast+mc')
    else:
        raw_provisioning = None
        provisioning = [fixed] * periods
        provisioning_cache = None
        raw_stats = None
        mapped_stats = _capacity_profile_stats(
            provisioning)
        requirement = (
            'forecast' if needs_forecast else 'none')

    realized_array = np.asarray(
        realized_demand, dtype=np.float64)
    protocol_split = periods // 2
    realized_stats = _capacity_profile_stats(
        realized_array)
    realized_train_stats = _capacity_profile_stats(
        realized_array[:protocol_split])
    realized_heldout_stats = _capacity_profile_stats(
        realized_array[protocol_split:])
    mapped_array = np.asarray(
        provisioning, dtype=np.float64)
    mapped_train_stats = _capacity_profile_stats(
        mapped_array[:protocol_split])
    mapped_heldout_stats = _capacity_profile_stats(
        mapped_array[protocol_split:])
    if needs_forecast:
        forecast_array = np.asarray(
            forecast, dtype=np.float64)
        forecast_actual_correlation = _finite_correlation(
            forecast_array, realized_array)
        forecast_mae = float(np.mean(np.abs(
            forecast_array - realized_array)))
        forecast_train_correlation = _finite_correlation(
            forecast_array[:protocol_split],
            realized_array[:protocol_split])
        forecast_heldout_correlation = _finite_correlation(
            forecast_array[protocol_split:],
            realized_array[protocol_split:])
    else:
        forecast_actual_correlation = None
        forecast_mae = None
        forecast_train_correlation = None
        forecast_heldout_correlation = None

    return {
        'forecast': forecast,
        'realized_demand': realized_demand,
        'provisioning': (
            provisioning.tolist()
            if isinstance(provisioning, np.ndarray) else provisioning),
        'demand_input': str(input_path),
        'forecast_input': (
            str(input_path) if needs_forecast else None),
        'forecast_cache': forecast_cache,
        'provisioning_cache': provisioning_cache,
        'requirement': requirement,
        'raw_mc_mean': (
            raw_stats['mean']
            if raw_stats is not None else None),
        'raw_mc_std': (
            raw_stats['std']
            if raw_stats is not None else None),
        'raw_mc_cv': (
            raw_stats['cv']
            if raw_stats is not None else None),
        'mapped_mc_mean': mapped_stats['mean'],
        'mapped_mc_std': mapped_stats['std'],
        'mapped_mc_cv': mapped_stats['cv'],
        'mapped_mc_min': mapped_stats['min'],
        'mapped_mc_max': mapped_stats['max'],
        'mapped_mc_training_mean': mapped_train_stats['mean'],
        'mapped_mc_heldout_mean': mapped_heldout_stats['mean'],
        'realized_demand_mean': realized_stats['mean'],
        'realized_demand_std': realized_stats['std'],
        'realized_demand_cv': realized_stats['cv'],
        'realized_demand_min': realized_stats['min'],
        'realized_demand_max': realized_stats['max'],
        'realized_demand_training_mean':
            realized_train_stats['mean'],
        'realized_demand_heldout_mean':
            realized_heldout_stats['mean'],
        'forecast_actual_correlation': forecast_actual_correlation,
        'forecast_training_correlation':
            forecast_train_correlation,
        'forecast_heldout_correlation':
            forecast_heldout_correlation,
        'forecast_mae': forecast_mae,
        'mc_capacity_mapping': (
            (
                'nominal fixed per-edge quota; standby borrowing disabled'
                if arglist.disable_resource_borrowing
                else (
                    'standardized temporal-shape stress mapping to target '
                    'CV %.6f with an exact common-mean projection applied '
                    'separately to the training and held-out halves'
                    % target_cv
                    if target_cv > 0.0
                    else (
                        'multiplicative mean-normalization to '
                        'fixed-edge-capacity budget')
                )
            ) if needs_mc else 'not used'),
    }


def mlp_model(input_tensor, num_outputs, scope, reuse=False,
              num_units=256, rnn_cell=None):
    del rnn_cell
    with tf.variable_scope(scope, reuse=reuse):
        hidden = input_tensor
        for _ in range(3):
            hidden = layers.fully_connected(
                hidden, num_outputs=num_units,
                activation_fn=tf.nn.relu)
        return layers.fully_connected(
            hidden, num_outputs=num_outputs, activation_fn=None)


def get_trainers(env, num_adversaries, obs_shape_n, arglist):
    del num_adversaries
    algo = arglist.algo.upper()
    # RandomOffload is a policy-free control. Building six actor/critic pairs,
    # replay buffers and checkpoints for it wastes most of its runtime and does
    # not change a single executed action or metric.
    if algo == 'RANDOMOFFLOAD':
        return []
    if algo in ['MADDPG', 'PRED_MADDPG']:
        trainer_class = MADDPGAgentTrainer
        local_q = False
    elif algo == 'MAPPO':
        trainer_class = MAPPOAgentTrainer
        local_q = False
    elif algo == 'SADDPG':
        trainer_class = MADDPGAgentTrainer
        local_q = True
    elif algo == 'MADQN':
        if MADQNAgentTrainer is None:
            raise ImportError('MADQN.py is required for --algo MADQN')
        trainer_class = MADQNAgentTrainer
        local_q = True
    else:
        raise ValueError('Unsupported algorithm: %s' % arglist.algo)

    trainers = []
    for i in range(env.n):
        if algo == 'MADQN':
            trainers.append(trainer_class(
                'agent_%d' % i, mlp_model, obs_shape_n,
                env.action_space, i, arglist))
        else:
            trainers.append(trainer_class(
                'agent_%d' % i, mlp_model, obs_shape_n,
                env.action_space, i, arglist,
                local_q_func=local_q))
    return trainers



def _nominal_job_eft_ms(job, world):
    """Single-workflow EFT proxy under the common nominal edge budget.

    The aggregate trace supplies one demand value per workflow record rather
    than task-level execution times.  We therefore use the same queueing model
    as the simulator at the nominal edge capacity, with no competing arrivals.
    This makes the synthetic deadline rule explicit and reproducible:

        D_j = k * EFT_j
    """
    fixed = max(float(getattr(
        world, 'fixed_edge_capacity', 800.0)), 1.0)
    demand = max(float(getattr(job, 'instnum', 1.0)), 0.0)
    rho = min(demand / fixed, 0.94)
    queue_compute = (
        0.0012
        + 0.0040 * rho / max(1.0 - rho, 1e-6))
    edge_communication = 0.0008
    return float(
        (edge_communication + queue_compute) * 1000.0)


def _apply_deadline_factor(world, arglist):
    """Apply the selected reproducible deadline construction."""
    factor = float(getattr(
        arglist, 'deadline_factor', NOMINAL_DEADLINE_FACTOR))
    if factor <= 0.0:
        raise ValueError('--deadline-factor must be positive')

    model = str(getattr(
        arglist, 'deadline_model', 'eft-factor'))
    scale = factor / float(NOMINAL_DEADLINE_FACTOR)

    for job in getattr(world, 'jobs', []):
        if model == 'eft-factor':
            eft_ms = _nominal_job_eft_ms(job, world)
            job.nominal_eft_ms = eft_ms
            job.nominal_deadline_ms = (
                NOMINAL_DEADLINE_FACTOR * eft_ms)
            job.deadline = factor * eft_ms
        else:
            nominal = float(getattr(
                job, 'nominal_deadline_ms',
                getattr(job, 'deadline', 0.0)))
            job.nominal_deadline_ms = nominal
            job.deadline = nominal * scale

    world.deadline_model = model
    world.deadline_factor = factor
    world.nominal_deadline_factor = float(NOMINAL_DEADLINE_FACTOR)
    world.deadline_scale = scale


def _reset_callback_with_interventions(scenario, arglist):
    def callback(world):
        scenario.reset_world(world)
        # The driver applies the deadline only after the current period's
        # realized aggregate-demand multiplier has been installed.  Applying
        # it here would construct a deadline from the unscaled base workflow.
    return callback



def _configure_world(world, scenario, arglist, forecast_lambda,
                     realized_demand, mc_provisioning):
    algo = arglist.algo.upper()
    world.random_seed = int(arglist.seed)
    world.no_forecast = (
        arglist.mode == 'pure' and algo != 'PRED_MADDPG')
    world.no_mc = (arglist.mode in ['pure', 'forecast'])
    world.provisioning_policy = {
        'pure': 'fixed',
        'forecast': 'forecast',
        'full': 'mc',
    }[arglist.mode]
    # The paper method has no actor-side keep/apply capacity action.
    world.provisioning_switch_weight = 0.0
    world.provisioning_change_weight = 0.0
    world.cloud_fallback = not arglist.disable_reactive_fallback
    world.scheduler_type = arglist.scheduler
    world.edge_capacity_ceiling = float(arglist.edge_capacity_ceiling)
    world.cloud_capacity = float(arglist.cloud_capacity)

    # One common capacity budget is used across pure/forecast/full.  The full
    # mode MC sequence has already been mapped to this capacity domain by
    # prepare_capacity_inputs(); using the raw MC mean as the baseline would
    # silently give different average resource budgets to different modes.
    world.fixed_edge_capacity = float(np.clip(
        arglist.fixed_edge_capacity, 1.0,
        world.edge_capacity_ceiling))

    raw_forecast = np.asarray(
        forecast_lambda,
        dtype=np.float32)
    if np.allclose(
            raw_forecast, 0.0):
        forecast_capacity = np.full(
            len(raw_forecast),
            world.fixed_edge_capacity,
            dtype=np.float32)
    else:
        forecast_capacity = (
            _map_forecast_by_protocol_split(
                raw_forecast,
                world.fixed_edge_capacity,
                world.edge_capacity_ceiling))

    split_index = len(forecast_lambda) // 2
    if split_index < 1 or split_index >= len(forecast_lambda):
        raise ValueError('Forecast input must contain train and evaluation periods')
    realized_array = np.asarray(
        realized_demand, dtype=np.float64)
    if len(realized_array) != len(forecast_lambda):
        raise ValueError(
            'Realized demand and forecast must have the same period count.')
    reference_mean = float(np.mean(
        realized_array[:split_index]))
    if not np.isfinite(reference_mean) or reference_mean <= 0.0:
        raise ValueError(
            'Training-period realized demand must have a positive finite mean.')
    world.realized_demand_reference_mean = reference_mean

    forecast_min, forecast_max = (
        _forecast_observation_bounds(
            raw_forecast))
    forecast_visible = (
        arglist.mode in ['forecast', 'full']
        or algo == 'PRED_MADDPG')
    if (
            forecast_visible
            and forecast_max
            - forecast_min
            <= 1e-12):
        raise ValueError(
            'The training forecast is constant, so the forecast-visible '
            'policy feature would contain no temporal information.')
    world.forecast_feature_min = forecast_min
    world.forecast_feature_max = forecast_max

    world.workflow_phase = 'train'
    world.workflow_batch_index = 0
    world.workflow_episode_index = 0
    for agent in world.agents:
        agent.d1 = 0.0
        agent.forecast_load = 0.0
        agent.mc_suggested_u = world.fixed_edge_capacity
        agent.forecast_capacity = world.fixed_edge_capacity
    scenario.reset_world(world)
    _apply_deadline_factor(world, arglist)
    # The configuration reset builds observation/action spaces but must not
    # consume the first formal decision-period workflow batch.  The first
    # training reset therefore starts from batch index zero.
    world.workflow_batch_index = 0
    world.workflow_episode_index = 0
    world.current_workflow_batch_index = -1
    world.current_workflow_record_indices = []
    return forecast_capacity, split_index


def _apply_realized_demand_to_workflows(
        world, realized_demand_value):
    """Apply one common temporal intensity multiplier to the slot's workflows."""
    reference = float(getattr(
        world, 'realized_demand_reference_mean', 1.0))
    if not np.isfinite(reference) or reference <= 0.0:
        raise RuntimeError(
            'Realized-demand reference mean must be finite and positive.')
    realized_demand_value = float(realized_demand_value)
    if not np.isfinite(realized_demand_value) or realized_demand_value < 0.0:
        raise RuntimeError(
            'Decision-period realized aggregate demand is invalid: %r.'
            % realized_demand_value)
    multiplier = realized_demand_value / reference
    offered_total = 0.0
    for agent in world.agents:
        for job in getattr(agent, 'jobs', []):
            base = float(getattr(job, 'base_instnum', job.instnum))
            job.instnum = float(max(1.0, base * multiplier))
            offered_total += job.instnum
    world.current_realized_demand = realized_demand_value
    world.current_demand_multiplier = float(multiplier)
    world.current_offered_workflow_load = float(offered_total)


def _install_period_inputs(world, scenario, forecast_value,
                           realized_demand_value, mc_value,
                           forecast_capacity_value,
                           logical_slot_index=None,
                           arglist=None):
    """Install one decision period's exogenous inputs without erasing state.

    ``env.step()`` finalizes the current slot and returns observations containing
    the measured post-execution load/latency.  The environment then clears
    ``a_lambda``/``a_jobs`` for the next decision.  Re-running performance
    evaluation here would therefore overwrite the just-measured load with zero.

    Update only Forecast/MC/capacity inputs.  ``load_ratio`` and ``latency`` stay
    as the latest measured execution state, while ``agent.u`` is advanced to the
    capacity available for the upcoming slot.
    """
    if logical_slot_index is not None:
        world.current_exogenous_slot_index = int(logical_slot_index)
    world.current_forecast_value = float(forecast_value)
    _apply_realized_demand_to_workflows(
        world, realized_demand_value)
    if arglist is not None:
        # D_j = k * EFT_j must use the same realized workflow multiplicity
        # that will be executed in this decision period.
        _apply_deadline_factor(
            world, arglist)
    world.current_mc_capacity_value = float(mc_value)
    world.current_forecast_capacity_value = float(
        forecast_capacity_value)

    for agent in world.agents:
        old_capacity = float(getattr(agent, 'u', 0.0))
        agent.forecast_load = float(forecast_value)
        agent.forecast_capacity = float(forecast_capacity_value)
        agent.mc_suggested_u = float(np.clip(
            mc_value, 1.0, world.edge_capacity_ceiling))
        if hasattr(scenario, '_active_capacity'):
            new_capacity = float(scenario._active_capacity(agent, world))
            agent.previous_capacity = old_capacity
            agent.u = new_capacity
            agent.provisioning_updated = (
                False if agent.is_cloud
                else not np.isclose(new_capacity, old_capacity))
            if agent.provisioning_updated:
                agent.slots_since_provisioning = 0
            else:
                agent.slots_since_provisioning = int(getattr(
                    agent, 'slots_since_provisioning', 0)) + 1
            agent.executed_provisioning_action = 0
    return [scenario.observation(agent, world) for agent in world.agents]


def _reset_workflow_batch_cursor(world):
    """Restart a split at its first workflow batch for controlled evaluation."""
    world.workflow_batch_index = 0
    # Compatibility with older feasibility-tie-break runtime files.
    world.workflow_episode_index = 0
    world.current_workflow_batch_index = -1
    world.current_workflow_record_indices = []


def _assert_decision_slot_alignment(
        world, expected_global_slot,
        expected_records=30):
    """Fail fast if workload and exogenous cursors no longer describe one slot."""
    batch_index = int(getattr(
        world, 'current_workflow_batch_index', -1))
    exogenous_index = int(getattr(
        world, 'current_exogenous_slot_index', -1))
    expected_global_slot = int(expected_global_slot)
    if batch_index != expected_global_slot:
        raise RuntimeError(
            'Workflow/exogenous slot misalignment: workflow batch=%d, '
            'expected global slot=%d.'
            % (batch_index, expected_global_slot))
    if exogenous_index != expected_global_slot:
        raise RuntimeError(
            'Forecast/capacity slot misalignment: exogenous slot=%d, '
            'expected global slot=%d.'
            % (exogenous_index, expected_global_slot))

    record_indices = list(getattr(
        world, 'current_workflow_record_indices', []))
    if len(record_indices) != int(expected_records):
        raise RuntimeError(
            'Decision slot contains %d workflow records; expected %d.'
            % (len(record_indices), int(expected_records)))
    if len(set(record_indices)) != len(record_indices):
        raise RuntimeError(
            'A decision slot contains duplicate workflow record indices.')
    if any(len(getattr(agent, 'jobs', [])) != 5
           for agent in world.agents):
        raise RuntimeError(
            'Every actor must receive exactly five workflows per decision slot.')


def _assert_post_step_execution_queues_cleared(world):
    """Ensure the runtime finalized slot t before workflow batch t+1 loads."""
    uncleared = [
        int(agent.id)
        for agent in world.agents
        if (
            len(getattr(agent, 'a_jobs', [])) != 0
            or not np.isclose(
                float(getattr(agent, 'a_lambda', 0.0)),
                0.0))]
    if uncleared:
        raise RuntimeError(
            'environment.py did not clear finalized execution queues for '
            'agents %s; refusing to load the next workflow batch.'
            % uncleared)


def _advance_to_next_decision_slot(
        world, scenario, arglist,
        forecast_value, realized_demand_value, mc_value,
        forecast_capacity_value,
        global_slot):
    """Advance workload and exogenous inputs after the current reward.

    The environment has already finalized execution metrics, reward, and info
    for slot t when this helper is called.  It then loads a fresh 30-workflow
    batch for slot t+1, applies that batch's synthetic deadline rule, installs
    the aligned aggregate forecast/capacity entry, and constructs s_(t+1).
    """
    advance = getattr(scenario, 'advance_workflow_batch', None)
    if not callable(advance):
        raise RuntimeError(
            'Scenario must implement advance_workflow_batch() for the '
            'one-new-batch-per-decision-slot protocol.')
    advance(world)
    observations = _install_period_inputs(
        world, scenario,
        forecast_value, realized_demand_value, mc_value,
        forecast_capacity_value,
        logical_slot_index=global_slot,
        arglist=arglist)
    _assert_decision_slot_alignment(
        world, global_slot)
    return observations


class _CapacityInputBlockCursor(object):
    """Prefetch one macro block, then serve decision-period entries.

    With the paper default ``block_size=2``, an update at slot 2k loads
    ``[(forecast_2k, u_2k), (forecast_2k+1, u_2k+1)]``.  Decision slot 2k
    consumes the first entry together with workflow batch 2k; slot 2k+1 uses
    the second entry with batch 2k+1.  The block is refreshed only when the
    next even slot is reached; no forecast model or MC sampler runs inside the
    environment loop.
    """

    def __init__(self, forecast_values, realized_demand_values,
                 mc_values, forecast_capacities, block_size=2):
        self.forecast_values = np.asarray(forecast_values, dtype=np.float32)
        self.realized_demand_values = np.asarray(
            realized_demand_values, dtype=np.float32)
        self.mc_values = np.asarray(mc_values, dtype=np.float32)
        self.forecast_capacities = np.asarray(
            forecast_capacities, dtype=np.float32)
        lengths = {
            len(self.forecast_values), len(self.realized_demand_values),
            len(self.mc_values),
            len(self.forecast_capacities)}
        if len(lengths) != 1 or not lengths or min(lengths) <= 0:
            raise ValueError('Capacity input arrays must have one equal, positive length')
        self.length = len(self.forecast_values)
        self.block_size = int(block_size)
        if self.block_size != 2:
            raise ValueError(
                '--provisioning-horizon must be 2 for the paper protocol')
        self._block_start = None
        self._block = None

    def get(self, global_slot):
        logical_slot = int(global_slot) % self.length
        block_start = (logical_slot // self.block_size) * self.block_size
        if self._block_start != block_start:
            indices = [
                (block_start + offset) % self.length
                for offset in range(self.block_size)
            ]
            self._block = [
                (float(self.forecast_values[index]),
                 float(self.realized_demand_values[index]),
                 float(self.mc_values[index]),
                 float(self.forecast_capacities[index]))
                for index in indices
            ]
            self._block_start = block_start
        offset = logical_slot - block_start
        return self._block[offset]


def _seed_environment_spaces(env, seed):
    """Seed Gym-style spaces explicitly for reproducible sampled actions."""
    seeded = 0
    for group_offset, spaces in enumerate([
            getattr(
                env, 'action_space', []),
            getattr(
                env, 'observation_space', [])]):
        for index, space in enumerate(spaces):
            seed_fn = getattr(
                space, 'seed', None)
            if callable(seed_fn):
                seed_fn(
                    int(seed)
                    + group_offset * 10000
                    + index)
                seeded += 1
    return seeded


def _assert_capacity_runtime_semantics(
        world, scenario, arglist,
        forecast_values, realized_demand_values, mc_values,
        forecast_capacities):
    """Verify that forecast visibility and installed capacity match the arm."""
    forecast_values = np.asarray(
        forecast_values,
        dtype=np.float64)
    realized_demand_values = np.asarray(
        realized_demand_values,
        dtype=np.float64)
    mc_values = np.asarray(
        mc_values,
        dtype=np.float64)
    forecast_capacities = np.asarray(
        forecast_capacities,
        dtype=np.float64)
    if not (
            len(forecast_values)
            == len(realized_demand_values)
            == len(mc_values)
            == len(forecast_capacities)
            and len(forecast_values) > 0):
        raise RuntimeError(
            'Capacity-runtime check received inconsistent input lengths.')

    candidate_indices = [0]
    if len(forecast_values) > 1:
        for values in (
                forecast_values,
                mc_values,
                forecast_capacities):
            candidate_indices.append(
                int(
                    np.argmax(
                        np.abs(
                            values
                            - values[0]))))
    edge_agents = [
        agent for agent in world.agents
        if not agent.is_cloud]
    fixed = float(
        world.fixed_edge_capacity)
    mode = str(arglist.mode)
    forecast_visible = (
        mode in ['forecast', 'full']
        or arglist.algo.upper()
        == 'PRED_MADDPG')
    observed_forecast_features = []

    for index in sorted(
            set(candidate_indices)):
        observations = _install_period_inputs(
            world,
            scenario,
            forecast_values[index],
            realized_demand_values[index],
            mc_values[index],
            forecast_capacities[index],
            arglist=arglist)
        expected_capacity = {
            'pure': fixed,
            'forecast':
                float(
                    forecast_capacities[
                        index]),
            'full':
                float(
                    mc_values[index]),
        }[mode]
        for edge in edge_agents:
            if not np.isclose(
                    float(edge.u),
                    expected_capacity,
                    rtol=1e-7,
                    atol=1e-5):
                raise RuntimeError(
                    'Capacity installation failure: mode=%s expected %.6f '
                    'but observed %.6f.'
                    % (
                        mode,
                        expected_capacity,
                        float(edge.u)))

        for observation in observations:
            if len(observation) < 8:
                raise RuntimeError(
                    'Observation schema is shorter than the declared '
                    'forecast/provisioning interface.')
            expected_forecast = (
                float(np.clip(
                    (
                        forecast_values[index]
                        - float(
                            world.forecast_feature_min)
                    )
                    / max(
                        float(
                            world.forecast_feature_max)
                        - float(
                            world.forecast_feature_min),
                        1e-12),
                    0.0,
                    1.0))
                if forecast_visible
                else 0.0)
            if not np.isclose(
                    float(observation[6]),
                    expected_forecast,
                    rtol=1e-6,
                    atol=1e-6):
                raise RuntimeError(
                    'Forecast observation failure for mode=%s algo=%s.'
                    % (
                        mode,
                        arglist.algo))
        observed_forecast_features.append(
            float(observations[0][6]))
        if mode != 'full':
            for edge_index, _ in enumerate(
                    edge_agents):
                if not np.isclose(
                        float(
                            observations[
                                edge_index][7]),
                        0.0,
                        atol=1e-7):
                    raise RuntimeError(
                        'Non-full arm received a non-zero MC provisioning '
                        'observation feature.')
        else:
            expected_delta = float(np.clip(
                (
                    expected_capacity
                    - fixed)
                / max(
                    float(
                        world.edge_capacity_ceiling)
                    - fixed,
                    1.0),
                -1.0,
                1.0))
            for edge_index, _ in enumerate(
                    edge_agents):
                if not np.isclose(
                        float(
                            observations[
                                edge_index][7]),
                        expected_delta,
                        rtol=1e-6,
                        atol=1e-6):
                    raise RuntimeError(
                        'Full arm received an incorrect MC provisioning '
                        'observation feature.')
    if (
            forecast_visible
            and max(
                observed_forecast_features)
            - min(
                observed_forecast_features)
            <= 1e-6):
        raise RuntimeError(
            'The forecast-visible arm produced a constant forecast feature '
            'across the runtime validation slots.')
    print(
        '[OK] Forecast visibility and installed-capacity semantics '
        'validated for %s/%s.'
        % (
            arglist.algo,
            arglist.mode))


def _scheduled_learning_rate(base_rate, train_step, total_steps):
    """Conservative late-training decay shared by optimizer step sizes."""
    fraction = train_step / max(float(total_steps), 1.0)
    base_rate = float(base_rate)
    if fraction >= 0.85:
        return base_rate * 0.1
    if fraction >= 0.50:
        return base_rate * 0.3
    return base_rate


def _learning_rate(arglist, train_step, total_steps):
    """Legacy/MADQN learning-rate schedule."""
    return _scheduled_learning_rate(
        arglist.lr, train_step, total_steps)


def _ddpg_learning_rates(arglist, train_step, total_steps):
    """User-selected non-freezing TTUR schedule.

    Decay starts only after replay warmup:

        critic_lr = critic_lr0 * 0.5 ** (2p)
        actor_lr  = actor_lr0  * 0.5 ** (4p)

    where p is post-warmup progress in [0, 1].
    """
    warmup = int(getattr(arglist, 'warmup_steps', 0))
    remaining = max(int(total_steps) - warmup, 1)
    progress = (
        max(int(train_step) - warmup, 0)
        / float(remaining)
    )
    progress = min(max(progress, 0.0), 1.0)

    base_c_lr = float(arglist.critic_lr)
    critic_lr = base_c_lr * (
        0.5 ** (progress * 2.0)
    )

    base_a_lr = float(arglist.actor_lr)
    actor_lr = base_a_lr * (
        0.5 ** (progress * 4.0)
    )

    return actor_lr, critic_lr


def _epsilon(arglist, train_step, total_steps):
    # Warmup is intentionally fully random for replay diversity.  After that,
    # use one explicit epsilon-greedy exploration process around the
    # deterministic discrete actor.  This avoids persistent categorical
    # sampling noise throughout all 8000 episodes.
    if train_step < int(arglist.warmup_steps):
        return 1.0

    remaining = max(
        int(total_steps) - int(arglist.warmup_steps), 1)
    decay_steps = max(
        int(float(arglist.exploration_fraction) * remaining), 1)
    post_warmup = max(
        int(train_step) - int(arglist.warmup_steps), 0)
    progress = min(
        max(post_warmup / float(decay_steps), 0.0), 1.0)

    start = float(arglist.epsilon)
    end = float(arglist.min_epsilon)
    return max(end, start - (start - end) * progress)


def _save_pickle(path, value):
    with open(path, 'wb') as stream:
        pickle.dump(value, stream, protocol=pickle.HIGHEST_PROTOCOL)


def _active_service_metrics(current_info):
    """Return task-weighted mean latency and active-node maximum latency.

    ``latency`` in the environment is application service latency only
    (communication + queueing/computation).  Nodes with no executed tasks in
    the current slot are excluded.  The mean is weighted by the number of
    executed tasks so that the reported AvgLat is an actual per-task average.
    """
    active = []
    total_tasks = 0
    weighted_latency = 0.0
    for info in current_info:
        task_count = int(info.get(
            'active_task_count', info.get('deadline_total', 0)))
        if task_count <= 0:
            continue
        latency = float(info.get('latency', 0.0))
        active.append(latency)
        total_tasks += task_count
        weighted_latency += latency * task_count

    if total_tasks <= 0:
        return 0.0, 0.0, 0

    return (
        float(weighted_latency / total_tasks),
        float(max(active)),
        int(total_tasks),
    )



def _slot_routing_diagnostics(current_info, requested_actions, executed_actions):
    """Collect read-only routing/latency diagnostics for one environment slot.

    The returned values are sums/counts so episode/window aggregation remains
    mathematically meaningful.  This function does not alter the environment,
    policy, replay buffers, random state, rewards, or actions.
    """
    node_count = len(current_info)
    cloud_id = node_count - 1

    edge_tasks = 0
    cloud_tasks = 0
    total_tasks = 0
    edge_latency_sum = 0.0
    cloud_latency_sum = 0.0
    edge_rho_sum = 0.0
    edge_capacity_sum = 0.0
    edge_arrival_sum = 0.0
    edge_node_count = 0
    edge_rho_samples = []
    edge_latency_ge_080_sum = 0.0
    edge_latency_ge_095_sum = 0.0
    edge_tasks_ge_080 = 0
    edge_tasks_ge_095 = 0
    requested_edge_count = 0
    requested_overloaded_edge_count = 0
    requested_overload_excess_sum = 0.0

    for node_index, info in enumerate(current_info):
        if node_index != cloud_id:
            requested_rho = float(info.get(
                'requested_load_ratio', info.get('load', 0.0)))
            requested_edge_count += 1
            if requested_rho >= 1.0:
                requested_overloaded_edge_count += 1
                requested_overload_excess_sum += max(
                    requested_rho - 1.0, 0.0)

        task_count = int(info.get(
            'active_task_count', info.get('deadline_total', 0)))
        if task_count <= 0:
            continue

        latency = float(info.get('latency', 0.0))
        rho = float(info.get('load', 0.0))
        total_tasks += task_count

        if node_index == cloud_id:
            cloud_tasks += task_count
            cloud_latency_sum += latency * task_count
        else:
            edge_tasks += task_count
            edge_latency_sum += latency * task_count
            edge_rho_sum += rho * task_count
            edge_rho_samples.extend([rho] * task_count)
            edge_capacity_sum += float(info.get('raw_u', 0.0))
            edge_arrival_sum += float(info.get('a_lambda', 0.0))
            edge_node_count += 1
            if rho >= 0.80:
                edge_tasks_ge_080 += task_count
                edge_latency_ge_080_sum += latency * task_count
            if rho >= 0.95:
                edge_tasks_ge_095 += task_count
                edge_latency_ge_095_sum += latency * task_count

    fallback_count = 0
    requested_cloud_count = 0
    decision_count = 0
    for requested, executed in zip(requested_actions, executed_actions):
        req = np.asarray(requested, dtype=np.int32).reshape(-1)
        exe = np.asarray(executed, dtype=np.int32).reshape(-1)

        # Only the five workflow-destination heads are compared.  There is no
        # provisioning action in the paper protocol, but limiting the length
        # also keeps this diagnostic safe with older checkpoints.
        count = min(len(req), len(exe), 5)
        if count <= 0:
            continue

        req = req[:count]
        exe = exe[:count]
        decision_count += count
        requested_cloud_count += int(np.sum(req == cloud_id))

        # Reactive fallback is specifically a non-cloud requested destination
        # whose actually executed destination is the cloud.
        fallback_count += int(np.sum(
            (req != cloud_id) & (exe == cloud_id) & (req != exe)))

    return {
        'edge_tasks': int(edge_tasks),
        'cloud_tasks': int(cloud_tasks),
        'total_tasks': int(total_tasks),
        'edge_latency_sum': float(edge_latency_sum),
        'cloud_latency_sum': float(cloud_latency_sum),
        'edge_rho_sum': float(edge_rho_sum),
        'edge_capacity_sum': float(edge_capacity_sum),
        'edge_arrival_sum': float(edge_arrival_sum),
        'edge_node_count': int(edge_node_count),
        'edge_rho_samples': edge_rho_samples,
        'edge_latency_ge_080_sum': float(edge_latency_ge_080_sum),
        'edge_latency_ge_095_sum': float(edge_latency_ge_095_sum),
        'edge_tasks_ge_080': int(edge_tasks_ge_080),
        'edge_tasks_ge_095': int(edge_tasks_ge_095),
        'requested_edge_count': int(requested_edge_count),
        'requested_overloaded_edge_count': int(
            requested_overloaded_edge_count),
        'requested_overload_excess_sum': float(
            requested_overload_excess_sum),
        'fallback_count': int(fallback_count),
        'requested_cloud_count': int(requested_cloud_count),
        'decision_count': int(decision_count),
    }



def _greedy_requested_cloud_ratio(trainers, observations, action_spaces):
    """Read-only cloud-choice ratio of deterministic policy modes.

    Prefer the trainer's public ``deterministic_action`` method.  For older
    local MADDPG copies that already expose ``p_debug['mode_act']`` but do not
    yet provide that wrapper, use the same deterministic actor mode directly.
    The diagnostic never replaces the behavior action used by the environment,
    replay buffer, reward, or optimizer update.
    """
    if not trainers:
        return float('nan')

    cloud_id = len(action_spaces) - 1
    cloud_requests = 0
    decision_count = 0

    for trainer, obs in zip(trainers, observations):
        action = None

        deterministic_fn = getattr(trainer, 'deterministic_action', None)
        if callable(deterministic_fn):
            action = deterministic_fn(obs)
        else:
            p_debug = getattr(trainer, 'p_debug', None)
            mode_fn = (
                p_debug.get('mode_act')
                if isinstance(p_debug, dict) else None
            )
            if callable(mode_fn):
                action = mode_fn(
                    np.asarray(obs, dtype=np.float32)[None])[0]

        if action is None:
            return float('nan')

        action = np.asarray(action, dtype=np.int32).reshape(-1)
        count = min(len(action), 5)
        if count <= 0:
            continue

        cloud_requests += int(np.sum(action[:count] == cloud_id))
        decision_count += count

    if decision_count <= 0:
        return float('nan')

    return float(cloud_requests / decision_count)


def _plot_curves(rewards, d1_values, latencies, output_dir):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    axes[0].plot(rewards)
    axes[0].set_title('Online exploratory training reward')
    axes[0].set_xlabel('Save interval')
    axes[0].grid(True, alpha=0.3)
    axes[1].plot(d1_values)
    axes[1].set_title('Online training objective D1')
    axes[1].set_xlabel('Save interval')
    axes[1].set_yscale('log')
    axes[1].grid(True, alpha=0.3)
    axes[2].plot(latencies)
    axes[2].set_title('Online training service latency')
    axes[2].set_xlabel('Save interval')
    axes[2].grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, 'training_result.png'), dpi=200)
    plt.close(fig)



def evaluate_policy_fixed_subset(env, scenario, trainers, arglist,
                                 forecast_values, realized_demand_values,
                                 mc_values,
                                 forecast_capacities, num_episodes):
    """Deterministic evaluation on the same held-out workload every call.

    The caller supplies a dedicated evaluation environment.  Both the workflow
    batch cursor and Forecast/MC cursor are reset here, so different training
    checkpoints are compared on identical decision-period workloads and inputs.
    """
    num_episodes = int(num_episodes)
    if num_episodes <= 0:
        return None

    env.world.workflow_phase = 'eval'
    _reset_workflow_batch_cursor(env.world)

    input_cursor = _CapacityInputBlockCursor(
        np.asarray(forecast_values),
        np.asarray(realized_demand_values),
        np.asarray(mc_values),
        np.asarray(forecast_capacities),
        block_size=arglist.provisioning_horizon)
    eval_rng = np.random.RandomState(arglist.seed + 200000)

    task_weighted_latency_sum = 0.0
    task_count_total = 0
    d1_values = []
    team_returns = []
    cloud_tasks = 0
    fallback_count = 0
    requested_cloud_count = 0
    decision_count = 0
    requested_overloaded_edges = 0
    requested_edge_count = 0

    for episode_index in range(num_episodes):
        env.reset()
        initial_slot = (
            episode_index * arglist.max_episode_len)
        (forecast_value, realized_demand_value,
         mc_value, forecast_capacity_value) = (
            input_cursor.get(initial_slot))
        observations = _install_period_inputs(
            env.world, scenario,
            forecast_value, realized_demand_value, mc_value,
            forecast_capacity_value,
            logical_slot_index=initial_slot,
            arglist=arglist)
        _assert_decision_slot_alignment(
            env.world, initial_slot)

        episode_return = 0.0

        for episode_step in range(arglist.max_episode_len):
            if arglist.algo.upper() == 'RANDOMOFFLOAD':
                actions = [
                    np.asarray([
                        eval_rng.randint(int(ncat))
                        for ncat in space.nvec
                    ], dtype=np.int32)
                    for space in env.action_space
                ]
            else:
                actions = [
                    np.asarray(
                        trainer.deterministic_action(obs),
                        dtype=np.int32
                    )
                    for trainer, obs in zip(trainers, observations)
                ]

            next_observations, reward_n, _, info_n = env.step(actions)
            _assert_post_step_execution_queues_cleared(
                env.world)
            current_info = info_n['n']
            executed_actions = info_n.get('executed_action_n', actions)

            avg_latency, max_latency, active_tasks = (
                _active_service_metrics(current_info)
            )
            task_weighted_latency_sum += (
                float(avg_latency) * int(active_tasks))
            task_count_total += int(active_tasks)

            total_u = max(
                sum(float(info['raw_u']) for info in current_info),
                1.0
            )
            d1_values.append(float(max_latency / total_u))
            episode_return += float(np.mean(reward_n))

            cloud_id = len(current_info) - 1
            for node_index, info in enumerate(current_info):
                count = int(info.get('active_task_count', 0))
                if node_index == cloud_id:
                    cloud_tasks += count
                else:
                    requested_edge_count += 1
                    requested_rho = float(info.get(
                        'requested_load_ratio',
                        info.get('load', 0.0)))
                    if requested_rho >= 1.0:
                        requested_overloaded_edges += 1

            for requested, executed in zip(actions, executed_actions):
                requested = np.asarray(
                    requested, dtype=np.int32).reshape(-1)
                executed = np.asarray(
                    executed, dtype=np.int32).reshape(-1)
                count = min(len(requested), len(executed), 5)
                if count <= 0:
                    continue
                requested_cloud_count += int(np.sum(
                    requested[:count] == cloud_id))
                fallback_count += int(np.sum(
                    (requested[:count] != cloud_id)
                    & (executed[:count] == cloud_id)))
                decision_count += count

            terminal = (
                episode_step + 1
                >= arglist.max_episode_len)
            if not terminal:
                next_slot = (
                    episode_index * arglist.max_episode_len
                    + episode_step + 1)
                (next_forecast, next_realized_demand,
                 next_mc, next_forecast_capacity) = (
                    input_cursor.get(next_slot))
                next_observations = _advance_to_next_decision_slot(
                    env.world, scenario, arglist,
                    next_forecast, next_realized_demand, next_mc,
                    next_forecast_capacity,
                    global_slot=next_slot)
            observations = next_observations

        team_returns.append(episode_return)

    avg_latency_seconds = (
        task_weighted_latency_sum / max(task_count_total, 1)
    )

    return {
        'episodes': int(num_episodes),
        'avg_latency_seconds': float(avg_latency_seconds),
        'avg_latency_ms': float(avg_latency_seconds * 1000.0),
        'mean_d1': float(np.mean(d1_values)),
        'team_return': float(np.mean(team_returns)),
        'cloud_task_ratio': float(
            cloud_tasks / max(task_count_total, 1)),
        'fallback_ratio': float(
            fallback_count / max(decision_count, 1)),
        'requested_cloud_ratio': float(
            requested_cloud_count / max(decision_count, 1)),
        'requested_edge_overload_ratio': float(
            requested_overloaded_edges
            / max(requested_edge_count, 1)),
    }


def evaluate_policy(env, scenario, trainers, arglist, forecast_values,
                    realized_demand_values, mc_values,
                    forecast_capacities):
    forecast_values = np.asarray(forecast_values, dtype=np.float64)
    realized_demand_values = np.asarray(
        realized_demand_values, dtype=np.float64)
    mc_values = np.asarray(mc_values, dtype=np.float64)
    forecast_capacities = np.asarray(
        forecast_capacities, dtype=np.float64)
    held_out_periods = int(len(forecast_values))
    if not (
            held_out_periods > 0
            and len(realized_demand_values) == held_out_periods
            and len(mc_values) == held_out_periods
            and len(forecast_capacities) == held_out_periods):
        raise ValueError(
            'Held-out forecast, MC, and capacity arrays must have one equal '
            'positive length.')
    if held_out_periods != 144:
        raise ValueError(
            'Protocol-v45 requires exactly 144 held-out decision periods; '
            'got %d.' % held_out_periods)

    env.world.workflow_phase = 'eval'
    _reset_workflow_batch_cursor(env.world)
    eval_rng = np.random.RandomState(arglist.seed + 100000)
    input_cursor = _CapacityInputBlockCursor(
        forecast_values,
        realized_demand_values,
        mc_values,
        forecast_capacities,
        block_size=arglist.provisioning_horizon)

    slot_latency = []
    slot_latency_task_counts = []
    slot_d1 = []
    slot_miss_ratio = []
    slot_tardiness = []
    slot_tardiness_penalty = []
    slot_team_reward = []
    slot_legacy_reward = []
    slot_provisioning_ratio = []
    slot_capacity_change = []

    total_misses = 0
    total_deadlines = 0
    total_tardiness_sum_ms = 0.0
    total_latency_task_seconds = 0.0
    total_latency_tasks = 0

    observations = None
    for slot_index in range(held_out_periods):
        episode_start = (
            slot_index % int(arglist.max_episode_len) == 0)
        if episode_start:
            env.reset()
            (forecast_value, realized_demand_value,
             mc_value, forecast_capacity_value) = (
                input_cursor.get(slot_index))
            observations = _install_period_inputs(
                env.world, scenario,
                forecast_value, realized_demand_value, mc_value,
                forecast_capacity_value,
                logical_slot_index=slot_index,
                arglist=arglist)
            _assert_decision_slot_alignment(
                env.world, slot_index)

        if arglist.algo.upper() == 'RANDOMOFFLOAD':
            actions = [
                np.asarray([
                    eval_rng.randint(int(ncat))
                    for ncat in space.nvec], dtype=np.int32)
                for space in env.action_space
            ]
        else:
            actions = [
                np.asarray(
                    trainer.deterministic_action(obs),
                    dtype=np.int32)
                for trainer, obs in zip(trainers, observations)
            ]

        next_observations, reward_n, _, info_n = env.step(actions)
        _assert_post_step_execution_queues_cleared(
            env.world)
        current_info = info_n['n']
        avg_task_latency, max_active_latency, active_tasks = (
            _active_service_metrics(current_info))
        slot_latency.append(float(avg_task_latency))
        slot_latency_task_counts.append(int(active_tasks))
        total_latency_task_seconds += (
            float(avg_task_latency) * int(active_tasks))
        total_latency_tasks += int(active_tasks)

        total_u = max(sum(
            float(info['raw_u']) for info in current_info), 1.0)
        slot_d1.append(float(max_active_latency / total_u))

        step_misses = int(sum(
            int(info.get('deadline_misses', 0))
            for info in current_info))
        step_deadlines = int(sum(
            int(info.get('deadline_total', 0))
            for info in current_info))
        step_tardiness_sum_ms = float(sum(
            float(info.get('tardiness_sum_ms', 0.0))
            for info in current_info))
        if step_misses > 0 and step_tardiness_sum_ms <= 1e-12:
            raise RuntimeError(
                'Deadline metric inconsistency: deadline_misses=%d but '
                'tardiness_sum_ms=%g.'
                % (step_misses, step_tardiness_sum_ms))
        total_misses += step_misses
        total_deadlines += step_deadlines
        total_tardiness_sum_ms += step_tardiness_sum_ms
        slot_miss_ratio.append(float(
            step_misses / max(step_deadlines, 1)))
        slot_tardiness.append(float(
            step_tardiness_sum_ms / max(step_deadlines, 1)))

        by_agent_components = getattr(
            env.world, 'last_reward_components_by_agent', {}) or {}
        if by_agent_components:
            step_penalty = float(np.mean([
                float(item.get('local_tardiness_penalty', 0.0))
                for item in by_agent_components.values()
            ]))
        else:
            reward_components = dict(getattr(
                env.world, 'last_reward_components', {}) or {})
            step_penalty = float(reward_components.get(
                'tardiness_penalty',
                reward_components.get(
                    'local_tardiness_penalty', 0.0)))
        slot_tardiness_penalty.append(step_penalty)

        slot_team_reward.append(float(np.mean(reward_n)))
        slot_legacy_reward.append(float(np.sum(reward_n)))
        edge_info = current_info[:-1]
        slot_provisioning_ratio.append(float(
            sum(int(info.get('provisioning_updated', 0))
                for info in edge_info)
            / max(len(edge_info), 1)))
        slot_capacity_change.append(float(np.mean([
            float(info.get('capacity_change', 0.0))
            for info in edge_info
        ])) if edge_info else 0.0)

        has_next = slot_index + 1 < held_out_periods
        next_starts_episode = (
            (slot_index + 1)
            % int(arglist.max_episode_len) == 0)
        if has_next and not next_starts_episode:
            (next_forecast, next_realized_demand,
             next_mc, next_forecast_capacity) = (
                input_cursor.get(slot_index + 1))
            next_observations = _advance_to_next_decision_slot(
                env.world, scenario, arglist,
                next_forecast, next_realized_demand, next_mc,
                next_forecast_capacity,
                global_slot=slot_index + 1)
        observations = next_observations

    def metric(values, mean_value=None, scale=1.0):
        array = np.asarray(values, dtype=np.float64)
        if array.size == 0:
            raise RuntimeError('Held-out evaluation produced an empty metric.')
        mean = (
            float(np.mean(array))
            if mean_value is None
            else float(mean_value))
        return {
            'mean': float(scale * mean),
            'std': float(scale * np.std(array, ddof=0)),
            'count': int(array.size),
        }

    # The held-out split contains exactly 144 decision periods, not 144
    # 25-step episodes.  Return is placed on the same 25-slot scale as the
    # training curves by multiplying the held-out mean slot reward by 25.
    return_horizon = float(arglist.max_episode_len)
    summary = {
        'latency': metric(
            slot_latency,
            mean_value=(
                total_latency_task_seconds
                / max(total_latency_tasks, 1))),
        'd1': metric(slot_d1),
        'deadline_miss_ratio': metric(
            slot_miss_ratio,
            mean_value=(
                total_misses
                / max(total_deadlines, 1))),
        'tardiness': metric(
            slot_tardiness,
            mean_value=(
                total_tardiness_sum_ms
                / max(total_deadlines, 1))),
        'tardiness_penalty': metric(
            slot_tardiness_penalty),
        'team_return': metric(
            slot_team_reward,
            scale=return_horizon),
        'legacy_return': metric(
            slot_legacy_reward,
            scale=return_horizon),
        'provisioning_update_ratio': metric(
            slot_provisioning_ratio),
        'mean_capacity_change': metric(
            slot_capacity_change),
    }
    summary['reward'] = dict(summary['team_return'])
    summary['legacy_reward'] = dict(summary['legacy_return'])
    summary['_metadata'] = {
        'held_out_decision_periods': held_out_periods,
        'workflows_per_decision_period': 30,
        'episode_horizon': int(arglist.max_episode_len),
        'team_return_definition': (
            'episode_horizon multiplied by the mean six-agent raw reward '
            'over held-out decision periods'),
        'workflow_forecast_capacity_alignment': (
            'one new 30-workflow batch, one aggregate forecast entry, and '
            'one capacity entry per decision period'),
    }
    if (
            summary.get('deadline_miss_ratio', {}).get('mean', 0.0) > 0.0
            and summary.get('tardiness', {}).get('mean', 0.0) <= 0.0):
        raise RuntimeError(
            'Evaluation summary is inconsistent: deadline-miss ratio is '
            'positive but mean tardiness is zero.'
        )
    with open(os.path.join(arglist.plots_dir, 'evaluation_summary.json'),
              'w', encoding='utf-8') as stream:
        json.dump(summary, stream, indent=2)
    env.world.workflow_phase = 'train'
    return summary



def _sha256_short(path):
    try:
        with open(path, 'rb') as stream:
            return hashlib.sha256(stream.read()).hexdigest()[:12]
    except (OSError, TypeError):
        return '<unavailable>'


def _sha256_file(path):
    if not path:
        return None
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(
                lambda: stream.read(
                    1024 * 1024),
                b''):
            digest.update(chunk)
    return digest.hexdigest()


def _runtime_source_path(obj):
    try:
        path = inspect.getsourcefile(obj)
    except (TypeError, OSError):
        path = None
    return os.path.abspath(path) if path else '<unknown>'


def _print_runtime_fingerprint(env, scenario, world, arglist):
    entries = [
        ('train.py', os.path.abspath(__file__)),
        ('environment.py', _runtime_source_path(type(env))),
        ('scenario.py', _runtime_source_path(type(scenario))),
        ('newcore.py', _runtime_source_path(type(world))),
        ('utils.py', _runtime_source_path(multiagent_utils)),
        ('maddpg.py', _runtime_source_path(maddpg_runtime)),
    ]
    print('RUNTIME FINGERPRINT')
    print('  protocol: %s' % TRAINING_PROTOCOL)
    for name, path in entries:
        print('  %s: %s [sha256=%s]' % (
            name, path, _sha256_short(path)))
    print(
        '  capacity: fixed_edge={:.1f}, edge_ceiling={:.1f}, cloud={:.1f}'
        .format(
            float(arglist.fixed_edge_capacity),
            float(arglist.edge_capacity_ceiling),
            float(arglist.cloud_capacity)))
    print(
        '  local_credit_reward=%s collaborative=%s'
        % (
            bool(getattr(world, 'local_credit_reward', False)),
            bool(getattr(world, 'collaborative', False))))


def _assert_environment_interface(env, world):
    """Fail before training if runtime files expose the wrong paper interface."""
    if int(getattr(env, 'n', -1)) != 6 or len(world.agents) != 6:
        raise RuntimeError(
            'Protocol-v45 requires exactly six decision actors.')
    observation_dims = [
        int(space.shape[0])
        for space in env.observation_space]
    if observation_dims != [40] * 6:
        raise RuntimeError(
            'Protocol-v45 requires six 40-dimensional observations; got %r.'
            % observation_dims)
    action_heads = []
    for space in env.action_space:
        nvec = np.asarray(
            getattr(space, 'nvec', []),
            dtype=np.int64).reshape(-1)
        action_heads.append(
            nvec.tolist())
    if action_heads != [[6] * 5 for _ in range(6)]:
        raise RuntimeError(
            'Protocol-v45 requires five six-class categorical heads per '
            'actor; got %r.' % action_heads)
    if (
            not bool(getattr(world, 'local_credit_reward', False))
            or bool(getattr(world, 'collaborative', True))):
        raise RuntimeError(
            'Protocol-v45 requires attributable per-agent rewards with '
            'world.local_credit_reward=True and world.collaborative=False.')



def _assert_optimizer_math_runtime(arglist):
    """Verify the loaded MADDPG optimizer implementation and TTUR formula.

    The TTUR endpoint is checked with an independent full-progress probe,
    so short smoke-test runs do not falsely fail merely because their
    training horizon does not exceed replay warm-up.
    """
    algo = str(getattr(arglist, 'algo', '')).upper()
    if algo not in ['MADDPG', 'PRED_MADDPG', 'SADDPG']:
        return

    expected = {
        'MATH_REVISION':
            'user-ttur-c2-a4-factorized-kl005-v39',
        'ACTOR_KL_BETA': 0.05,
        'ACTOR_KL_HEAD_REDUCTION': 'mean',
        'CRITIC_HUBER_DELTA': 1.0,
        'TWIN_CRITIC_LOSS_REDUCTION': 'mean',
    }

    failures = []

    # 1. Verify that the intended maddpg.py implementation is loaded.
    for name, wanted in expected.items():
        actual = getattr(maddpg_runtime, name, None)

        if isinstance(wanted, float):
            if actual is None or not np.isclose(
                    float(actual),
                    wanted,
                    rtol=0.0,
                    atol=1e-12):
                failures.append(
                    '%s=%r expected=%r'
                    % (name, actual, wanted)
                )
        elif actual != wanted:
            failures.append(
                '%s=%r expected=%r'
                % (name, actual, wanted)
            )

    # 2. Verify the mathematical endpoint of the TTUR schedule.
    #
    # Use an artificial one-step post-warm-up interval. This guarantees
    # progress == 1 independently of the selected smoke-test/training length.
    warmup_steps = max(
        int(getattr(arglist, 'warmup_steps', 0)),
        0,
    )
    probe_total_steps = warmup_steps + 1

    probe_actor_lr, probe_critic_lr = _ddpg_learning_rates(
        arglist,
        probe_total_steps,
        probe_total_steps,
    )

    expected_actor_lr = float(arglist.actor_lr) * 0.0625
    expected_critic_lr = float(arglist.critic_lr) * 0.25

    if not np.isclose(
            probe_actor_lr,
            expected_actor_lr,
            rtol=1e-10,
            atol=1e-15):
        failures.append(
            'TTUR endpoint ActorLR=%g expected=%g'
            % (probe_actor_lr, expected_actor_lr)
        )

    if not np.isclose(
            probe_critic_lr,
            expected_critic_lr,
            rtol=1e-10,
            atol=1e-15):
        failures.append(
            'TTUR endpoint CriticLR=%g expected=%g'
            % (probe_critic_lr, expected_critic_lr)
        )

    if failures:
        raise RuntimeError(
            'Optimizer math runtime mismatch. Loaded maddpg.py=%s. %s'
            % (
                _runtime_source_path(maddpg_runtime),
                '; '.join(failures),
            )
        )

    # 3. Report the endpoint that the current run will actually reach.
    actual_total_steps = max(
        int(arglist.num_episodes)
        * int(arglist.max_episode_len),
        1,
    )

    actual_actor_lr, actual_critic_lr = _ddpg_learning_rates(
        arglist,
        actual_total_steps,
        actual_total_steps,
    )

    print(
        'OPTIMIZER MATH LOCK: TTUR C/A=2/4; '
        'factorized five-head KL beta=0.05 with head-mean; '
        'Twin-Q loss=mean; Huber=1.0'
    )
    print(
        'TTUR mathematical endpoint ActorLR/CriticLR: '
        '%.2e/%.2e'
        % (probe_actor_lr, probe_critic_lr)
    )
    print(
        'Current-run endpoint ActorLR/CriticLR: %.2e/%.2e '
        '(total_steps=%d, warmup_steps=%d)'
        % (
            actual_actor_lr,
            actual_critic_lr,
            actual_total_steps,
            warmup_steps,
        )
    )

    if bool(getattr(arglist, 'evaluation_only', False)):
        print(
            'EVALUATION-ONLY MODE: optimizer updates are intentionally '
            'disabled; the restored checkpoint will be evaluated on '
            'held-out periods.'
        )
    elif actual_total_steps <= warmup_steps:
        print(
            'WARNING: current training horizon does not exceed replay '
            'warm-up; this training run will perform no DDPG optimizer '
            'updates. Increase --num-episodes or reduce --warmup-steps '
            'when optimizer updates are required.'
        )



def _assert_reward_integrity(world, reward_n):
    """Abort immediately if mixed runtime files alter reward semantics."""
    if not getattr(world, 'local_credit_reward', False):
        raise RuntimeError(
            'Reward integrity failure: local_credit_reward is False. '
            'Wrong scenario.py/newcore.py runtime is loaded.')

    rewards = np.asarray(reward_n, dtype=np.float64).reshape(-1)
    components = getattr(
        world, 'last_reward_components_by_agent', {}) or {}

    n_agents = len(world.agents)
    if rewards.size != n_agents:
        raise RuntimeError(
            'Reward integrity failure: %d rewards for %d agents.'
            % (rewards.size, n_agents))

    if len(components) != n_agents:
        raise RuntimeError(
            'Reward integrity failure: %d per-agent component records for %d '
            'agents. Mixed environment.py/scenario.py versions are likely.'
            % (len(components), n_agents))

    expected_base = 3500.0 / (n_agents * 25.0)

    for index, agent in enumerate(world.agents):
        agent_id = int(agent.id)
        comp = components.get(agent_id)
        if comp is None:
            raise RuntimeError(
                'Reward integrity failure: missing components for agent %d.'
                % agent_id)

        base = float(comp.get('base', float('nan')))
        if not np.isfinite(base) or not np.isclose(
                base, expected_base, rtol=0.0, atol=1e-9):
            raise RuntimeError(
                'Reward integrity failure: agent %d base=%r, expected %.12f. '
                'This protocol retains c1; do not mix a zero-baseline scenario.'
                % (agent_id, base, expected_base))

        omega = float(comp.get('omega', 0.4))
        risk_penalty = float(comp.get('risk_penalty', 0.0))

        reconstructed = (
            base
            - omega * float(comp.get('d1_term', 0.0))
            - (1.0 - omega) * float(comp.get('latency_term', 0.0))
            - float(comp.get('load_penalty', 0.0))
            - float(comp.get('local_tardiness_penalty', 0.0))
            - risk_penalty
            - float(comp.get('provisioning_cost', 0.0))
        )

        if not np.isclose(
                float(rewards[index]), reconstructed,
                rtol=1e-7, atol=1e-7):
            raise RuntimeError(
                'Reward integrity failure for agent %d: reward=%.9f, '
                'reconstructed=%.9f. Mixed runtime files detected.'
                % (agent_id, float(rewards[index]), reconstructed))


def train(arglist, forecast_lambda, realized_demand, mc_provisioning):
    random.seed(arglist.seed)
    np.random.seed(arglist.seed)
    tf.reset_default_graph()
    tf.set_random_seed(arglist.seed)

    logger = start_logging(arglist)
    process = psutil.Process(os.getpid()) if psutil else None
    run_start = time.time()

    from multiagent.environment import MultiAgentEnv
    import multiagent.scenarios as scenarios

    scenario = scenarios.load(arglist.scenario + '.py').Scenario()
    if not callable(getattr(
            scenario, 'advance_workflow_batch', None)):
        raise RuntimeError(
            'Loaded scenario.py is incompatible with protocol-v45: '
            'advance_workflow_batch() is required so every decision slot '
            'receives a new 30-workflow batch.')
    world = scenario.make_world()
    actual_trace = getattr(
        world, 'trace_input', None)
    if arglist.trace_input:
        if (
                actual_trace is None
                or Path(
                    actual_trace).resolve()
                != Path(
                    arglist.trace_input).resolve()):
            raise RuntimeError(
                'Scenario trace mismatch: requested %s but loaded %s.'
                % (
                    arglist.trace_input,
                    actual_trace))
    print(
        'Aggregate MARL trace: %s'
        % (
            actual_trace
            if actual_trace
            else '<scenario did not disclose path>'))
    forecast_capacity, split_index = _configure_world(
        world, scenario, arglist, forecast_lambda,
        realized_demand, mc_provisioning)

    if int(arglist.num_cpu) < 1:
        raise ValueError('--num-cpu must be at least 1')

    print_runtime_devices()

    with make_gpu_session(
            num_cpu=int(arglist.num_cpu),
            gpu_id=0) as session:

        gpu_devices = [
            device.name
            for device in session.list_devices()
            if device.device_type == 'GPU'
        ]

        print('Active GPU devices: %s' % gpu_devices)

        if not gpu_devices:
            raise RuntimeError(
                'TensorFlow session was created without an active GPU.'
            )

        env = MultiAgentEnv(
            world,
            _reset_callback_with_interventions(
                scenario,
                arglist
            ),
            scenario.reward,
            scenario.observation,
            scenario.info
        )
        seeded_spaces = (
            _seed_environment_spaces(
                env,
                arglist.seed))
        print(
            'Explicitly seeded %d environment space(s).'
            % seeded_spaces)
        _assert_environment_interface(
            env,
            world)
        _assert_capacity_runtime_semantics(
            world,
            scenario,
            arglist,
            forecast_lambda,
            realized_demand,
            mc_provisioning,
            forecast_capacity)

        periodic_eval_env = None
        periodic_eval_scenario = None
        periodic_eval_forecast_capacity = None
        periodic_eval_split_index = None
        if int(getattr(arglist, 'periodic_eval_episodes', 0)) > 0:
            periodic_eval_scenario = (
                scenarios.load(arglist.scenario + '.py').Scenario())
            periodic_eval_world = periodic_eval_scenario.make_world()
            (periodic_eval_forecast_capacity,
             periodic_eval_split_index) = _configure_world(
                periodic_eval_world,
                periodic_eval_scenario,
                arglist,
                forecast_lambda,
                realized_demand,
                mc_provisioning)
            periodic_eval_env = MultiAgentEnv(
                periodic_eval_world,
                _reset_callback_with_interventions(
                    periodic_eval_scenario, arglist),
                periodic_eval_scenario.reward,
                periodic_eval_scenario.observation,
                periodic_eval_scenario.info)
            _seed_environment_spaces(
                periodic_eval_env,
                arglist.seed + 500000)

        obs_shape_n = [
            (env.observation_space[i].shape[0],)
            for i in range(env.n)
        ]

        _print_runtime_fingerprint(
            env, scenario, world, arglist)
        _assert_optimizer_math_runtime(arglist)
        if periodic_eval_env is not None:
            eval_obs_shape_n = [
                (periodic_eval_env.observation_space[i].shape[0],)
                for i in range(periodic_eval_env.n)
            ]
            if eval_obs_shape_n != obs_shape_n:
                raise RuntimeError(
                    'Periodic eval observation shape mismatch: %r vs %r'
                    % (eval_obs_shape_n, obs_shape_n))
        trainers = get_trainers(
            env, min(env.n, arglist.num_adversaries),
            obs_shape_n, arglist)

        U.initialize()
        trainable_run = bool(trainers)
        saver = tf.train.Saver(max_to_keep=3) if tf.global_variables() else None
        if arglist.restore:
            if saver is None:
                raise ValueError('Cannot restore a policy-free RANDOMOFFLOAD run')
            load_dir = arglist.load_dir or arglist.save_dir
            U.load_state(load_dir, saver=saver)
        else:
            for trainer in trainers:
                if hasattr(trainer, 'initialize_targets'):
                    trainer.initialize_targets()

        if arglist.evaluation_only:
            if not arglist.restore:
                raise ValueError(
                    '--evaluation-only requires --restore and --load-dir')
            evaluation = evaluate_policy(
                env, scenario, trainers, arglist,
                np.asarray(forecast_lambda[split_index:]),
                np.asarray(realized_demand[split_index:]),
                np.asarray(mc_provisioning[split_index:]),
                np.asarray(forecast_capacity[split_index:]))
            print(
                'Evaluation-only held-out result: %s'
                % json.dumps(evaluation))
            print(
                '[%s] %s evaluation-only complete.'
                % (arglist.algo, arglist.mode))
            sys.stdout = sys.__stdout__
            logger.close()
            return evaluation

        total_steps = arglist.num_episodes * arglist.max_episode_len
        train_step = 0
        losses = []
        episode_team_returns = []
        episode_legacy_returns = []
        episode_latencies = []
        episode_d1 = []
        episode_tardiness = []
        episode_times = []
        episode_memories = []
        episode_comms = []

        # Read-only diagnostic histories. These are not optimization targets and
        # are not used by the replay/update path.
        episode_edge_latencies = []
        episode_cloud_latencies = []
        episode_cloud_task_ratios = []
        episode_edge_rhos = []
        episode_edge_rho_p50 = []
        episode_edge_rho_p90 = []
        episode_edge_rho_p95 = []
        episode_edge_rho_ge_080 = []
        episode_edge_rho_ge_095 = []
        episode_mean_edge_capacity = []
        episode_mean_edge_arrival = []
        episode_fallback_ratios = []
        episode_requested_cloud_ratios = []
        episode_greedy_cloud_ratios = []
        episode_edge_tail_latency_ge_080 = []
        episode_edge_tail_latency_ge_095 = []
        episode_requested_edge_overload_ratio = []
        episode_requested_overload_excess = []
        episode_fallback_by_origin = []

        episode_reward_base = []
        episode_reward_d1_penalty = []
        episode_reward_avg_latency_penalty = []
        episode_reward_load_penalty = []
        episode_reward_tardiness_penalty = []
        episode_reward_requested_risk = []
        episode_reward_spread = []
        episode_reward_raw_team_slot = []

        final_rewards = []       # historical six-agent sum
        final_team_rewards = []  # true cooperative team return
        final_latencies = []
        final_fixed_eval_latency = []
        final_fixed_eval_team_return = []
        final_fixed_eval_cloud_task = []
        final_fixed_eval_fallback = []
        final_fixed_eval_requested_cloud = []
        final_d1 = []
        final_tardiness = []
        final_times = []
        final_memories = []
        final_comms = []

        best_reward = -float('inf')
        training_periods = split_index
        training_input_cursor = _CapacityInputBlockCursor(
            np.asarray(forecast_lambda[:training_periods]),
            np.asarray(realized_demand[:training_periods]),
            np.asarray(mc_provisioning[:training_periods]),
            np.asarray(forecast_capacity[:training_periods]),
            block_size=arglist.provisioning_horizon)

        if arglist.mode == 'full':
            print(
                'MC capacity-domain check: mean=%.3f target_fixed=%.3f '
                'std=%.3f CV=%.4f min=%.3f max=%.3f' % (
                    float(np.mean(mc_provisioning)),
                    float(world.fixed_edge_capacity),
                    float(np.std(mc_provisioning, ddof=0)),
                    (
                        float(np.std(mc_provisioning, ddof=0))
                        / max(
                            abs(float(np.mean(mc_provisioning))),
                            1e-12)),
                    float(np.min(mc_provisioning)),
                    float(np.max(mc_provisioning))))

        print(
            'Deep diagnostic cadence: every %d step(s)%s' % (
                int(getattr(arglist, 'deep_debug_every', 0)),
                '' if int(getattr(arglist, 'deep_debug_every', 0)) > 0
                else ' [disabled]'))

        if trainers and arglist.algo.upper() in [
                'MADDPG', 'PRED_MADDPG', 'SADDPG']:
            public_det = all(
                callable(getattr(trainer, 'deterministic_action', None))
                for trainer in trainers)
            debug_det = all(
                isinstance(getattr(trainer, 'p_debug', None), dict)
                and callable(getattr(trainer, 'p_debug', {}).get('mode_act'))
                for trainer in trainers)
            print(
                'Deterministic diagnostic interface: public=%s p_debug_mode=%s'
                % (public_det, debug_det))

        legacy_reward_ceiling = (
            3500.0  # 6 agents x 25 slots x [3500/(6*25)]
        )
        print(
            'Reward reporting: console/rewards.pkl = legacy six-agent sum '
            '(nominal base ceiling ~= %.1f); team_rewards.pkl = true team '
            'episode return; replay reward is never agent-summed'
            % legacy_reward_ceiling)

        print(
            'Learning semantics: replay=requested_policy_actions; '
            'reactive_fallback=per-slot-unbiased-seeded-capacity-feasibility; '
            'DDPG/MADQN behavior=deterministic mode + decayed epsilon; '
            'MAPPO behavior=on-policy sampling')
        print(
            'Decision protocol: strictly simultaneous; collision-awareness='
            'previous-slot requested-rho EMA only; no current peer action leak')
        print(
            'Reward execution: local_credit_reward=True => six attributable '
            'agent rewards remain separate; shared_reward flattening is bypassed')
        print(
            'Reward baseline: c1=3500/(6*25)=23.333333 retained; '
            'it is action-independent and kept for historical reporting scale')
        print(
            'Reward weights: global D1=0.40, local latency=0.60, '
            'requested-edge risk=%.2f'
            % float(getattr(world, 'reward_risk_weight', 5.0)))
        print(
            'Checkpoint policy: final full-budget model is reported; '
            'archival interval={} episodes; held-out access during training='
            'disabled'.format(int(arglist.checkpoint_rate)))

        print(
            'Run configuration: algo=%s mode=%s seed=%d action=%s '
            'reward_divisor=%g batch=%d warmup=%d update_every=%d '
            'actor_lr=%g critic_lr=%g policy_delay=%d '
            'forecast_visible=%s provisioning=%s capacity_inputs=%s '
            'provisioning_horizon=%d fallback=%s' % (
                arglist.algo, arglist.mode, arglist.seed,
                '5 destinations',
                arglist.reward_scale, arglist.batch_size,
                arglist.warmup_steps, arglist.update_every,
                arglist.actor_lr, arglist.critic_lr,
                int(arglist.policy_delay),
                not world.no_forecast, world.provisioning_policy,
                ('forecast+mc-cache' if arglist.mode == 'full'
                 else ('forecast-cache'
                       if _uses_dynamic_capacity_inputs(arglist)
                       else 'fixed-capacity slot alignment')),
                int(arglist.provisioning_horizon), world.cloud_fallback))
        print(
            'DDPG stability: deterministic straight-through actor gradient; '
            'factorized five-head KL beta=0.05; '
            'Twin-Q critic losses averaged; '
            'critic updates every event; actor updates every %d critic event(s)'
            % int(arglist.policy_delay))
        print(
            'TTUR: warmup-aware critic exponent=2.0, '
            'actor exponent=4.0')

        for episode_index in range(arglist.num_episodes):
            episode_start = time.time()
            env.reset()
            (forecast_value, realized_demand_value,
             mc_value, forecast_capacity_value) = (
                training_input_cursor.get(train_step))
            observations = _install_period_inputs(
                world, scenario, forecast_value,
                realized_demand_value, mc_value,
                forecast_capacity_value,
                logical_slot_index=train_step,
                arglist=arglist)
            _assert_decision_slot_alignment(
                world, train_step)

            team_return_total = 0.0
            legacy_return_total = 0.0
            step_latencies = []
            step_d1 = []
            step_tardiness = []

            diag_edge_tasks = 0
            diag_cloud_tasks = 0
            diag_total_tasks = 0
            diag_edge_latency_sum = 0.0
            diag_cloud_latency_sum = 0.0
            diag_edge_rho_sum = 0.0
            diag_edge_capacity_sum = 0.0
            diag_edge_arrival_sum = 0.0
            diag_edge_node_count = 0
            diag_edge_rho_samples = []
            diag_edge_latency_ge_080_sum = 0.0
            diag_edge_latency_ge_095_sum = 0.0
            diag_edge_tasks_ge_080 = 0
            diag_edge_tasks_ge_095 = 0
            diag_requested_edge_count = 0
            diag_requested_overloaded_edge_count = 0
            diag_requested_overload_excess_sum = 0.0
            diag_greedy_cloud_sum = 0.0
            diag_greedy_cloud_count = 0
            diag_fallback_count = 0
            diag_requested_cloud_count = 0
            diag_decision_count = 0
            diag_origin_fallback = np.zeros(env.n, dtype=np.float64)
            diag_origin_decisions = np.zeros(env.n, dtype=np.float64)

            reward_base_values = []
            reward_d1_penalty_values = []
            reward_avg_latency_penalty_values = []
            reward_load_penalty_values = []
            reward_tardiness_penalty_values = []
            reward_requested_risk_values = []
            reward_spread_values = []
            reward_raw_team_slot_values = []

            for episode_step in range(arglist.max_episode_len):
                # For dynamic modes, the next slot's cached inputs were already
                # installed after the preceding env.step(). Reinstalling them
                # here repeated a global six-agent feature refresh every slot.
                algo = arglist.algo.upper()
                epsilon = _epsilon(arglist, train_step, total_steps)

                deep_debug_every = int(getattr(arglist, 'deep_debug_every', 0))
                if (deep_debug_every > 0
                        and train_step % deep_debug_every == 0
                        and algo != 'RANDOMOFFLOAD'):
                    greedy_ratio = _greedy_requested_cloud_ratio(
                        trainers, observations, env.action_space)
                    if not np.isfinite(greedy_ratio):
                        trainer_types = [
                            '%s.%s' % (
                                type(trainer).__module__,
                                type(trainer).__name__)
                            for trainer in trainers
                        ]
                        raise RuntimeError(
                            'Deep greedy diagnostic is enabled but no finite '
                            'deterministic action ratio was produced. '
                            'Trainer types: %s' % trainer_types)
                    diag_greedy_cloud_sum += float(greedy_ratio)
                    diag_greedy_cloud_count += 1

                if algo == 'RANDOMOFFLOAD':
                    actions = [
                        np.asarray(space.sample(), dtype=np.int32)
                        for space in env.action_space
                    ]
                else:
                    actions = []
                    for i, (trainer, obs) in enumerate(
                            zip(trainers, observations)):
                        if algo == 'MAPPO':
                            # MAPPO must sample its actual on-policy behavior.
                            action = np.asarray(
                                trainer.action(obs), dtype=np.int32)
                        else:
                            # MADDPG/PRED_MADDPG/SADDPG/MADQN execute the
                            # deterministic policy mode and use one explicit
                            # epsilon-greedy process for exploration.
                            action = np.asarray(
                                trainer.deterministic_action(obs),
                                dtype=np.int32)
                            if np.random.rand() < epsilon:
                                action = np.asarray(
                                    env.action_space[i].sample(),
                                    dtype=np.int32)
                        actions.append(action)

                next_observations, reward_n, done_n, info_n = env.step(actions)
                _assert_post_step_execution_queues_cleared(
                    world)

                # Runtime-version guard only: validate the reward path once on
                # the first real environment transition, then stay completely
                # out of the training hot path.
                if not getattr(world, '_reward_integrity_checked', False):
                    _assert_reward_integrity(world, reward_n)
                    world._reward_integrity_checked = True
                    print(
                        '[OK] Reward integrity validated once; '
                        'continuing normal training.')

                terminal = (
                    episode_step + 1
                    >= arglist.max_episode_len)
                if not terminal:
                    (next_forecast, next_realized_demand,
                     next_mc, next_forecast_capacity) = (
                        training_input_cursor.get(train_step + 1))
                    next_observations = _advance_to_next_decision_slot(
                        world, scenario, arglist,
                        next_forecast, next_realized_demand, next_mc,
                        next_forecast_capacity,
                        global_slot=train_step + 1)
                executed_actions = info_n.get('executed_action_n', actions)
                if trainable_run:
                    scaled_reward_n = [
                        float(value) / float(arglist.reward_scale)
                        for value in reward_n
                    ]

                    # The policy-requested destination is the action of the MDP.
                    # Reactive fallback is an environment-side feasibility
                    # correction and therefore belongs to the transition/reward.
                    # Storing fallback-corrected destinations in replay creates
                    # an actor-critic semantic mismatch: the critic is trained
                    # on executed cloud actions while the actor is optimized on
                    # its original edge requests. Keep requested actions in
                    # replay for every learning algorithm; executed_actions are
                    # retained only for diagnostics and physical metrics.
                    replay_actions = actions

                    for i, trainer in enumerate(trainers):
                        trainer.experience(
                            observations[i], replay_actions[i],
                            scaled_reward_n[i], next_observations[i],
                            done_n[i], terminal)

                train_step += 1
                current_lr = _learning_rate(
                    arglist, train_step, total_steps)
                current_actor_lr, current_critic_lr = (
                    _ddpg_learning_rates(
                        arglist, train_step, total_steps))

                if (algo == 'MAPPO'
                        and train_step > 0
                        and train_step % int(arglist.ppo_batch_size) == 0):
                    for trainer in trainers:
                        trainer.preupdate()
                    for trainer in trainers:
                        loss = trainer.update(trainers, train_step)
                        if loss is not None:
                            losses.append(loss)
                elif algo in ['MADDPG', 'PRED_MADDPG', 'SADDPG']:
                    if (train_step >= arglist.warmup_steps
                            and train_step % int(arglist.update_every) == 0):
                        for trainer in trainers:
                            trainer.preupdate()
                        for trainer in trainers:
                            loss = trainer.update(
                                trainers, train_step,
                                actor_learning_rate=current_actor_lr,
                                critic_learning_rate=current_critic_lr)
                            if loss is not None:
                                losses.append(loss)
                elif algo == 'MADQN':
                    if (train_step >= arglist.warmup_steps
                            and train_step % int(arglist.update_every) == 0):
                        for trainer in trainers:
                            trainer.preupdate()
                        for trainer in trainers:
                            loss = trainer.update(
                                trainers, train_step,
                                learning_rate=current_lr)
                            if loss is not None:
                                losses.append(loss)

                current_info = info_n['n']

                reward_components = dict(
                    getattr(world, 'last_reward_components', {}) or {})
                reward_base_values.append(float(
                    reward_components.get('base', 0.0)))
                diagnostic_omega = float(
                    reward_components.get('omega', 0.4))
                reward_d1_penalty_values.append(
                    diagnostic_omega
                    * float(reward_components.get('d1_term', 0.0)))
                reward_avg_latency_penalty_values.append(
                    (1.0 - diagnostic_omega)
                    * float(reward_components.get('latency_term', 0.0)))
                reward_load_penalty_values.append(float(
                    reward_components.get('load_penalty', 0.0)))
                reward_tardiness_penalty_values.append(float(
                    reward_components.get(
                        'local_tardiness_penalty',
                        reward_components.get(
                            'tardiness_penalty', 0.0))))

                by_agent_components = getattr(
                    world, 'last_reward_components_by_agent', {}) or {}
                reward_requested_risk_values.append(float(np.mean([
                    float(item.get(
                        'risk_penalty',
                        float(item.get('risk_weight', 5.0))
                        * float(item.get(
                            'local_requested_overload_excess', 0.0))))
                    for item in by_agent_components.values()
                ])) if by_agent_components else 0.0)

                reward_spread_values.append(float(np.std(
                    np.asarray(reward_n, dtype=np.float64))))

                reward_raw_team_slot_values.append(float(
                    np.mean(np.asarray(reward_n, dtype=np.float64))))

                for origin_index, (requested_action, executed_action) in enumerate(
                        zip(actions, executed_actions)):
                    requested_arr = np.asarray(
                        requested_action, dtype=np.int32).reshape(-1)
                    executed_arr = np.asarray(
                        executed_action, dtype=np.int32).reshape(-1)
                    count = min(len(requested_arr), len(executed_arr), 5)
                    if count <= 0:
                        continue
                    cloud_id = env.n - 1
                    diag_origin_fallback[origin_index] += float(np.sum(
                        (requested_arr[:count] != cloud_id)
                        & (executed_arr[:count] == cloud_id)))
                    diag_origin_decisions[origin_index] += float(count)

                slot_diag = _slot_routing_diagnostics(
                    current_info, actions, executed_actions)
                diag_edge_tasks += slot_diag['edge_tasks']
                diag_cloud_tasks += slot_diag['cloud_tasks']
                diag_total_tasks += slot_diag['total_tasks']
                diag_edge_latency_sum += slot_diag['edge_latency_sum']
                diag_cloud_latency_sum += slot_diag['cloud_latency_sum']
                diag_edge_rho_sum += slot_diag['edge_rho_sum']
                diag_edge_capacity_sum += slot_diag['edge_capacity_sum']
                diag_edge_arrival_sum += slot_diag['edge_arrival_sum']
                diag_edge_node_count += slot_diag['edge_node_count']
                diag_edge_rho_samples.extend(slot_diag['edge_rho_samples'])
                diag_edge_latency_ge_080_sum += slot_diag['edge_latency_ge_080_sum']
                diag_edge_latency_ge_095_sum += slot_diag['edge_latency_ge_095_sum']
                diag_edge_tasks_ge_080 += slot_diag['edge_tasks_ge_080']
                diag_edge_tasks_ge_095 += slot_diag['edge_tasks_ge_095']
                diag_requested_edge_count += slot_diag['requested_edge_count']
                diag_requested_overloaded_edge_count += (
                    slot_diag['requested_overloaded_edge_count'])
                diag_requested_overload_excess_sum += (
                    slot_diag['requested_overload_excess_sum'])
                diag_fallback_count += slot_diag['fallback_count']
                diag_requested_cloud_count += slot_diag['requested_cloud_count']
                diag_decision_count += slot_diag['decision_count']

                avg_task_latency, max_active_latency, _ = (
                    _active_service_metrics(current_info)
                )
                total_capacity = max(sum(
                    info.get('raw_u', 0.0) for info in current_info), 1.0)

                # AvgLat is the task-weighted mean service latency.
                # D1 keeps its max-latency objective, but only among nodes that
                # actually execute tasks in the current slot.
                step_latencies.append(avg_task_latency)
                step_d1.append(max_active_latency / total_capacity)
                step_tardiness.append(max(
                    info.get('tardiness', 0.0) for info in current_info))
                slot_team_reward = float(np.mean(reward_n))
                team_return_total += slot_team_reward
                legacy_return_total += float(np.sum(reward_n))
                observations = next_observations

                if all(done_n):
                    break

            episode_team_returns.append(team_return_total)
            episode_legacy_returns.append(legacy_return_total)
            episode_latencies.append(float(np.mean(step_latencies)))
            episode_d1.append(float(np.mean(step_d1)))
            episode_tardiness.append(
                float(np.mean(reward_tardiness_penalty_values))
            )
            episode_times.append(time.time() - episode_start)
            episode_memories.append(
                process.memory_info().rss / (1024.0 ** 2)
                if process else float('nan'))
            episode_comms.append(
                len(env.agents) * env.world.dim_c * 4.0 / 1024.0)

            episode_edge_latencies.append(
                float(diag_edge_latency_sum / diag_edge_tasks)
                if diag_edge_tasks > 0 else float('nan'))
            episode_cloud_latencies.append(
                float(diag_cloud_latency_sum / diag_cloud_tasks)
                if diag_cloud_tasks > 0 else float('nan'))
            episode_cloud_task_ratios.append(
                float(diag_cloud_tasks / max(diag_total_tasks, 1)))
            episode_edge_rhos.append(
                float(diag_edge_rho_sum / diag_edge_tasks)
                if diag_edge_tasks > 0 else float('nan'))

            if diag_edge_rho_samples:
                rho_array = np.asarray(diag_edge_rho_samples, dtype=np.float64)
                episode_edge_rho_p50.append(float(np.percentile(rho_array, 50)))
                episode_edge_rho_p90.append(float(np.percentile(rho_array, 90)))
                episode_edge_rho_p95.append(float(np.percentile(rho_array, 95)))
                episode_edge_rho_ge_080.append(float(np.mean(rho_array >= 0.80)))
                episode_edge_rho_ge_095.append(float(np.mean(rho_array >= 0.95)))
            else:
                episode_edge_rho_p50.append(float('nan'))
                episode_edge_rho_p90.append(float('nan'))
                episode_edge_rho_p95.append(float('nan'))
                episode_edge_rho_ge_080.append(0.0)
                episode_edge_rho_ge_095.append(0.0)

            episode_mean_edge_capacity.append(
                float(diag_edge_capacity_sum / diag_edge_node_count)
                if diag_edge_node_count > 0 else float('nan'))
            episode_mean_edge_arrival.append(
                float(diag_edge_arrival_sum / diag_edge_node_count)
                if diag_edge_node_count > 0 else float('nan'))

            episode_fallback_ratios.append(
                float(diag_fallback_count / max(diag_decision_count, 1)))
            episode_requested_cloud_ratios.append(
                float(diag_requested_cloud_count / max(diag_decision_count, 1)))
            episode_requested_edge_overload_ratio.append(float(
                diag_requested_overloaded_edge_count
                / max(diag_requested_edge_count, 1)))
            episode_requested_overload_excess.append(float(
                diag_requested_overload_excess_sum
                / max(diag_requested_edge_count, 1)))
            episode_fallback_by_origin.append(np.divide(
                diag_origin_fallback,
                np.maximum(diag_origin_decisions, 1.0)))

            episode_reward_base.append(float(np.mean(reward_base_values)))
            episode_reward_d1_penalty.append(float(
                np.mean(reward_d1_penalty_values)))
            episode_reward_avg_latency_penalty.append(float(
                np.mean(reward_avg_latency_penalty_values)))
            episode_reward_load_penalty.append(float(
                np.mean(reward_load_penalty_values)))
            episode_reward_tardiness_penalty.append(float(
                np.mean(reward_tardiness_penalty_values)))
            episode_reward_requested_risk.append(float(
                np.mean(reward_requested_risk_values)))
            episode_reward_spread.append(float(
                np.mean(reward_spread_values)))
            episode_reward_raw_team_slot.append(float(
                np.mean(reward_raw_team_slot_values)))

            episode_greedy_cloud_ratios.append(
                float(diag_greedy_cloud_sum / diag_greedy_cloud_count)
                if diag_greedy_cloud_count > 0 else float('nan'))

            total_edge_latency_sum = (
                diag_edge_latency_sum if diag_edge_latency_sum > 0.0 else 1.0)
            episode_edge_tail_latency_ge_080.append(float(
                diag_edge_latency_ge_080_sum / total_edge_latency_sum))
            episode_edge_tail_latency_ge_095.append(float(
                diag_edge_latency_ge_095_sum / total_edge_latency_sum))

            completed = episode_index + 1
            if completed % arglist.save_rate == 0:
                window = slice(completed - arglist.save_rate, completed)
                mean_team_return = float(np.mean(
                    episode_team_returns[window]))
                mean_legacy_return = float(np.mean(
                    episode_legacy_returns[window]))
                mean_latency = float(np.mean(episode_latencies[window]))
                mean_d1 = float(np.mean(episode_d1[window]))
                mean_tardiness = float(np.mean(episode_tardiness[window]))

                mean_edge_latency = float(np.nanmean(
                    episode_edge_latencies[window]))
                mean_cloud_latency = float(np.nanmean(
                    episode_cloud_latencies[window]))
                mean_cloud_task_ratio = float(np.mean(
                    episode_cloud_task_ratios[window]))
                mean_edge_rho = float(np.nanmean(
                    episode_edge_rhos[window]))
                edge_rho_p50 = float(np.nanmean(
                    episode_edge_rho_p50[window]))
                edge_rho_p90 = float(np.nanmean(
                    episode_edge_rho_p90[window]))
                edge_rho_p95 = float(np.nanmean(
                    episode_edge_rho_p95[window]))
                edge_rho_ge_080 = float(np.mean(
                    episode_edge_rho_ge_080[window]))
                edge_rho_ge_095 = float(np.mean(
                    episode_edge_rho_ge_095[window]))
                mean_edge_capacity = float(np.nanmean(
                    episode_mean_edge_capacity[window]))
                mean_edge_arrival = float(np.nanmean(
                    episode_mean_edge_arrival[window]))
                mean_fallback_ratio = float(np.mean(
                    episode_fallback_ratios[window]))
                mean_requested_cloud_ratio = float(np.mean(
                    episode_requested_cloud_ratios[window]))
                greedy_window = np.asarray(
                    episode_greedy_cloud_ratios[window], dtype=np.float64)
                finite_greedy = greedy_window[np.isfinite(greedy_window)]

                # Always take one read-only deterministic-policy snapshot at
                # every save boundary. This makes GreedyReqCloud available
                # even when the high-frequency deep diagnostic is disabled
                # (e.g. figures/formal runs). Only a handful of actor forward
                # passes are added once per save interval.
                greedy_snapshot_ratio = float('nan')
                if trainers and arglist.algo.upper() != 'RANDOMOFFLOAD':
                    greedy_snapshot_ratio = _greedy_requested_cloud_ratio(
                        trainers, observations, env.action_space)

                if finite_greedy.size > 0:
                    mean_greedy_cloud_ratio = float(np.mean(finite_greedy))
                    greedy_diagnostic_source = 'window-sampled'
                elif np.isfinite(greedy_snapshot_ratio):
                    mean_greedy_cloud_ratio = float(greedy_snapshot_ratio)
                    greedy_diagnostic_source = 'save-boundary-snapshot'
                else:
                    mean_greedy_cloud_ratio = float('nan')
                    greedy_diagnostic_source = 'unavailable'

                edge_tail_latency_ge_080 = float(np.mean(
                    episode_edge_tail_latency_ge_080[window]))
                edge_tail_latency_ge_095 = float(np.mean(
                    episode_edge_tail_latency_ge_095[window]))
                requested_edge_overload_ratio = float(np.mean(
                    episode_requested_edge_overload_ratio[window]))
                requested_overload_excess = float(np.mean(
                    episode_requested_overload_excess[window]))
                fallback_by_origin = np.mean(np.asarray(
                    episode_fallback_by_origin[window],
                    dtype=np.float64), axis=0)

                reward_base = float(np.mean(
                    episode_reward_base[window]))
                reward_d1_penalty = float(np.mean(
                    episode_reward_d1_penalty[window]))
                reward_avg_latency_penalty = float(np.mean(
                    episode_reward_avg_latency_penalty[window]))
                reward_load_penalty = float(np.mean(
                    episode_reward_load_penalty[window]))
                reward_tardiness_penalty = float(np.mean(
                    episode_reward_tardiness_penalty[window]))
                reward_requested_risk = float(np.mean(
                    episode_reward_requested_risk[window]))
                reward_spread = float(np.mean(
                    episode_reward_spread[window]))
                reward_raw_team_slot = float(np.mean(
                    episode_reward_raw_team_slot[window]))

                fixed_eval = None
                if periodic_eval_env is not None:
                    eval_split = int(periodic_eval_split_index)
                    fixed_eval = evaluate_policy_fixed_subset(
                        periodic_eval_env,
                        periodic_eval_scenario,
                        trainers,
                        arglist,
                        np.asarray(forecast_lambda[eval_split:]),
                        np.asarray(realized_demand[eval_split:]),
                        np.asarray(mc_provisioning[eval_split:]),
                        np.asarray(
                            periodic_eval_forecast_capacity[eval_split:]),
                        int(arglist.periodic_eval_episodes))

                final_rewards.append(mean_legacy_return)
                final_team_rewards.append(mean_team_return)
                final_latencies.append(mean_latency)
                if fixed_eval is not None:
                    final_fixed_eval_team_return.append(
                        fixed_eval['team_return'])
                    final_fixed_eval_latency.append(
                        fixed_eval['avg_latency_seconds'])
                    final_fixed_eval_cloud_task.append(
                        fixed_eval['cloud_task_ratio'])
                    final_fixed_eval_fallback.append(
                        fixed_eval['fallback_ratio'])
                    final_fixed_eval_requested_cloud.append(
                        fixed_eval['requested_cloud_ratio'])
                else:
                    final_fixed_eval_team_return.append(float('nan'))
                    final_fixed_eval_latency.append(float('nan'))
                    final_fixed_eval_cloud_task.append(float('nan'))
                    final_fixed_eval_fallback.append(float('nan'))
                    final_fixed_eval_requested_cloud.append(float('nan'))
                final_d1.append(mean_d1)
                final_tardiness.append(mean_tardiness)
                final_times.append(float(np.mean(episode_times[window])))
                final_memories.append(float(np.nanmean(episode_memories[window])))
                final_comms.append(float(np.mean(episode_comms[window])))

                metric_map = {
                    'rewards': final_rewards,
                    'team_rewards': final_team_rewards,
                    'latency': final_latencies,
                    'd1': final_d1,
                    'tardiness': final_tardiness,
                    'time': final_times,
                    'memory': final_memories,
                    'comm': final_comms,
                }
                if periodic_eval_env is not None:
                    metric_map.update({
                        'fixed_eval_latency': final_fixed_eval_latency,
                        'fixed_eval_team_return':
                            final_fixed_eval_team_return,
                        'fixed_eval_cloud_task': final_fixed_eval_cloud_task,
                        'fixed_eval_fallback': final_fixed_eval_fallback,
                        'fixed_eval_requested_cloud':
                            final_fixed_eval_requested_cloud,
                    })
                for key, values in metric_map.items():
                    _save_pickle(
                        os.path.join(arglist.plots_dir, key + '.pkl'), values)
                checkpoint_due = (
                    saver is not None
                    and int(arglist.checkpoint_rate) > 0
                    and completed % int(arglist.checkpoint_rate) == 0)
                if checkpoint_due:
                    _save_pickle(
                        os.path.join(arglist.plots_dir, 'loss_data.pkl'), losses)
                    U.save_state(arglist.save_dir, saver=saver)

                if (saver is not None
                        and arglist.save_best_checkpoint
                        and fixed_eval is not None
                        and float(fixed_eval['team_return']) > best_reward):
                    previous_best = best_reward
                    best_reward = float(fixed_eval['team_return'])
                    best_dir = os.path.join(
                        os.path.dirname(arglist.save_dir), 'best_model')
                    os.makedirs(best_dir, exist_ok=True)
                    U.save_state(best_dir, saver=saver)

                    best_meta = {
                        'criterion': (
                            'fixed held-out deterministic team_return maximum'),
                        'episodes_completed': int(completed),
                        'training_steps': int(train_step),
                        'team_return': float(best_reward),
                        'training_window_team_return': float(mean_team_return),
                        'fixed_heldout_team_return': float(best_reward),
                        'legacy_six_agent_return': float(mean_legacy_return),
                        'avg_latency_seconds': float(mean_latency),
                        'avg_latency_ms': float(mean_latency * 1000.0),
                        'mean_d1': float(mean_d1),
                        'mean_tardiness': float(mean_tardiness),
                        'previous_best_team_return': (
                            None if not np.isfinite(previous_best)
                            else float(previous_best)),
                        'fixed_heldout_evaluation': fixed_eval,
                        'checkpoint_dir': best_dir,
                    }
                    with open(
                            os.path.join(
                                arglist.plots_dir,
                                'best_checkpoint.json'),
                            'w', encoding='utf-8') as stream:
                        json.dump(
                            best_meta, stream,
                            indent=2, ensure_ascii=False)

                    print(
                        "*** NEW BEST CHECKPOINT *** "
                        "episodes={} FixedEvalTeamReturn={:.3f} "
                        "AvgLat={:.3f}ms D1={:.6f}".format(
                            completed,
                            best_reward,
                            mean_latency * 1000.0,
                            mean_d1 * 1e6))
                    print("*** Saved: {} ***".format(best_dir))

                progress = {
                    'episodes_completed': completed,
                    'training_steps': train_step,
                    'mean_team_episode_return': mean_team_return,
                    'mean_legacy_six_agent_return': mean_legacy_return,
                    'mean_raw_reward': mean_legacy_return,
                    'mean_latency_seconds': mean_latency,
                    'fixed_heldout_evaluation': fixed_eval,
                    'mean_d1': mean_d1,
                    'mean_tardiness': mean_tardiness,
                    'diagnostics': {
                        'edge_task_weighted_latency_seconds': mean_edge_latency,
                        'cloud_task_weighted_latency_seconds': mean_cloud_latency,
                        'cloud_task_ratio': mean_cloud_task_ratio,
                        'task_weighted_mean_edge_rho': mean_edge_rho,
                        'edge_rho_p50': edge_rho_p50,
                        'edge_rho_p90': edge_rho_p90,
                        'edge_rho_p95': edge_rho_p95,
                        'edge_rho_ge_0_80_ratio': edge_rho_ge_080,
                        'edge_rho_ge_0_95_ratio': edge_rho_ge_095,
                        'mean_active_edge_capacity': mean_edge_capacity,
                        'mean_active_edge_arrival': mean_edge_arrival,
                        'reactive_fallback_ratio': mean_fallback_ratio,
                        'requested_cloud_ratio': mean_requested_cloud_ratio,
                        'greedy_requested_cloud_ratio': mean_greedy_cloud_ratio,
                        'greedy_requested_cloud_snapshot_ratio':
                            greedy_snapshot_ratio,
                        'greedy_diagnostic_source':
                            greedy_diagnostic_source,
                        'edge_latency_share_from_rho_ge_0_80':
                            edge_tail_latency_ge_080,
                        'edge_latency_share_from_rho_ge_0_95':
                            edge_tail_latency_ge_095,
                        'requested_edge_overload_ratio':
                            requested_edge_overload_ratio,
                        'requested_overload_excess':
                            requested_overload_excess,
                    },
                    'learning_rate': current_lr,
                    'actor_learning_rate': current_actor_lr,
                    'critic_learning_rate': current_critic_lr,
                    'policy_delay': int(arglist.policy_delay),
                    'epsilon': _epsilon(arglist, train_step, total_steps),
                    'elapsed_seconds': time.time() - run_start,
                }
                with open(os.path.join(arglist.plots_dir, 'progress.json'),
                          'w', encoding='utf-8') as stream:
                    json.dump(progress, stream, indent=2)
                # Keep the original compact console format.  The full
                # machine-readable record is still saved to progress.json.
                print(
                    "steps: {}, episodes: {}, mean reward: {:.2f}, "
                    "TeamReturn: {:.2f}, D1: {:.6f}, AvgLat: {:.3f}ms, "
                    "ActorLR/CriticLR: {:.1e}/{:.1e}, time: {}".format(
                        train_step,
                        completed,
                        mean_legacy_return,
                        mean_team_return,
                        mean_d1 * 1e6,
                        mean_latency * 1000.0,
                        current_actor_lr,
                        current_critic_lr,
                        round(time.time() - run_start)))
                print(
                    "  DIAG EdgeLat: {:.3f}ms, CloudLat: {:.3f}ms, "
                    "CloudTask: {:.1f}%, EdgeRho: {:.3f}, "
                    "Fallback: {:.1f}%, ReqCloud: {:.1f}%".format(
                        mean_edge_latency * 1000.0,
                        mean_cloud_latency * 1000.0,
                        mean_cloud_task_ratio * 100.0,
                        mean_edge_rho,
                        mean_fallback_ratio * 100.0,
                        mean_requested_cloud_ratio * 100.0))
                print(
                    "  TAIL EdgeRho P50/P90/P95: {:.3f}/{:.3f}/{:.3f}, "
                    ">=0.80: {:.1f}%, >=0.95: {:.1f}%, "
                    "MeanEdgeU: {:.1f}, MeanEdgeArrival: {:.1f}".format(
                        edge_rho_p50,
                        edge_rho_p90,
                        edge_rho_p95,
                        edge_rho_ge_080 * 100.0,
                        edge_rho_ge_095 * 100.0,
                        mean_edge_capacity,
                        mean_edge_arrival))
                if np.isfinite(mean_greedy_cloud_ratio):
                    greedy_text = "{:.1f}% ({})".format(
                        mean_greedy_cloud_ratio * 100.0,
                        greedy_diagnostic_source)
                else:
                    greedy_text = "N/A ({})".format(
                        greedy_diagnostic_source)

                print(
                    "  DEEP GreedyReqCloud: {}, "
                    "EdgeLatShare(rho>=0.80): {:.1f}%, "
                    "EdgeLatShare(rho>=0.95): {:.1f}%".format(
                        greedy_text,
                        edge_tail_latency_ge_080 * 100.0,
                        edge_tail_latency_ge_095 * 100.0))
                print(
                    "  CREDIT ReqEdgeOverload: {:.1f}%, "
                    "MeanReqOverExcess: {:.3f}".format(
                        requested_edge_overload_ratio * 100.0,
                        requested_overload_excess))
                print(
                    "  ORIGIN Fallback: {} | spread={:.1f}pp".format(
                        " ".join(
                            "A{}:{:.1f}%".format(i, value * 100.0)
                            for i, value in enumerate(fallback_by_origin)
                        ),
                        (float(np.max(fallback_by_origin))
                         - float(np.min(fallback_by_origin))) * 100.0))
                print(
                    "  REWARD Base: {:.3f}, D1Pen: {:.3f}, "
                    "LocalLatPen: {:.3f}, LoadPen: {:.3f}, "
                    "ReqRiskPen: {:.3f}, RewardSpread: {:.3f}, "
                    "TardyPen: {:.3f}, MeanAgentReward/slot: {:.3f}".format(
                        reward_base,
                        reward_d1_penalty,
                        reward_avg_latency_penalty,
                        reward_load_penalty,
                        reward_requested_risk,
                        reward_spread,
                        reward_tardiness_penalty,
                        reward_raw_team_slot))
                if fixed_eval is not None:
                    print(
                        "  FIXEDEVAL AvgLat: {:.3f}ms, CloudTask: {:.1f}%, "
                        "Fallback: {:.1f}%, ReqCloud: {:.1f}%, "
                        "ReqEdgeOverload: {:.1f}%".format(
                            fixed_eval['avg_latency_ms'],
                            fixed_eval['cloud_task_ratio'] * 100.0,
                            fixed_eval['fallback_ratio'] * 100.0,
                            fixed_eval['requested_cloud_ratio'] * 100.0,
                            fixed_eval[
                                'requested_edge_overload_ratio'] * 100.0))

        if saver is not None:
            # A single final checkpoint preserves reproducibility even when
            # periodic checkpointing is disabled or sparse.
            U.save_state(arglist.save_dir, saver=saver)
            _save_pickle(
                os.path.join(arglist.plots_dir, 'loss_data.pkl'), losses)

        evaluation = evaluate_policy(
            env, scenario, trainers, arglist,
            np.asarray(forecast_lambda[split_index:]),
            np.asarray(realized_demand[split_index:]),
            np.asarray(mc_provisioning[split_index:]),
            np.asarray(forecast_capacity[split_index:]))
        if not arglist.skip_run_plot:
            _plot_curves(
                final_rewards, final_d1, final_latencies,
                arglist.plots_dir)
        print('Held-out evaluation: %s' % json.dumps(evaluation))
        print('[%s] %s training complete.' %
              (arglist.algo, arglist.mode))

    sys.stdout = sys.__stdout__
    logger.close()
    return evaluation


def _prepare_run_paths(args):
    results_root = os.path.abspath(args.plots_dir)
    experiment_root = os.path.join(results_root, args.exp_name)
    suffix_parts = []
    if args.disable_reactive_fallback:
        suffix_parts.append('no_fallback')
    if args.disable_resource_borrowing:
        suffix_parts.append('no_borrowing')
    if args.evaluation_only:
        suffix_parts.append('eval_only')
    intervention_suffix = (
        '_' + '_'.join(suffix_parts)
        if suffix_parts else '')
    run_name = '%s_%s_%s%s_seed_%d' % (
        args.algo.lower(), args.mode, args.scheduler.lower(),
        intervention_suffix, args.seed)
    run_dir = os.path.join(experiment_root, run_name)
    existing_manifest_path = os.path.join(
        run_dir, 'manifest.json')
    if os.path.isfile(existing_manifest_path):
        with open(
                existing_manifest_path,
                'r', encoding='utf-8') as stream:
            existing_manifest = json.load(stream)
        existing_protocol = existing_manifest.get(
            'experiment_protocol_version')
        if existing_protocol != TRAINING_PROTOCOL:
            raise RuntimeError(
                'Existing run directory uses protocol %r, not %r. '
                'Use a new --plots-dir; v45 results must not be mixed with '
                'older workflow/forecast timing semantics.'
                % (existing_protocol, TRAINING_PROTOCOL))
    os.makedirs(run_dir, exist_ok=True)
    args.plots_dir = run_dir + os.sep
    args.save_dir = os.path.join(run_dir, 'checkpoints', 'model')
    return results_root, experiment_root, run_dir


def main():
    args = parse_args()
    if int(args.max_episode_len) != 25:
        raise ValueError(
            '--max-episode-len must be 25 for the paper protocol; the '
            'reward intercept and reported team-return scale are defined '
            'for 25 decision slots.')
    if int(args.provisioning_horizon) != 2:
        raise ValueError(
            '--provisioning-horizon must be 2 for the paper protocol')
    if int(args.forecast_periods) != 288:
        raise ValueError(
            '--forecast-periods must be exactly 288 for the paper protocol')
    if int(args.periodic_eval_episodes) != 0:
        raise ValueError(
            '--periodic-eval-episodes must be 0: protocol-v45 evaluates the '
            'final checkpoint once on the 144 held-out periods')
    if bool(args.save_best_checkpoint):
        raise ValueError(
            '--save-best-checkpoint is incompatible with protocol-v45; '
            'checkpoint selection requires a separate validation split')
    if args.trace_input:
        trace_path = (
            Path(
                args.trace_input)
            .expanduser()
            .resolve())
        if not trace_path.is_file():
            raise FileNotFoundError(
                'Trace input not found: %s'
                % trace_path)
        args.trace_input = str(
            trace_path)
        os.environ[
            'MECC_TRACE_INPUT'] = (
                args.trace_input)
    if args.reward_scale <= 0.0:
        raise ValueError('--reward-scale must be positive')
    if args.actor_lr <= 0.0:
        raise ValueError('--actor-lr must be positive')
    if args.critic_lr <= 0.0:
        raise ValueError('--critic-lr must be positive')
    if int(args.policy_delay) < 1:
        raise ValueError('--policy-delay must be at least 1')
    if int(args.mc_samples) < 10:
        raise ValueError('--mc-samples must be at least 10')
    if float(args.deadline_factor) <= 0.0:
        raise ValueError('--deadline-factor must be positive')
    if float(args.fixed_edge_capacity) <= 0.0:
        raise ValueError('--fixed-edge-capacity must be positive')
    if float(args.edge_capacity_ceiling) < float(
            args.fixed_edge_capacity):
        raise ValueError(
            '--edge-capacity-ceiling must be at least '
            '--fixed-edge-capacity')
    if float(args.cloud_capacity) <= 0.0:
        raise ValueError('--cloud-capacity must be positive')
    if not 0.0 <= float(
            args.stress_capacity_target_cv) <= 0.5:
        raise ValueError(
            '--stress-capacity-target-cv must be in [0, 0.5]')
    if args.evaluation_only and not args.load_dir:
        raise ValueError(
            '--evaluation-only requires an explicit --load-dir')

    if args.capacity_inputs_only:
        results_root = os.path.abspath(
            args.plots_dir)
        os.makedirs(
            results_root, exist_ok=True)
        capacity_inputs = prepare_capacity_inputs(
            args, results_root)
        (
            forecast_observation_min,
            forecast_observation_max) = (
                _forecast_observation_bounds(
                    capacity_inputs[
                        'forecast']))
        profile = {
            'experiment_protocol_version':
                TRAINING_PROTOCOL,
            'algo': str(args.algo),
            'mode': str(args.mode),
            'capacity_input_requirement':
                capacity_inputs['requirement'],
            'fixed_edge_capacity_budget':
                float(args.fixed_edge_capacity),
            'edge_capacity_ceiling':
                float(args.edge_capacity_ceiling),
            'stress_capacity_target_cv':
                float(args.stress_capacity_target_cv),
            'forecast_input':
                capacity_inputs['forecast_input'],
            'forecast_input_sha256':
                _sha256_file(
                    capacity_inputs['forecast_input']),
            'demand_input':
                capacity_inputs['demand_input'],
            'demand_input_sha256':
                _sha256_file(
                    capacity_inputs['demand_input']),
            'forecast_cache':
                capacity_inputs['forecast_cache'],
            'provisioning_cache':
                capacity_inputs['provisioning_cache'],
            'forecast_periods':
                int(len(capacity_inputs['forecast'])),
            'mc_samples':
                int(args.mc_samples),
            'mc_seed':
                int(args.mc_seed),
            'mc_capacity_mapping':
                capacity_inputs['mc_capacity_mapping'],
            'raw_mc_mean':
                capacity_inputs['raw_mc_mean'],
            'raw_mc_std':
                capacity_inputs['raw_mc_std'],
            'raw_mc_cv':
                capacity_inputs['raw_mc_cv'],
            'mapped_mc_mean':
                capacity_inputs['mapped_mc_mean'],
            'mapped_mc_std':
                capacity_inputs['mapped_mc_std'],
            'mapped_mc_cv':
                capacity_inputs['mapped_mc_cv'],
            'mapped_mc_min':
                capacity_inputs['mapped_mc_min'],
            'mapped_mc_max':
                capacity_inputs['mapped_mc_max'],
            'mapped_mc_training_mean':
                capacity_inputs['mapped_mc_training_mean'],
            'mapped_mc_heldout_mean':
                capacity_inputs['mapped_mc_heldout_mean'],
            'realized_demand_mean':
                capacity_inputs['realized_demand_mean'],
            'realized_demand_std':
                capacity_inputs['realized_demand_std'],
            'realized_demand_cv':
                capacity_inputs['realized_demand_cv'],
            'realized_demand_min':
                capacity_inputs['realized_demand_min'],
            'realized_demand_max':
                capacity_inputs['realized_demand_max'],
            'realized_demand_training_mean':
                capacity_inputs['realized_demand_training_mean'],
            'realized_demand_heldout_mean':
                capacity_inputs['realized_demand_heldout_mean'],
            'forecast_actual_correlation':
                capacity_inputs['forecast_actual_correlation'],
            'forecast_training_correlation':
                capacity_inputs['forecast_training_correlation'],
            'forecast_heldout_correlation':
                capacity_inputs['forecast_heldout_correlation'],
            'forecast_mae':
                capacity_inputs['forecast_mae'],
            'forecast_observation_normalization': (
                'training-half min-max scaling to [0,1]; '
                'held-out values are clipped'),
            'forecast_observation_train_min':
                forecast_observation_min,
            'forecast_observation_train_max':
                forecast_observation_max,
        }
        output_path = Path(
            args.capacity_profile_output
            if args.capacity_profile_output
            else os.path.join(
                results_root,
                'capacity_profile_preflight.json')
        ).expanduser().resolve()
        output_path.parent.mkdir(
            parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(
                profile, indent=2,
                ensure_ascii=False),
            encoding='utf-8')
        print(
            'Capacity input preflight written to %s'
            % output_path)
        print(json.dumps(
            profile, indent=2,
            ensure_ascii=False))
        return profile

    results_root, experiment_root, run_dir = _prepare_run_paths(args)

    completion_path = os.path.join(
        run_dir,
        'COMPLETED.json')
    with open(
            completion_path,
            'w',
            encoding='utf-8') as stream:
        json.dump({
            'status': 'running',
            'experiment_protocol_version':
                TRAINING_PROTOCOL,
            'started_at_unix':
                time.time(),
        }, stream, indent=2)

    capacity_inputs = prepare_capacity_inputs(args, results_root)
    forecast = capacity_inputs['forecast']
    realized_demand = capacity_inputs['realized_demand']
    provisioning = capacity_inputs['provisioning']
    if np.allclose(
            np.asarray(
                forecast,
                dtype=np.float64),
            0.0):
        forecast_capacity_profile = (
            np.full(
                len(forecast),
                float(
                    args.fixed_edge_capacity),
                dtype=np.float32))
    else:
        forecast_capacity_profile = (
            _map_forecast_by_protocol_split(
                forecast,
                args.fixed_edge_capacity,
                args.edge_capacity_ceiling))
    forecast_capacity_stats = (
        _capacity_profile_stats(
            forecast_capacity_profile))
    capacity_split = len(forecast_capacity_profile) // 2
    forecast_capacity_train_stats = _capacity_profile_stats(
        forecast_capacity_profile[:capacity_split])
    forecast_capacity_heldout_stats = _capacity_profile_stats(
        forecast_capacity_profile[capacity_split:])
    (
        forecast_observation_min,
        forecast_observation_max) = (
            _forecast_observation_bounds(
                forecast))

    manifest = vars(args).copy()
    manifest.update({
        'experiment_protocol_version': TRAINING_PROTOCOL,
        'reviewer_extension': REVIEWER_EXTENSION,
        'evaluation_only': bool(args.evaluation_only),
        'sensitivity_tag': str(args.sensitivity_tag),
        'deadline_model': str(args.deadline_model),
        'deadline_definition': (
            'D_j = deadline_factor * EFT_j; EFT_j uses the simulator '
            'edge communication and queue/computation equations after the '
            'current realized-demand multiplier is applied and under the '
            'common nominal fixed-edge capacity'),
        'deadline_factor': float(args.deadline_factor),
        'nominal_deadline_factor': float(NOMINAL_DEADLINE_FACTOR),
        'mc_samples': int(args.mc_samples),
        'mc_seed': int(args.mc_seed),
        'disable_resource_borrowing': bool(
            args.disable_resource_borrowing),
        'action_encoding': '5 workflow destination heads',
        'replay_action_semantics': (
            'requested policy destinations; reactive fallback remains part '
            'of the environment transition/reward'),
        'dynamic_state_carryover': (
            'after slot-t reward/info are finalized, slot-(t+1) loads a new '
            '30-workflow batch and aligned Forecast/MC inputs without zeroing '
            'the latest measured load/latency and contention state'),
        'overload_credit_assignment': (
            'the residual executed-overload penalty is shared, and each '
            'origin additionally receives the mean pre-fallback overload '
            'excess of its own requested edge destinations; all simultaneous '
            'contributors to an infeasible edge therefore receive local '
            'congestion credit'),
        'reward_reporting_convention': (
            'team_rewards.pkl stores the mean six-agent cooperative return; '
            'rewards.pkl stores its six-agent-summed reporting scale'),
        'latency_reward_alignment': (
            'global D1 remains shared; each actor receives the mean executed '
            'latency of its own five workflows. The mean across six actors '
            'equals the global 30-workflow mean latency'),
        'admission_semantics': (
            'reactive fallback is feasibility-only: simultaneous edge requests '
            'use a reproducible seeded pseudo-random tie-break that changes '
            'every decision slot and is independent of agent ID/task size; '
            'the environment never compares edge/cloud latency'),
        'decision_protocol': (
            'strict simultaneous actor decisions; no actor observes another '
            'actor current-slot action before choosing'),
        'contention_state': (
            'causal requested-rho exponential moving average from completed '
            'previous slots only; alpha=0.5'),
        'fallback_credit_assignment': (
            'the rejected origin workflow directly experiences cloud latency; '
            'all contributors to the infeasible requested edge also receive '
            'their local requested-overload risk term'),
        'replay_reward_convention': (
            'each agent stores its own attributable cooperative reward divided '
            'by reward_scale; rewards are never summed before optimization'),
        'ddpg_family_exploration': (
            'deterministic categorical mode plus one epsilon-greedy process; '
            'epsilon=1 during warmup then 0.25->0.02 over the first 15% of '
            'post-warmup training by default'),
        'madqn_exploration': (
            'deterministic branching-DQN action plus the same epsilon schedule'),
        'exploration_fraction': float(args.exploration_fraction),
        'madqn_q_factorization': (
            'five categorical Q branches; joint Q approximated by sum of '
            'selected branch values'),
        'aggregate_dag_scheduling_executed': False,
        'scheduler_interface': (
            'SUP label fixed for aggregate MARL; no DAG ordering is executed '
            'inside this surrogate'),
        'task_level_sup_implementation': (
            'separate sup_scheduler.py for reconstructed-DAG scheduling study'),
        'capacity_action_in_actor': False,
        'offloading_learner_implementation': (
            'MADDPGAgentTrainer'
            if args.algo.upper() in [
                'MADDPG', 'PRED_MADDPG']
            else args.algo.upper()),
        'capacity_source': (
            'fixed edge capacity; forecast visible; no MC call'
            if (
                args.mode == 'pure'
                and args.algo.upper() == 'PRED_MADDPG')
            else {
                'pure': 'fixed edge capacity; no forecast or MC call',
                'forecast': (
                    'shared cached forecast-derived capacity; no MC call'),
                'full': 'shared cached Forecast-MC provisioning',
            }[args.mode]),
        'capacity_input_requirement': capacity_inputs['requirement'],
        'mc_capacity_mapping': capacity_inputs['mc_capacity_mapping'],
        'raw_mc_mean': capacity_inputs['raw_mc_mean'],
        'raw_mc_std': capacity_inputs['raw_mc_std'],
        'raw_mc_cv': capacity_inputs['raw_mc_cv'],
        'mapped_mc_mean': capacity_inputs['mapped_mc_mean'],
        'mapped_mc_std': capacity_inputs['mapped_mc_std'],
        'mapped_mc_cv': capacity_inputs['mapped_mc_cv'],
        'mapped_mc_min': capacity_inputs['mapped_mc_min'],
        'mapped_mc_max': capacity_inputs['mapped_mc_max'],
        'mapped_mc_training_mean':
            capacity_inputs['mapped_mc_training_mean'],
        'mapped_mc_heldout_mean':
            capacity_inputs['mapped_mc_heldout_mean'],
        'mapped_forecast_capacity_mean':
            forecast_capacity_stats['mean'],
        'mapped_forecast_capacity_std':
            forecast_capacity_stats['std'],
        'mapped_forecast_capacity_cv':
            forecast_capacity_stats['cv'],
        'mapped_forecast_capacity_min':
            forecast_capacity_stats['min'],
        'mapped_forecast_capacity_max':
            forecast_capacity_stats['max'],
        'mapped_forecast_capacity_training_mean':
            forecast_capacity_train_stats['mean'],
        'mapped_forecast_capacity_heldout_mean':
            forecast_capacity_heldout_stats['mean'],
        'forecast_observation_normalization': (
            'training-half min-max scaling to [0,1]; '
            'held-out values are clipped'),
        'forecast_observation_train_min':
            forecast_observation_min,
        'forecast_observation_train_max':
            forecast_observation_max,
        'stress_capacity_target_cv':
            float(args.stress_capacity_target_cv),
        'stress_capacity_intervention': (
            'not used'
            if (
                float(
                    args.stress_capacity_target_cv)
                == 0.0
                or args.mode != 'full')
            else (
                'equal-mean disclosed stress mapping; preserves the '
                'standardized Forecast-MC temporal shape and sets its target '
                'coefficient of variation before separate training/held-out '
                'capacity-bound projections')),
        'fixed_edge_capacity_budget': float(args.fixed_edge_capacity),
        'edge_capacity_ceiling': float(args.edge_capacity_ceiling),
        'cloud_capacity': float(args.cloud_capacity),
        'capacity_cache_advance': (
            'one two-slot cached block per provisioning update; each slot '
            'uses its own entry together with a new aligned workflow batch'
            if _uses_dynamic_capacity_inputs(args) else 'not used'),
        'provisioning_horizon_slots': int(args.provisioning_horizon),
        'latency_metric': (
            'task-weighted mean application service latency over executed '
            'tasks only; communication + queueing/computation; excludes '
            'Forecast/MC, cache, RL training, checkpoint and plotting time'),
        'debug_latency_diagnostics': (
            'read-only EdgeLat, CloudLat, CloudTaskRatio, task-weighted '
            'EdgeRho, EdgeRho P50/P90/P95, high-rho task and latency-share '
            'ratios, mean active-edge capacity/arrival, reactive fallback, '
            'behavior requested-cloud ratio, and sampled greedy-policy '
            'requested-cloud ratio; not used by training or reward'),
        'deep_debug_every': int(getattr(args, 'deep_debug_every', 0)),
        'greedy_snapshot_at_every_save_boundary': True,
        'periodic_fixed_eval_episodes': 0,
        'periodic_heldout_evaluation': False,
        'periodic_fixed_eval_semantics': (
            'disabled; held-out data are not inspected during training'),
        'checkpoint_selection_policy': (
            'pre-specified final checkpoint after the full training budget; '
            'no best-checkpoint selection'),
        'heldout_access_policy': (
            'the final checkpoint is evaluated once on exactly 144 held-out '
            'decision periods after all optimizer updates are complete'),
        'd1_latency_component': (
            'maximum application service latency among active execution '
            'nodes only; idle nodes are excluded'),
        'reward_scaling_shared_by_all_algorithms': args.reward_scale,
        'mappo_additional_reward_multiplier': 1.0,
        'forecast_cache': capacity_inputs['forecast_cache'],
        'provisioning_cache': capacity_inputs['provisioning_cache'],
        'demand_input': capacity_inputs['demand_input'],
        'demand_input_sha256':
            _sha256_file(
                capacity_inputs['demand_input']),
        'forecast_input': capacity_inputs['forecast_input'],
        'forecast_input_sha256':
            _sha256_file(
                capacity_inputs[
                    'forecast_input']),
        'trace_input_sha256':
            _sha256_file(
                args.trace_input),
        'forecast_periods': len(forecast),
        'realized_demand_mean':
            capacity_inputs['realized_demand_mean'],
        'realized_demand_std':
            capacity_inputs['realized_demand_std'],
        'realized_demand_cv':
            capacity_inputs['realized_demand_cv'],
        'realized_demand_min':
            capacity_inputs['realized_demand_min'],
        'realized_demand_max':
            capacity_inputs['realized_demand_max'],
        'realized_demand_training_mean':
            capacity_inputs['realized_demand_training_mean'],
        'realized_demand_heldout_mean':
            capacity_inputs['realized_demand_heldout_mean'],
        'forecast_actual_correlation':
            capacity_inputs['forecast_actual_correlation'],
        'forecast_training_correlation':
            capacity_inputs['forecast_training_correlation'],
        'forecast_heldout_correlation':
            capacity_inputs['forecast_heldout_correlation'],
        'forecast_mae':
            capacity_inputs['forecast_mae'],
        'realized_workload_application': (
            'each decision-period base workflow multiplicity is multiplied '
            'by realized_demand_t divided by the training-period realized '
            'demand mean; relative workflow sizes are preserved'),
        'training_steps': args.num_episodes * args.max_episode_len,
        'tensorflow_cpu_threads': int(args.num_cpu),
        'checkpoint_rate': int(args.checkpoint_rate),
        'save_best_checkpoint': bool(args.save_best_checkpoint),
        'reported_checkpoint': 'final',
        'per_run_preview_plot': not bool(args.skip_run_plot),
        'randomoffload_policy_free_fast_path': args.algo.upper() == 'RANDOMOFFLOAD',
        'workflow_train_records': 'rows 0-7999',
        'workflow_evaluation_records': 'rows 8000-9999',
        'workflow_records_per_decision_slot': 30,
        'workflow_records_per_25_slot_episode': (
            30 * int(args.max_episode_len)),
        'workflow_batch_window_stride': 31,
        'workflow_batch_update_semantics': (
            'one new 30-record aggregate-workflow batch per environment '
            'decision slot; batches change within the 25-slot episode'),
        'forecast_workflow_capacity_alignment': (
            'global decision slot t jointly selects workflow batch t, the '
            'aggregate forecast entry t, and the corresponding capacity '
            'entry t; training entries cycle over the first 144 forecast '
            'periods and held-out evaluation consumes the final 144 once'),
        'held_out_evaluation_periods_per_seed': (
            int(len(forecast) - len(forecast) // 2)),
        'held_out_team_return_semantics': (
            '25-slot-equivalent return: max_episode_len multiplied by the '
            'mean six-agent raw reward across the held-out decision periods'),
        'instance_winsorization': 'training-record 99th percentile',
        'instance_scale': 0.25,
        'observation_features': (
            'normalized self load/latency/requested-rho/contention-EMA/'
            'cloud-flag/installed-capacity; forecast/provisioning feature; '
            'normalized total offered demand; five per-workflow loads aligned '
            'one-to-one to five action heads; every other destination exposes '
            'load/latency/requested-rho/contention-EMA/installed-capacity'),
        'critic_action_representation': 'five concatenated one-hot heads',
        'actor_gradient_estimator': 'temperature-1 deterministic straight-through softmax/argmax',
        'optimizer_math_revision':
            'user-ttur-c2-a4-factorized-kl005-v39',
        'actor_kl_structure':
            'five independent categorical heads',
        'actor_kl_beta': 0.05,
        'actor_kl_head_reduction': 'mean',
        'critic_huber_delta': 1.0,
        'twin_critic_loss_reduction': 'mean',
        'ddpg_lr_schedule':
            'warmup-aware critic*0.5^(2p), actor*0.5^(4p)',
        'ddpg_actor_lr_initial': float(args.actor_lr),
        'ddpg_critic_lr_initial': float(args.critic_lr),
        'ddpg_policy_delay': int(args.policy_delay),
        'ddpg_update_semantics': (
            'critic every update event; actor/actor-target once every '
            'policy_delay critic updates'),
        'python_version': platform.python_version(),
        'tensorflow_version': tf.__version__,
        'numpy_version': np.__version__,
        'pandas_version': pd.__version__,
        'platform': platform.platform(),
    })
    with open(os.path.join(run_dir, 'manifest.json'),
              'w', encoding='utf-8') as stream:
        json.dump(manifest, stream, indent=2, ensure_ascii=False)

    evaluation = train(
        args, forecast, realized_demand, provisioning)
    completed = {
        'status': 'completed',
        'experiment_protocol_version':
            TRAINING_PROTOCOL,
        'finished_at_unix': time.time(),
        'evaluation': evaluation,
    }
    with open(completion_path,
              'w', encoding='utf-8') as stream:
        json.dump(completed, stream, indent=2)


if __name__ == '__main__':
    main()
