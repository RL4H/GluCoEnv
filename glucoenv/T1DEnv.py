import yaml
import numpy as np
import torch
from importlib.resources import files
from glucoenv.env.env import T1DSimEnv
from glucoenv.agent.sbb.benchmark import SBB


def get_env_params(FILE):
    with open(FILE, 'r') as stream:
        dictionary = yaml.safe_load(stream)
    patients, n_env, scenario = [], 0, {}
    for p in dictionary['patients']:
        n_env += dictionary['patients'][p]['n_env']
        for i in range(0, dictionary['patients'][p]['n_env']):
            patients.append(dictionary['patients'][p]['name'])

    if not dictionary['use_individual_meal_protocol']: # a common meal protocol for all subjects
        scenario = {
            'prob': np.repeat(np.array([dictionary['meal_protocol']['probability']]), n_env, axis=0),
            'time_lb': np.repeat(np.array([dictionary['meal_protocol']['time_lower_bound']]), n_env, axis=0),
            'time_ub': np.repeat(np.array([dictionary['meal_protocol']['time_upper_bound']]), n_env, axis=0),
            'time_mu': np.repeat(np.array([dictionary['meal_protocol']['time_mu']]), n_env, axis=0),
            'time_sigma': np.repeat(np.array([dictionary['meal_protocol']['time_sigma']]), n_env, axis=0),
            'amount_mu': np.repeat(np.array([dictionary['meal_protocol']['amount_mu']]), n_env, axis=0),
            'amount_sigma': np.repeat(np.array([dictionary['meal_protocol']['amount_sigma']]), n_env, axis=0)
        }
    else:
        raise NotImplementedError('Individual meal protocols are not implemented')

    sensor = dictionary['sensor']
    pump = dictionary['pump']
    device = dictionary['device']
    seed = dictionary['seed']
    env_type = dictionary['env_type']
    obs_type = dictionary['obs_type']
    reward_fun = None

    # get start time info.
    if dictionary['use_start_time']:
        start_time = np.full((n_env, 1), dictionary['start_time'])
    else:
        if dictionary['start_midnight']:
            start_time = np.repeat(np.array([[0]]), n_env, axis=0)
        else:  # random start times
            start_time = np.random.default_rng(seed).integers(0, 1439, size=(n_env, 1))

    return device, patients, sensor, pump, scenario, n_env, reward_fun, start_time, seed, env_type, obs_type


def get_scenario(scenario_name, n_env):
    FILE = str(files('glucoenv') / ('settings/scenarios/' + scenario_name + '.yaml'))
    with open(FILE, 'r') as stream:
        dictionary = yaml.safe_load(stream)
    scenario = {
        'prob': np.repeat(np.array([dictionary['meal_protocol']['probability']]), n_env, axis=0),
        'time_lb': np.repeat(np.array([dictionary['meal_protocol']['time_lower_bound']]), n_env, axis=0),
        'time_ub': np.repeat(np.array([dictionary['meal_protocol']['time_upper_bound']]), n_env, axis=0),
        'time_mu': np.repeat(np.array([dictionary['meal_protocol']['time_mu']]), n_env, axis=0),
        'time_sigma': np.repeat(np.array([dictionary['meal_protocol']['time_sigma']]), n_env, axis=0),
        'amount_mu': np.repeat(np.array([dictionary['meal_protocol']['amount_mu']]), n_env, axis=0),
        'amount_sigma': np.repeat(np.array([dictionary['meal_protocol']['amount_sigma']]), n_env, axis=0)
    }
    return scenario


def _patients(env, n_env):
    names = [env] if isinstance(env, str) else list(env)
    if not names or not all(isinstance(name, str) for name in names):
        raise ValueError('env must be a patient name or a nonempty list of names')
    n_env = len(names) if n_env is None else n_env
    if isinstance(n_env, bool) or not isinstance(n_env, (int, np.integer)) or n_env < len(names):
        raise ValueError('n_env is the total environment count and must be >= the number of patient names')
    return [names[i % len(names)] for i in range(n_env)], int(n_env)


def make(settings=None, env=None, n_env=None, env_type=None, obs_type=None, scenario=None, device=None,
         solver='dopri5', substeps=32, rtol=1e-8, atol=1e-8, dtype=None, compile=False, **kwargs):
    """Create a vectorized simulator; n_env is the total number of instances.

    Adaptive Dopri5 is the reference path. Select 'rk4' for eager fixed steps
    or 'rk4-fused' for CUDA float32 Triton integration (compile=False).
    Qualify each solver and precision separately before a study.
    """
    if settings is None and env is None:
        raise ValueError('Provide settings or at least one patient name in env')
    unknown = set(kwargs) - {'pump', 'sensor', 'seed', 'start_time', 'reward_fun'}
    if unknown:
        raise TypeError(f'Unknown environment options: {sorted(unknown)}')
    if isinstance(dtype, str):
        if dtype not in ('float32', 'float64'):
            raise ValueError('dtype must be float32 or float64')
        dtype = getattr(torch, dtype)
    if settings is not None:
        (settings_device, patients, sensor, pump, scenario, n_env, reward_fun,
         start_time, seed, settings_type, settings_obs) = get_env_params(settings)
        device = settings_device if device is None else device
        env_type = settings_type if env_type is None else env_type
        obs_type = settings_obs if obs_type is None else obs_type
    else:
        patients, n_env = _patients(env, n_env)
        scenario = get_scenario('moderate' if scenario is None else scenario, n_env)
        device = 'cpu' if device is None else device
        pump, sensor, seed = 'Insulet', 'GuardianRT', kwargs.get('seed', 0)
        env_type = 'train' if env_type is None else env_type
        obs_type = 'current' if obs_type is None else obs_type
        start_time = (np.random.default_rng(seed).integers(0, 1439, size=(n_env, 1))
                      if env_type == 'train' else np.zeros((n_env, 1)))
    pump, sensor = kwargs.get('pump', pump), kwargs.get('sensor', sensor)
    seed = kwargs.get('seed', seed)
    start_time = np.broadcast_to(np.asarray(kwargs.get('start_time', start_time)).reshape(-1, 1), (n_env, 1)).copy()
    return T1DSimEnv(device=device, patients=patients, sensor=sensor, pump=pump, scenario=scenario, n_env=n_env,
                     reward_fun=kwargs.get('reward_fun'), start_time=start_time, seed=seed, obs_type=obs_type,
                     solver=solver, substeps=substeps, rtol=rtol, atol=atol, dtype=dtype, compile=compile)


def benchmark_controller(settings=None, env=None, n_env=None, mode=None, sample_time=None, device=None, env_device=None):
    if settings is None and env is None:
        raise ValueError('Provide settings or patient names matching the simulator')
    if sample_time is None:
        raise ValueError('Provide sample_time=env.sample_time')
    if settings is not None:
        _, patients, _, _, _, n_env, _, _, _, _, _ = get_env_params(settings)
    else:
        patients, n_env = _patients(env, n_env)
    return SBB('cpu' if device is None else device, patients, n_env, mode, sample_time,
               'cpu' if env_device is None else env_device)
