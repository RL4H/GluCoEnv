import torch
import torch.nn as nn
import pandas as pd
from importlib.resources import files
from functools import lru_cache
from glucoenv.env.patient import T1DCohort
from glucoenv.env.sensor import Sensor
from glucoenv.env.pump import InsulinPump
from glucoenv.env.scenario import Scenario

SENSOR_PARA_FILE = str(files('glucoenv') / 'env/params/sensor_params.csv')
PATIENT_PARA_FILE = str(files('glucoenv') / 'env/params/vpatient_params.csv')
INSULIN_PUMP_PARA_FILE = str(files('glucoenv') / 'env/params/pump_params.csv')
QUEST_FILE = str(files('glucoenv') / 'env/params/Quest.csv')


class Action:
    def __init__(self, n_env, device):
        self.action = {key: torch.zeros(n_env, 1, device=device) for key in ('CHO', 'insulin')}

    def set_action(self, ins=None, cho=None):
        if cho is not None:
            self.action['CHO'] = cho
        if ins is not None:
            self.action['insulin'] = ins

    def get_action(self):
        return self.action


class Info:
    def __init__(self, n_env, device):
        self.info = {}

    def update(self, key, value):
        self.info[key] = value

    def add(self, key, value):
        self.info[key] = value

    def get(self):
        return self.info


@lru_cache(maxsize=None)
def _table(path):
    return pd.read_csv(path)


def _named(path, name):
    table = _table(path)
    rows = table.loc[table.Name == name]
    if len(rows) != 1:
        raise ValueError(f'Unknown or ambiguous parameter name: {name!r}')
    return rows.iloc[0].copy()


def get_params_withID(patient_id):
    '''
    Construct patient by patient_id
    id are integers from 1 to 30.
    1  - 10: adolescent#001 - adolescent#010
    11 - 20: adult#001 - adult#010
    21 - 30: child#001 - child#010
    '''
    patient_params = _table(PATIENT_PARA_FILE)
    params = patient_params.iloc[patient_id - 1, :]
    return params


def get_params_withName(name):
    '''
    Construct patient by name.
    Names can be
        adolescent#001 - adolescent#010
        adult#001 - adult#010
        child#001 - child#010
    '''
    params = _named(PATIENT_PARA_FILE, name)
    return params


def get_quest_withName(name):
    '''
    Construct patient by name.
    Names can be
        adolescent#001 - adolescent#010
        adult#001 - adult#010
        child#001 - child#010
    '''
    params = _named(QUEST_FILE, name)
    return params


def setup_sensor(name='Dexcom', n_env=None, device=None, seed=None):
    p = _named(SENSOR_PARA_FILE, name)
    param_torch_dict = nn.ParameterDict(
        {'Name': nn.Parameter(torch.tensor([0], dtype=torch.int32, device=device), requires_grad=False)})  # Name is passed as an int
    keys = p.index.values
    for i in range(1, len(keys)):
        param_torch_dict.update(
            {keys[i]: nn.Parameter(torch.tensor([p[keys[i]]], dtype=torch.float32, device=device), requires_grad=False)})
    sensor = Sensor(param_torch_dict, n_env, device, seed=seed)
    return sensor


def setup_pump(name='Insulet', device=None):
    p = _named(INSULIN_PUMP_PARA_FILE, name)
    param_torch_dict = nn.ParameterDict(
        {'Name': nn.Parameter(torch.tensor([0], dtype=torch.int32, device=device), requires_grad=False)})  # Name is passed as an int
    keys = p.index.values
    for i in range(1, len(keys)):
        param_torch_dict.update(
            {keys[i]: nn.Parameter(torch.tensor([p[keys[i]]], dtype=torch.float32, device=device), requires_grad=False)})
    pump = InsulinPump(param_torch_dict)
    return pump


def setup_scenario(device, params, n_env, meal_type='normal', start_time = 1, seed=0):
    scenario = Scenario(device, params, n_env, meal_type='normal', start_time=1, seed=seed)
    return scenario


def setup_envs(device, patient_params, n_env, seed, **solver_options):
    # Parameters are immutable. Reuse one device copy per unique subject instead
    # of allocating every scalar again for every parallel replica.
    unique = {}
    params = []
    dtype = solver_options.get('dtype') or torch.float32
    for name in patient_params:
        if name not in unique:
            row = get_params_withName(name).drop('Name')
            # Transfer the entire patient row once. Keep the existing one-element
            # tensors as views for callers that inspect the original parameters.
            values = torch.tensor(row.tolist(), dtype=dtype, device=device)
            unique[name] = dict(zip(row.index, values.split(1)))
        params.append(unique[name])
    if len(params) != n_env:
        raise ValueError('patient_params must contain exactly n_env names')
    return T1DCohort(device, params, n_env, seed=seed, **solver_options)


def setup_benchmark_controller(device, patient_params, n_patients):
    unique = {}
    for name in set(patient_params):
        p, q = get_params_withName(name), get_quest_withName(name)
        values = {key: q[key] for key in ('TDI', 'CR', 'CF')}
        values.update({key: p[key] for key in ('u2ss', 'BW')})
        unique[name] = {key: torch.tensor([value], device=device, dtype=torch.float32)
                        for key, value in values.items()}
    return [unique[name] for name in patient_params]
