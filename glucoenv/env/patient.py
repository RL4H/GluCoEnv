"""Batched UVA/Padova patient dynamics with configurable integration.

The physiological state stays in one (patients, 13) tensor. Adaptive Dopri5
is the accuracy-oriented default; fixed-step RK4 is an opt-in throughput mode
whose timestep must be validated for each experimental protocol.
"""
import torch
import torch.nn as nn
from torchdiffeq import odeint


class T1DCohort(nn.Module):
    _PARAMETERS = {
        "BW": "BW", "KMAX": "kmax", "B": "b", "D": "d", "KMIN": "kmin",
        "KABS": "kabs", "F": "f", "KP1": "kp1", "KP2": "kp2", "KP3": "kp3",
        "FSNC": "Fsnc", "KE1": "ke1", "KE2": "ke2", "K1": "k1", "K2": "k2",
        "VM0": "Vm0", "VMX": "Vmx", "KM0": "Km0", "M1": "m1", "M2": "m2",
        "M4": "m4", "KA1": "ka1", "KA2": "ka2", "VI": "Vi", "P2U": "p2u",
        "IB": "Ib", "KI": "ki", "M30": "m30", "KD": "kd", "KSC": "ksc", "VG": "Vg",
    }
    _RESET_FLOATS = (
        "planned_meal", "to_eat", "_last_foodtaken", "_last_action_ins",
        "_last_action_CHO", "action_ins", "action_CHO",
    )

    def __init__(self, device, params, n_patients, init_state=None,
                 random_init_bg=False, seed=None, t0=None, *, solver="dopri5",
                 substeps=32, rtol=1e-8, atol=1e-8, dtype=None, compile=False):
        super().__init__()
        if n_patients < 1 or len(params) != n_patients:
            raise ValueError("params must contain one entry for each patient")
        if solver not in ("dopri5", "rk4", "rk4-fused"):
            raise ValueError("solver must be 'dopri5', 'rk4' or 'rk4-fused'")
        if isinstance(substeps, bool) or not isinstance(substeps, int) or substeps < 1:
            raise ValueError("substeps must be a positive integer")
        if rtol <= 0 or atol <= 0:
            raise ValueError("rtol and atol must be positive")
        dtype = torch.float32 if dtype is None else dtype
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("patient dtype must be torch.float32 or torch.float64")
        if solver == "rk4-fused":
            if torch.device(device).type != "cuda" or dtype != torch.float32 or compile:
                raise ValueError("rk4-fused requires CUDA float32 with compile=False")
            try:
                from glucoenv.env.rk4_fused import integrate
            except ImportError as error:
                raise ImportError("rk4-fused requires the Triton package for your CUDA PyTorch build") from error
            self._integrate_fused = integrate
        if random_init_bg:
            raise NotImplementedError("random_init_bg is not implemented for batched patients")
        self.device = device
        self.n_envs = n_patients
        self.n_states = 13
        self.patients = params
        self.solver = solver
        self.substeps = substeps
        self.rtol = rtol
        self.atol = atol
        self.compiled = bool(compile)
        self.odeint = odeint

        # setup_envs reuses a parameter dictionary across replicas. Construct
        # each column once per unique object and expand it in patient order.
        subjects = {id(patient): patient for patient in params}
        replicas = None
        if len(subjects) < n_patients:
            positions = {key: index for index, key in enumerate(subjects)}
            replicas = torch.tensor([positions[id(patient)] for patient in params], device=device)

        def column(key):
            values = torch.stack([
                torch.as_tensor(p[key], device=device, dtype=dtype).reshape(())
                for p in subjects.values()
            ])
            if replicas is not None:
                values = values.index_select(0, replicas)
            return values.reshape(n_patients, 1)

        for name, key in self._PARAMETERS.items():
            self.register_buffer(name, column(key))
        initial = torch.cat([column("x0_" + (f" {s}" if s < 10 else str(s)))
                             for s in range(1, 14)], dim=1)
        if init_state is not None:
            initial = torch.as_tensor(init_state, device=device, dtype=dtype)
            if initial.shape == (13,):
                initial = initial.expand(n_patients, -1)
            if initial.shape != (n_patients, 13):
                raise ValueError("init_state must have shape (13,) or (patients, 13)")
        self.register_buffer("_initial_states", initial.detach().clone())
        self.register_buffer("states", initial.detach().clone())
        # Retain additions smaller than a state ULP across RK4 substeps and
        # across minute calls. Otherwise float32 insulin states can stall near
        # equilibrium when a small timestep is used for long experiments.
        self.register_buffer("_rk4_compensation", torch.zeros_like(initial))
        for name in self._RESET_FLOATS:
            self.register_buffer(name, torch.zeros(n_patients, 1, device=device, dtype=dtype))
        self.register_buffer("is_eating", torch.zeros(n_patients, 1, device=device, dtype=torch.bool))
        self.register_buffer("_last_Qsto", initial[:, :2].sum(dim=1, keepdim=True).clone())
        self.register_buffer("t0", torch.as_tensor([0.0 if t0 is None else t0], device=device, dtype=dtype))
        self.register_buffer("SAMPLE_TIME", torch.ones(1, device=device, dtype=dtype))
        self.register_buffer("EAT_RATE", torch.full((n_patients, 1), 5.0, device=device, dtype=dtype))
        self.register_buffer("const_zero", torch.zeros(n_patients, 1, device=device, dtype=dtype))
        self.register_buffer("const_ones", torch.ones(n_patients, 1, device=device, dtype=dtype))
        # Dynamics are autonomous. Relative endpoints avoid increasing clock
        # roundoff, and eliminate 498 unused dense interpolation outputs/minute.
        self.register_buffer("lin_space", torch.tensor([0.0, 1.0], device=device, dtype=dtype))
        self._rhs = torch.compile(self._tensor_rhs, fullgraph=True) if compile else self._tensor_rhs

    @property
    def tuple_state(self):
        """Legacy diagnostic adapter; the simulation itself never scalarizes."""
        return self.matrix_2_tuple(self.states)

    @tuple_state.setter
    def tuple_state(self, value):
        self.states = self.tuple_2_matrix(value)
        self._rk4_compensation.zero_()

    def init_states(self):
        self.full_reset()

    def _tensor_rhs(self, x, cho, insulin, last_qsto, last_foodtaken):
        # Column views are O(13), independent of the number of environments.
        xs = x.split(1, dim=1)
        qsto = xs[0] + xs[1]
        # Qsto is mg and the consumed food accumulator is g (Simglucose issue41).
        dbar = last_qsto + last_foodtaken * 1000
        aa = 2.5 / (1 - self.B) / (dbar + 1e-7)
        cc = 2.5 / self.D / (dbar + 1e-7)
        kgut_meal = self.KMIN + (self.KMAX - self.KMIN) / 2 * (
            torch.tanh(aa * (qsto - self.B * dbar))
            - torch.tanh(cc * (qsto - self.D * dbar)) + 2)
        kgut = torch.where(dbar > 0, kgut_meal, self.KMAX)
        rat = self.F * self.KABS * xs[2] / self.BW
        egp = self.KP1 - self.KP2 * xs[3] - self.KP3 * xs[8]
        renal = torch.where(xs[3] > self.KE2, self.KE1 * (xs[3] - self.KE2), 0.0)
        uid = (self.VM0 + self.VMX * xs[6]) * xs[4] / (self.KM0 + xs[4])
        it = xs[5] / self.VI
        derivatives = (
            -self.KMAX * xs[0] + cho * 1000,
            self.KMAX * xs[0] - xs[1] * kgut,
            kgut * xs[1] - self.KABS * xs[2],
            (egp.clamp_min(0) + rat - self.FSNC - renal - self.K1 * xs[3] + self.K2 * xs[4]) * (xs[3] >= 0),
            (-uid + self.K1 * xs[3] - self.K2 * xs[4]) * (xs[4] >= 0),
            (-(self.M2 + self.M4) * xs[5] + self.M1 * xs[9] + self.KA1 * xs[10] + self.KA2 * xs[11]) * (xs[5] >= 0),
            -self.P2U * xs[6] + self.P2U * (it - self.IB),
            -self.KI * (xs[7] - it),
            -self.KI * (xs[8] - xs[7]),
            (-(self.M1 + self.M30) * xs[9] + self.M2 * xs[5]) * (xs[9] >= 0),
            (insulin * 6000 / self.BW - (self.KA1 + self.KD) * xs[10]) * (xs[10] >= 0),
            (self.KD * xs[10] - self.KA2 * xs[11]) * (xs[11] >= 0),
            (-self.KSC * xs[12] + self.KSC * xs[3]) * (xs[12] >= 0),
        )
        return torch.cat(derivatives, dim=1)

    def forward(self, t, x):
        legacy = isinstance(x, (tuple, list))
        if legacy:
            x = self.tuple_2_matrix(x)
        dx = self._rhs(x, self.action_CHO, self.action_ins,
                       self._last_Qsto, self._last_foodtaken)
        return self.matrix_2_tuple(dx) if legacy else dx

    @torch.no_grad()
    def step(self, action):
        def action_column(key):
            value = torch.as_tensor(action[key], device=self.states.device, dtype=self.states.dtype)
            if value.numel() != self.n_envs:
                raise ValueError(f"{key} must have one value per patient")
            return value.reshape(self.n_envs, 1)

        self.action_ins = action_column("insulin").clone()
        self.action_CHO = self._announce_meal(action_column("CHO"))
        started = (self.action_CHO > 0) & (self._last_action_CHO <= 0)
        self._last_Qsto = torch.where(started, self.states[:, :2].sum(dim=1, keepdim=True), self._last_Qsto)
        self._last_foodtaken = torch.where(started, 0.0, self._last_foodtaken)
        self.is_eating = self.is_eating | started
        self._last_foodtaken = torch.where(self.is_eating, self._last_foodtaken + self.action_CHO, self._last_foodtaken)
        ended = (self.action_CHO <= 0) & (self._last_action_CHO > 0)
        self.is_eating = self.is_eating & ~ended
        self._last_action_ins = self.action_ins.clone()
        self._last_action_CHO = self.action_CHO.clone()

        if self.solver == "dopri5":
            # Original scalar-tuple error control was max(abs(error ratio)),
            # not an RMS across patients; retain that batch-independent norm.
            self.states = self.odeint(
                self, self.states, self.lin_space, method="dopri5",
                rtol=self.rtol, atol=self.atol,
                options={"dtype": torch.float64, "norm": lambda error: error.abs().max()},
            )[-1].detach()
            self._rk4_compensation.zero_()
        elif self.solver == "rk4-fused":
            self.states, self._rk4_compensation = self._integrate_fused(self)
        else:
            x = self.states
            h = 1.0 / self.substeps
            compensate = x.dtype == torch.float32
            correction = self._rk4_compensation
            for _ in range(self.substeps):
                k1 = self.forward(None, x)
                k2 = self.forward(None, x + h * k1 / 2)
                k3 = self.forward(None, x + h * k2 / 2)
                k4 = self.forward(None, x + h * k3)
                increment = h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
                if compensate:
                    compensated_increment = increment - correction
                    updated = x + compensated_increment
                    correction = (updated - x) - compensated_increment
                    x = updated
                else:
                    x = x + increment
            self.states = x.detach()
            self._rk4_compensation = correction.detach()
        self.t0 = self.t0 + self.SAMPLE_TIME

    def _announce_meal(self, meal):
        self.planned_meal = self.planned_meal + meal
        self.to_eat = self.planned_meal.clamp(min=0).minimum(self.EAT_RATE)
        self.planned_meal = (self.planned_meal - self.to_eat).clamp_min(0)
        return self.to_eat

    @torch.no_grad()
    def reset(self, envs):
        selection = torch.as_tensor(envs, device=self.states.device)
        if selection.dtype == torch.bool:
            if selection.numel() != self.n_envs:
                raise ValueError("reset mask must have one value per patient")
            mask = selection.reshape(self.n_envs, 1)
        else:
            selection = selection.to(dtype=torch.long).reshape(-1)
            mask = torch.zeros(self.n_envs, device=self.states.device, dtype=torch.bool)
            mask[selection] = True
            mask = mask.reshape(self.n_envs, 1)
        # Fixed output shapes also when no rows finish: boolean advanced
        # indexing would invoke nonzero and synchronize dynamic sizes on CUDA.
        self.states = torch.where(mask, self._initial_states, self.states)
        self._rk4_compensation = torch.where(mask, 0.0, self._rk4_compensation)
        self._last_Qsto = torch.where(
            mask, self._initial_states[:, :2].sum(dim=1, keepdim=True), self._last_Qsto)
        for name in self._RESET_FLOATS:
            setattr(self, name, torch.where(mask, 0.0, getattr(self, name)))
        self.is_eating = self.is_eating & ~mask

    def full_reset(self):
        # A Boolean mask avoids host iteration, including on CUDA.
        self.reset(torch.ones(self.n_envs, device=self.states.device, dtype=torch.bool))
        self.t0.zero_()

    def matrix_2_tuple(self, matrix):
        return torch.split(matrix.reshape(-1), 1)

    def tuple_2_matrix(self, input_tuple):
        return torch.cat(input_tuple).reshape(self.n_envs, self.n_states)

    def observation(self):
        return self.states[:, 12:13] / self.VG

    def t(self):
        return self.t0


# Implementation for a single T1D patient, not used in the simulator
class T1DPatient(nn.Module):
    def __init__(self, device, params, init_state=None, random_init_bg=False, seed=None, t0=0.0):
        super().__init__()
        self.device = device
        self._params = params
        self._init_state = init_state
        self.random_init_bg = random_init_bg
        self._seed = nn.Parameter(torch.tensor([seed]), requires_grad=False)
        self.t0 = torch.zeros(1, device=self.device) #nn.Parameter(torch.tensor([0.0]))
        self.name = self._params['Name']
        self.const_zero = torch.zeros(1, device=self.device)  # g/min CHO
        self.const_ones = torch.ones(1, device=self.device)  # g/min CHO
        self.reset()
        self.SAMPLE_TIME = nn.Parameter(torch.tensor([1.0]), requires_grad=False)  # min
        self.EAT_RATE = 5 * torch.ones(1, device=self.device)  # g/min CHO
        self.odeint = odeint

    def forward(self, t, x):
        action = self.cur_action
        params = self._params
        last_Qsto = self._last_Qsto
        last_foodtaken = self._last_foodtaken

        dxdt = nn.Parameter(torch.zeros(13, device=self.device), requires_grad=False)

        d = action['CHO'] * 1000  # g -> mg
        insulin = action['insulin'] * 6000 / params['BW']  # U/min -> pmol/kg/min
        #basal = params['u2ss'] * params['BW'] / 6000  # U/min

        # Glucose in the stomach
        qsto = x[0] + x[1]
        Dbar = last_Qsto + last_foodtaken

        # Stomach solid
        dxdt[0] = -params['kmax'] * x[0] + d

        if Dbar > 0:
            aa = 5 / 2 / (1 - params['b']) / Dbar
            cc = 5 / 2 / params['d'] / Dbar
            kgut = params['kmin'] + (params['kmax'] - params['kmin']) / 2 * (torch.tanh(
                aa * (qsto - params['b'] * Dbar)) - torch.tanh(cc * (qsto - params['d'] * Dbar)) + 2)
        else:
            kgut = params['kmax']

        # stomach liquid
        dxdt[1] = params['kmax'] * x[0] - x[1] * kgut

        # intestine
        dxdt[2] = kgut * x[1] - params['kabs'] * x[2]

        # Rate of appearance
        Rat = params['f'] * params['kabs'] * x[2] / params['BW']
        # Glucose Production
        EGPt = params['kp1'] - params['kp2'] * x[3] - params['kp3'] * x[8]
        # Glucose Utilization
        Uiit = params['Fsnc']

        # renal excretion
        if x[3] > params['ke2']:
            Et = params['ke1'] * (x[3] - params['ke2'])
        else:
            Et = self.const_ones * 0

        # glucose kinetics
        # plus dextrose IV injection input u[2] if needed
        dxdt[3] = torch.max(EGPt, self.const_zero) + Rat - Uiit - Et - \
            params['k1'] * x[3] + params['k2'] * x[4]
        dxdt[3] = (x[3] >= 0) * dxdt[3]

        Vmt = params['Vm0'] + params['Vmx'] * x[6]
        Kmt = params['Km0']
        Uidt = Vmt * x[4] / (Kmt + x[4])
        dxdt[4] = -Uidt + params['k1'] * x[3] - params['k2'] * x[4]
        dxdt[4] = (x[4] >= 0) * dxdt[4]

        # insulin kinetics
        dxdt[5] = -(params['m2'] + params['m4']) * x[5] + params['m1'] * x[9] + params['ka1'] * \
            x[10] + params['ka2'] * x[11]  # plus insulin IV injection u[3] if needed
        It = x[5] / params['Vi']
        dxdt[5] = (x[5] >= 0) * dxdt[5]

        # insulin action on glucose utilization
        dxdt[6] = -params['p2u'] * x[6] + params['p2u'] * (It - params['Ib'])

        # insulin action on production
        dxdt[7] = -params['ki'] * (x[7] - It)

        dxdt[8] = -params['ki'] * (x[8] - x[7])

        # insulin in the liver (pmol/kg)
        dxdt[9] = -(params['m1'] + params['m30']) * x[9] + params['m2'] * x[5]
        dxdt[9] = (x[9] >= 0) * dxdt[9]

        # subcutaneous insulin kinetics
        dxdt[10] = insulin - (params['ka1'] + params['kd']) * x[10]
        dxdt[10] = (x[10] >= 0) * dxdt[10]

        dxdt[11] = params['kd'] * x[10] - params['ka2'] * x[11]
        dxdt[11] = (x[11] >= 0) * dxdt[11]

        # subcutaneous glcuose
        dxdt[12] = (-params['ksc'] * x[12] + params['ksc'] * x[3])
        dxdt[12] = (x[12] >= 0) * dxdt[12]

        # if action.insulin > basal:
        #     logger.debug('t = {}, injecting insulin: {}'.format(
        #         t, action.insulin))
        #
        return dxdt[0], dxdt[1], dxdt[2], dxdt[3], dxdt[4], dxdt[5], dxdt[6], dxdt[7], dxdt[8], dxdt[9], dxdt[10], dxdt[11], dxdt[12]

    def reset(self):
        '''
        Reset the patient state to default intial state
        '''
        #print('initialising ########')
        if self._init_state is None:
            self.init_state = (self._params['x0_ 1'], self._params['x0_ 2'], self._params['x0_ 3'],
                               self._params['x0_ 4'], self._params['x0_ 5'], self._params['x0_ 6'],
                               self._params['x0_ 7'], self._params['x0_ 8'], self._params['x0_ 9'],
                               self._params['x0_10'], self._params['x0_11'], self._params['x0_12'],
                               self._params['x0_13'])
        else:
            self.init_state = self._init_state
        self.state = self.init_state  # chirath addition

        self.rand_gen = torch.Generator(device=self.device) #np.random.RandomState(self.seed)
        # if self.random_init_bg:
        #     # Only randomize glucose related states, x4, x5, and x13
        #     mean = [1.0 * self.init_state[3],
        #             1.0 * self.init_state[4],
        #             1.0 * self.init_state[12]]
        #     cov = np.diag([0.1 * self.init_state[3],
        #                    0.1 * self.init_state[4],
        #                    0.1 * self.init_state[12]])
        #     bg_init = self.random_state.multivariate_normal(mean, cov)
        #     self.init_state[3] = 1.0 * bg_init[0]
        #     self.init_state[4] = 1.0 * bg_init[1]
        #     self.init_state[12] = 1.0 * bg_init[2]

        self._last_Qsto = self.init_state[0] + self.init_state[1]
        self._last_action = nn.ParameterDict({'CHO': nn.Parameter(torch.tensor([0.0]), requires_grad=False),
                               'insulin': nn.Parameter(torch.tensor([0.0]), requires_grad=False)})
        self.is_eating = False
        self._last_foodtaken = self.const_ones * 0
        self.planned_meal = self.const_ones * 0
        self.to_eat = self.const_ones * 0

    def _announce_meal(self, meal):
        '''
        patient announces meal.
        The announced meal will be added to self.planned_meal
        The meal is consumed in self.EAT_RATE
        The function will return the amount to eat at current time
        '''

        self.planned_meal += meal
        if self.planned_meal > 0:
            self.to_eat = torch.min(self.EAT_RATE, self.planned_meal)
            self.planned_meal -= self.to_eat
            self.planned_meal = torch.max(self.const_zero, self.planned_meal)
        else:
            self.to_eat = self.const_ones * 0
        return self.to_eat

    def step(self, action):
        # Convert announcing meal to the meal amount to eat at the moment
        to_eat = self._announce_meal(action['CHO'])
        action.update({'CHO': nn.Parameter(to_eat, requires_grad=False)})  #action = action._replace(CHO=to_eat)

        # Detect eating or not and update last digestion amount
        if action['CHO'] > 0 and self._last_action['CHO'] <= 0:
            #logger.info('t = {}, patient starts eating ...'.format(self.t))
            self._last_Qsto = self.state[0] + self.state[1]
            self._last_foodtaken = self.const_ones * 0
            self.is_eating = True

        # if to_eat > 0:
        #     print('patient eats')

        if self.is_eating:
            self._last_foodtaken += action['CHO']   # g

        # Detect eating ended
        if action['CHO'] <= 0 and self._last_action['CHO'] > 0:
            #logger.info('t = {}, Patient finishes eating!'.format(self.t))
            print('finished eating')
            self.is_eating = False

        # Update last input
        self._last_action = action
        self.cur_action = action  # because i cant update some params in the forward

        t0 = self.t0
        event_t = t0 + self.SAMPLE_TIME
        # tt = torch.linspace(float(t0), float(event_t), int((float(event_t) - float(t0)) * 500), device=self.device)[1:-1]
        # tt = torch.cat([t0.reshape(-1), tt, event_t.reshape(-1)])
        # solution = odeint(self, self.state, tt, atol=1e-8, rtol=1e-8)
        #
        # self.state = tuple(s[-1] for s in solution)
        # self.t0 = event_t

    def update_state(self):
        # todo: appropriately update.
        return self.state

    def observation(self):
        '''
        return the observation from patient - subcutaneous glucose level
        '''
        GM = self.state[12]  # subcutaneous glucose (mg/kg)
        Gsub = GM / self._params['Vg']
        #observation = Observation(Gsub=Gsub)
        return Gsub

    def t(self):
        return self.t0
