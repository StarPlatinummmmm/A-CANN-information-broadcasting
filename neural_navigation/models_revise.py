import numpy as np
import brainpy as bp
import brainpy.math as bm
import jax
import jax.numpy as jnp
from .config import DefaultConfig
from .utils import map2pi

class Grid_cells(bp.DynamicalSystem):
    def __init__(self, num=20, tau=1., tau_v=10., mbar=1., k=0.25,
                 A=10., J0=10., a=None, x_min=-bm.pi, x_max=bm.pi):
        super(Grid_cells, self).__init__()

        self.tau = tau
        self.tau_v = tau_v
        self.num_x = num
        self.num_y = num
        self.num = self.num_x * self.num_y
        self.k = k / self.num * 20
        self.a = a if a is not None else 2 / 9 * bm.pi
        self.A = A
        self.J0 = J0 / self.num * 20
        self.m = mbar * tau / tau_v

        self.coor_transform = bm.array([[1, -1 / bm.sqrt(3)], [0, 2 / bm.sqrt(3)]], dtype=bm.float32)

        self.x_range = x_max - x_min
        phi_x = bm.linspace(x_min, x_max, self.num_x + 1, dtype=bm.float32)
        self.x = phi_x[0:-1]
        self.y_range = self.x_range
        phi_y = bm.linspace(x_min, x_max, self.num_y + 1, dtype=bm.float32)
        self.y = phi_y[0:-1]
        x_grid, y_grid = bm.meshgrid(self.x, self.y)
        self.x_grid = x_grid.flatten()
        self.y_grid = y_grid.flatten()
        self.value_grid = bm.stack([self.x_grid, self.y_grid]).T
        self.rho = self.num / (self.x_range * self.y_range)
        self.dxy = 1 / self.rho

        self.conn_mat = self.make_conn()

        self.r = bm.Variable(bm.zeros(self.num, dtype=bm.float32))
        self.u = bm.Variable(bm.zeros(self.num, dtype=bm.float32))
        self.v = bm.Variable(bm.zeros(self.num, dtype=bm.float32))
        self.input = bm.Variable(bm.zeros(self.num, dtype=bm.float32))
        self.input_hpc = bm.Variable(bm.zeros(self.num, dtype=bm.float32))
        self.center = bm.Variable(bm.zeros(2, dtype=bm.float32))
        self.centerI = bm.Variable(bm.zeros(2, dtype=bm.float32))

        self.integral = bp.odeint(method='exp_euler', f=self.derivative)

    def dist(self, d):
        d = map2pi(d)
        delta_x = d[:, 0]
        delta_y = (d[:, 1] - 1 / 2 * d[:, 0]) * 2 / bm.sqrt(3)
        return bm.sqrt(delta_x ** 2 + delta_y ** 2)

    def make_conn(self):
        @jax.vmap
        def get_J(v):
            d = self.dist(v - self.value_grid)
            return self.J0 * bm.exp(-0.5 * bm.square(d / self.a)) / (bm.sqrt(2 * bm.pi) * self.a)
        return get_J(self.value_grid)

    def get_center(self):
        exppos_x = bm.exp(1j * self.x_grid)
        exppos_y = bm.exp(1j * self.y_grid)
        r = self.u
        self.center[0] = bm.angle(bm.sum(exppos_x * (1e-5 + r)))
        self.center[1] = bm.angle(bm.sum(exppos_y * (1e-5 + r)))
        self.centerI[0] = bm.angle(bm.sum(exppos_x * (1e-5 + self.input_hpc)))
        self.centerI[1] = bm.angle(bm.sum(exppos_y * (1e-5 + self.input_hpc)))

    @property
    def derivative(self):
        du = lambda u, t, Irec: (-u + Irec + self.input - self.v) / self.tau
        dv = lambda v, t: (-v + self.m * self.u) / self.tau_v
        return bp.JointEq([du, dv])

    def get_stimulus_by_phase(self, Phase):
        d = self.dist(bm.asarray(Phase, dtype=bm.float32) - self.value_grid)
        gaussian_factor = float(getattr(
            self, "input_gaussian_factor", 0.25,
        ))
        return self.A * bm.exp(-gaussian_factor * bm.square(d / self.a))

    def reset_state(self):
        self.r.value = bm.Variable(bm.zeros(self.num, dtype=bm.float32))
        self.u.value = bm.Variable(bm.zeros(self.num, dtype=bm.float32))
        self.v.value = bm.Variable(bm.zeros(self.num, dtype=bm.float32))
        self.input.value = bm.Variable(bm.zeros(self.num, dtype=bm.float32))

    def update(self, Phase):
        self.get_center()
        self.input.value = self.get_stimulus_by_phase(Phase)
        self.u.value = self.input.value
        r1 = bm.square(self.u)
        r2 = 1.0 + self.k * bm.sum(r1)
        self.r.value = r1 / r2

    def inference(self, hpc_input, hpc2mec_stre):
        self.input_hpc.value = hpc_input
        Irec = bm.dot(self.conn_mat, self.r)
        u = self.u + (-self.u + hpc_input * hpc2mec_stre + Irec) / self.tau * bm.dt
        self.u.value = bm.where(u > 0, u, 0)
        r1 = bm.square(self.u)
        r2 = 1.0 + self.k * bm.sum(r1)
        self.r.value = r1 / r2
        self.get_center()

class Head_direction_cell(bp.DynamicalSystem):
    def __init__(self, num_LBC, env_num=1, cfg=None, z_min=-bm.pi, z_max=bm.pi):
        super(Head_direction_cell, self).__init__()
        if cfg is None:
            cfg = DefaultConfig()

        num = getattr(cfg, "num_hd", 128)
        self.tau = getattr(cfg, "tau_hd", getattr(cfg, "tau", 1.0))
        self.tau_W = getattr(cfg, "tau_W_in", 20000)
        self.w_max = getattr(cfg, "w_max_hd", 0.2)
        self.spike_num = getattr(cfg, "spike_num_hd", 10)
        self.k = getattr(cfg, "k_hd", 0.1) / num * 90
        self.a = getattr(cfg, "a_hd", bm.pi / 9)
        self.A = getattr(cfg, "A_hd", 30.0)
        self.J0 = getattr(cfg, "J0_hd", getattr(cfg, "J_band", 1.1)) / num * 20
        self.norm_fac = getattr(cfg, "norm_fac_hd", 10.0)
        self.norm_fac_HD = getattr(cfg, "norm_fac_HD", 1.0)
        self.lr = getattr(cfg, "lr_hd", 1e3)
        self.env_num = env_num
        self.top_k = getattr(cfg, "top_k_hd", 10)
        self.grad_clip_norm = getattr(cfg, "hd_grad_clip_norm", 1.0)
        self.bearing_amp_thres = getattr(cfg, "hd_bearing_amp_thres", 0.02)
        self.bearing_loc_thres = getattr(cfg, "hd_bearing_loc_thres", 0.4)

        self.num = num
        self.num_place = 1000
        self.num_bearing = num_LBC

        self.z_min = z_min
        self.z_max = z_max
        self.z_range = z_max - z_min
        x1 = bm.linspace(z_min, z_max, num + 1, dtype=bm.float32)
        self.x = x1[0:-1]
        self.rho = num / self.z_range
        self.dx = self.z_range / num

        conn_mat = self.make_conn()
        self.conn_fft = bm.fft.fft(conn_mat)
        self.conn_bearing = bm.Variable(bm.random.normal(0., 0.05, [self.num_place, num, self.num_bearing, env_num]))

        self.r = bm.Variable(bm.zeros(num, dtype=bm.float32))
        self.u = bm.Variable(bm.zeros(num, dtype=bm.float32))
        self.input_bearing_raw = bm.Variable(bm.zeros(num, dtype=bm.float32))
        self.input_bearing = bm.Variable(bm.zeros(num, dtype=bm.float32))
        self.bearing_localize = bm.Variable(bm.zeros(1, dtype=bm.float32))
        self.r_place = bm.Variable(bm.zeros(self.num_place, dtype=bm.float32))
        self.center = bm.Variable(bm.zeros(1, dtype=bm.float32))
        self.center_bear = bm.Variable(bm.zeros(1, dtype=bm.float32))
        self.pos_estimate = bm.Variable(bm.zeros(1, dtype=bm.float32))

    def dist(self, d):
        d = self.circle_period(d)
        d = bm.where(d > 0.5 * self.z_range, d - self.z_range, d)
        return d

    def make_conn(self):
        d = self.dist(bm.abs(self.x[0] - self.x))
        return self.J0 * bm.exp(-0.5 * bm.square(d / self.a)) / (2 * bm.pi * self.a ** 2)

    def get_center(self, r, x):
        exppos = bm.exp(1j * x)
        center = bm.angle(bm.sum(exppos * r) / (bm.sum(r) + 1e-5))
        return center.reshape(-1,)

    def circle_period(self, A):
        B = bm.where(A > bm.pi, A - 2 * bm.pi, A)
        return bm.where(B < -bm.pi, B + 2 * bm.pi, B)

    def reset_state(self):
        self.r.value = bm.zeros(self.num, dtype=bm.float32)
        self.u.value = bm.zeros(self.num, dtype=bm.float32)
        self.input_bearing_raw.value = bm.zeros(self.num, dtype=bm.float32)
        self.input_bearing.value = bm.zeros(self.num, dtype=bm.float32)
        self.bearing_localize.value = bm.zeros(1, dtype=bm.float32)
        self.r_place.value = bm.zeros(self.num_place, dtype=bm.float32)
        self.center.value = bm.zeros(1, dtype=bm.float32)
        self.center_bear.value = bm.zeros(1, dtype=bm.float32)
        self.pos_estimate.value = bm.zeros(1, dtype=bm.float32)

class LandmarkVectorCells(bp.DynamicalSystem):
    def __init__(self, cfg, env_type='normal'):
        super(LandmarkVectorCells, self).__init__()

        self.cfg = cfg
        self.env_type = env_type

        self.N_dis = cfg.N_dis
        self.N_theta = cfg.N_theta
        self.N_lbc_theta = self.N_theta
        self.a_land = cfg.a_land
        self.a_theta = getattr(cfg, 'a_theta_lvc', bm.pi / 9)
        self.allo_view = getattr(cfg, 'lvc_view', 4.0 * bm.pi / 3.0)

        loc_land_init, self.connectivity, walls_init, self.ampl_vec = self._init_topology()

        self.loc_land = bm.Variable(loc_land_init)
        self.walls = bm.Variable(walls_init)
        self.conn_mat = bm.asarray(self.connectivity, dtype=bm.float32)
        self.ampl_vec = bm.asarray(self.ampl_vec, dtype=bm.float32)

        self.n_land = self.loc_land.shape[0]
        self.n_walls = self.walls.shape[0]
        self.n_population = self.conn_mat.shape[0]

        dis_max = float(getattr(cfg, "lvc_dis_max", 1.0))
        self.dis_l = bm.linspace(0.025, dis_max, self.N_dis, dtype=bm.float32)

        self.theta_l = bm.linspace(-np.pi, np.pi, self.N_theta, endpoint=False, dtype=bm.float32)
        self.theta_lbc = bm.linspace(-np.pi, np.pi, self.N_lbc_theta, endpoint=False, dtype=bm.float32)
        theta_a = map2pi(self.theta_l)

        Theta_Allo, Dis = bm.meshgrid(theta_a, self.dis_l)
        self.rel_x = Dis[None, :, :] * bm.cos(Theta_Allo[None, :, :])
        self.rel_y = Dis[None, :, :] * bm.sin(Theta_Allo[None, :, :])
        self.dis_grid = Dis[None, :, :]
        self.theta_grid = Theta_Allo[None, :, :]
        self.I_ego_pop = bm.Variable(bm.zeros((self.n_population, self.N_dis, self.N_theta), dtype=bm.float32))
        self.I_allo_pop = bm.Variable(bm.zeros((self.n_population, self.N_dis, self.N_theta), dtype=bm.float32))
        self.I_lbc_pop = bm.Variable(bm.zeros((self.n_population, self.N_lbc_theta), dtype=bm.float32))

    def _init_topology(self):
        if self.env_type != 'normal': raise ValueError('Only the main four-landmark task is included')
        loc=self.cfg.loc_land
        return bm.asarray(loc,dtype=bm.float32), np.eye(len(loc)), bm.zeros((0,2,2),dtype=bm.float32), np.ones(len(loc))*2.

class Path_integrator(bp.DynamicalSystemNS):
    """Fixed MEC scaffold; all spatial connections remain fixed."""
    def __init__(self, cfg, spacing=.3, angle=0., **kwargs):
        from .band_dynamics import NeuralBandCells
        super().__init__()
        self.cfg, self.spacing = cfg, spacing
        self.Band_1 = NeuralBandCells(cfg.num_band, angle, spacing)
        self.Band_2 = NeuralBandCells(cfg.num_band, angle+np.pi/3, spacing)
        self.Grid = Grid_cells(num=cfg.num_mec, a=cfg.mec_phase_bump_width)
        self.band_x = self.Band_1.x
        self.x_grid, self.y_grid = self.Grid.x_grid, self.Grid.y_grid
        self.num_band, self.num_hpc, self.num_grid = cfg.num_band, 0, self.Grid.num
        self.conn_out = bm.Variable(bm.zeros((0, self.num_grid), dtype=bm.float32))
        self.conn_in = bm.Variable(bm.zeros((self.num_grid, 0), dtype=bm.float32))
        self.phase_band = bm.Variable(bm.zeros(2, dtype=bm.float64))
        self.grid_output = bm.Variable(bm.zeros(0, dtype=bm.float32))
        self.grid_r = bm.Variable(bm.zeros(self.num_grid, dtype=bm.float32))
        self.input_hpc = bm.Variable(bm.zeros(self.num_grid, dtype=bm.float32))
    def reset_state(self):
        self.Band_1.reset_state(); self.Band_2.reset_state(); self.Grid.reset_state()
