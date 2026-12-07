"""Lumerical setup shared by the time-varying screen.

A 1D stack is run as a 2D FDTD simulation one mesh cell wide in x, with periodic x
boundaries, PML in y, and a plane wave at normal incidence along +y (one and two cells gave
identical R, T; one is 1.6x faster). The mesh is uniform
with staircase meshing. Staircasing puts an E node that lies exactly on an object's
boundary inside the object, so a slab spanning [0, d] on grid points acts d + dy thick
(measured against TMM: 9e-3 error in T at d, 4e-5 at d + dy). layer() therefore puts
every boundary halfway between grid points, which makes the thickness the solver sees
exactly m*dy and lets the TMM use the same numbers.
"""
import os
import sys

import numpy as np

sys.path.append(os.environ.get('LUMAPI_PATH', '/opt/lumerical/v252/api/python'))
import lumapi  # noqa: E402

C0 = 299792458.0
PLUGIN_TYPE = 'Time-Varying Drude'
PLUGIN_PARAMS = ('wp', 'gamma', 'delta_eps_inf', 'level_on', 't_on', 'tau_on',
                 'level_off', 't_off', 'tau_off')
NX = 1
WIDE = 1e-3  # x span of structures, much wider than the simulation region


def open_fdtd():
    return lumapi.FDTD(hide=True)


class Grid:
    def __init__(self, y_min, dy):
        self.y_min, self.dy = y_min, dy

    def node(self, y):
        """Index of the grid point nearest to y."""
        return int(round((y - self.y_min) / self.dy))

    def cells(self, thickness):
        return max(1, int(round(thickness / self.dy)))

    def half(self, j):
        """Boundary position between grid points j-1 and j."""
        return self.y_min + (j - 0.5) * self.dy


def setup_region(fdtd, y_min, y_max, dy, sim_time, pml_layers=48):
    """Returns the Grid used for placing layers."""
    fdtd.addfdtd()
    fdtd.set('dimension', '2D')
    fdtd.set('x', 0.0)
    fdtd.set('x span', NX * dy)
    fdtd.set('y min', y_min)
    fdtd.set('y max', y_max)
    fdtd.set('x min bc', 'Periodic')
    fdtd.set('y min bc', 'PML')
    fdtd.set('y max bc', 'PML')
    fdtd.set('pml layers', pml_layers)
    fdtd.set('mesh type', 'uniform')
    fdtd.set('define x mesh by', 'maximum mesh step')
    fdtd.set('dx', dy)
    fdtd.set('define y mesh by', 'maximum mesh step')
    fdtd.set('dy', dy)
    fdtd.set('mesh refinement', 'staircase')
    fdtd.set('simulation time', sim_time)
    fdtd.set('use early shutoff', False)
    return Grid(y_min, dy)


def dielectric(fdtd, name, n):
    m = fdtd.addmaterial('Dielectric')
    fdtd.setmaterial(m, 'name', name)
    fdtd.setmaterial(name, 'Refractive Index', float(n))
    return name


def plasma(fdtd, name, eps_inf, wp, gamma):
    m = fdtd.addmaterial('Plasma')
    fdtd.setmaterial(m, 'name', name)
    fdtd.setmaterial(name, 'Permittivity', float(eps_inf))
    fdtd.setmaterial(name, 'Plasma resonance', float(wp))
    fdtd.setmaterial(name, 'Plasma collision', float(gamma))
    return name


def tv_drude(fdtd, name, base, wp, gamma, delta_eps_inf=0.0, level_on=1.0, t_on=0.0,
             tau_on=0.0, level_off=0.0, t_off=0.0, tau_off=0.0):
    """Plugin material; t_on <= 0 with tau_on = 0 means carriers present from the start."""
    m = fdtd.addmaterial(PLUGIN_TYPE)
    fdtd.setmaterial(m, 'name', name)
    fdtd.setmaterial(name, 'base material', base)
    vals = dict(wp=wp, gamma=gamma, delta_eps_inf=delta_eps_inf, level_on=level_on,
                t_on=t_on, tau_on=tau_on, level_off=level_off, t_off=t_off, tau_off=tau_off)
    for k in PLUGIN_PARAMS:
        fdtd.setmaterial(name, k, float(vals[k]))
    return name


def layer(fdtd, grid, name, j0, ncells, material):
    """Layer covering grid points j0 .. j0+ncells-1, i.e. ncells*dy thick."""
    fdtd.addrect()
    fdtd.set('name', name)
    fdtd.set('x', 0.0)
    fdtd.set('x span', WIDE)
    fdtd.set('y min', grid.half(j0))
    fdtd.set('y max', grid.half(j0 + ncells))
    fdtd.set('material', material)


def stack(fdtd, grid, y_start, layers):
    """Adjacent layers [(thickness, material, name), ...] from y_start upwards.
    Returns the thicknesses the solver sees and the first grid point of each layer."""
    j = grid.node(y_start)
    seen, starts = [], []
    for d, mat, name in layers:
        m = grid.cells(d)
        layer(fdtd, grid, name, j, m, mat)
        seen.append(m * grid.dy)
        starts.append(j)
        j += m
    return seen, starts


def plane_wave(fdtd, y, **time_domain):
    """+y plane wave, E along z. Pass frequency, pulselength, offset for a time-domain pulse,
    or wavelength_start, wavelength_stop for a broadband one."""
    fdtd.addplane()
    fdtd.set('name', 'source')
    fdtd.set('injection axis', 'y')
    fdtd.set('direction', 'Forward')
    fdtd.set('x', 0.0)
    fdtd.set('x span', WIDE)
    fdtd.set('y', y)
    fdtd.set('polarization angle', 90.0)
    if 'frequency' in time_domain:
        # without both of these the source silently stays a 'broadband' pulse
        # (33-354 THz for a 600 fs request at 193 THz)
        fdtd.set('set time domain', True)
        fdtd.set('optimize for short pulse', False)
        fdtd.set('pulse type', 'standard')
        fdtd.set('frequency', time_domain['frequency'])
        fdtd.set('pulselength', time_domain['pulselength'])
        fdtd.set('offset', time_domain['offset'])
    else:
        fdtd.set('wavelength start', time_domain['wavelength_start'])
        fdtd.set('wavelength stop', time_domain['wavelength_stop'])


def power_monitor(fdtd, name, y, nfreq):
    fdtd.addpower()
    fdtd.set('name', name)
    fdtd.set('monitor type', 'Linear X')
    fdtd.set('x', 0.0)
    fdtd.set('x span', WIDE)
    fdtd.set('y', y)
    fdtd.set('override global monitor settings', True)
    fdtd.set('frequency points', nfreq)


def point_monitor(fdtd, name, y, plugin=None, samples_per_cycle=None):
    """plugin: name of a plugin material whose storage fields should also be recorded.
    samples_per_cycle: time sampling relative to the highest source frequency (default 10)."""
    fdtd.addtime()
    fdtd.set('name', name)
    fdtd.set('monitor type', 'Point')
    fdtd.set('x', 0.0)
    fdtd.set('y', y)
    if samples_per_cycle:
        fdtd.set('min sampling per cycle', float(samples_per_cycle))
    if plugin:
        fdtd.set('plugin material', plugin)


def run(fdtd, path):
    fdtd.save(path)  # lumapi's run() needs a saved project
    fdtd.run()


def time_trace(fdtd, name, comp='Ez'):
    """(t, field) at a point monitor, as 1D arrays."""
    t = np.asarray(fdtd.getdata(name, 't')).ravel()
    f = np.asarray(fdtd.getdata(name, comp)).ravel()
    return t, f


def transmission(fdtd, name):
    f = np.asarray(fdtd.getdata(name, 'f')).ravel()
    T = np.asarray(fdtd.transmission(name)).ravel()
    return f, T
