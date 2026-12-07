#include "tvdrude.h"
#include <cmath>

const char* TimeVaryingDrudePlugin::names[10] = {
    "wp", "gamma", "delta_eps_inf",
    "level_on", "t_on", "tau_on",
    "level_off", "t_off", "tau_off",
    0};

static double ramp(double t, double t0, double tau)
{
    if (t < t0) return 0.0;
    if (tau <= 0.0 || t >= t0 + tau) return 1.0;
    return 0.5 - 0.5 * std::cos(M_PI * (t - t0) / tau);
}

void TimeVaryingDrudePlugin::initialize(const double** parameters, double dt_)
{
    dt = dt_;
    for (int i = 0; i < 3; i++) {
        double wp = parameters[0][i];
        double gamma = parameters[1][i];
        wp2[i] = wp * wp;
        ja[i] = (1.0 - 0.5 * gamma * dt) / (1.0 + 0.5 * gamma * dt);
        jb[i] = dt / (1.0 + 0.5 * gamma * dt);
        deps[i] = parameters[2][i];
        level_on[i] = parameters[3][i];
        t_on[i] = parameters[4][i];
        tau_on[i] = parameters[5][i];
        level_off[i] = parameters[6][i];
        t_off[i] = parameters[7][i];
        tau_off[i] = parameters[8][i];
    }
}

double TimeVaryingDrudePlugin::schedule(int axis, double t) const
{
    double g = level_on[axis] * ramp(t, t_on[axis], tau_on[axis]);
    if (t_off[axis] > 0.0)
        g += (level_off[axis] - level_on[axis]) * ramp(t, t_off[axis], tau_off[axis]);
    return g;
}

float TimeVaryingDrudePlugin::calculate(int axis, float U, float V, float E, float* storage)
{
    // E is E^n; returns E^{n+1}.
    double n = storage[0];
    double t = n * dt;
    double g = schedule(axis, t);
    double g_prev = schedule(axis, t - dt);
    double s = (g < g_prev && g_prev > 0.0) ? g / g_prev : 1.0;

    double J = ja[axis] * s * storage[1] + jb[axis] * wp2[axis] * g * E;
    double P = storage[2] + dt * J;
    double eps = U + deps[axis] * schedule(axis, t + dt);

    storage[0] = float(n + 1.0);
    storage[1] = float(J);
    storage[2] = float(P);
    return float((V - P) / eps);
}

float TimeVaryingDrudePlugin::calculateEx(float U, float V, float Ex, float* storage)
{
    return calculate(0, U, V, Ex, storage);
}

float TimeVaryingDrudePlugin::calculateEy(float U, float V, float Ey, float* storage)
{
    return calculate(1, U, V, Ey, storage);
}

float TimeVaryingDrudePlugin::calculateEz(float U, float V, float Ez, float* storage)
{
    return calculate(2, U, V, Ez, storage);
}

MATERIAL_PLUGIN(TimeVaryingDrudePlugin);
