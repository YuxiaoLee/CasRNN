/*
    Time-varying Drude material plugin for Lumerical FDTD.

    On top of the base material (whose permittivity the solver folds into U) this adds

        dJ/dt + gamma J = wp^2 g(t) E,    dP/dt = J       (P in units of eps0 E)
        delta_eps_inf g(t) E                            (instantaneous)

    and solves  U E + delta_eps_inf g E + P = V  for the new E, V being D/eps0.

    The J equation has no d(wp^2)/dt term, so carriers created by the pump are born at
    rest. When g falls, J is scaled by the same ratio: carriers that recombine take their
    momentum with them. A jump in g leaves D continuous.

    Schedule, raised-cosine ramps R(t; t0, tau) going 0 -> 1 over tau (tau = 0 is a step):
        g(t) = level_on R(t; t_on, tau_on) + (level_off - level_on) R(t; t_off, tau_off)
    t_off <= 0 turns the second ramp off. All times are in seconds, rates in rad/s.

    The solver does not pass the time, so every cell counts its own updates in storage[0].
    That is exact as long as the solver calls calculate once per cell per time step.
*/
#ifndef _TVDRUDE_H
#define _TVDRUDE_H

#include "imaterialplugin.h"

class TimeVaryingDrudePlugin : public IMaterialPlugin
{
public:
    TimeVaryingDrudePlugin(){};
    virtual ~TimeVaryingDrudePlugin(){};

    const char* name() const {return "Time-Varying Drude";};
    const char* uniqueId() const {return "{3B77431C-6FDC-43E6-8C7A-545BAD7D28B3}";};
    const char** parameterNames() const {return names;};

    float calculateEx(float U, float V, float Ex, float* storage);
    float calculateEy(float U, float V, float Ey, float* storage);
    float calculateEz(float U, float V, float Ez, float* storage);
    void initialize(const double** parameters, double dt);
    void initializeStorageEx(float* storage){clear(storage);};
    void initializeStorageEy(float* storage){clear(storage);};
    void initializeStorageEz(float* storage){clear(storage);};

    // step count, J^{n-1/2}, P^n
    size_t storageSizeE() const {return 3;};

private:
    float calculate(int axis, float U, float V, float E, float* storage);
    double schedule(int axis, double t) const;
    static void clear(float* storage){storage[0] = storage[1] = storage[2] = 0.f;};

    double dt;
    double wp2[3], ja[3], jb[3], deps[3];
    double level_on[3], t_on[3], tau_on[3], level_off[3], t_off[3], tau_off[3];

    static const char* names[10];
};

#endif
