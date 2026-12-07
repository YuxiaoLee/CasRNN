/*
    Drives libtvdrude.so the way Lumerical does (D update, then E = calculateEx(U, V, E^n)),
    on a periodic 1D grid filled with the plugin material, in natural units (c = eps0 = 1).
    Starts from a forward plane wave cos(kz) in the base medium and records the e^{ikz}
    Fourier amplitude of E and H.

    usage : test_harness PLUGIN.so OUT.bin < params
    params: nz dz dt nsteps rec_every U k  wp gamma delta_eps_inf
            level_on t_on tau_on level_off t_off tau_off
    output: int64 nrec, then nrec rows of (tE, Re aE, Im aE, tH, Re aH, Im aH) as doubles
*/
#include "imaterialplugin.h"

#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdint>
#include <dlfcn.h>
#include <iostream>
#include <string>
#include <vector>

typedef IMaterialPluginFactory* (*CreateFactory)();

int main(int argc, char** argv)
{
    if (argc != 3) { std::cerr << "usage: test_harness PLUGIN.so OUT.bin < params\n"; return 2; }
    const std::string plugin_path = argv[1], out_path = argv[2];
    long nz, nsteps, rec_every;
    double dz, dt, U, k;
    double p[9];
    std::cin >> nz >> dz >> dt >> nsteps >> rec_every >> U >> k;
    for (double& x : p) std::cin >> x;
    if (!std::cin) { std::cerr << "bad input\n"; return 2; }

    void* lib = dlopen(plugin_path.c_str(), RTLD_NOW);
    if (!lib) { std::cerr << dlerror() << "\n"; return 1; }
    CreateFactory create = (CreateFactory)dlsym(lib, "createFactoryV1");
    if (!create) { std::cerr << "no createFactoryV1\n"; return 1; }
    IMaterialPluginFactory* factory = create();
    IMaterialPlugin* mat = factory->createInstance();

    double px[9][3];
    const double* rows[9];
    for (int i = 0; i < 9; i++) {
        px[i][0] = px[i][1] = px[i][2] = p[i];
        rows[i] = px[i];
    }
    mat->initialize(rows, dt);
    const size_t ns = mat->storageSizeE();
    std::vector<float> storage(nz * ns);
    for (long i = 0; i < nz; i++) mat->initializeStorageEx(&storage[i * ns]);

    // forward wave in the base medium, H at t = -dt/2 from the discrete dispersion relation
    const double n0 = std::sqrt(U);
    const double w = 2.0 / dt * std::asin(dt / (n0 * dz) * std::sin(0.5 * k * dz));
    std::vector<double> E(nz), H(nz), D(nz);
    for (long i = 0; i < nz; i++) {
        E[i] = std::cos(k * i * dz);
        H[i] = n0 * std::cos(k * (i + 0.5) * dz + 0.5 * w * dt);
        D[i] = U * E[i];
    }
    std::vector<std::complex<double>> phE(nz), phH(nz);
    for (long i = 0; i < nz; i++) {
        phE[i] = std::polar(2.0 / nz, -k * i * dz);
        phH[i] = std::polar(2.0 / nz, -k * (i + 0.5) * dz);
    }

    const long nrec = nsteps / rec_every;
    std::vector<double> out;
    out.reserve(nrec * 6);
    const double c = dt / dz;
    for (long n = 0; n < nsteps; n++) {
        for (long i = 0; i < nz; i++)
            H[i] -= c * (E[(i + 1) % nz] - E[i]);
        for (long i = 0; i < nz; i++) {
            D[i] -= c * (H[i] - H[(i + nz - 1) % nz]);
            E[i] = mat->calculateEx(float(U), float(D[i]), float(E[i]), &storage[i * ns]);
        }
        if ((n + 1) % rec_every == 0) {
            std::complex<double> aE = 0, aH = 0;
            for (long i = 0; i < nz; i++) {
                aE += phE[i] * E[i];
                aH += phH[i] * H[i];
            }
            out.push_back((n + 1) * dt);
            out.push_back(aE.real());
            out.push_back(aE.imag());
            out.push_back((n + 0.5) * dt);
            out.push_back(aH.real());
            out.push_back(aH.imag());
        }
    }

    FILE* f = std::fopen(out_path.c_str(), "wb");
    if (!f) { std::cerr << "cannot write " << out_path << "\n"; return 1; }
    int64_t nr = nrec;
    std::fwrite(&nr, sizeof(nr), 1, f);
    std::fwrite(out.data(), sizeof(double), out.size(), f);
    std::fclose(f);

    factory->destroyInstance(mat);
    return 0;
}
