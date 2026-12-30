"""Paired local GP flow experiments. Run from the repository root."""
import os
# Small GP solves are faster on one BLAS thread, especially in the RK4 loop.
os.environ['OPENBLAS_NUM_THREADS'] = os.environ['MKL_NUM_THREADS'] = '1'

import argparse
import json
from pathlib import Path
import numpy as np
import config as C
from course import lap_spline, stations, xyz
from flow import demonstrations, normalization, pairs, fit, fuse, LETTERS
from guidance import constraints, correct

RESULTS = Path('results')


def integrate(models, source, mean, scale, guided):
    times = np.linspace(0, 1, C.STEPS+1)
    states = np.empty((len(times), *source.shape))
    states[0] = source
    calls = []
    if guided:
        evaluate = constraints()
        r0 = np.maximum(0., -evaluate(source*scale+mean)[0])

    def velocity(x, t):
        nominal = fuse(models, x, t)[0]
        if not guided:
            return nominal
        # Differentiating x*scale + mean eliminates the constant mean.
        physical, log = correct(evaluate, r0, x*scale+mean, nominal*scale, t)
        calls.append(log)
        return physical/scale

    dt = 1/C.STEPS
    for j in range(C.STEPS):
        x, t = states[j], times[j]
        mid = t + .5*dt
        k1 = velocity(x, t)
        k2 = velocity(x + .5*dt*k1, mid)
        k3 = velocity(x + .5*dt*k2, mid)
        k4 = velocity(x + dt*k3, times[j+1])
        states[j+1] = x + dt*(k1 + 2*k2 + 2*k3 + k4)/6

    # RK substages aren't accepted states. Query each accepted state anew.
    history = [fuse(models, x, t) for x, t in zip(states, times)]
    _, weights, variances, mask, means = map(np.stack, zip(*history))
    s = stations(C.DISPLAY)
    controls = states[-1]*scale+mean
    path = xyz(s, lap_spline(controls)(s))
    run = dict(times=times, states=states, weights=weights, variances=variances,
               mask=mask[0], means=means, path_s=s, path=path, final_controls=controls,
               avg_weights=np.trapezoid(weights, times, axis=0),
               avg_variances=np.trapezoid(variances, times, axis=0))
    if guided:
        for key in calls[0]:
            run['solver_'+key] = np.array([log[key] for log in calls])
    return run


def experiment(models, mean, scale, seed):
    from checks import metrics, initial_conflict
    source = np.random.default_rng(seed).standard_normal((C.M, 2))
    report = dict(seed=seed, initial_feasibility=initial_conflict(source*scale+mean))
    paired = {}
    for method in ('unguided', 'guided'):
        run = integrate(models, source, mean, scale, method == 'guided')
        np.testing.assert_array_equal(run['states'][0], source)
        paired[method] = run
        stats = report[method] = metrics(run)
        print(seed, method, 'geometry', stats['geometry_pass'], 'min h', round(stats['min_h'], 6),
              'unresolved', stats.get('unresolved', 'n/a'), flush=True)
    difference = paired['guided']['path']-paired['unguided']['path']
    report['max_path_difference_m'] = float(np.linalg.norm(difference, axis=1).max())
    report['max_weight_difference'] = float(abs(paired['guided']['weights']-paired['unguided']['weights']).max())
    arrays = {f'{method}_{key}': value for method, run in paired.items() for key, value in run.items()}
    np.savez_compressed(RESULTS/f'seed_{seed}.npz', seed=seed, source=source, **arrays)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--all', action='store_true', help='run all configured inference seeds')
    mode.add_argument('--plot-only', action='store_true', help='redraw saved seed 0')
    args = parser.parse_args()
    if not args.plot_only:
        RESULTS.mkdir(exist_ok=True)
        data = demonstrations()
        mean, scale = normalization(data['controls'])
        models = [fit(*pairs(data, i, mean, scale)) for i in range(len(LETTERS))]
        np.savez_compressed(RESULTS/'training.npz', mean=mean, scale=scale, **data)
        settings = {k: v for k, v in vars(C).items() if k.isupper()}
        seeds = sorted({0, *C.SEEDS}) if args.all else (0,)
        runs = [experiment(models, mean, scale, seed) for seed in seeds]
        payload = dict(config=settings, runs=runs)
        (RESULTS/'metrics.json').write_text(json.dumps(payload, indent=2, allow_nan=False))

    from plots import render
    render(RESULTS)


if __name__ == '__main__':
    main()
