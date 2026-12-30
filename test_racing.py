"""Run python -m unittest -v after generating the default results."""
import unittest
from unittest.mock import patch

from main import RESULTS, integrate
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.interpolate import CubicHermiteSpline
from scipy.spatial.distance import cdist

import config as C
from course import midpoints, lap_spline, basis, stations, xyz, solids
from checks import gate_checks, solid_checks, join_errors, initial_conflict
from flow import support, combine, fuse, fit, predict, kernel, normalization, pairs, demonstrations
from guidance import constraints, project, correct, envelope


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = demonstrations()

    def test_saved_trajectories(self):
        with np.load(RESULTS/'training.npz') as saved:
            for field, values in self.data.items():
                assert_array_equal(saved[field], values)
            self.assertEqual(saved['controls'].shape, (10, 100, 5, 2))
            self.assertEqual(len(np.unique(saved['trajectory_ids'])), 1000)
            for i, s in enumerate(saved['knot_s']):
                rows = saved['trajectory_ids'][i]
                selected = saved['plot_ids'][i]
                self.assertEqual(len(np.unique(selected)), 12)
                self.assertTrue(np.isin(selected, rows).all())
                self.assertEqual(len(np.unique(saved['controls'][i], axis=0)), 100)
                spline = CubicHermiteSpline(s, saved['knots'][i], saved['slopes'][i], axis=1)
                phases = midpoints()[support(midpoints())[:, i]]
                assert_array_equal(phases, saved['phases'][i])
                assert_allclose(spline(phases), saved['controls'][i])
                dense = np.linspace(*saved['ranges'][i], C.DEMO_DISPLAY)
                assert_allclose(xyz(dense, spline(dense)), saved['curves'][i])

    def test_normalization_and_pairs(self):
        mean, scale = normalization(self.data['controls'])
        self.assertEqual(normalization(np.ones((10, 2)))[1][0], 1)
        for i, controls in enumerate(self.data['controls']):
            inputs, velocity = pairs(self.data, i, mean, scale)
            self.assertEqual(inputs.shape, (500, 5))
            self.assertEqual(velocity.shape, (500, 2))
            # Recover X1 from Xt and the FM target for every ordered row.
            x1 = inputs[:, :2]+(1-inputs[:, -1:])*velocity
            assert_allclose(x1*scale+mean, controls.reshape(-1, 2), atol=1e-14)
            mu, var = predict(fit(inputs, velocity), inputs[:5])
            self.assertEqual(mu.shape, (5, 2))
            self.assertEqual(var.shape, (5,))
            self.assertTrue(np.isfinite(mu).all() and (var >= 0).all())

    def test_kernel(self):
        x = np.random.default_rng(42).normal(size=(12, 5))
        assert_allclose(kernel(x, x), kernel(x, x).T)
        assert_allclose(np.diag(kernel(x, x)), C.SIGNAL)
        expected = C.SIGNAL*np.exp(-.5*cdist(x/C.ARD, x/C.ARD, 'sqeuclidean'))
        with patch.object(C, 'STATIONARY', True):
            assert_allclose(kernel(x, x), expected)
        with patch.object(C, 'STRENGTH', 0.):
            assert_allclose(kernel(x, x), expected)


class FusionTests(unittest.TestCase):
    def test_quarters_and_wrap(self):
        mask = support([0., .25, .50, .75, 1.])
        assert_array_equal(mask[:4].sum(axis=1), [3, 2, 3, 2])
        assert_array_equal(mask[0], mask[-1])
        assert_array_equal(support(midpoints()), np.repeat(mask[:4], 5, axis=0))
        assert_array_equal(np.flatnonzero(support(.35)), [3, 4])
        assert_allclose(midpoints()[:5], [.025, .075, .125, .175, .225])

    def test_inactive_nan_equal_variance_and_no_gain(self):
        s = midpoints()
        mask = support(s)
        means = np.where(mask[..., None], np.ones((C.M, 10, 2)), np.nan)
        for value in (.1, 1., 2., 0.):
            var = np.where(mask, value, np.nan)
            velocity, weights = combine(means, var, mask, s)
            assert_allclose(weights, mask/mask.sum(axis=1, keepdims=True))
            assert_allclose(velocity, 1)
        with self.assertRaisesRegex(ValueError, 'phase'):
            combine(means, var, np.zeros_like(mask), s)

    def test_de_precisions(self):
        s = np.array([.35])
        mask = support(s)
        # Equal gain via equal prior/posterior ratios, precision ratio 3:1.
        var = np.full((1, 10), np.nan)
        var[mask] = [1/6, 1/2]
        means = np.full((1, 10, 2), np.nan)
        means[mask] = np.eye(2)
        velocity, weights = combine(means, var, mask, s, prior=np.where(mask, 2*var, 1))
        assert_allclose(weights[mask], [.75, .25])
        assert_array_equal(weights[~mask], 0.)
        assert_allclose(velocity, [[.75, .25]])

    def test_local_query_invariance(self):
        x = np.random.default_rng(0).normal(size=(C.M, 2))
        models = list(range(10))

        def mock_gp(i, query):
            self.assertEqual(query.shape, (5, 5))
            return np.full((len(query), 2), i), np.full(len(query), .1)

        with patch('flow.predict', mock_gp):
            original = fuse(models, x, .5)[0]
            models[0] = 100
            changed = fuse(models, x, .5)[0]
        assert_array_equal(original[~support(midpoints())[:, 0]], changed[~support(midpoints())[:, 0]])
        self.assertFalse(np.array_equal(original, changed))

    def test_rk4_queries_each_substage(self):
        # A constant correction in metres gives a known linear FM solution.
        x = np.zeros((C.M, 2))
        mean, scale = np.array([3., 4.]), np.array([2., 5.])
        mask = support(midpoints())
        weights = mask/mask.sum(axis=1, keepdims=True)

        def field(models, state, t):
            return x, weights, weights, mask, np.zeros((*mask.shape, 2))

        def correction(evaluate, r0, controls, nominal, t):
            assert_allclose(nominal, 0)
            return nominal + 1., dict(time=t)

        with patch.object(C, 'STEPS', 2), patch('main.fuse', side_effect=field) as query, \
                patch('main.correct', side_effect=correction) as guide:
            run = integrate([], x, mean, scale, True)
            self.assertEqual(guide.call_count, 8)
            self.assertEqual(query.call_count, 8+3)
            assert_allclose(run['solver_time'], [0,.25,.25,.5,.5,.75,.75,1])
            for call in query.call_args_list:
                _, state, t = call.args
                assert_allclose(state, x+t/scale)
            assert_allclose(run['final_controls'], x+mean+1.)

    def test_paired_histories(self):
        import json
        for report in json.loads((RESULTS/'metrics.json').read_text())['runs']:
            seed = report['seed']
            with np.load(RESULTS/f'seed_{seed}.npz') as saved:
                source = np.random.default_rng(seed).standard_normal((C.M, 2))
                assert_array_equal(source, saved['source'])
                for method in ('unguided_', 'guided_'):
                    assert_array_equal(saved[method+'states'][0], source)
                    w = saved[method+'weights']
                    mask = saved[method+'mask']
                    assert_array_equal(mask, support(midpoints()))
                    self.assertEqual(w.shape, (101, 20, 10))
                    self.assertTrue(np.isfinite(w).all() and (w >= 0).all())
                    assert_allclose(w.sum(axis=2), 1., atol=1e-10, rtol=0)
                    assert_array_equal(w[:, ~mask], 0.)
                    for field in ('variances', 'means'):
                        values = saved[method+field]
                        self.assertTrue(np.isnan(values[:, ~mask]).all())
                        self.assertTrue(np.isfinite(values[:, mask]).all())
                    assert_allclose(saved[method+'avg_weights'], np.trapezoid(w, saved[method+'times'], axis=0))
                residual = saved['guided_solver_residual']
                self.assertEqual(len(residual), 400)
                self.assertEqual(report['guided']['unresolved'], (residual > C.TOL).sum())


class CourseTests(unittest.TestCase):
    def test_spline_basis_and_endpoints(self):
        s = stations(C.GUIDANCE)
        B, fixed = basis(s)
        for seed in C.SEEDS:
            controls = np.random.default_rng(seed).normal(size=(C.M, 2))
            spline = lap_spline(controls)
            assert_allclose(B @ controls+fixed, spline(s), atol=1e-13)
            assert_allclose(spline([0, 1], 1), 0, atol=1e-12)
            assert_allclose(xyz(np.array([0., 1.]), spline([0, 1])),
                            [[10.4,0,3.2], [9.6,0,2.9]], atol=1e-12)
            self.assertLess(max(join_errors(spline)), 1e-10)

    def test_gate_bypass_and_reverse(self):
        s = stations(C.VALIDATION)
        path = xyz(s, np.zeros((len(s), 2)))
        self.assertTrue(all(g['forward'] and g['inside'] for g in gate_checks(s, path)))
        gate = C.GATES[1][0]
        i = np.searchsorted(s, gate)
        path[i] = xyz(gate, [1.3, 0.])
        self.assertEqual(solid_checks(path[i:i+1])['penetration_samples'], 0)
        self.assertFalse(gate_checks(s, path)[1]['inside'])
        path[[i-1, i+1]] = path[[i+1, i-1]]
        self.assertFalse(gate_checks(s, path)[1]['forward'])

    def test_hidden_collision(self):
        centers, rotation, _ = solids()
        step = rotation[0, :, 2]
        sparse = centers[0] + np.array([-step, step])
        self.assertGreater(solid_checks(sparse)['min_h'], 0.)
        self.assertLess(solid_checks(np.linspace(*sparse, 101))['min_h'], 0.)

    def test_all_constraint_gradients(self):
        evaluate = constraints()
        x = np.random.default_rng(2).normal(size=(C.M, 2))
        h, J = evaluate(x)
        self.assertEqual(len(h), len(stations(C.GUIDANCE))*(len(solids()[0])+4)+12)
        for col, e in enumerate(np.eye(x.size)):
            step = 1e-6*e.reshape(x.shape)
            numeric = (evaluate(x+step)[0]-evaluate(x-step)[0])/2e-6
            assert_allclose(J[:, col], numeric, rtol=1e-5, atol=1e-7)

    def test_projection_and_failure_flags(self):
        J = np.array([[1.,0.], [1.,1.], [0.,1.]])
        delta, status, residual = project(J, np.array([2.,3.,0.]))
        assert_allclose(delta, [2.,1.])
        self.assertLess(residual.max(), C.TOL)
        self.assertEqual(status, 'qp')
        _, status, residual = project(np.array([[1.],[-1.]]), np.ones(2))
        self.assertEqual(status, 'fallback')
        self.assertGreater(residual.max(), C.TOL)
        zeros = np.zeros((1, 2))
        _, log = correct(lambda x: (-np.ones(1), zeros), np.zeros(1), zeros, zeros, 1.)
        self.assertEqual(log['unusable'], 1)
        self.assertGreater(log['residual'], C.TOL)

    def test_envelope_and_seed2_conflict(self):
        r0 = np.array([1., 0.])
        assert_array_equal(envelope(r0, 1.), np.zeros((2, 2)))
        assert_allclose(envelope(r0, 0.), [r0, -2*r0])
        with np.load(RESULTS/'training.npz') as data:
            x = np.random.default_rng(2).standard_normal((C.M, 2))
            conflict = initial_conflict(x*data['scale']+data['mean'])
            self.assertGreater(conflict['minimum_slack'], C.TOL)


if __name__ == '__main__':
    unittest.main()
