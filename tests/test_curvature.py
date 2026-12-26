import importlib.util
import unittest

AVAILABLE = all(importlib.util.find_spec(m) for m in ("torch", "vggt_omega"))


@unittest.skipUnless(AVAILABLE, "requires pilot environment")
class CurvatureTests(unittest.TestCase):
    def setUp(self):
        import torch
        from omega_pilot.curvature import curvature
        rng = torch.Generator().manual_seed(44)
        self.x = torch.randn(7, 4, 5, dtype=torch.double, generator=rng)
        self.w = torch.randn(5, 4, dtype=torch.double, generator=rng)
        self.y = torch.eye(3, dtype=torch.double).repeat(7, 3, 1, 1)
        self.h, self.g = curvature(self.w, self.x, self.y)
        self.eye = torch.eye(self.w.numel(), dtype=torch.double)

    def test_exact_and_damped_inverse(self):
        import torch
        from omega_pilot.curvature import extremes, solve
        from omega_pilot.rotation import readout

        def loss(w):
            return readout(w[None], self.x[None], self.y[None])[0].mean()

        dense = torch.autograd.functional.hessian(loss, self.w).reshape_as(self.eye)
        torch.testing.assert_close(self.h(self.eye), dense)
        lo, hi = extremes(self.h, len(dense))
        eig = torch.linalg.eigvalsh(dense)
        self.assertAlmostEqual(lo, float(eig[0]))
        self.assertAlmostEqual(hi, float(eig[-1]))
        damping = 1.5 * max(1., -lo)
        rhs = self.eye[:, :4].clone()
        rhs[:, 0] = 0
        result, info = solve(self.h, rhs, damping, tol=1e-10)
        torch.testing.assert_close(result, torch.linalg.solve(dense + damping*self.eye, rhs))
        self.assertLess(info["residual"], 1.01e-10)

    def test_ggn_and_kronecker_diagonal(self):
        import torch
        from vggt_omega.utils.rotation import quat_to_mat

        def residual(w):
            r = quat_to_mat(self.x @ w)
            return (r[:, 1:] @ r[:, :1].mT - self.y) / (len(self.x)*3)**0.5

        jac = torch.autograd.functional.jacobian(residual, self.w).reshape(-1, 20)
        dense = jac.T @ jac
        torch.testing.assert_close(self.g(self.eye), dense)
        torch.testing.assert_close(self.g.diagonal().flatten(), dense.diagonal())
        a = self.x.flatten(0, 1)
        inputs = torch.linalg.eigh(a.T @ a).eigenvectors
        outputs, diag = self.g.eigenbasis(inputs)
        basis = torch.kron(inputs.contiguous(), outputs.contiguous())
        torch.testing.assert_close(diag.flatten(), (basis.T @ dense @ basis).diagonal())

    def test_astra_matches_ekfac_then_dense_inverse(self):
        import torch
        from omega_pilot.astra import astra
        from omega_pilot.benchmark import ekfac

        a = self.x.flatten(0, 1)
        inputs = torch.linalg.eigh(a.T @ a).eigenvectors
        g, q = self.eye[:7], self.eye[7:11]
        result, first, info = astra(self.g, inputs, g, q, 2., refinements=80)
        torch.testing.assert_close(first, ekfac(self.g, inputs, g, q, 2.))
        target = g @ torch.linalg.solve(self.g(self.eye) + 2*self.eye, q.T) / len(g)
        torch.testing.assert_close(result, target, atol=1e-10, rtol=1e-8)
        self.assertLess(info["residuals"][-1], info["residuals"][0])

    def test_indefinite_or_unconverged_fails(self):
        from omega_pilot.curvature import SolveError, solve
        with self.assertRaises(SolveError):
            solve(lambda v: -v, self.eye, .1)
        with self.assertRaises(SolveError):
            solve(self.g, self.eye, .1, limit=1)
