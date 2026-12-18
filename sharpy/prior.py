"""
Bilby-style priors for sharpy.

The priors are defined in a dictionary, as in bilby:

    priors = PriorDict({
        "chirp_mass" : UniformInComponentsChirpMass(25., 100.),
        "mass_ratio" : UniformInComponentsMassRatio(0.125, 1.),
        "ra"         : Uniform(0., 2*np.pi, boundary="periodic"),
        "tc"         : DeltaFunction(0.),          # fixed
        "mass_1"     : Constraint(5., 100.),       # constraint on a derived parameter
        ...
    })

and `PriorDict` turns them into what `run_sharpy` needs:

    priors.prior_bounds, priors.boundary_conditions, priors.log_prior,
    priors.wrap_log_likelihood(log_likelihood)

Why priors are applied through the unit cube
--------------------------------------------
sharpy draws its initial particles uniformly in the unit cube, and its evidence and
posterior reconstruction assume that this uniform distribution *is* the prior. A non-uniform
prior therefore cannot be passed as a log-density through run_sharpy's `prior` argument.
Each prior here instead provides `rescale(u)`, the inverse CDF that maps u ~ U(0, 1) to the
parameter (the same thing bilby's `rescale` does for nested samplers). The sampler explores
the unit cube and the likelihood is evaluated at rescale(u).

Constraints (e.g. bilby's Constraint on mass_1, mass_2) are applied by setting the
log-likelihood to -inf outside the allowed region. The prior seen by sharpy is then not
renormalised: logZ_sharpy = logZ_bilby + log(f), with f the prior fraction that satisfies
the constraints. Use `PriorDict.log_constraint_fraction` to correct logZ.

Densities implemented (same as bilby):
    Uniform, LogUniform, PowerLaw, Sine, Cosine, DeltaFunction, Constraint,
    UniformInComponentsChirpMass   p(mc) ∝ mc
    UniformInComponentsMassRatio   p(q)  ∝ (1+q)^(2/5) q^(-6/5)
    AlignedSpin                    chi = a cos(tilt), a ~ U(0, a_max), cos(tilt) ~ U(-1, 1)
    UniformComovingVolume          p(dL) ∝ dVc/ddL                 (Planck15, bilby default)
    UniformSourceFrame             p(dL) ∝ dVc/ddL / (1 + z)        (Planck15, bilby default)

`aligned_spin_bbh_priors()` returns bilby's aligned_spins_bbh.prior (the BBHPriorDict
file for aligned spins, which is what IMRPhenomD in sharpy can use).
"""

import numpy as np
import jax
import jax.numpy as jnp
from scipy.special import hyp2f1


# --------------------------------------------------------------------------------------
# One-dimensional priors
# --------------------------------------------------------------------------------------

class Prior:
    """Base class. `rescale` maps u in [0, 1] to the parameter; `ln_prob` is the normalised
    log-density. boundary: None/'reflective' (0 in sharpy) or 'periodic' (1 in sharpy)."""

    sampled = True

    def __init__(self, minimum, maximum, boundary=None):
        self.minimum  = float(minimum)
        self.maximum  = float(maximum)
        self.boundary = boundary

    def rescale(self, u):
        raise NotImplementedError

    def ln_prob(self, x):
        raise NotImplementedError

    def _in_bounds(self, x):
        return (x >= self.minimum) & (x <= self.maximum)

    def __repr__(self):
        return f"{type(self).__name__}(minimum={self.minimum}, maximum={self.maximum}, boundary={self.boundary!r})"


class Uniform(Prior):
    def rescale(self, u):
        return self.minimum + u * (self.maximum - self.minimum)

    def ln_prob(self, x):
        return jnp.where(self._in_bounds(x), -jnp.log(self.maximum - self.minimum), -jnp.inf)


class PowerLaw(Prior):
    """p(x) ∝ x^alpha on [minimum, maximum]."""

    def __init__(self, alpha, minimum, maximum, boundary=None):
        super().__init__(minimum, maximum, boundary)
        self.alpha = float(alpha)

    def rescale(self, u):
        if self.alpha == -1:
            return self.minimum * (self.maximum / self.minimum) ** u
        a1 = self.alpha + 1
        return (self.minimum**a1 + u * (self.maximum**a1 - self.minimum**a1)) ** (1 / a1)

    def ln_prob(self, x):
        if self.alpha == -1:
            norm = np.log(np.log(self.maximum / self.minimum))
        else:
            a1   = self.alpha + 1
            norm = np.log((self.maximum**a1 - self.minimum**a1) / a1)
        return jnp.where(self._in_bounds(x), self.alpha * jnp.log(x) - norm, -jnp.inf)

    def __repr__(self):
        return f"{type(self).__name__}(alpha={self.alpha}, minimum={self.minimum}, maximum={self.maximum}, boundary={self.boundary!r})"


class LogUniform(PowerLaw):
    def __init__(self, minimum, maximum, boundary=None):
        super().__init__(-1., minimum, maximum, boundary)


class UniformInComponentsChirpMass(PowerLaw):
    """bilby.gw.prior.UniformInComponentsChirpMass: p(mc) ∝ mc."""

    def __init__(self, minimum, maximum, boundary=None):
        super().__init__(1., minimum, maximum, boundary)

    def __repr__(self):
        return Prior.__repr__(self)


class Sine(Prior):
    """p(x) ∝ sin(x), default on [0, pi] (theta_jn, tilts)."""

    def __init__(self, minimum=0., maximum=np.pi, boundary=None):
        super().__init__(minimum, maximum, boundary)

    def rescale(self, u):
        cmin, cmax = np.cos(self.minimum), np.cos(self.maximum)
        return jnp.arccos(cmin - u * (cmin - cmax))

    def ln_prob(self, x):
        norm = np.cos(self.minimum) - np.cos(self.maximum)
        return jnp.where(self._in_bounds(x), jnp.log(jnp.sin(x)) - np.log(norm), -jnp.inf)


class Cosine(Prior):
    """p(x) ∝ cos(x), default on [-pi/2, pi/2] (declination)."""

    def __init__(self, minimum=-np.pi / 2, maximum=np.pi / 2, boundary=None):
        super().__init__(minimum, maximum, boundary)

    def rescale(self, u):
        smin, smax = np.sin(self.minimum), np.sin(self.maximum)
        return jnp.arcsin(smin + u * (smax - smin))

    def ln_prob(self, x):
        norm = np.sin(self.maximum) - np.sin(self.minimum)
        return jnp.where(self._in_bounds(x), jnp.log(jnp.cos(x)) - np.log(norm), -jnp.inf)


class DeltaFunction(Prior):
    """Parameter fixed at `peak`; it is not sampled."""

    sampled = False

    def __init__(self, peak):
        super().__init__(peak, peak, None)
        self.peak = float(peak)

    def rescale(self, u):
        return jnp.full(jnp.shape(u), self.peak)

    def ln_prob(self, x):
        return jnp.where(x == self.peak, 0., -jnp.inf)

    def __repr__(self):
        return f"DeltaFunction(peak={self.peak})"


class Constraint(Prior):
    """Keeps only points with minimum <= value <= maximum. The key must be a parameter
    returned by the PriorDict's conversion function (e.g. mass_1, mass_2)."""

    sampled = False

    def rescale(self, u):
        raise TypeError("A Constraint is not sampled.")

    def ln_prob(self, x):
        return jnp.where(self._in_bounds(x), 0., -jnp.inf)

    def __repr__(self):
        return f"Constraint(minimum={self.minimum}, maximum={self.maximum})"


class Interped(Prior):
    """Prior given by a tabulated CDF on a grid; rescale interpolates the inverse CDF."""

    def __init__(self, x_grid, cdf_grid, pdf_grid, boundary=None):
        x_grid, cdf_grid, pdf_grid = map(np.asarray, (x_grid, cdf_grid, pdf_grid))
        super().__init__(x_grid[0], x_grid[-1], boundary)
        cdf_grid      = (cdf_grid - cdf_grid[0]) / (cdf_grid[-1] - cdf_grid[0])
        norm          = np.trapezoid(pdf_grid, x_grid)
        self._x       = jnp.asarray(x_grid)
        self._cdf     = jnp.asarray(cdf_grid)
        self._ln_pdf  = jnp.asarray(np.log(pdf_grid / norm))

    def rescale(self, u):
        return jnp.interp(u, self._cdf, self._x)

    def ln_prob(self, x):
        return jnp.where(self._in_bounds(x), jnp.interp(x, self._x, self._ln_pdf), -jnp.inf)


class UniformInComponentsMassRatio(Interped):
    """bilby.gw.prior.UniformInComponentsMassRatio: p(q) ∝ (1+q)^(2/5) q^(-6/5).
    The CDF is the exact one, ∫ p dq = -5 q^(-1/5) 2F1(-2/5, -1/5; 4/5; -q), tabulated."""

    def __init__(self, minimum, maximum, boundary=None, n_grid=10_000):
        q   = np.linspace(minimum, maximum, n_grid)
        cdf = -5. * q**(-1 / 5) * hyp2f1(-2 / 5, -1 / 5, 4 / 5, -q)
        pdf = (1. + q)**(2 / 5) / q**(6 / 5)
        super().__init__(q, cdf, pdf, boundary)


class AlignedSpin(Interped):
    """bilby.gw.prior.AlignedSpin with a_prior = Uniform(0, a_max) and z_prior = Uniform(-1, 1):
    chi = a * cos(tilt), so p(chi) = ln(a_max / |chi|) / (2 a_max) on [-a_max, a_max].
    bilby's aligned_spins_bbh.prior uses a_max = 0.99."""

    def __init__(self, a_max=0.99, boundary=None, n_grid=20_001):
        self.a_max = float(a_max)
        chi = np.linspace(-a_max, a_max, n_grid)
        ac  = np.abs(chi)
        with np.errstate(divide="ignore", invalid="ignore"):
            cdf = 0.5 + np.sign(chi) * np.where(ac > 0, ac / (2 * a_max) * (1 + np.log(a_max / ac)), 0.)
            pdf = np.log(a_max / ac) / (2 * a_max)
        # the density diverges (integrably) at chi = 0: put the bin average there for ln_prob
        mid = n_grid // 2
        h   = chi[1] - chi[0]
        pdf[mid] = (1 + np.log(a_max / (h / 2))) / (2 * a_max)
        pdf = np.maximum(pdf, 1e-300)
        super().__init__(chi, cdf, pdf, boundary)

    def ln_prob(self, x):
        val = jnp.log(jnp.log(self.a_max / jnp.abs(x)) / (2 * self.a_max))
        return jnp.where((jnp.abs(x) <= self.a_max) & (x != 0), val, -jnp.inf)

    def __repr__(self):
        return f"AlignedSpin(a_max={self.a_max}, boundary={self.boundary!r})"


class _CosmologicalDistance(Interped):
    """Luminosity-distance prior from a redshift density p(z), tabulated with astropy."""

    def __init__(self, minimum, maximum, cosmology=None, boundary=None, n_grid=5_000):
        from astropy import units as u
        from astropy.cosmology import z_at_value
        if cosmology is None:
            from astropy.cosmology import Planck15 as cosmology   # bilby's default cosmology
        self.cosmology = cosmology
        z_min = z_at_value(cosmology.luminosity_distance, minimum * u.Mpc).value
        z_max = z_at_value(cosmology.luminosity_distance, maximum * u.Mpc).value
        z     = np.linspace(z_min, z_max, n_grid)
        dL    = cosmology.luminosity_distance(z).to_value(u.Mpc)
        dL[0], dL[-1] = minimum, maximum
        p_z   = self._redshift_density(z)
        cdf   = np.concatenate([[0.], np.cumsum(0.5 * (p_z[1:] + p_z[:-1]) * np.diff(z))])
        p_dL  = p_z / np.gradient(dL, z)                                # p(dL) = p(z) dz/ddL
        super().__init__(dL, cdf, p_dL, boundary)
        self.minimum, self.maximum = float(minimum), float(maximum)

    def _redshift_density(self, z):
        raise NotImplementedError

    def __repr__(self):
        return f"{type(self).__name__}(minimum={self.minimum}, maximum={self.maximum}, cosmology={self.cosmology.name})"


class UniformComovingVolume(_CosmologicalDistance):
    """bilby.gw.prior.UniformComovingVolume on the luminosity distance: p(z) ∝ dVc/dz."""

    def _redshift_density(self, z):
        return self.cosmology.differential_comoving_volume(z).value


class UniformSourceFrame(_CosmologicalDistance):
    """bilby.gw.prior.UniformSourceFrame on the luminosity distance: p(z) ∝ dVc/dz / (1+z)."""

    def _redshift_density(self, z):
        return self.cosmology.differential_comoving_volume(z).value / (1 + z)


# --------------------------------------------------------------------------------------
# Conversions between parameter dictionaries and sharpy's parameter vector
# --------------------------------------------------------------------------------------

# Order of sharpy's GW parameter vector (see sharpy/GW_likelihood.py)
#   ra, dec, log(dL/Mpc), theta_jn, phase, psi, chirp_mass, mass_ratio, tc, chi_1, chi_2
# tc is the coalescence time in seconds relative to the detectors' trigger time.
SHARPY_GW_PARAMETERS = ["ra", "dec", "luminosity_distance", "theta_jn", "phase", "psi",
                        "chirp_mass", "mass_ratio", "tc", "chi_1", "chi_2"]


def sharpy_gw_vector(p):
    """Dictionary of physical parameters (bilby names) -> sharpy's GW parameter vector."""
    values = [jnp.log(p[k]) if k == "luminosity_distance" else p[k] for k in SHARPY_GW_PARAMETERS]
    return jnp.stack(jnp.broadcast_arrays(*values), axis=-1)


def bbh_conversion(p):
    """Add derived mass parameters (as bilby's BBHPriorDict conversion does), so that
    Constraint priors on them can be checked."""
    p = dict(p)
    if "chirp_mass" in p and "mass_ratio" in p:
        mc, q = p["chirp_mass"], p["mass_ratio"]
        p["mass_1"]                = mc * (1 + q)**(1 / 5) * q**(-3 / 5)
        p["mass_2"]                = q * p["mass_1"]
        p["total_mass"]            = p["mass_1"] + p["mass_2"]
        p["symmetric_mass_ratio"]  = q / (1 + q)**2
    return p


# --------------------------------------------------------------------------------------
# Prior dictionary
# --------------------------------------------------------------------------------------

class PriorDict(dict):
    """Dictionary name -> Prior, with the pieces run_sharpy needs.

    Every parameter of `to_vector` must have a prior (use DeltaFunction to fix one).
    The sampled parameters are the non-fixed, non-constraint ones, in insertion order.
    """

    def __init__(self, priors, conversion_function=bbh_conversion, to_vector=sharpy_gw_vector):
        super().__init__(priors)
        self.conversion_function = conversion_function
        self.to_vector           = to_vector

    # parameter groups ------------------------------------------------------------------
    @property
    def sampled_keys(self):
        return [k for k, p in self.items() if p.sampled]

    @property
    def fixed_keys(self):
        return [k for k, p in self.items() if isinstance(p, DeltaFunction)]

    @property
    def constraint_keys(self):
        return [k for k, p in self.items() if isinstance(p, Constraint)]

    # inputs for run_sharpy -------------------------------------------------------------
    @property
    def prior_bounds(self):
        """The sampler works in the unit cube."""
        return jnp.array([[0., 1.]] * len(self.sampled_keys))

    @property
    def boundary_conditions(self):
        """1: periodic, 0: reflective (sharpy convention)."""
        return jnp.array([1 if self[k].boundary == "periodic" else 0 for k in self.sampled_keys])

    @staticmethod
    def log_prior(u):
        """Flat in the unit cube: the priors enter through `rescale`."""
        return 0.

    def wrap_log_likelihood(self, log_likelihood):
        """log_likelihood(sharpy parameter vector) -> log_likelihood(u in the unit cube)."""
        def log_likelihood_unit(u):
            params = self.unit_to_dict(u)
            logl   = log_likelihood(self.to_vector(params))
            if self.constraint_keys:
                logl = jnp.where(self.in_constraints(params), logl, -jnp.inf)
            return logl
        return log_likelihood_unit

    # transformations -------------------------------------------------------------------
    def unit_to_dict(self, u):
        """u (..., n_sampled) -> dict of all non-constraint parameters."""
        u      = jnp.asarray(u)
        params = {}
        i      = 0
        for k, p in self.items():
            if isinstance(p, Constraint):
                continue
            if p.sampled:
                params[k] = p.rescale(u[..., i])
                i += 1
            else:
                params[k] = p.rescale(jnp.zeros(u.shape[:-1]))
        return params

    def unit_to_sampled(self, u):
        """u (..., n_sampled) -> sampled parameters (..., n_sampled), e.g. for corner plots."""
        params = self.unit_to_dict(u)
        return jnp.stack([params[k] for k in self.sampled_keys], axis=-1)

    def in_constraints(self, params):
        if not self.constraint_keys:
            return True
        converted = self.conversion_function(params)
        ok = True
        for k in self.constraint_keys:
            ok = ok & self[k]._in_bounds(converted[k])
        return ok

    # utilities -------------------------------------------------------------------------
    def sample(self, key, n):
        """n prior draws (dict of arrays), with constraints applied by rejection."""
        out, n_have = [], 0
        while n_have < n:
            key, sub = jax.random.split(key)
            params   = self.unit_to_dict(jax.random.uniform(sub, (2 * n, len(self.sampled_keys))))
            keep     = jnp.broadcast_to(self.in_constraints(params), (2 * n,))
            out.append({k: v[keep] for k, v in params.items()})
            n_have  += int(keep.sum())
        return {k: jnp.concatenate([o[k] for o in out])[:n] for k in out[0]}

    def log_constraint_fraction(self, key=jax.random.PRNGKey(0), n=1_000_000):
        """log of the prior fraction that satisfies the constraints (Monte Carlo).
        bilby-normalised evidence: logZ_bilby = logZ_sharpy - log_constraint_fraction."""
        if not self.constraint_keys:
            return 0.
        params = self.unit_to_dict(jax.random.uniform(key, (n, len(self.sampled_keys))))
        return float(jnp.log(jnp.mean(self.in_constraints(params))))

    def __repr__(self):
        lines = [f"  {k!r}: {p!r}," for k, p in self.items()]
        return "PriorDict({\n" + "\n".join(lines) + "\n})"


# --------------------------------------------------------------------------------------
# bilby defaults
# --------------------------------------------------------------------------------------

def aligned_spin_bbh_priors():
    """bilby's aligned_spins_bbh.prior (BBHPriorDict(aligned_spin=True)), plus a coalescence
    time prior of ±0.1 s around the trigger (bilby adds the time prior separately)."""
    return PriorDict({
        "mass_1"              : Constraint(5., 100.),
        "mass_2"              : Constraint(5., 100.),
        "mass_ratio"          : UniformInComponentsMassRatio(0.125, 1.),
        "chirp_mass"          : UniformInComponentsChirpMass(25., 100.),
        "luminosity_distance" : UniformSourceFrame(1e2, 5e3),
        "dec"                 : Cosine(),
        "ra"                  : Uniform(0., 2 * np.pi, boundary="periodic"),
        "theta_jn"            : Sine(),
        "psi"                 : Uniform(0., np.pi, boundary="periodic"),
        "phase"               : Uniform(0., 2 * np.pi, boundary="periodic"),
        "chi_1"               : AlignedSpin(a_max=0.99),
        "chi_2"               : AlignedSpin(a_max=0.99),
        "tc"                  : Uniform(-0.1, 0.1),
    })
