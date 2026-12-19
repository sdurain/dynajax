# Adding a constitutive law

In DynaJAX a constitutive law is a **strain energy density**, a JAX function $\psi(\boldsymbol\varepsilon;
p_1, \dots, p_n)$ of the strain at a material point and of its parameters. Its stress is $\partial\psi/\partial
\boldsymbol\varepsilon$ and its tangent $\partial^2\psi/\partial\boldsymbol\varepsilon^2$, both computed by JAX at
the material point; the element matrices are explicit contractions of that tangent with the shape-function gradients
(`dyna_jax/elements/solid.py`). A new law is therefore a function, and a few lines that declare it.

## What a law looks like

The laws live in `dyna_jax/elements/materials.py`:

```text
def isotropic_elastic(eps, E, nu):
    """Isotropic linear elasticity: psi = lambda / 2 tr(eps)^2 + mu eps : eps."""
    lam, mu = lame(E, nu)
    return 0.5 * lam * jnp.trace(eps) ** 2 + mu * jnp.sum(eps * eps)
```

`eps` is the symmetric $3\times3$ strain, $\operatorname{sym}\nabla\mathbf u$. The parameters are the arguments
after `eps`; their names become the keywords of `Setup.material` and the named values
`"<material>.<parameter>"` that `jax.grad` and `jax.vmap` vary.

Before touching the library, the energy can be checked on its own. The tangent of the isotropic law, computed by
`jax.hessian`, is the classical $\lambda\,\delta_{ij}\delta_{kl} + \mu(\delta_{ik}\delta_{jl} + \delta_{il}
\delta_{jk})$:

```python
import jax
import jax.numpy as jnp

import dyna_jax as dj

E, nu = 210e9, 0.3
lam, mu = dj.elements.materials.lame(E, nu)
I = jnp.eye(3)
expected = (lam * jnp.einsum("ij,kl->ijkl", I, I)
            + mu * (jnp.einsum("ik,jl->ijkl", I, I) + jnp.einsum("il,jk->ijkl", I, I)))


def density(eps):
    return dj.elements.materials.isotropic_elastic(eps, E, nu)


tangent = jax.hessian(density)(jnp.zeros((3, 3)))
# In an unconstrained 3x3 eps the Hessian lacks the minor symmetry: symmetrize it.
sym = 0.5 * (tangent + tangent.transpose(0, 1, 3, 2))
assert jnp.allclose(sym, expected, rtol=1e-12, atol=1e-3)    # exact: 0 measured
```

A new law is written the same way and checked the same way: its stress against a closed form, its tangent against
`jax.hessian`, its energy zero and stationary at zero strain (for an elastic law).

## Declaring it

1. **The density**, in `dyna_jax/elements/materials.py`, with a docstring that writes the energy, the meaning and
   the units of each parameter, and the admissible range.
2. **Its name**, in `_LAWS` of `dyna_jax/model/setup.py` (`law -> density`): `Setup.material(name, law="<it>",
   **parameters)` then accepts it, checks the keywords against the signature, and turns each parameter into a named
   value.
3. **Its refusals**, if some values are not admissible (a negative modulus, a Poisson's ratio at or above 0.5, a
   compliance that is not positive definite): a function in `_REFUSALS` of `materials.py`, called by `Setup.material`,
   by the build and on the values given to a structure.
4. **Its modulus** in `_MODULI` (the parameters whose mean scales the contact penalty, or a function of the
   parameters): every law has one.
5. **Linear laws only**: if the energy is quadratic in `eps` at fixed parameters, put it in `_LINEAR` (its internal
   force is then $K_e u_e$ from cell matrices computed once per analysis, much faster in transients), and in
   `_SCALES` if the energy is proportional to one parameter (the cells of a `jax.vmap` over that parameter then share
   one $K_e$). Both lists are explicit on purpose: a nonlinear law put there would compute wrong forces.
6. **No internal state**: a law is a function of the strain and of its parameters alone, and the element kernels
   pass it nothing else.

## Testing it

* At the point: stress and tangent against closed forms; `jax.grad` with respect to every parameter against finite
  differences; `jax.vmap` over a batch of strains and of parameters.
* In a model: a patch test (a uniform strain reproduced exactly by any mesh), a case with a closed form (a bar, Lamé's
  cylinder), the equality of the Hessian of the cell energy and the stiffness matrix, the round trip of the setup
  (`to_mapping`, `from_mapping`).
* Its tolerances and measured figures in the docstrings of the tests ({doc}`testing`).

## Documenting it

The law is a public name of `dyna_jax.elements.materials`: it appears in the {doc}`API reference
</api/elements>` from its docstring, gets a line in the table of laws of
{doc}`/user_guide/materials`, and its theory in {doc}`/theory/constitutive_laws`.
