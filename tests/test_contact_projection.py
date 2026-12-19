"""The shape functions on JAX arrays (`elements.reference`), the one projection of a point on a facet
(`elements.contact.projection`), the pairing of the planar contact that goes through it, and the private hook of the
contact in `analysis.static_analysis` (`model.contact._hook`).

The references are independent of the projection: NumPy shape functions and their finite differences; the closest
point found by scipy's constrained minimization (SLSQP, from several starts) on the NumPy shape functions; the closed
forms of affine facets (the orthogonal projection, the parameter of a segment); finite differences of the
projection itself for its derivative (``custom_jvp``), within one active set.
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import minimize

import dyna_jax as dj
from box import rectangle
from dyna_jax.elements import contact as law
from dyna_jax.model import Mesh
from dyna_jax.model import contact as model_contact

pytestmark = pytest.mark.usefixtures("on_the_cpu")
TYPES = ("hex8", "hex20", "tet4", "tet10", "quad4", "quad8", "tri3", "tri6", "line2", "line3")
#: the facets of the projection and the dimension of their space
FACETS = (("line2", 2), ("line3", 2), ("tri3", 3), ("quad4", 3), ("tri6", 3), ("quad8", 3))
#: the vertices of each facet type, the first rows of its node table
VERTICES = {"line2": 2, "line3": 2, "tri3": 3, "tri6": 3, "quad4": 4, "quad8": 4}


def facet(rng, name, space, curvature):
    """The nodes [n, space] of a random facet of type ``name``: its parent nodes by a random affine map, its middle
    nodes then moved by ``curvature`` times a normal draw (a curved quadratic facet)."""
    ref = dj.elements.reference_element(name)
    jacobian = rng.normal(size=(space, ref.dim)) + 2.0 * np.eye(space, ref.dim)
    y = ref.nodes @ jacobian.T + rng.normal(size=space)
    y[VERTICES[name]:] += curvature * rng.normal(size=(ref.n_nodes - VERTICES[name], space))
    return y


def closest_by_scipy(ref, y, x):
    """The closest point of the facet to ``x`` by SLSQP on the NumPy shape functions, from four starts: (xi, f)."""
    f = lambda xi: 0.5 * np.sum((ref.shape_functions(xi)[0] @ y - x) ** 2)
    if ref.name.startswith("tri"):
        constraints = [{"type": "ineq", "fun": lambda z: np.array([z[0], z[1], 1.0 - z[0] - z[1]])}]
        bounds, starts = None, [[0.2, 0.2], [0.6, 0.2], [0.2, 0.6], [0.05, 0.05]]
    else:
        constraints, bounds = [], [(-1.0, 1.0)] * ref.dim
        starts = [np.zeros(ref.dim), np.full(ref.dim, 0.7), np.full(ref.dim, -0.7), np.r_[0.7, -0.7][:ref.dim]]
    runs = [minimize(f, np.asarray(s, dtype=float), method="SLSQP", bounds=bounds, constraints=constraints,
                     options={"ftol": 1e-16, "maxiter": 500}) for s in starts]
    best = min(runs, key=lambda r: r.fun)
    return best.x, best.fun


def projected(name):
    """``projection`` of type ``name`` mapped over facets [b, n, D] and points [b, D], compiled."""
    ref = dj.elements.reference_element(name)
    return ref, jax.jit(jax.vmap(lambda y, x: law.projection(ref, y, x)))


# ------------------------------------------------------------------------------------ shape functions
@pytest.mark.parametrize("cell_type", TYPES)
def test_the_shape_functions_take_jax_arrays(cell_type):
    """A JAX array gives JAX arrays equal to the NumPy tables (the same arithmetic); ``jax.jacfwd`` of N is dN to
    round-off; ``jit`` and ``vmap`` take them; NumPy points still give NumPy arrays (the host tables)."""
    ref = dj.elements.reference_element(cell_type)
    xi = np.random.default_rng(0).uniform(-0.3, 0.6, (5, ref.dim))
    N, dN = ref.shape_functions(jnp.asarray(xi)), ref.shape_gradients(jnp.asarray(xi))
    assert isinstance(N, jax.Array) and isinstance(dN, jax.Array) and N.dtype == jnp.float64
    assert type(ref.shape_functions(xi)) is np.ndarray and type(ref.shape_gradients(xi)) is np.ndarray
    np.testing.assert_allclose(N, ref.shape_functions(xi), rtol=0, atol=1e-15)
    np.testing.assert_allclose(dN, ref.shape_gradients(xi), rtol=0, atol=1e-15)
    one = lambda p: ref.shape_functions(p)[0]
    np.testing.assert_allclose(jax.vmap(jax.jacfwd(one))(jnp.asarray(xi)), ref.shape_gradients(xi), rtol=0,
                               atol=1e-14)
    np.testing.assert_allclose(jax.jit(jax.vmap(one))(jnp.asarray(xi)), ref.shape_functions(xi), rtol=0, atol=1e-15)
    # second derivatives: the jacobian of dN against central differences of the NumPy dN
    second = jax.jacfwd(lambda p: ref.shape_gradients(p)[0])(jnp.asarray(xi[0]))
    step = 1e-6
    for d in range(ref.dim):
        e = np.zeros(ref.dim)
        e[d] = step
        fd = (ref.shape_gradients(xi[0] + e)[0] - ref.shape_gradients(xi[0] - e)[0]) / (2 * step)
        np.testing.assert_allclose(second[..., d], fd, rtol=0, atol=1e-8)


# --------------------------------------------------------------------------------- the projection
@pytest.mark.parametrize("name, space", FACETS)
def test_the_projection_is_the_closest_point_of_the_facet(name, space):
    """On 40 random facets (the quadratic ones curved by 10 % of their size) and points inside, beyond an edge or a
    vertex, within half the facet size: the distance at xi equals the smallest one found by SLSQP from four starts
    to 1e-12 of the squared size (never above it by more), xi equals its point to 1e-6 (SLSQP's own accuracy), xi
    lies in the parent domain, and inside the facet the gradient of the distance vanishes to 1e-12."""
    rng = np.random.default_rng(1)
    ref, projection = projected(name)
    ys, xs = [], []
    for _ in range(40):
        y = facet(rng, name, space, 0.1)
        size = np.ptp(y, axis=0).max()
        parent = rng.uniform(-1.4, 1.4, ref.dim) if not name.startswith("tri") else rng.uniform(-0.3, 1.0, ref.dim)
        on = ref.shape_functions(np.clip(parent, -1.0, 1.0))[0] @ y
        ys.append(y)
        xs.append(on + 0.5 * size * rng.uniform(-1.0, 1.0, space) / np.sqrt(space))
    xi, outside = (np.asarray(a) for a in projection(jnp.asarray(np.array(ys)), jnp.asarray(np.array(xs))))
    domain = law._domain(ref)
    for y, x, z, out in zip(ys, xs, xi, outside):
        size = np.ptp(y, axis=0).max()
        f = 0.5 * np.sum((ref.shape_functions(z)[0] @ y - x) ** 2)
        z_ref, f_ref = closest_by_scipy(ref, y, x)
        assert f <= f_ref + 1e-12 * size ** 2
        np.testing.assert_allclose(z, z_ref, rtol=0, atol=1e-6)
        assert np.all(domain.A @ z <= domain.b + 1e-15)
        if not out:                          # the gradient vanishes inside; on the boundary, within the tolerance
            args = (jnp.asarray(y), jnp.asarray(x), jnp.asarray(z))
            g = np.asarray(law._gradient(ref, *args))
            if np.all(domain.A @ z < domain.b - 1e-12):
                np.testing.assert_allclose(g, 0.0, atol=1e-12 * size ** 2)
            else:
                hessian = np.asarray(jax.jacfwd(law._gradient, argnums=3)(ref, *args))
                assert np.abs(np.linalg.solve(hessian, g)).max() <= law.XI_TOLERANCE
    assert 5 <= outside.sum() <= 35                                            # both kinds were tried


def test_affine_facets_are_exact():
    """A line2 and a tri3, a quad4 on a parallelogram: the parameter of the orthogonal projection, inside, to
    1e-14; beyond an end of the segment, the end, exactly; beyond the hypotenuse of a right isosceles tri3 (its
    parent map a rotation and a scale: the closest point is the nearest point of the parent triangle), that
    point; beyond a vertex, the vertex exactly."""
    line = dj.elements.reference_element("line2")
    a, b = np.array([0.3, -0.2]), np.array([1.7, 0.5])
    for t, offset in ((0.37, 0.2), (-0.81, -0.05), (0.0, 1.0)):
        x = a + (t + 1) / 2 * (b - a) + offset * np.array([-(b - a)[1], (b - a)[0]])
        xi, out = law.projection(line, np.stack([a, b]), x)
        np.testing.assert_allclose(xi, [t], rtol=0, atol=1e-14)
        assert not out
    for beyond, end in ((1.3, 1.0), (-2.0, -1.0)):
        xi, out = law.projection(line, np.stack([a, b]), a + (beyond + 1) / 2 * (b - a))
        assert float(xi[0]) == end and bool(out)

    rotation = np.array([[0.6, -0.8, 0.0], [0.8, 0.6, 0.0], [0.0, 0.0, 1.0]])
    tri = dj.elements.reference_element("tri3")
    y = 2.5 * np.c_[tri.nodes, np.zeros(3)] @ rotation.T + np.array([1.0, 2.0, 3.0])
    point = lambda p, h: 2.5 * np.r_[p, h] @ rotation.T + np.array([1.0, 2.0, 3.0])
    xi, out = law.projection(tri, y, point([0.2, 0.3], 0.7))
    np.testing.assert_allclose(xi, [0.2, 0.3], rtol=0, atol=1e-14)
    assert not out
    xi, out = law.projection(tri, y, point([0.8, 0.6], -0.4))                  # beyond the hypotenuse
    np.testing.assert_allclose(xi, [0.6, 0.4], rtol=0, atol=1e-14)
    assert bool(out)
    xi, out = law.projection(tri, y, point([1.5, -0.3], 0.1))                  # beyond the vertex (1, 0)
    np.testing.assert_array_equal(xi, [1.0, 0.0])
    assert bool(out)

    quad = dj.elements.reference_element("quad4")
    corners = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.5, 1.0, 0.0], [0.5, 1.0, 0.0]])    # a parallelogram
    xi, out = law.projection(quad, corners, np.array([1.25, 0.5, -0.3]))
    np.testing.assert_allclose(xi, [0.0, 0.0], rtol=0, atol=1e-14)
    assert not out
    xi, out = law.projection(quad, corners, np.array([4.0, 3.0, 0.2]))           # beyond the corner (2.5, 1)
    np.testing.assert_array_equal(xi, [1.0, 1.0])
    assert bool(out)


@pytest.mark.parametrize("name, space", FACETS)
def test_a_point_on_a_node_of_the_facet_is_put_on_it(name, space):
    """A point on a node of a (curved) facet, its vertices and its middle nodes, or off it along the normal by 1e-3
    of its size at a vertex: xi is that node exactly, and the shape functions there are exactly 1 at the node and 0
    elsewhere (the exact zero gaps of coincident nodes); 1e-6 away in the parent domain, xi is not moved."""
    rng = np.random.default_rng(2)
    ref = dj.elements.reference_element(name)
    y = facet(rng, name, space, 0.1)
    for a in range(ref.n_nodes):
        xi, out = law.projection(ref, y, y[a])
        np.testing.assert_array_equal(xi, ref.nodes[a])
        np.testing.assert_array_equal(ref.shape_functions(np.asarray(xi))[0], np.eye(ref.n_nodes)[a])
        assert not out
    inner = ref.nodes.mean(axis=0) + 0.5 * (ref.nodes[0] - ref.nodes.mean(axis=0))
    near = inner + 1e-6
    xi, _ = law.projection(ref, y, ref.shape_functions(near)[0] @ y)
    np.testing.assert_allclose(xi, near, rtol=0, atol=1e-12)


def test_a_start_on_a_stationary_point_that_is_no_minimum():
    """Seen from beyond its centre of curvature, the middle of a curved line3 is a stationary point where the distance
    is largest (the gradient zero at the centre of the parent domain, where Newton starts): the other starts (the
    vertices) find the closest point. The arc (-1, 0), (0, 1), (1, 0) from (0, -5): its ends, at sqrt(26) (the first);
    the parabola (xi, (1 - xi^2) / 2) from (0, -0.8), beyond its centre of curvature (0, -0.5): the closest points at
    xi = +-sqrt(0.6), at the distance sqrt(1.6) (the middle at 1.3, the ends at sqrt(1.64))."""
    line = dj.elements.reference_element("line3")
    xi, out = law.projection(line, np.array([[-1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]), np.array([0.0, -5.0]))
    assert float(xi[0]) == -1.0 and bool(out)
    y = np.array([[-1.0, 0.0], [1.0, 0.0], [0.0, 0.5]])
    x = np.array([0.0, -0.8])
    xi, out = law.projection(line, y, x)
    np.testing.assert_allclose(np.abs(xi), [np.sqrt(0.6)], rtol=1e-14)
    np.testing.assert_allclose(np.linalg.norm(line.shape_functions(np.asarray(xi))[0] @ y - x), np.sqrt(1.6),
                               rtol=1e-14)
    assert not out


def test_outside_is_beyond_the_tolerance():
    """On a segment, a point whose unconstrained parameter is 1 + 2e-8 is outside, 1 + 5e-9 inside (the tolerance
    `XI_TOLERANCE` = 1e-8 of the former pairing); on a quad4 and a tri3, beyond an edge and beyond a vertex."""
    line = dj.elements.reference_element("line2")
    y = np.array([[0.0, 0.0], [2.0, 0.0]])
    assert law.XI_TOLERANCE == 1e-8
    for beyond, expected in ((2e-8, True), (5e-9, False), (-5e-9, False)):
        xi, out = law.projection(line, y, np.array([2.0 + beyond, 0.3]))
        assert bool(out) is expected
        assert float(xi[0]) == min(1.0, 1.0 + beyond)
    quad = dj.elements.reference_element("quad4")
    square = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
    for x, expected in (([0.5, 0.5, 0.2], False), ([1.2, 0.5, 0.2], True), ([1.2, 1.3, 0.2], True)):
        assert bool(law.projection(quad, square, np.array(x))[1]) is expected


# ------------------------------------------------------------------------------------- derivatives
@pytest.mark.parametrize("name, space", FACETS)
def test_the_derivative_of_xi_against_finite_differences(name, space):
    """jacfwd of xi in the facet nodes and the point against central differences, inside the facet (to 1e-7),
    on an edge (2D facets: xi moves along the edge only) and beyond a vertex, against both edges that leave it (xi
    held: zero derivative); jacrev = jacfwd to 1e-12; the second derivative of xi in the point against the
    differences of jacfwd (to 1e-6)."""
    rng = np.random.default_rng(3)
    ref = dj.elements.reference_element(name)
    y = jnp.asarray(facet(rng, name, space, 0.1))
    size = float(np.ptp(np.asarray(y), axis=0).max())
    inside = ref.nodes.mean(axis=0) + 0.3 * (ref.nodes[1] - ref.nodes.mean(axis=0))
    T = ref.shape_gradients(inside)[0].T @ np.asarray(y)                      # [k, D], the tangents there
    normal = np.array([-T[0, 1], T[0, 0]]) if space == 2 else np.cross(T[0], T[1])
    cases = [("inside", ref.shape_functions(inside)[0] @ np.asarray(y) + 0.05 * size * normal / np.linalg.norm(normal))]
    if ref.dim == 2:                         # beyond the edge between the vertices 0 and 1, then beyond vertex 0
        middle = 0.5 * (ref.nodes[0] + ref.nodes[1])
        out = middle + 0.4 * (middle - ref.nodes.mean(axis=0))
        cases.append(("edge", ref.shape_functions(out)[0] @ np.asarray(y)))
    tangents = ref.shape_gradients(ref.nodes[0])[0].T @ np.asarray(y)       # [k, D] at vertex 0, into the facet
    away = -sum(t / np.linalg.norm(t) for t in tangents)                     # against every edge from the vertex
    cases.append(("vertex", np.asarray(y[0]) + 0.3 * size * away))
    xi_of = jax.jit(lambda y, x: law.projection(ref, y, x)[0])
    forward = jax.jit(jax.jacfwd(xi_of, argnums=(0, 1)))
    reverse = jax.jit(jax.jacrev(xi_of, argnums=(0, 1)))
    jac = jax.jit(jax.jacfwd(xi_of, argnums=1))
    second = jax.jit(jax.jacfwd(jac, argnums=1))
    for kind, x in cases:
        x = jnp.asarray(x)
        xi, out = law.projection(ref, y, x)
        assert bool(out) is (kind != "inside")
        dy, dx = forward(y, x)
        ry, rx = reverse(y, x)
        np.testing.assert_allclose(ry, dy, rtol=0, atol=1e-12)
        np.testing.assert_allclose(rx, dx, rtol=0, atol=1e-12)
        if kind == "vertex":
            np.testing.assert_array_equal(np.asarray(xi), ref.nodes[0])
            np.testing.assert_array_equal(dx, 0.0)
            np.testing.assert_array_equal(dy, 0.0)
            continue
        step = 1e-6 * size
        for d in range(space):
            e = jnp.zeros(space).at[d].set(step)
            fd = (xi_of(y, x + e) - xi_of(y, x - e)) / (2 * step)
            np.testing.assert_allclose(dx[:, d], fd, rtol=0, atol=1e-7)
        for a in range(ref.n_nodes):
            e = jnp.zeros_like(y).at[a, -1].set(step)
            fd = (xi_of(y + e, x) - xi_of(y - e, x)) / (2 * step)
            np.testing.assert_allclose(dy[:, a, -1], fd, rtol=0, atol=1e-7)
        if kind == "edge":                   # along the edge: the normal of the parent domain's edge is held
            held = law._domain(ref).A[np.argmax(law._domain(ref).A @ np.asarray(xi) - law._domain(ref).b)]
            np.testing.assert_allclose(held @ np.asarray(dx), 0.0, atol=1e-14)
        e = jnp.zeros(space).at[0].set(step)
        np.testing.assert_allclose(second(y, x)[..., 0], (jac(y, x + e) - jac(y, x - e)) / (2 * step), rtol=0,
                                   atol=1e-6)


@pytest.mark.slow
def test_the_projection_under_vmap_equals_the_loop():
    """vmap over points near one facet (inside it and beyond its edges) equals the loop to 1e-13 (two programs,
    both converged)."""
    rng = np.random.default_rng(4)
    ref = dj.elements.reference_element("quad8")
    y = jnp.asarray(facet(rng, "quad8", 3, 0.1))
    parents = rng.uniform(-1.3, 1.3, (6, 2))
    xs = jnp.asarray(ref.shape_functions(np.clip(parents, -1.0, 1.0)) @ np.asarray(y) + 0.1 * rng.normal(size=(6, 3)))
    mapped, flags = jax.vmap(lambda x: law.projection(ref, y, x))(xs)
    assert 0 < int(flags.sum()) < 6
    for k in range(6):
        xi, out = law.projection(ref, y, xs[k])
        np.testing.assert_allclose(mapped[k], xi, rtol=0, atol=1e-13)
        assert bool(flags[k]) is bool(out)


def test_projection_refuses_what_is_no_facet():
    with pytest.raises(ValueError, match="a facet is a line2, line3, tri3, quad4, tri6 or quad8, got hex8"):
        law.projection(dj.elements.reference_element("hex8"), np.zeros((8, 3)), np.zeros(3))
    with pytest.raises(ValueError, match=r"y is \[3, D\] and x \[D\]"):
        law.projection(dj.elements.reference_element("tri3"), np.zeros((3, 3)), np.zeros(2))


# --------------------------------------------------------------------- the pairing goes through it
def test_the_planar_pairing_takes_the_projection():
    """Two blocks, the slave finer (7 cells on 3): the parent coordinate of each pair is that of the orthogonal
    projection on its master line2 (closed form, to 1e-14); coincident blocks: every slave node is on a master
    node, xi exactly +-1, the shape functions exactly 0 or 1."""
    def blocks(n_lower, n_upper):
        lower, upper = rectangle(n_lower, 2, 1.0, 1.0, origin=(0.0, -1.0)), rectangle(n_upper, 2, 1.0, 1.0)
        n = lower.n_nodes
        cells = {t: np.concatenate([lower.cells[t], upper.cells[t] + n]) for t in lower.cells}
        sets = {**{f"lower_{k}": v for k, v in lower.node_sets.items()},
                **{f"upper_{k}": v + n for k, v in upper.node_sets.items()}}
        mesh = Mesh(np.vstack([lower.nodes, upper.nodes]), cells, sets)
        setup = dj.model.Setup(mesh)
        setup.material("polymer", E=1000.0, nu=0.3)
        setup.elements("bodies", formulation="plane_strain")
        setup.displacement("base", nodes="lower_y0", x=0.0, y=0.0)
        setup.displacement("press", nodes="upper_y1", x=0.0, y=0.0)
        setup.contact("touch", slave="upper_y0", master="lower_y1")
        return mesh, setup.build()

    mesh, structure = blocks(3, 7)
    pairs, = structure.topology.contacts
    x = mesh.nodes[pairs.slave, :2]
    a, b = mesh.nodes[pairs.master[:, 0], :2], mesh.nodes[pairs.master[:, 1], :2]
    exact = 2.0 * np.sum((x - a) * (b - a), axis=1) / np.sum((b - a) ** 2, axis=1) - 1.0
    np.testing.assert_allclose(pairs.xi[:, 0], exact, rtol=0, atol=1e-14)
    mesh, structure = blocks(4, 4)
    pairs, = structure.topology.contacts
    assert set(np.abs(pairs.xi[:, 0])) == {1.0}
    assert set(pairs.N.ravel()) == {0.0, 1.0}
    np.testing.assert_array_equal(structure.contact_state(jnp.zeros((mesh.n_nodes, 2))).gap, 0.0)


def test_the_candidates_hold_the_closest_facet():
    """The pairing projects each slave node on its candidate facets only (`model.contact._candidates`): on an arc of
    40 line3 facets (radius 1, curved between their ends) and 300 points within 0.5 of it, more than one chunk of
    the pairing, every facet whose distance to the point is within the tolerance of the smallest one over all the
    facets (`projection` on every facet, compiled) is a candidate, and `_closest` gives on it the same xi."""
    rng = np.random.default_rng(7)
    ref = dj.elements.reference_element("line3")
    angles = np.linspace(0.0, np.pi, 41)
    ends = np.c_[np.cos(angles), np.sin(angles)]
    middles = np.c_[np.cos(angles[:-1] + np.pi / 80), np.sin(angles[:-1] + np.pi / 80)]
    y = np.stack([ends[:-1], ends[1:], middles], axis=1)                                   # [40, 3, 2]
    radius, angle = 1.0 + rng.uniform(-0.5, 0.5, 300), rng.uniform(-0.3, np.pi + 0.3, 300)
    x = np.c_[radius * np.cos(angle), radius * np.sin(angle)]
    tolerance = 1e-9
    xi_all, _ = jax.jit(jax.vmap(jax.vmap(lambda f, p: law.projection(ref, f, p), in_axes=(0, None)),
                                 in_axes=(None, 0)))(jnp.asarray(y), jnp.asarray(x))
    points = np.einsum("sma,mai->smi", ref.shape_functions(np.asarray(xi_all).reshape(-1, 1)).reshape(300, 40, 3), y)
    distance = np.linalg.norm(points - x[:, None], axis=-1)
    index, mask, xi, *_ = model_contact._closest(ref, x, y, tolerance)
    assert x.shape[0] > model_contact._CHUNK and index.shape[1] < 40
    for i in range(300):
        nearest = np.flatnonzero(distance[i] <= distance[i].min() + tolerance)
        assert set(nearest) <= set(index[i, mask[i]])
        for k in np.flatnonzero(mask[i]):
            np.testing.assert_allclose(xi[i, k], np.asarray(xi_all)[i, index[i, k]], rtol=0, atol=1e-14)


def test_a_facet_of_no_size_is_refused():
    """A master facet whose nodes coincide (a collapsed cell edge) is refused at the build, with its nodes."""
    lower, upper = rectangle(2, 1, 1.0, 1.0, origin=(0.0, -1.0)), rectangle(2, 1, 1.0, 1.0)
    nodes = np.vstack([lower.nodes, upper.nodes])
    nodes[4] = nodes[5]                                                 # the top of the lower block: one edge collapsed
    cells = {"quad4": np.concatenate([lower.cells["quad4"], upper.cells["quad4"] + lower.n_nodes])}
    sets = {"lower_y1": lower.node_sets["y1"], "upper_y0": upper.node_sets["y0"] + lower.n_nodes,
            "lower_y0": lower.node_sets["y0"], "upper_y1": upper.node_sets["y1"] + lower.n_nodes}
    setup = dj.model.Setup(Mesh(nodes, cells, sets))
    setup.material("polymer", E=1000.0, nu=0.3)
    setup.elements("bodies", formulation="plane_strain")
    setup.displacement("base", nodes="lower_y0", x=0.0, y=0.0)
    setup.displacement("press", nodes="upper_y1", x=0.0, y=0.0)
    setup.contact("touch", slave="upper_y0", master="lower_y1")
    with pytest.raises(ValueError, match=r"1 master facets have no size \(their nodes coincide\)"):
        setup.build()


# ---------------------------------------------------------------------------------------- the hook
def test_the_hook_of_the_penalty():
    """The hook of a structure with contact: no state, forces -grad E_c, update the identity, bound >= |H| z for
    z >= 0 (H the Hessian of E_c, at a field where pairs are closed), energy E_c; None without contact; one object
    for every structure (the compiled equilibrium is reused)."""
    mesh = rectangle(4, 2, 1.0, 1.0)
    setup = dj.model.Setup(mesh)
    setup.material("polymer", E=1000.0, nu=0.3)
    setup.elements("bodies", formulation="plane_strain")
    setup.displacement("press", nodes="y1", x=0.0, y=-1e-3)
    plain = setup.build()
    assert model_contact._hook(plain) is None
    setup.rigid("floor", point=(0.0, 0.0), normal=(0.2, 1.0))
    setup.contact("touch", slave="y0", master="floor", penalty=50.0)
    structure = setup.build()
    hook = model_contact._hook(structure)
    assert hook is model_contact._hook(setup.build())
    params = structure.values
    u = jnp.asarray(np.random.default_rng(5).normal(scale=1e-2, size=(mesh.n_nodes, 2)))
    state = hook.rest(structure, params)
    assert state == ()
    assert hook.update(structure, params, u, state) == ()
    forces = hook.forces(structure, params, u, state)
    np.testing.assert_array_equal(forces, -jax.grad(hook.energy, argnums=2)(structure, params, u))
    assert hook.energy is model_contact._energy
    closed = np.asarray(structure.contact_state(u).gap) < 0
    assert 0 < closed.sum() < closed.size
    H = jax.hessian(lambda v: hook.energy(structure, params, v.reshape(-1, 2)))(u.ravel())
    for z in (np.ones(u.size), np.random.default_rng(6).uniform(size=u.size)):
        bound = np.asarray(hook.bound(structure, params, jnp.asarray(z).reshape(-1, 2), state)).ravel()
        assert np.all(bound >= np.abs(np.asarray(H)) @ z - 1e-12 * bound.max())
