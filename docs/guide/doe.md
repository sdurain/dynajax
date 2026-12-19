# Design of experiments

The full text that the short docstrings of these functions leave out: the details, the reasons, the
measures and the cases. The docstring is what the editor shows; this page is what to read when it is not enough.

## lhs

Latin hypercube design of ``n_samples`` points over ``space``.

Parameters
----------
space : dict[str, law or (low, high)]
    One entry per parameter, in the order of the design columns: `Uniform`, `Normal`,
    `LogNormal`, or bounds ``(low, high)`` of a uniform law.
n_samples : int
    Number of points, and of strata per parameter.
key : int or jax.random key
    Seed of the draw: the same key gives the same design.
candidates : int
    Number of Latin hypercubes drawn together; the maximin one is kept. Candidate ``i`` is the
    design ``lhs(space, n_samples, key=jax.random.split(key, candidates)[i])``.

## run

Evaluate ``model`` at every point of ``design`` and keep the chosen outputs.

Parameters
----------
model : callable
    ``model(sample) -> dict``: ``sample`` maps each parameter name to a scalar; the result maps
    names to arrays, nodal fields as ``[..., n_nodes, d]`` (``structure.dofmap.expand(u)``, d = 3
    for solids, 2 for planar cells), a status of Diffrax (``TransientResult.status``: kept as its
    integer code, 0 for success, -1 at the points not computed, the messages of the codes in
    ``results.info["statuses"]``).
    It must be traceable by JAX (dyna_jax operations, ``jnp``). A transient analysis
    (`analysis.transient_analysis`) keeps its observations only (``observe=``, `Select`): the
    memory of a point is then its observations, whatever the size of the model.
design : Design or dict[str, array [n]]
    The points (a plain dict is a design given as arrays, e.g. read from a file).
outputs : None, list of names, or dict
    What is kept at every point: None keeps everything the model returns; a list keeps those
    quantities; a dict ``{stored name: choice}`` takes a name, a `Select` (nodes, components,
    reduction of a nodal field) or a function of the model's dict. The choice runs inside the
    compiled evaluation: unselected fields are never stored or transferred.
gradients : bool
    Also keep the derivative of every kept real (or complex) output with respect to every
    parameter, from the same evaluation (``jax.jacfwd``): ``results.gradients[output][parameter]``;
    an integer output (a status, a count) is kept without derivatives. The forward mode: a
    transient analysis takes ``transient_settings(derivatives="forward")`` (its default, the
    reverse mode of ``jax.grad``, is refused with a message that says so). A point that fails
    with ``throw=False`` (`transient_settings`: a Newton that does not converge, a load or a
    start that is not finite) gives the NaN of its analysis and its status, the other points
    going on; values that make its matrices not finite (a NaN modulus) raise for the batch, at
    the factorization or the stable step (the limits of the solvers raise whatever ``throw``).
batch_size : int
    Points per vectorized call. Each point holds its sparse factorizations in
    ``dyna_jax.linalg.STORE`` (64 by default) during the call: keep ``batch_size`` times the
    factorizations of one point below ``STORE.max_count``, or raise it with ``STORE.configure``.
store : path or None
    None keeps the results in memory. A folder writes them there batch by batch as memory-mapped
    ``.npy`` files, so the memory used stays about one batch whatever the design size. Calling
    again on the same folder and design resumes after the last finished batch, or reads a
    finished folder back without computing; the model is not hashed, so resume it with the same
    model. Another design or choice of outputs on that folder raises.
memory_limit : int
    Bytes allowed in memory without ``store``. The size of the results is known before any
    computation (``jax.eval_shape``); beyond the limit `run` raises instead of filling the RAM.
metadata : dict or None
    Free JSON-ready provenance kept in ``results.info["metadata"]`` (units, mesh file...).
