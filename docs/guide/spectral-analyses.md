# Modal, harmonic and linearized analyses

The full text that the short docstrings of these functions leave out: the details, the reasons, the
measures and the cases. The docstring is what the editor shows; this page is what to read when it is not enough.

## harmonic_analysis

The steady harmonic response of ``structure`` (``Setup.build``) at the frequencies of ``path``, to its
declared loads, each A cos(omega t + phase) (``Setup.force``, ``pressure``, ``gravity``, the imposed
displacements and the forces of ``displacement``, their ``phase=``, and the second members of ``constraint``, in
phase), with its damping (``Setup.damping``: Rayleigh's, by region):
Z(omega) u = f(omega) on the free dofs, Z = K - omega^2 M + i omega C, omega = 2 pi f (see the module).

Required:

* ``structure``: its materials need ``rho``; without contact (refused: the response is linear; the forced
  response about a prestressed contact state is not in dyna_jax). A structure that no displacement holds is
  singular at f = 0 (refused by the factorization when it runs, `linalg.SingularMatrixError`), as an undamped one
  at a resonance.
* ``values``: named values ``{"<declaration>.<keyword>": value}``, optional and partial (None: those of
  ``structure.values``), the same at every frequency: those of K, M and C (E, nu, the thickness, rho, the
  damping) stay here, beside the amplitudes and the phases that do not change with the frequency.
* ``path`` (positional, so that ``jax.vmap(harmonic_analysis, in_axes=(None, 0, None))`` maps the values and
  shares the frequencies): a dict whose reserved key ``"frequency"`` holds the frequencies [n_f] in Hz (1-D, n_f
  >= 1, finite and >= 0, in any order). Its other keys are named values of the loads with a leading axis of the
  frequencies [n_f, ...]: amplitudes and phases that change with the frequency (an unbalance in omega^2, a
  shaker driven to a spectrum). A value of K, M or C, an initial velocity, a value of a contact, and a key given
  in ``values`` are refused there. A new path of the same keys and shapes compiles nothing again.

Optional:

* ``inputs``: None, the response to all the declared loads together (with their phases); or a tuple of names of
  load declarations (a ``constraint`` included: its second member), the response to each one alone (the
  amplitudes of the other load declarations zero, the supports staying supports): the transfer functions, an
  axis of the inputs after that of the frequencies, **one factorization per frequency** for all of them (the
  right-hand sides solved together). A unit load (a ``total=True`` force of 1 N) gives the receptance
  (``displacement``), the mobility (``velocity``) and the accelerance (``acceleration``) of every dof. A name that
  is not a load declaration is refused, with the close names.
* ``settings``: what `harmonic_settings` returns (the method, the solver, its backend, the mass, the chunk of
  frequencies, with ``method="modal"`` the modes, their static correction and their settings); None:
  ``harmonic_settings()``, the direct solve. ``"modal"`` takes a modal damping ratio (``Setup.damping(...,
  ratio=)``), ``"direct"`` refuses it. See "On the modes" in the module.
* ``observe``: ``{name: choice}``, the outputs kept at each frequency in place of the fields, as those of
  `transient_analysis`: a choice is a function of the result of a frequency, a `HarmonicResult` of one
  frequency (``r.frequency``, ``r.displacement``, ``r.velocity``, ``r.acceleration``, ``r.reactions``: [n_nodes,
  d] complex; of one input: with ``inputs`` it is evaluated for each),
  that returns an array, real or complex, such as a
  ``dj.doe.Select`` (``Select("displacement", nodes="TIP", components="z", structure=structure)``; its
  ``reduce="rms"`` and ``"norm_max"`` take the modulus of a complex field) or ``lambda r:
  jnp.abs(r.displacement[tip, 2])``. The fields of a frequency never leave the loop. A choice is static (a new
  function compiles again).

Returns a `HarmonicResult` whose ``values`` and ``path`` are those given.

**The solve.** At each frequency the values of Z on the pattern of K (``K.values - omega^2 M.values + i omega
C.values``) are factorized (``"factorization"``: a host callback, the factors kept in ``linalg.STORE`` within its
budgets) or the dense Z factorized by LU in JAX (``"dense"``), then solved for the inputs together. The loop over
the frequencies is one ``jax.lax.map`` of batches of at most ``settings.chunk`` frequencies, one after the other
in the forward and in the reverse pass (`_batched`), each frequency under ``jax.checkpoint``: the reverse mode
makes each factorization again instead of keeping n_f of them (the store keeps 64). The right-hand side carries
the dynamic lifting of the imposed displacements, -Z_fp u_p (its stiffness, inertia and damping, products on every
dof without a matrix: `Structure._internal_force`, ``_inertia``, ``_damping_force``), and the reactions are
[Z u]_p - f_p by the same products (with linear relations, T^T of the right-hand side and r_P + B_S^T r_S).

**The derivatives** in every named value (the materials, rho, the damping, the amplitudes, the phases, the values
of the path), the frequencies themselves and the coordinates (`Structure.with_nodes`), forward and reverse, to
any order (``jax.jacfwd(jax.grad(...))``): they come from the linear equation of each solve
(``jax.lax.custom_linear_solve``, its transposed solve that of Z^T, never of the conjugate), never from SuperLU.
The cost of a gradient in reverse mode is two factorizations and two solves per frequency (the forward pass,
then the factorization made again in the reverse pass, and the solve of Z^T); in forward mode (``jax.jvp``,
``jax.jacfwd``) one factorization and two solves.

For independent cases, ``jax.vmap(harmonic_analysis, in_axes=(None, 0, None))(structure, values, path)``: the
structure is an argument, shared; ``jax.vmap`` equals the loop. Under ``jax.vmap`` over N cases a host callback
factorizes N times ``chunk`` matrices at once, all kept in ``linalg.STORE`` until their solves: beyond its
``max_count`` (64) the first are evicted before (`linalg.FactorizationEvictedError`): raise it,
``dj.linalg.STORE.configure(max_count=...)``, or map fewer cases at a time. A new value, or a new list of
frequencies of the same length, compiles nothing again.

**The memory.** The factorizations of the past frequencies stay in ``linalg.STORE`` within its budgets (64
factorizations, 16 GiB of host memory), evicted oldest first: a box of 30 720 free dofs fills the 16 GiB in 20
frequencies. ``dj.linalg.STORE.configure(max_bytes=...)`` bounds it lower (a frequency needs its own
factorization alive until its solves: at least one, ``chunk`` with the factorization).

Example::

    setup.force("shaker", nodes="TIP", z=1.0, total=True)              # 1 N, phase 0
    setup.force("side", nodes="TIP", y=0.5, total=True, phase=jnp.pi / 2)
    setup.damping(mass=5.0, stiffness=1e-6)
    structure = setup.build()
    f = jnp.linspace(10.0, 2000.0, 400)
    frf = dj.analysis.harmonic_analysis(structure, None, {"frequency": f}, inputs=("shaker", "side"))
    H = frf.displacement                                    # [400, 2, n_nodes, 3] complex

    setup.damping(ratio=0.01)                     # zeta of every mode
    fast = dj.analysis.harmonic_settings(method="modal", modes=40)
    f = jnp.linspace(1.0, 3000.0, 3000)
    tip = dj.analysis.harmonic_analysis(setup.build(), None, {"frequency": f}, settings=fast,
                                        observe={"tip": lambda r: r.acceleration[node, 2]})   # on the modes

## harmonic_settings

The settings of `harmonic_analysis`, checked before any array exists: ``harmonic_analysis(structure, values,
path, settings=harmonic_settings(...))``. ``harmonic_settings()`` gives the defaults:

* ``method="direct"``: the solve of Z(omega) u = f(omega) at each frequency (`HARMONIC_METHODS`).
  ``method="modal"``: the superposition of
  the ``modes`` lowest modes, then a small dense system of ``modes`` unknowns per frequency (a division when the
  damping on the modes is diagonal), and the static correction of the modes left out; the response of a
  structure on hundreds of frequencies in a fraction of the direct time, and the way of the GPU (everything
  but the modes and, with ``residual``, the factorization of K, is dense JAX). See `harmonic_analysis`, "On the
  modes". ``modes``, ``residual`` and ``modal`` are the settings of that method, refused with ``"direct"``.
* ``solver="auto"``: how Z(omega) is solved (with ``method="modal"``: how the real K of the static correction is
  factorized, once per analysis: ``"factorization"`` on the host, ``"dense"`` the dense LU of JAX up to
  `DENSE_LIMIT`, ``"auto"`` as below; refused, as ``backend``, with ``residual=False`` unless the response
  to a base excitation still needs K) (`HARMONIC_SOLVERS`): ``"factorization"``, a sparse complex
  factorization by ``backend`` on the host (SuperLU in complex128: the factors of Z, complex symmetric but not
  Hermitian, by its LU with partial pivoting), one per frequency, every input solved by it at once;
  ``"dense"``, the dense complex LU of JAX (``jax.scipy.linalg.lu_factor``) on the device of the arrays, refused
  above `DENSE_LIMIT` free dofs (``dj.analysis.DENSE_LIMIT``, 6000: its matrices are n^2 complex numbers);
  ``"auto"``, the factorization on the CPU, and on the GPU the dense LU up to `DENSE_LIMIT` free dofs, above
  it the factorization of the host with a WARNING (Z and the loads go to the host and the responses come back
  at every frequency; README, section "CPU or GPU").
* ``backend=None``: the sparse direct solver of the factorization, a name of `linalg.backend_names` that
  factorizes complex matrices: ``"superlu"`` (``"pardiso"`` and ``"cudss"`` factorize real matrices only and are
  refused here). None takes SuperLU, also where PARDISO (the CPU with Intel MKL) or cuDSS (the GPU) is the
  default of the real matrices, unless ``DYNA_JAX_SOLVER`` names a backend of complex matrices (on the CPU).
  Refused with ``solver="dense"``.
* ``mass=None``: the mass of M and of the mass term of C, ``"consistent"`` (None) or ``"lumped"``
  (`analysis.MASSES`, `Structure.mass`).
* ``chunk=None``: the most frequencies computed together (one host callback, or one batch of dense LU), an
  integer >= 1; None: with the factorization 1 (one factorization made at a time), with the dense LU the most
  whose matrices hold `DENSE_BYTES` (chunk 16 n^2 <= 2^30 bytes, at least 1); with ``method="modal"`` the most
  with chunk x 16 x (n^2 + 8 n_free n_inputs) <= 2^30 bytes (n the modes, n_inputs the inputs: the modal systems
  and the fields alive in a batch; an order of magnitude only, the reactions, the copy of the LU and the cases
  of an outer ``jax.vmap`` are not counted). The batches are made as equal as
  can be, ceil(n_f / ceil(n_f / chunk)) frequencies each, the last completed by the last frequency again (its
  results dropped). With the factorization a larger chunk saves host callbacks (216 free dofs: 4.2 ms per
  frequency with 1, 3.2 with 16; 3000 free dofs: nothing), and a chunk above ``linalg.STORE.max_count`` is
  refused by the analysis (the store would evict the first factorizations of a batch before their solves). The
  factorizations of a batch must also hold in ``linalg.STORE.max_bytes``, and under ``jax.vmap`` a batch holds
  chunk times the cases: neither is known before the factorizations run, and a store too small for them raises
  `linalg.FactorizationEvictedError` when the result is read (a smaller chunk, or
  ``dj.linalg.STORE.configure(...)``).

* ``modes=None``: with ``method="modal"`` an integer >= 1, the number of modes superposed (below the free dofs
  of the structure); required there, refused with ``"direct"``. The modes should reach 1.5 to 2 times the
  highest frequency of the path: above the last one the modal response is wrong (an INFO message says it).
* ``residual=None`` (with ``"modal"``: True): the static correction of the modes left out,
  [K^-1 - Phi Lambda^-1 Phi^T] f, which makes the response exact below the first mode left out where the
  truncation misses it (the mode-acceleration method); True needs K invertible (a structure that its
  displacements hold), False factorizes nothing (all on the device). Refused with ``"direct"``.
* ``modal=None`` (with ``"modal"``: ``modal_settings()``): what `modal_settings` returns (or the dict of its
  fields), the settings of the modes (Lanczos on the host on the CPU, the dense method or LOBPCG in JAX on the
  GPU: `analysis.modal_analysis`). Refused with ``"direct"``.

Raises ValueError (TypeError for a type that cannot be the setting). The settings that need the structure (the
device of ``"auto"``, the size of the dense LU) are left to `harmonic_analysis`.

## linearize

The equations of motion of ``structure`` linearized about the static equilibrium ``start``, contact included:
its stiffness K_T, mass and damping on the free dofs (see the module), whose modes are the prestressed modes.

* ``structure``: the `model.Structure` of ``start``.
* ``start``: a `StaticResult` of ``static_analysis(structure, ...)`` for **one** configuration: on a load path,
  its last increment; a result of ``jax.vmap`` is refused (map the linearization over the cases,
  ``jax.vmap(linearize, in_axes=(None, 0))(structure, statics)``). Its displacement, the state of its contact
  (slips, multipliers) and the statuses of its pairs (``start.contact.status``: open, stuck, sliding) set the
  tangent; its values (and those of the last increment of its path) are the values of the computation.
* ``values``: optional, those that do not change the equilibrium: the densities ``"<material>.rho"`` (refused when
  the structure has a gravity, which they load) and the dampings ``"<damping>.mass"`` and
  ``"<damping>.stiffness"``; any other is refused (give it to `static_analysis`, then linearize its result).
* ``lumped``: the lumped mass (and the mass part of the damping), as ``Structure.mass(lumped=True)``.
* ``slip_damping``: True adds to C_T the damping of the friction across the sliding, C_i = mu N_i / |P V_i| (P_i -
  s_i s_i^T) on the relative motion of each closed pair that slides under a drive (G^T blockdiag(C_i) G; a force
  per velocity), which the CEA of the thesis omits and a transient sees (see the module: valid for omega tau << 1,
  tau = mu N / (k |PV|)); ``damping`` is then not None when it is taken (a contact with friction and a drive,
  in 3D). Zero in plane (not added), for an open or a stuck pair, without a drive (no refusal; the INFO message
  says whether it is taken). False (the default): the matrices of the thesis,
  unchanged. A Python bool, as ``lumped`` (static under ``jax.jit``: close it by ``functools.partial`` before
  ``jax.vmap``).
* ``friction``: False linearizes the contacts with friction and a drive without their friction, at the same
  statuses and equilibrium (a sliding pair k n n^T, bonded along n alone): K_T and M_T symmetric, the **nominal
  problem** of the homotopy (``modal_analysis(..., nominal=(K0, M0))``, method ``"homotopy"``), with
  the contact stiffness of the friction model and its pattern. The pairs stuck stay stuck, an open pair open.
  Refused with ``slip_damping=True`` (the damping of the friction it removes). True (the default): the tangent.
* ``basis``: a real array V [n_free, m] of motions of the free dofs (``system.free_dofs`` of real modes of the
  nominal, or of `reduction.homotopy_basis`), built once, at a friction of reference; the tangent of
  the whole structure at ``start`` is projected on Q = keep ⊙ V, V without the dofs that the bonds of methods
  ``"lagrange"`` and ``"augmented"`` eliminate **at this equilibrium** (its statuses: a pair open here and closed
  at the reference keeps the motion of V, a pair closed here has its pivot set by its bond): K_r = Q^T K_T Q, M_r =
  Q^T M_T Q, C_r = Q^T C_T Q, dense [m, m], for ``modal_analysis(..., settings=modal_settings(symmetric=False,
  method="dense"))``. The Galerkin projection of the unknowns of K_T is the Petrov-Galerkin projection of the
  motion (P_T Q on the right, P_W Q on the left, the projection of the thesis); E_T^T Q = 0 removes the spurious
  modes of the bonds, and ``free_dofs(y)`` gives P_T Q y. The static and the tangent stay those of the whole model:
  only the eigenproblem is reduced. Under ``jax.jit`` and ``jax.vmap(..., in_axes=(None, 0))`` over the statics
  with V shared (give V as an argument of the compiled function, not as a constant of its program: 287 MB on the
  mesh of the paper of Sadet et al.), differentiable in the values and in V. A complete basis (every physical
  mode) gives the eigenvalues of the whole tangent to the round-off. Refused: a basis given with a reduced model
  (projected already), and an array that is not real [n_free, m], m >= 1. A basis with more columns than the
  physical motions of an equilibrium (n_free minus its eliminated dofs) makes M_r singular. Without contact, V^T
  K V, V^T M V and V^T C V. Example::

      reference = static_analysis(structure, {"rub.friction": 0.6})
      system = linearize(structure, reference)
      bonded = linearize(structure, reference, friction=False)
      V = system.free_dofs(reduction.homotopy_basis(system.stiffness, system.mass, 20,
                                                    C=system.damping,
                                                    nominal=(bonded.stiffness, bonded.mass)))

      def eigenvalues(static, V):                        # each friction: [m, m]
          small = linearize(structure, static, basis=V)
          return modal_analysis(small.stiffness, small.mass, 20, C=small.damping,
                                settings=modal_settings(symmetric=False, method="dense")).eigenvalues
      statics = jax.vmap(lambda mu: static_analysis(structure, {"rub.friction": mu}))(mus)
      jax.jit(jax.vmap(eigenvalues, in_axes=(0, None)))(statics, V)

With linear relations (``Setup.constraint``, a support driven by a force), the matrices are on the independent
dofs, T^T K T and so on, as ``Structure.stiffness()``; a node of a contact pair whose dof a relation determines is
refused.

The contact: every contact in small sliding on linear facets (line2, tri3, quad4, against them or a rigid); a pair
is linearized by its status at the equilibrium (an open pair has no stiffness; a pair sliding without a drive is
stuck, also under a rigid turned by its angle: a WARNING, its steady rotation is ``drive="rotation"``); the contacts
of methods ``"lagrange"`` and ``"augmented"`` bonded (see the module), refused where a slave node of theirs is also
the slave of another bonded contact or a node of the master facet of a bonded pair, or, with friction, has a
prescribed dof whose direction the support of its pair moves (take ``method="penalty"`` there).
The spurious modes of the bonds are at least sqrt(`SPURIOUS`) times the frequency of the largest diag K / diag M:
a dense method that asks for every mode sees them (the INFO message gives their frequency), and they raise the
default shift of `modal_analysis` (its ``spectrum_scale``, 1860 times on the pin-disc: Lanczos 391 s instead of
36 s): on a large bonded model give ``modal_settings(method="lanczos", sigma=-1e-8 * max(diag K / diag M))`` of the
structure, or a shift near the band of interest (the shift is a setting of Lanczos: LOBPCG, the default of the
GPU, takes none).

**A reduced model** (`reduction.ReducedModel` and its ``static_analysis(reduced, values)``): K_T = K_r - W^T
blockdiag(D) W, M_r and C_r on its m coordinates, dense [m, m] (W the rows of its pairs on q, D their tangents as
above), for ``modal_analysis(..., settings=modal_settings(symmetric=False, method="dense"))`` (the default for
dense matrices); with ``slip_damping=True``, C_r + W^T blockdiag(C_i) W. Its contacts are of method ``"penalty"``
(the bonds of ``"lagrange"`` and ``"augmented"`` are eliminated on the slave dofs of a structure: refused);
``values`` and ``lumped=True`` are refused (its densities and dampings are frozen in its basis, its mass is that
of its build).

Returns a `LinearizedSystem`. Differentiable in every value (E, rho, the penalty, mu, the drive, the rigid bodies,
the dampings; with ``slip_damping=True`` the pressing too, by N) and in the coordinates (`Structure.with_nodes`),
forward and reverse; with bonds, piecewise: where
two components of a normal (or of n + mu s) tie, the pivot of its row changes, and with it the values of the
matrices (another representation of the same system: its physical eigenvalues do not jump). ``jax.vmap`` over the
static results (the statuses are data) equals the loop; a new value compiles nothing again. A pair closed in
``start.contact.status`` that its law finds open at ``start`` raises (``start`` of other values). Without mass
(``rho`` 0), the spurious entries are of mass 1 and stiffness `SPURIOUS` times the largest diag K. Example::

    def first_frequency(E):
        static = static_analysis(structure, {"pad.E": E})
        system = linearize(structure, static)
        return modal_analysis(system.stiffness, system.mass, 1).frequencies[0]
    jax.grad(first_frequency)(3e9)                         # through the equilibrium and the tangent

The growth rate of the least stable mode against the friction (the complex eigenvalue analysis, see the
module)::

    def growth(mu):
        static = static_analysis(structure, {"rub.friction": mu})
        system = linearize(structure, static)
        cea = modal_analysis(system.stiffness, system.mass, 20, C=system.damping,
                             settings=modal_settings(symmetric=False))
        return jnp.max(cea.eigenvalues.real)               # > 0: a mode grows (squeal)
    jax.vmap(growth)(jnp.linspace(0.1, 0.8, 20))           # the threshold of stability: sigma = 0
    jax.grad(growth)(0.4)                                  # at the statuses of the static

With the damping of the slip, as a transient sees it::

    system = linearize(brake, static, slip_damping=True)   # + mu N / |PV| (P - s s^T) across the sliding
    cea = modal_analysis(system.stiffness, system.mass, 20, C=system.damping,
                         settings=modal_settings(symmetric=False))

## mac

The modal assurance criterion (Allemang and Brown, 1982) between the modes of ``a`` and those of ``b``,
``MAC[i, j] = |a_i^H b_j|^2 / ((a_i^H a_i) (b_j^H b_j))``: 1 for two modes that are the same shape whatever
their scales and phases, 0 for two orthogonal ones. The same definition as the correlation of hytwin
(``hytwin/domains/vibration/correlation.py``), for real and complex modes.

Parameters
----------
a : the modes in columns [n, m_a], real or complex: ``ModalResult.modes`` (on the free dofs), or
    ``LinearizedSystem.free_dofs(modes.modes)`` for the modes of a linearized system
b : modes on the same n dofs [n, m_b], or None (the default): ``a`` itself, the AutoMAC, whose diagonal is 1
    and whose terms off the diagonal say how far the modes of ``a`` are from one another

Returns: a real array [m_a, m_b], row i the mode i of ``a``, column j the mode j of ``b``. A zero column gives
NaN. Differentiable in ``a`` and ``b`` (|z|^2 is written z conj(z), smooth at 0), ``jax.jit``, ``jax.vmap``
over cases, on the CPU and the GPU (pure ``jax.numpy``, a product in ``Precision.HIGHEST``).

The MAC compares shapes only: two methods (a reduced model and the whole model, a test and a model) are paired
by it, their eigenvalues compared mode by mode. Near a coalescence of a pair of complex modes, both modes of the
pair tend to the same shape: their MAC tends to 1 and their AutoMAC shows it::

    fom = dj.analysis.modal_analysis(system.stiffness, system.mass, 20, C=system.damping,
                                     settings=dj.analysis.modal_settings(symmetric=False))
    shapes = system.free_dofs(fom.modes)                       # the motion of the free dofs
    auto = dj.analysis.mac(shapes)                             # [20, 20]
    dj.view.mac_figure(auto, title="AutoMAC of the FOM", xlabel="FOM mode", ylabel="FOM mode")

## operating_shapes

The operating deflection shapes (ODS) of a transient: how the structure moves at the frequencies where its
motion is, read from the instants of a `TransientResult`.
The displacement of the free dofs x(t) over the window
[t_start, t_end] is weighted by a Hann window w(t) = sin^2(pi (t - t_start) / (t_end - t_start)) (zero outside),
its weighted mean taken out, and transformed (``jnp.fft.rfft`` over every instant: the grid of frequencies is
1 / (n_t h), the window choosing the instants, not the grid). The peaks are the local maxima of the power summed
over the free dofs, sum_i |X_i(f)|^2, in ``band``, chosen the largest first: each one chosen rules out the local
maxima of its side lobes, those within 2 bins of the window (its main lobe: a bin is 1 / (t_end - t_start)) and
those whose power is below 10 times the bound of its lobes, 1 / (pi d (d^2 - 1))^2 of its own at d bins (the
Hann window: -31.5 dB at 2.5 bins, then 18 dB per octave; ``LOBES``). With a window shorter than the record the
grid is finer than the window and its lobes are local maxima: without this rule a second shape asked would be a
lobe of the first. The shape of a peak
is 2 X(f) / sum(w): a harmonic a cos(2 pi f t + p) on the grid gives a e^{i p}, its amplitude in the units of the
displacement and its phase at ``result.time[0]`` (the same instant for two analyses on the same path: a full and a
reduced model compare in phase too).

Parameters
----------
structure : the `model.Structure` of the analysis, or the `reduction.ReducedModel` (reduced with every node,
    ``reduce(basis, structure, keep="all")``: its results are then at every node, in their order; one reduced
    without them is refused, its results being at its kept nodes only)
result : its `TransientResult`: its ``displacement``, or with ``observe`` its ``observed["displacement"]`` (keep
    it: ``observe={..., "displacement": lambda r: r.displacement}``); one case (``jax.vmap`` for several); instants
    of one step (``path={"time": t0 + h * arange(n)}``: a spread of the steps above 1e-6 of the step is refused)
window : (t_start, t_end), the instants analysed; None (the default): all of them. At least 4 instants
band : (f_low, f_high) in Hz, where the peaks are sought; None (the default): above 0, to the Nyquist frequency
count : the peaks kept (default 1)

Returns: a `ModalResult` of ``count`` columns, ``modes`` [n_free, count] complex (on the free dofs of the
structure, as ``modal_analysis`` gives them), ``frequencies`` [count] (Hz), ``eigenvalues`` (2 pi f)^2 (real: a
steady harmonic; the viewer titles each with its frequency alone). A peak asked beyond those found is
refused, with the number found (under a trace, where it cannot be counted: NaN). A displacement that is not
finite in the window (a transient that failed, ``throw=False``) is refused with the instant where it starts; the
instants outside the window weigh nothing, NaN included. Differentiable in the displacement (the peaks chosen by
their power are constant under a small change), ``jax.jit`` (the window too), ``jax.vmap``, ``jax.eval_shape``, on
the CPU and the GPU (pure ``jax.numpy``). The resolution of a
frequency is the grid, 1 / (n_t h); that of a shape, the window: a peak off the grid loses up to 15 % of its
amplitude by the Hann window (its phase and its shape stay).

Because it is a `ModalResult`, ``view.scene``, ``view.film`` and ``analysis.mac`` take the shapes as complex
modes. The squeal of a brake, the full model against the reduced one at about 15 ms::

    observe = {..., "displacement": lambda r: r.displacement}
    fom = dj.analysis.operating_shapes(structure, motions["FOM"], window=(13e-3, 17e-3))
    rom = dj.analysis.operating_shapes(reduced, motions["ROM"], window=(13e-3, 17e-3))   # keep="all"
    print(dj.analysis.mac(rom.modes, fom.modes))                                    # 0.998 (18/12/2026)
    both = jax.tree.map(lambda a, b: jnp.concatenate([a, b], axis=-1), fom, rom)
    dj.view.film(dj.view.scene(structure, both), None, mode=[0, 1], panels=["FOM", "ROM"], component="z",
                 cmap="coolwarm", edges=True)

## modal_analysis

The ``n_modes`` eigenpairs closest to the shift, in ascending order, with frequencies in Hz and the scale of
the spectrum; with a damping ``C`` or ``modal_settings(symmetric=False)``, the complex modes.

Parameters
----------
K, M : the stiffness and the mass, both sparse (`linalg.SparseMatrix`, one pattern: a structure on its free
    dofs) or both dense [n, n] (a reduced model, ``reduction.reduce(basis, K)``)
n_modes : the number of modes, 1 <= n_modes < n (complex modes by the dense method: <= n, the whole spectrum of
    Im lambda >= 0 when none is real)
C : the damping, None (the default: the real problem, unless ``symmetric=False``) or a matrix like K: sparse on
    the pattern of K (`model.Structure.damping`) or dense [n, n]. Given, the problem is the quadratic one,
    (lambda^2 M + lambda C + K) phi = 0, its modes complex: a C of zeros gives lambda = +-i omega.
    ``structure.damping()`` is None without a damping declared, which asks the real problem (eigenvalues omega^2,
    ``left_modes`` None): the complex modes of an undamped structure take ``C=K * 0.0``.
settings : what `modal_settings` returns (method, shift, normalization, ARPACK settings, symmetric), checked again
    here; None: ``modal_settings()``, the defaults (for sparse matrices Lanczos on the CPU and LOBPCG on the GPU,
    the dense method for dense ones; complex modes: Arnoldi for sparse matrices on the CPU)
cache : the path of a file (str or `pathlib.Path`, ``"results/modes.npz"``; its folder is made), or None (the
    default: nothing read nor written). When the file holds the modes of these matrices (its key the same: the bytes
    of K, M and C, ``n_modes``, the settings, the device and the sparse solver that the defaults resolve to, and the
    sources of the code that computes them, `CODE`; `reduction._cache`), the result is read back, nothing computed;
    otherwise it is computed and the file written over (into a temporary file renamed: never half a file), after an
    INFO that says why (which part of the key differs). On the host, outside ``jax.jit``, ``jax.vmap`` and
    ``jax.grad`` (refused under a trace: the bytes of concrete matrices); the result read has no derivative in K, M
    and C. A file that cannot be written leaves a WARNING.: the free modes of a reduction basis
    (`reduction.concatenate_basis`).
nominal : the pair (K0, M0) of the symmetric nominal problem of ``method="homotopy"`` (below), of the kind of K
    (sparse on its pattern, or dense [n, n]), M0 positive definite: the caller says so, as with ``symmetric=True``.
    None (the default): the symmetric parts (K + K^T) / 2 and (M + M^T) / 2 (a pattern structurally symmetric).
    Refused with another method. The key of ``cache`` holds it.

Select ``result.eigenvalues``, ``result.modes``, ``result.frequencies`` or ``result.spectrum_scale`` from this
one analysis. All are differentiable in K and M, by the same rule for the three methods and both representations
(LOBPCG solves its bordered systems by a conjugate gradient in JAX on the complement of the modes computed: the
derivatives of its modes need the gap lambda_(n_modes + 1) - lambda_i, and raise when it is too small to converge);
unused eigenvector derivatives are eliminated by JAX. Frequencies clamp round-off negative eigenvalues to zero.
Their derivative is singular at zero: differentiate eigenvalues instead for free structures.

**Complex modes** (C given, or ``symmetric=False``): the ``n_modes`` eigenvalues lambda = sigma + i omega of Im
lambda >= 0 (one of each conjugate pair; a real one, overdamped, counted once) closest to the shift, sorted by Im
lambda then Re lambda; ``Re lambda`` is the growth rate (1/s, unstable when > 0), ``-Re lambda / |lambda|`` the
damping ratio, ``frequencies`` ``max(Im lambda, 0) / 2 pi``; ``left_modes`` the left modes (`ModalResult`).
Differentiable in K, M and C to any order by one rule for both methods (the bordered system of each mode,
factorized once for the right and the left modes; none when only eigenvalues are used), for simple eigenvalues: a
free body without damping (lambda = 0 double) is refused, repeated eigenvalues warn when differentiated.
A Rayleigh damping beta K puts a cluster of real roots near -1 / beta (each mode above omega = 2 / beta): when
1 / beta is comparable to the |lambda| looked for, Arnoldi converges slowly there (its INFO gives the number of
solves); a complex shift near the useful band avoids it.

Compose with ``jax.vmap`` for independent cases (on the same sparse pattern). With Lanczos, the host callback
receives the whole batch and each matrix still uses ARPACK on CPU; the dense method and LOBPCG run in JAX (LOBPCG's
iterations go on until the slowest case has converged).

The device is JAX's (that of K and M, else ``jax.default_device``): see the README, section "CPU or GPU". On the
GPU, ``method=None`` takes LOBPCG, in JAX on the GPU (on too few dofs for its block, ``3 block >= n``,
``"dense"``, and above `DENSE_LIMIT` Lanczos on the host with a WARNING); ``method="lanczos"`` runs on the host (K
and M go to it, the modes come back), and ``method="dense"`` (n <= `DENSE_LIMIT`) stays on the GPU. Complex modes
on the GPU: ``method=None`` takes ``"dense"`` up to ``DENSE_LIMIT // 2`` free dofs, above it ``"arnoldi"`` on the
host with a WARNING.

**The homotopy** (``method="homotopy"``): the
complex modes projected on a basis of ``real_modes`` real modes of a symmetric nominal problem (K0, M0) and of the
perturbed modes of the homotopy perturbation method up to ``homotopy_order`` (Sadet et al., *Mech. Syst. Signal
Process.* 153 (2021) 107492), of the problem and of its transposed (the left modes). An approximation, a few real
modes and one real factorization of K0 instead of the Arnoldi of the whole state form: on the GPU every step runs
on the card (LOBPCG, cuDSS, the ``eig`` of the reduced problem). For a sliding contact the nominal is the tangent
without friction, which keeps the contact stiffness (the symmetric part of K_T is indefinite there: its normal
penalty and mu k (s n^T + n s^T) / 2)::

    static = static_analysis(brake)
    system = linearize(brake, static)                         # K_T, M_T, C_T: not symmetric
    bonded = linearize(brake, static, friction=False)          # the nominal: symmetric, the same statuses
    cea = modal_analysis(system.stiffness, system.mass, 20, C=system.damping,
                         nominal=(bonded.stiffness, bonded.mass),
                         settings=modal_settings(method="homotopy", symmetric=False))
    sigma = cea.eigenvalues.real                              # the defaults: order 3, 40 real modes

Its INFO gives the basis (the vectors kept, those set aside as dependent), the backward errors of the right and left
modes on the whole matrices and the largest change of the growth rates from the order d - 1 to d; above 5 % (the
criterion of the paper) a WARNING says to raise ``homotopy_order`` or ``real_modes``. On the small brake of `meshes/brake.py` (744 dofs)
(744 dofs, 20 modes, 40 real modes) |d lambda| / |lambda| is 4.9e-4 at order 0 (the classical projection on the
real modes), 2.2e-5 at order 1 and 1.3e-8 at order 3; on the brake of the paper (51 384 unknowns, 44
modes, 88 real modes) 5.3e-4 at order 0 and 1.8e-8 at order 3, the growth rate of its unstable mode to 6e-7. The
derivatives are those of the eigenpairs of (K, M, C), the rule of the other methods evaluated at the modes of the
homotopy (the nominal does not enter them). The real modes are the lowest of the nominal problem: a complex shift 2 pi i
f above them is refused (raise ``real_modes``), and so is a nominal that is not symmetric. A backend of the GPU
(``backend="cudss"``) factorizes K0 - tau M0.

**From a structure to its modes.** The operators of a `model.Structure` are ``stiffness(values)``, ``mass(values)``
and ``damping(values)`` (its supports applied: the modes are on its free dofs, and ``structure.dofmap.expand``
puts them on its nodes, zero on the supports); ``values`` None takes the declared values. The modes of the
structure at rest, then the modes around its declared static state (`linearize`: the prestressed tangent, contact
included; for a linear structure without contact, the same modes)::

    mesh = box(6, 2, 3, 0.6, 0.1, 0.15)                   # a hex8 cantilever (meshes/box.py)
    setup = dj.model.Setup(mesh)
    setup.material("steel", E=210e9, nu=0.3, rho=7850.0)
    setup.displacement("clamp", nodes="x0", x=0.0, y=0.0, z=0.0)
    setup.force("tip", nodes="x1", z=-1000.0, total=True)
    structure = setup.build()
    modes = dj.analysis.modal_analysis(structure.stiffness(), structure.mass(), 5)
    shapes = structure.dofmap.expand(modes.modes.T)        # [5, n_nodes, dofs per node]
    static = dj.analysis.static_analysis(structure)
    pre = dj.analysis.linearize(structure, static)
    prestressed = dj.analysis.modal_analysis(pre.stiffness, pre.mass, 5)

Its frequencies (Hz, measured on the CPU): 276.3808, 370.5553, 1227.6820, 1603.7434, 1937.4865; the test
`tests/test_modal.py::test_modes_of_a_structure_by_its_operators` runs this code and checks them to 1e-6, the
prestressed route to 1e-10 and the dense solver to 1e-10.

Example::

    K, M, C = structure.stiffness(), structure.mass(), structure.damping()
    modes = modal_analysis(K, M, 12, C=C)
    rate = jax.grad(lambda E: modal_analysis(structure.stiffness({"steel.E": E}), M, 4,
                                             C=C).eigenvalues[0].real)(210e9)

## modal_settings

The settings of `modal_analysis`, checked and normalised before any matrix exists: ``modal_analysis(K, M,
n_modes, settings=modal_settings(...))``. ``modal_settings()`` gives the defaults, which suit held and free
structures in any consistent units; change a setting only when needed:

* ``method=None``: for sparse matrices ``"lanczos"`` on the CPU and ``"lobpcg"`` on the GPU (the device of K and
  M: README, "CPU or GPU"; on a model too small for the block of LOBPCG, ``3 block >= n``, ``"dense"`` there up to
  `DENSE_LIMIT` dofs, ``"lanczos"`` on the host above, with a WARNING), ``"dense"`` for dense ones. The method
  decides what ``tol`` and ``max_iterations`` mean (below): with ``method=None`` they are those of ARPACK on the
  CPU and those of LOBPCG on the GPU; give the method with them to fix their meaning. ``"lanczos"``: ARPACK
  (implicitly restarted Lanczos) in shift-invert mode, with one sparse factorization of ``K - sigma M`` on the
  host; sparse matrices only.
  ``"dense"``: LAPACK in JAX (Cholesky of M, symmetric eigensolver), exact, for small models (n <= `DENSE_LIMIT` on
  sparse matrices) and checks, and for dense matrices (a reduced model). ``"lobpcg"``: LOBPCG (Knyazev) in JAX
  with the Jacobi preconditioner of ``K - sigma M`` (the default shift), on the device of the arrays without a
  round trip to the host; the lowest modes (no ``sigma``), sparse matrices only, a block of ``n_modes`` and
  ``max(4, ceil(n_modes / 5))`` guard vectors with ``3 block < n``. On the CPU ARPACK is 2 to 9 times faster;
  Jacobi needs more iterations on fine and slender models
  (about 1 / h: 440 on the 46 080 free dofs of the beam of the benchmarks). Its eigenvalues are exact to about
  eps lambda_max (relative 4e-10 on the lowest of that beam, ARPACK's shift-invert 1e-13).
  **Complex modes** (``C=`` given to `modal_analysis`, or ``symmetric=False``) take a method of
  `COMPLEX_METHODS`: ``"arnoldi"`` (ARPACK, implicitly restarted Arnoldi, in shift-invert mode on the state form
  of 2n unknowns, one sparse factorization of ``K + sigma C + sigma^2 M`` on the host; sparse matrices only, the
  default on the CPU), ``"dense"`` (the state form and ``jax.lax.linalg.eig`` on the device of the arrays, n <=
  ``DENSE_LIMIT // 2`` on sparse matrices; the default of dense matrices, and of sparse ones on the GPU up to that
  size), ``"homotopy"`` (the projection on the real modes of a nominal problem and their perturbed modes, above:
  never a default). ``"lanczos"`` is refused there, ``"arnoldi"`` and ``"homotopy"`` on the real problem.
* ``homotopy_order=None`` (3) and ``real_modes=None`` (2 n_modes, at most n - 1): the settings of ``"homotopy"``,
  the order d of its perturbed modes (0: the projection on the real modes alone) and the number of real modes of the
  nominal problem in its basis (n_modes <= real_modes < n); its basis has real_modes + 4 d n_modes vectors (2 d
  n_modes with ``symmetric=True``). Refused with another method. The settings of Lanczos (``tol``,
  ``max_iterations``, ``lanczos_vectors``, ``backend``) are those of its real modes.
* ``symmetric=True``: K, C and M are symmetric and M positive definite (a structure, its Rayleigh damping: the
  caller guarantees it, JAX cannot check it under ``jit``); the left modes of complex modes are then the right
  ones up to a scale (one Arnoldi run). ``False``: K, C and M are any matrices, M invertible (the tangent of a
  sliding contact): the problem is complex even without C, and the left modes are computed (two Arnoldi runs on
  the same factorization, or the inverse of the eigenvectors of the state form).
* ``sigma=None``: the shift follows the scale of the problem, ``-linalg.eigen.SHIFT_FRACTION`` (1e-8) times
  ``ModalResult.spectrum_scale`` (``max(diag K / diag M)``), so the lowest modes come out (rigid-body ones
  included); a given sigma (rad^2/s^2) gives the modes closest to it and must not be an eigenvalue. For complex
  modes sigma shifts lambda (rad/s), real or complex: ``2j * jnp.pi * 3000.0`` gives the modes closest to 3 kHz
  (a complex shift factorizes in complex, by SuperLU); None takes ``-sqrt(SHIFT_FRACTION * spectrum_scale)``,
  the modes of lowest |lambda|. A complex sigma is refused for the real problem. On an indefinite K (``K - alpha
  M``, a spin past its critical speed) Lanczos and ``"dense"`` give the modes closest to the shift, about zero, and
  LOBPCG (no sigma) the most negative ones: take ``method="lanczos"`` with sigma there; LOBPCG refuses a diagonal
  of ``K - sigma M`` that is not positive (its Jacobi preconditioner).
* ``normalization="mass"``: phi^T M phi = 1, the sign making the first significant component positive;
  ``"max"``: the largest component of each mode is 1 in absolute value, with the same sign rule (dividing by
  that component itself would flip the mode when two symmetric components of opposite signs swap places). Its
  derivative does not exist where the largest |component| is reached at two dofs (symmetric structures):
  differentiating there warns; differentiate mass-normalised modes instead. Complex modes: ``"mass"``, phi^H M_s
  phi = 1 (M_s = (M + M^T) / 2), the component of largest modulus (the first within 1e-12) real positive;
  ``"max"``, that component equal to 1; in both the left modes by psi^T (2 lambda M + C) phi = 1.
* LOBPCG settings: ``tol``, the relative residual |K x - theta M x| / (|theta| |M x|) of each pair, in (0, 1)
  (None: 1e-10; a pair whose backward error is at round-off, 1e3 eps, passes too: the rigid-body modes, the lowest
  modes of a stiff model), and ``max_iterations`` (None: 2000); not converged, the analysis raises a RuntimeError
  when its result is read. ``sigma``, ``tol=0``, ``lanczos_vectors`` and ``backend`` are refused with it, and
  with ``method=None`` on the GPU (give ``method="lanczos"`` to run ARPACK on the host there; on a model too small
  for its block, ``method=None`` takes ``"dense"``, which refuses ``tol`` and ``max_iterations`` too, but takes
  ``sigma``).
* Lanczos settings, ``None`` leaving ARPACK's defaults: ``tol`` (relative accuracy of the eigenvalues; None = 0
  = machine precision), ``max_iterations`` (Arnoldi update iterations), ``lanczos_vectors`` (size of the
  Lanczos basis, n_modes < lanczos_vectors <= n) and ``backend`` (sparse direct solver of the shift-invert,
  among `linalg.backend_names`, of the host: ARPACK runs on the host and solves at every Lanczos step; None,
  also on the GPU: ``DYNA_JAX_SOLVER`` if set, else PARDISO when Intel MKL is installed, SuperLU without it or
  below `linalg.backends.SMALL` dofs; a backend of the GPU, ``"cudss"``, refused). Refused with
  ``method="dense"``. The same settings serve ``"arnoldi"`` (``lanczos_vectors`` is then the size of the
  Arnoldi basis on the state form, ``2 min(2 n_modes + 4, 2n - 2) + 2 <= lanczos_vectors <= 2n``); with a complex
  sigma, a backend that factorizes real matrices only (PARDISO) is refused.

Checked here: the names of ``method``, ``normalization`` and ``backend`` (`METHODS` and `COMPLEX_METHODS`,
`NORMALIZATIONS`, `linalg.backend_names`; with ``method="lanczos"`` or ``"arnoldi"``, the default backend of
``DYNA_JAX_SOLVER`` too), the ARPACK settings refused with ``method="dense"``, ``"lanczos"`` refused with
``symmetric=False`` or a complex sigma, ``"lobpcg"`` with ``symmetric=False``, ``sigma``, ``tol`` outside (0, 1),
``lanczos_vectors`` or ``backend``, the types (Python, NumPy or JAX scalars; ``symmetric`` a bool), ``sigma``
finite, ``tol`` finite and >= 0, ``max_iterations >= 1`` and ``lanczos_vectors >= 2``. Left to `modal_analysis`,
which needs the number of modes, the matrices and the damping: ``1 <= n_modes < n``, ``n_modes < lanczos_vectors
<= n``, the method of the matrices and of the device (Lanczos and LOBPCG refused on dense ones, the settings of
Lanczos too, and on the GPU with ``method=None``), the size limit of ``method="dense"`` on sparse matrices, the
block of ``method="lobpcg"`` (``3 block < n``) and their positive definite mass, ``"arnoldi"`` and a complex sigma
refused for the real problem (C None and ``symmetric=True``). Raises ValueError.

Example::

    settings = modal_settings(sigma=2j * jnp.pi * 3000.0, symmetric=False)   # unsymmetric, near 3 kHz
    flutter = modal_analysis(K_t, M, 12, C=C, settings=settings)

## LinearizedSystem

The linearized equations of motion of a structure about a static equilibrium (`linearize`): M_T ddu + C_T du' + K_T du =
0 on the n_free free dofs.

* ``stiffness``: `linalg.SparseMatrix` [n_free, n_free], K_T: the stiffness of the structure and that of its closed
  contact pairs at the equilibrium (stuck, or sliding steadily under a drive: not symmetric), projected on the bonds of
  the contacts of methods ``"lagrange"`` and ``"augmented"`` (their spurious modes at `SPURIOUS` times the largest diag
  K / diag M, its `NORM`-norm, on the eliminated dofs; see the module)
* ``mass``: `linalg.SparseMatrix`, M_T, on the pattern of K_T: M (consistent, or lumped), projected as K_T
* ``damping``: `linalg.SparseMatrix` on the pattern of K_T, C_T (the dampings of ``Setup.damping`` and, with
  ``slip_damping=True``, that of the slip of the pairs, mu N / |PV| (P - s s^T) on their relative motions; then
  projected), None without a damping declared nor the damping of the slip
* ``values``: the named values of the computation: those of the static result (its values, and the last increment of its
  path) and the ``values`` given to `linearize`
* ``symmetric``: False when a contact declares friction and a drive (its steady sliding makes K_T, and M_T with bonds,
  not symmetric; from the declarations, not the statuses: the matrices may still be symmetric, every pair open or
  still): the complex modes, ``modal_analysis(..., settings=modal_settings(symmetric=False))``; True otherwise (K_T, M_T
  and C_T symmetric, M_T positive definite)

``free_dofs(q)`` maps unknowns q [n_free, ...] (the modes of these matrices) to the free dofs of the structure, the
eliminated dofs set by the bonds; the identity without a bonded contact. A JAX pytree (under ``jax.vmap`` of
`linearize`, every array with the leading axis of the cases: map ``free_dofs`` too).

**Of a reduced model** (`reduction.ReducedModel`): the unknowns are its m reduced coordinates q (u = B q),
the three matrices dense JAX arrays [m, m] (K_T = K_r - W^T blockdiag(D) W, W the rows of the pairs on q; M_r; C_r, None
without damping), for the dense methods of `modal_analysis`; ``free_dofs(q)`` [n_kept, d, ...] is the motion of its kept
nodes (``reduced.nodes``, the rows of a region ``reduced.rows(region)``), as the fields of its analyses, zero on their
prescribed dofs.

**On a basis** (``linearize(..., basis=V)``): the unknowns are the m coordinates y of q = Q y (Q = V
without the dofs eliminated at this equilibrium), the three matrices dense JAX arrays [m, m] (Q^T K_T Q, Q^T M_T Q, Q^T
C_T Q), for the dense methods of `modal_analysis`; ``free_dofs(y)`` [n_free, ...] is P_T Q y, the motion of the free
dofs as for the whole tangent.
