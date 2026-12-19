DynaJAX 101
===========

A course in twelve chapters, from the finite element method on a bar to a first inverse problem solved with
gradients. It is written for students, engineers who use a commercial finite element code and want to see what
happens inside one, and researchers who come to DynaJAX for its derivatives.

**What it assumes.** Python and NumPy at the level of a first course; mechanics of materials (stress, strain,
Hooke's law, beams); linear algebra (a linear system, an eigenvalue problem). No knowledge of JAX is needed: each
of its tools (``jax.grad``, ``jax.vmap``, ``jax.jit``) is introduced where it is first used. The installation is
in :doc:`/getting_started/installation`; :doc:`/getting_started/first_steps/plot_01_quickstart` is a five-minute
preview of the whole path.

**How to read it.** In order: each chapter uses only what the chapters before it introduced, and introduces one
notion at a time. Every chapter is a script that runs on its own and checks its results against a closed form or
an identity, with ``assert`` lines whose tolerances are written next to them. Download it at the bottom of its
page, as a Python script or a Jupyter notebook, run it, then change it: the exercises at the end of each chapter
say where to start. Every chapter has the same twelve headings: learning objectives, prerequisites, physical
problem, mathematical formulation, model description, step-by-step implementation, results, physical
interpretation, common mistakes, exercises, related API and theory, references.

.. list-table:: The twelve chapters
   :header-rows: 1
   :widths: 6 30 40 24

   * - #
     - Chapter
     - What you learn
     - API introduced
   * - 1
     - :doc:`/learn/plot_01_fem_in_one_dimension`
     - Strong and weak forms, shape functions, element stiffness, assembly and solve written by hand on a bar;
       convergence with the mesh; the same bar in DynaJAX
     - ``Mesh``, ``Setup``, ``static_analysis`` (truss cells)
   * - 2
     - :doc:`/learn/plot_02_meshes_and_elements`
     - Nodes, cells and their node order, sets of nodes, cells and facets, quadratic cells, reading an Abaqus
       deck, what a model checks
     - ``Mesh``, ``with_degree``, ``with_sets``, ``nodes_where``, ``boundary``, ``read_deck``, ``from_deck``
   * - 3
     - :doc:`/learn/plot_03_shape_functions_and_quadrature`
     - Shape functions on the parent element, partition of unity, Gauss quadrature and its degree, locking of
       linear cells in bending, full and reduced integration
     - ``reference_element``, ``ReferenceElement``, ``integration=``
   * - 4
     - :doc:`/learn/plot_04_materials_as_energies`
     - A law as an energy density: the stress as its gradient, the tangent as its Hessian; orthotropy, plane
       stress and turned axes at a material point
     - ``elements.materials``, ``jax.grad``, ``jax.hessian``, ``Setup.material(law=...)``
   * - 5
     - :doc:`/learn/plot_05_boundary_conditions_and_loads`
     - Supports, imposed displacements, forces, pressures, gravity, reactions and the global balance; linear
       constraints; what is a value and what is static
     - ``displacement``, ``force``, ``pressure``, ``gravity``, ``constraint``, ``Structure.load``
   * - 6
     - :doc:`/learn/plot_06_assembly`
     - The global stiffness and mass as sparse matrices, their pattern, the elimination of the supports,
       rigid-body modes, consistent and lumped masses, the cost of an assembly
     - ``Structure.stiffness``, ``Structure.mass``, ``linalg.SparseMatrix``, ``jax.jacfwd``
   * - 7
     - :doc:`/learn/plot_07_static_analysis`
     - Static equilibrium: the solve, its result and its checks
     - ``static_analysis``, ``StaticResult``
   * - 8
     - :doc:`/learn/plot_08_modal_analysis`
     - Natural frequencies and mode shapes
     - ``modal_analysis``, ``modal_settings``
   * - 9
     - :doc:`/learn/plot_09_structural_dynamics`
     - The response in time
     - ``transient_analysis``, ``transient_settings``
   * - 10
     - :doc:`/learn/plot_10_automatic_differentiation`
     - How a derivative is taken through an analysis
     - ``jax.grad``, ``jax.jvp``, ``jax.vmap``
   * - 11
     - :doc:`/learn/plot_11_sensitivity_analysis`
     - Which parameters matter, and where in the structure
     - ``jax.grad`` with respect to fields of values
   * - 12
     - :doc:`/learn/plot_12_first_inverse_problem`
     - Finding parameters from measurements with gradients
     - ``jax.grad`` and an optimizer

Chapters 1 to 6 build a finite element model piece by piece and open each piece; chapters 7 to 12 use the model:
the analyses, then their derivatives. The theory behind each chapter is in the :doc:`/theory/index`, and the
:doc:`/user_guide/index` documents each feature in full.

.. examples-by-level::
   :gallery: learn
