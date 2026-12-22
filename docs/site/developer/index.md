# Developer guide

How DynaJAX is built, and how to extend it without breaking what makes it useful: one public entry per operation,
derivatives that are exact and tested, the same results on the CPU and the GPU.

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} Architecture
:link: architecture
:link-type: doc
The packages, their layers and the import contracts that `tools/check.sh` enforces.
:::

:::{grid-item-card} Implementing gradients
:link: gradients
:link-type: doc
Custom linear solves, implicit derivatives, host callbacks: how a new operation stays differentiable.
:::

:::{grid-item-card} Adding an element
:link: adding_an_element
:link-type: doc
A reference element, its shape functions and quadrature, and what the model must learn of it.
:::

:::{grid-item-card} Adding a constitutive law
:link: adding_a_law
:link-type: doc
A strain energy density, registered under a name, with its parameters as named values.
:::

:::{grid-item-card} Adding a solver
:link: adding_a_solver
:link-type: doc
A sparse direct solver plugged in by `register_backend`, differentiated without a line of derivative code.
:::

:::{grid-item-card} Testing
:link: testing
:link-type: doc
The test suite, its markers, its receipts, and the rule of the numerical tests.
:::

:::{grid-item-card} Contributing
:link: contributing
:link-type: doc
Branches, commits, decisions, reviews and licences.
:::

:::{grid-item-card} Writing the documentation
:link: writing_docs
:link-type: doc
Where each page lives, the format of the scripts and of the examples, the build.
:::
::::

```{toctree}
:hidden:
:maxdepth: 1

architecture
gradients
adding_an_element
adding_a_law
adding_a_solver
testing
contributing
writing_docs
docstrings
```
