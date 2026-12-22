"""`Results` of a design of experiments: its points, the outputs kept at every point, provenance."""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from dyna_jax.doe.lhs import Design

#: `Results.table` refuses wider tables (a whole field is not a table: keep it as an array).
MAX_COLUMNS = 10_000


@dataclass(eq=False)
class Results:
    """What `dyna_jax.doe.run` gives, `dyna_jax.doe.load` reads back and `dyna_jax.doe.export` writes.

    Attributes
    ----------
    design : Design
        The points; ``results.samples`` is ``design.samples``.
    outputs : dict[str, array [n, ...]]
        The outputs kept at every point: in memory, or memory-mapped ``.npy`` files of the results
        folder (read on demand, so a large study does not fill the RAM).
    gradients : dict[str, dict[str, array [n, ...]]] or None
        ``gradients[output][parameter]``: derivative of each output with respect to each parameter.
    selection : dict or None
        The choice of outputs, as JSON (None: every quantity the model returns).
    info : dict
        Provenance: model name, versions, dates, batch size, computing time, user metadata, folder.
    done : bool array [n]
        Points computed; the others (an interrupted run) hold no result.
    """

    design: Design
    outputs: dict
    gradients: dict | None = None
    selection: dict | None = None
    info: dict = field(default_factory=dict)
    done: np.ndarray | None = None

    def __post_init__(self):
        if self.done is None:
            self.done = np.ones(len(self.design), dtype=bool)

    @property
    def samples(self) -> dict:
        """The physical values of the parameters of the points: ``design.samples``."""
        return self.design.samples

    @property
    def complete(self) -> bool:
        """True when every point has its results (``done`` is true everywhere)."""
        return bool(np.all(self.done))

    @property
    def nbytes(self) -> int:
        """The size in bytes of the outputs and gradients held here."""
        return sum(a.nbytes for a in _leaves(self.outputs, self.gradients))

    def __len__(self) -> int:
        return len(self.design)

    def __getitem__(self, name: str):
        return self.outputs[name]

    def __repr__(self) -> str:
        shapes = ", ".join(f"{k}{list(v.shape[1:])}" for k, v in self.outputs.items())
        status = "complete" if self.complete else f"partial {int(np.sum(self.done))}/{len(self)}"
        where = self.info.get("store") or "memory"
        grads = f", gradients wrt {list(self.design.names)}" if self.gradients else ""
        return (f"Results({len(self)} points of {list(self.design.names)}; outputs {shapes}{grads}; "
                f"{status}; {_size(self.nbytes)} in {where})")

    def table(self) -> dict:
        """Return the flat columns ``{name: [n]}``: parameters, outputs (``f[0]``) and gradients (``d(f[0])/d(E)``).

        Points not computed hold NaN. Ready for ``pandas.DataFrame(results.table())`` or a CSV file.

        Returns
        -------
        dict
            One column [n] per scalar; an array output gives one column per entry.
        """
        arrays = [(name, self.samples[name]) for name in self.design.names]
        arrays += list(self.outputs.items())
        for out, per in (self.gradients or {}).items():
            arrays += [(f"d({out})/d({p})", a) for p, a in per.items()]
        widths = {name: int(np.prod(a.shape[1:], dtype=np.int64)) for name, a in arrays}
        if sum(widths.values()) > MAX_COLUMNS:
            widest = max(widths, key=widths.get)
            raise ValueError(f"the table would have {sum(widths.values())} columns ({widest!r}: {widths[widest]}); "
                             "keep wide outputs as arrays, or choose fewer values with outputs=/Select")
        columns = {}
        for name, a in arrays:
            a = np.asarray(a)
            if np.iscomplexobj(a):
                raise ValueError(f"{name!r} is complex: return its real and imaginary parts, or its modulus")
            a = np.where(self.done.reshape((-1,) + (1,) * (a.ndim - 1)), a.astype(np.float64), np.nan)
            if a.ndim == 1:
                columns[name] = a
            for index in np.ndindex(a.shape[1:]) if a.ndim > 1 else ():
                label = name.replace(")/d(", f"[{','.join(map(str, index))}])/d(", 1) if name.startswith("d(") \
                    else f"{name}[{','.join(map(str, index))}]"
                columns[label] = a[(slice(None),) + index]
        return columns

    def where(self, index: np.ndarray) -> "Results":
        """Return the results at some points, in memory (a results folder reads only those rows).

        Parameters
        ----------
        index : array of bool [n] or of int
            A mask, or the indices of the points.

        Returns
        -------
        Results
            The chosen points, in the order of ``index``, as arrays in memory.
        """
        index = np.asarray(index)
        index = np.flatnonzero(index) if index.dtype == bool else index.astype(np.int64).reshape(-1)
        d = self.design
        design = replace(d, unit=None if d.unit is None else np.asarray(d.unit)[index],
                         samples={k: np.asarray(v)[index] for k, v in d.samples.items()},
                         settings={**d.settings, "selected_from": len(d)})
        take = lambda a: np.asarray(a[index])  # noqa: E731
        gradients = None if self.gradients is None else \
            {o: {p: take(a) for p, a in per.items()} for o, per in self.gradients.items()}
        return Results(design, {k: take(a) for k, a in self.outputs.items()}, gradients, self.selection,
                       {**self.info, "store": None}, np.asarray(self.done)[index])


def _leaves(outputs: dict, gradients: dict | None) -> list:
    return list(outputs.values()) + [a for per in (gradients or {}).values() for a in per.values()]


def _size(nbytes: int) -> str:
    for unit in ("B", "kB", "MB", "GB"):
        if nbytes < 1000 or unit == "GB":
            return f"{nbytes:.0f} {unit}" if unit == "B" else f"{nbytes:.1f} {unit}"
        nbytes /= 1000
    return ""
