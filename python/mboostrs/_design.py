"""Read the study design a frame's columns imply.

Discovery treats every column as an exchangeable predictor, and the causal
routes take their design from what the caller declares. Neither looks at how
the rows relate to each other. This module does: it finds an entity column
and a time column whose pairs identify the rows (a panel), and the binary
columns that switch on within an entity over time (a treatment adopted at
some point). Callers use the reading to keep an identifier out of smooth
terms and to say when a fitted coefficient is not the effect a reader will
take it for.

The reading is structural. It does not look at column names, so a column
called ``treated`` that never changes within an entity is not a switch, and
a column called ``id`` that does not index the rows together with a time
column is not an entity.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mboostrs._frame import column_names, read_column

__all__ = ["DesignReading", "PanelDesignWarning", "Switch", "read_design"]


class PanelDesignWarning(UserWarning):
    """The rows are repeated measurements of entities over time, and a
    result was computed as though they were independent rows."""


@dataclass(frozen=True)
class Switch:
    """A binary column that changes value within at least one entity."""

    name: str
    #: ``"absorbing"`` when it turns on and stays on in every entity,
    #: ``"reversing"`` when some entity turns it off again.
    pattern: str
    #: Entities in which the column changes value.
    n_switching: int
    #: Entities in which it is on in every observed period.
    n_always: int
    #: Entities in which it is off in every observed period.
    n_never: int
    #: The distinct periods at which it turns on, sorted. Empty for a
    #: reversing switch.
    adoption_periods: tuple = ()

    @property
    def staggered(self) -> bool:
        """Whether entities adopt at more than one period."""
        return self.pattern == "absorbing" and len(self.adoption_periods) > 1


@dataclass(frozen=True)
class DesignReading:
    """What the frame's structure says about its rows.

    ``kind`` is ``"panel"`` when an entity column and a time column identify
    the rows, and ``"cross_section"`` otherwise.
    """

    kind: str = "cross_section"
    entity: str | None = None
    time: str | None = None
    n_entities: int = 0
    n_periods: int = 0
    #: Whether every entity is observed in every period.
    balanced: bool = False
    #: Columns that do not change within an entity (entity attributes).
    entity_constant: tuple[str, ...] = ()
    switches: tuple[Switch, ...] = ()
    notes: tuple[str, ...] = ()

    @property
    def is_panel(self) -> bool:
        return self.kind == "panel"

    def switch(self, name):
        """The :class:`Switch` for column ``name``, or None."""
        return next((s for s in self.switches if s.name == name), None)

    def describe(self) -> str:
        """The reading in one sentence."""
        if not self.is_panel:
            return "rows read as independent: no entity and time columns index them"
        text = (f"panel: {self.n_entities} values of {self.entity!r} observed over "
                f"{self.n_periods} values of {self.time!r}"
                + ("" if self.balanced else ", unbalanced"))
        for s in self.switches:
            if s.pattern == "absorbing":
                when = ("at one period" if len(s.adoption_periods) == 1
                        else f"at {len(s.adoption_periods)} different periods")
                text += (f"; {s.name!r} turns on and stays on in {s.n_switching} "
                         f"entities, {when}")
            else:
                text += f"; {s.name!r} turns on and off within entities"
        return text


#: A time column needs at least this many distinct values.
_MIN_PERIODS = 3


def _codes(column):
    """Integer codes of a column's distinct values, -1 where missing."""
    values = column.values
    missing = np.isnan(values)
    codes = np.full(values.shape, -1, dtype=np.int64)
    if (~missing).any():
        _, inverse = np.unique(values[~missing], return_inverse=True)
        codes[~missing] = inverse
    return codes


def _candidates(columns, n_rows):
    """Columns that could index entities, and columns that could index time.

    Both repeat each value at least twice and have at most half as many
    values as rows. An entity takes whole numbers or labels; a time takes
    ordered values (numbers or dates) with at least three distinct values.
    """
    entities, times = [], []
    for column in columns:
        if column.n_missing:
            continue
        codes = _codes(column)
        counts = np.bincount(codes)
        levels = counts.size
        if levels < 2 or levels > n_rows // 2 or counts.min() < 2:
            continue
        values = column.values
        whole = column.kind != "numeric" or bool(np.all(values == np.round(values)))
        if column.kind in ("numeric", "categorical") and whole:
            entities.append((column, codes))
        if column.ordered and column.kind != "boolean" and levels >= _MIN_PERIODS:
            times.append((column, codes))
    return entities, times


def _constant_within(group_codes, columns, skip):
    """Names of the columns that take one value within every group."""
    constant = []
    n_groups = int(group_codes.max()) + 1
    for column in columns:
        if column.name in skip:
            continue
        codes = _codes(column)
        lo = np.full(n_groups, np.iinfo(np.int64).max)
        hi = np.full(n_groups, np.iinfo(np.int64).min)
        np.minimum.at(lo, group_codes, codes)
        np.maximum.at(hi, group_codes, codes)
        if np.all(lo == hi):
            constant.append(column.name)
    return constant


def _switches(columns, entity_codes, time_values, skip):
    """Binary columns that change value within at least one entity."""
    order = np.lexsort((time_values, entity_codes))
    entity_sorted = entity_codes[order]
    time_sorted = time_values[order]
    starts = np.r_[True, entity_sorted[1:] != entity_sorted[:-1]]
    within = ~starts[1:]
    n_groups = int(entity_codes.max()) + 1
    size = np.bincount(entity_sorted, minlength=n_groups)
    found = []
    for column in columns:
        if column.name in skip or column.n_missing:
            continue
        distinct = np.unique(column.values)
        if distinct.size != 2:
            continue
        on = (column.values == distinct[1]).astype(np.int64)[order]
        step = np.diff(on)
        if not np.any(step[within] != 0):
            continue
        total = np.bincount(entity_sorted, weights=on, minlength=n_groups)
        n_always = int(np.sum(total == size))
        n_never = int(np.sum(total == 0))
        reverses = bool(np.any(step[within] < 0))
        adoption = ()
        if not reverses:
            first_on = np.r_[False, (step == 1) & within]
            adoption = tuple(float(v) for v in np.unique(time_sorted[first_on]))
        found.append(Switch(name=column.name,
                            pattern="reversing" if reverses else "absorbing",
                            n_switching=n_groups - n_always - n_never,
                            n_always=n_always, n_never=n_never,
                            adoption_periods=adoption))
    return found


def _orientation_score(columns, entity, time):
    """How strongly the rows read as ``entity`` observed over ``time``.

    A higher score wins between the two readings of one pair. In order of
    weight: a date column is the time; an unordered label column is the
    entity; columns constant within the entity (its attributes) outnumber
    those constant within the time; a binary column turns on and stays on
    within the entity as time increases.
    """
    e_col, e_codes = entity
    t_col, t_codes = time
    score = 0.0
    if t_col.kind == "datetime":
        score += 100
    if e_col.kind == "categorical" and not e_col.ordered:
        score += 100
    skip = {e_col.name, t_col.name}
    score += 10 * len(_constant_within(e_codes, columns, skip))
    score -= 10 * len(_constant_within(t_codes, columns, skip))
    switches = _switches(columns, e_codes, t_col.values, skip)
    score += sum(1 for s in switches if s.pattern == "absorbing")
    return score


def read_design(data, response=None) -> DesignReading:
    """Read whether the rows of ``data`` form a panel, and what switches in it.

    A panel is an entity column and a time column whose pairs are unique and
    cover every row; the entity has at least two values and the time at least
    three, and each value of both repeats. When several pairs qualify, the
    one with the fewest entity-period cells, the one closest to balanced, is
    used, and the reading's notes say so. ``response`` is left out of the
    search.
    """
    columns = []
    for name in column_names(data):
        if name == response:
            continue
        try:
            columns.append(read_column(data, name))
        except TypeError:
            continue
    if not columns:
        return DesignReading()
    n_rows = int(columns[0].values.shape[0])
    if n_rows < 6:
        return DesignReading()
    entities, times = _candidates(columns, n_rows)
    found = []
    for entity in entities:
        for time in times:
            if entity[0].name == time[0].name:
                continue
            e_codes, t_codes = entity[1], time[1]
            n_t = int(t_codes.max()) + 1
            if np.unique(e_codes * n_t + t_codes).size != n_rows:
                continue
            found.append(((int(e_codes.max()) + 1) * n_t, entity, time))
    if not found:
        return DesignReading()
    found.sort(key=lambda item: item[0])
    _, entity, time = found[0]
    # The same pair read the other way round is the usual tie: a store id
    # and a month index both repeat and both index the rows.
    flipped = [item for item in found if item[1][0].name == time[0].name
               and item[2][0].name == entity[0].name]
    if flipped and (_orientation_score(columns, flipped[0][1], flipped[0][2])
                    > _orientation_score(columns, entity, time)):
        entity, time = flipped[0][1], flipped[0][2]
    pairs = {frozenset((item[1][0].name, item[2][0].name)) for item in found}
    e_col, e_codes = entity
    t_col, t_codes = time
    n_entities = int(e_codes.max()) + 1
    n_periods = int(t_codes.max()) + 1
    skip = {e_col.name, t_col.name}
    notes: tuple[str, ...] = ()
    if len(pairs) > 1:
        notes = ("more than one pair of columns indexes the rows; the reading "
                 f"uses {e_col.name!r} and {t_col.name!r}",)
    return DesignReading(
        kind="panel",
        entity=e_col.name,
        time=t_col.name,
        n_entities=n_entities,
        n_periods=n_periods,
        balanced=n_entities * n_periods == n_rows,
        entity_constant=tuple(_constant_within(e_codes, columns, skip)),
        switches=tuple(_switches(columns, e_codes, t_col.values, skip)),
        notes=notes,
    )
