"""What landed on whom, and when — the numbers a fight is actually about.

The timeline carries 764 damage rows for one 93-second replay and the renderer
saw none of them. Units lost health and the bar over their head moved, which
says *that* something happened and never *what*: no amount, no crit, no sense
of whether a swing was the one that killed.

Two decisions shape this, and both come from looking at the data rather than
from taste:

**Rows are coalesced per target per beat.** A single ability can produce
seventy-four damage rows against one unit — a multi-hit weapon resolving hit by
hit. Seventy-four numbers stacked over one Barbgaunt is not detail, it is
noise, and it hides the seven other units the same ability hit. One number per
victim per beat is the readable unit, and it is also the honest one: it is
exactly what that unit lost in that moment.

**Timing comes from the beat, not from the event.** :meth:`clock.Beat.offset_of`
already spreads a beat's resolutions across its second half so the cause reads
before the effect. A number that appears on the swing rather than the impact
reads as a miss, so hits inherit that spread — and a target's number lands with
its *first* row, so several victims of one blast stagger while one victim's
seventy-four arrive together.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Sequence


@dataclass(frozen=True, slots=True)
class Hit:
    """One unit's total loss in one beat, at the moment it should read."""

    t: float
    target: str
    amount: int
    #: Any row in the group was a critical.
    crit: bool = False
    #: This is the group that took the unit to zero.
    lethal: bool = False

    def to_dict(self) -> dict[str, Any]:
        entry: dict[str, Any] = {
            "t": round(self.t, 4),
            "target": self.target,
            "amount": self.amount,
        }
        # Flags are omitted when false: they are rare, and a bundle carrying
        # `"crit": false` on 700 hits is mostly the word "false".
        if self.crit:
            entry["crit"] = True
        if self.lethal:
            entry["lethal"] = True
        return entry


def beat_hits(beat: Any) -> list[Hit]:
    """Coalesce one beat's damage into a hit per target, in landing order."""
    groups: dict[str, list] = {}
    first_positions: dict[str, int] = {}
    for position, event in enumerate(beat.events):
        if event.kind == "damage" and event.target:
            target_key = str(event.target)
            if target_key not in groups:
                groups[target_key] = [event]
                first_positions[target_key] = position
            else:
                groups[target_key].append(event)

    out: list[Hit] = []
    for target, rows in groups.items():
        amount = sum(int((row.data or {}).get("final_damage", 0) or 0) for row in rows)
        if amount <= 0:
            # A row that took nothing off is a resisted or absorbed hit. It is
            # real, and a floating "0" over a unit is worse than silence.
            continue
        first_pos = first_positions[target]
        t = beat.offset_at(first_pos) if hasattr(beat, "offset_at") else beat.offset_of(rows[0])
        out.append(
            Hit(
                t=t,
                target=target,
                amount=amount,
                crit=any(bool((row.data or {}).get("is_crit")) for row in rows),
                # The LAST row decides: an earlier one in the same group can
                # leave the unit alive and only the final blow empties the bar.
                lethal=int((rows[-1].data or {}).get("remaining_hp", 1) or 0) <= 0,
            )
        )
    out.sort(key=lambda hit: (hit.t, hit.target))
    return out


def project(beats: Iterable[Any]) -> list[list[dict[str, Any]]]:
    """Every beat's hits, as the bundle carries them."""
    return [[hit.to_dict() for hit in beat_hits(beat)] for beat in beats]


def total_damage(hits: Sequence[Hit]) -> int:
    """Sum of a hit list — used to check a projection against the timeline."""
    return sum(hit.amount for hit in hits)
