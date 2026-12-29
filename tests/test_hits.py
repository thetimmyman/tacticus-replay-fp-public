"""Coalescing damage rows into the numbers a viewer reads.

The corpus is the argument for every decision here: 764 rows in one replay, up
to 74 of them against a single unit in a single beat.
"""

from __future__ import annotations

from replay_fp.clock import Beat
from replay_fp.hits import Hit, beat_hits, project, total_damage
from replay_fp.schema import Keyframe


def _damage(target: str, amount: int, *, crit: bool = False, remaining: int = 100) -> Keyframe:
    return Keyframe(
        seq=0,
        turn=1,
        kind="damage",
        actor="attacker",
        target=target,
        data={
            "damage": amount,
            "final_damage": amount,
            "is_crit": crit,
            "remaining_hp": remaining,
            "was_overkill": remaining <= 0,
        },
    )


def _beat(*events: Keyframe, duration: float = 1.0) -> Beat:
    lead = Keyframe(seq=0, turn=1, kind="ability", actor="attacker", target=None, data={})
    return Beat(index=0, turn=1, t_start=10.0, duration=duration, lead=lead, events=list(events))


def test_many_rows_on_one_target_become_one_number() -> None:
    """A multi-hit weapon resolves hit by hit — seventy-four rows against one
    Barbgaunt in the real corpus. Seventy-four floating numbers over one model
    is not detail, and it hides everyone else the same ability hit."""
    beat = _beat(*[_damage("gaunt", 100) for _ in range(74)])
    hits = beat_hits(beat)
    assert len(hits) == 1
    assert hits[0].amount == 7400


def test_each_victim_of_a_blast_gets_its_own_number() -> None:
    beat = _beat(_damage("a", 10), _damage("b", 20), _damage("c", 30))
    assert [(h.target, h.amount) for h in beat_hits(beat)] == [
        ("a", 10),
        ("b", 20),
        ("c", 30),
    ]


def test_nothing_is_lost_or_invented_in_the_coalescing() -> None:
    """The projection is a regrouping, so its total must be the timeline's."""
    rows = [_damage("a", 7), _damage("b", 11), _damage("a", 13)]
    assert total_damage(beat_hits(_beat(*rows))) == 31


def test_a_crit_anywhere_in_the_group_marks_the_number() -> None:
    beat = _beat(_damage("a", 10), _damage("a", 10, crit=True), _damage("a", 10))
    assert beat_hits(beat)[0].crit is True


def test_lethal_is_decided_by_the_last_row_not_any_row() -> None:
    """An early row in a group can leave the unit alive; only the final blow
    empties the bar. Taking `any` would mark a hit lethal because some middle
    row happened to read zero on a target that survived."""
    survived = _beat(_damage("a", 10, remaining=0), _damage("a", 10, remaining=40))
    killed = _beat(_damage("a", 10, remaining=40), _damage("a", 10, remaining=0))
    assert beat_hits(survived)[0].lethal is False
    assert beat_hits(killed)[0].lethal is True


def test_a_hit_that_took_nothing_off_is_not_shown() -> None:
    """A resisted or fully absorbed hit is real. A floating "0" is worse than
    silence — it reads as a rendering fault, not as a mechanic."""
    assert beat_hits(_beat(_damage("a", 0))) == []


def test_numbers_land_after_the_swing_not_on_it() -> None:
    """`Beat.offset_of` puts resolutions in the second half so cause reads
    before effect; a number on the swing reads as a miss."""
    beat = _beat(_damage("a", 10), _damage("b", 10), duration=2.0)
    hits = beat_hits(beat)
    assert all(hit.t >= beat.t_start + beat.duration * 0.5 for hit in hits)


def test_several_victims_stagger_but_one_victims_rows_do_not() -> None:
    """Different targets arrive in turn, which reads as a sweep. One target's
    rows are a single figure and so have a single moment."""
    beat = _beat(_damage("a", 10), _damage("b", 10), _damage("a", 10), duration=2.0)
    hits = {hit.target: hit.t for hit in beat_hits(beat)}
    assert hits["a"] != hits["b"]


def test_a_beat_that_resolves_nothing_projects_an_empty_list() -> None:
    """Thirty of seventy-eight beats in one replay are moves. The renderer
    should need no special case for them."""
    assert project([_beat()]) == [[]]


def test_flags_are_omitted_when_false() -> None:
    """700 hits carrying `"crit": false` is mostly the word "false"."""
    assert Hit(t=1.0, target="a", amount=5).to_dict() == {"t": 1.0, "target": "a", "amount": 5}
    assert Hit(t=1.0, target="a", amount=5, crit=True).to_dict()["crit"] is True
