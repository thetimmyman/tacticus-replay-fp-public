"""Decoding Mecanim clips, and the linear algebra underneath.

The clip format is undocumented and was reconstructed from the bytes. These
tests pin the parts of that reconstruction that would otherwise be one
plausible guess among several — especially the ones where a wrong answer still
produces a clip that decodes cleanly and animates nonsense.
"""

from __future__ import annotations

import math
import struct

import pytest

from replay_fp.mecanim import (
    BIND_POSITION,
    BIND_ROTATION,
    BIND_SCALE,
    Clip,
    CubicKey,
    decode_clip,
    decode_streamed,
    layout,
    sample_streamed,
    total_curves,
)
from replay_fp.transform3d import (
    IDENTITY,
    from_trs,
    inverse,
    mirror_x_matrix,
    mirror_x_point,
    mirror_x_quat,
    multiply,
    transform_point,
)

# --- curve layout -----------------------------------------------------------


def test_each_attribute_claims_the_right_number_of_curves() -> None:
    """A quaternion is four curves and a position is three.

    Get this wrong and every binding after the first is reading somebody
    else's numbers — which decodes without complaint.
    """
    bindings = layout(
        [
            {"path": 10, "attribute": BIND_POSITION},
            {"path": 10, "attribute": BIND_ROTATION},
            {"path": 10, "attribute": BIND_SCALE},
        ]
    )
    assert [b.first_curve for b in bindings] == [0, 3, 7]
    assert total_curves(bindings) == 10


def test_an_unknown_attribute_claims_a_single_curve() -> None:
    bindings = layout([{"path": 1, "attribute": 99}, {"path": 1, "attribute": BIND_POSITION}])
    assert [b.first_curve for b in bindings] == [0, 1]


# --- the streamed section ---------------------------------------------------


def _stream(frames: list[tuple[float, list[tuple[int, tuple]]]]) -> list[int]:
    """Pack frames the way Unity does, so the decoder is tested on real bytes."""
    words: list[int] = []
    for time, keys in frames:
        words.append(struct.unpack("<I", struct.pack("<f", time))[0])
        words.append(len(keys))
        for index, coeff in keys:
            words.append(index)
            for value in coeff:
                words.append(struct.unpack("<I", struct.pack("<f", value))[0])
    return words


def test_a_streamed_curve_is_a_cubic_in_time_since_its_key() -> None:
    """Verified against the shipped data: evaluating one frame's cubic at the
    next frame's offset reproduces that frame's constant term to 8e-9."""
    words = _stream([(0.0, [(0, (1.0, 2.0, 3.0, 4.0))])])
    curves = decode_streamed(words)
    key = curves[0][0]
    assert key.at(0.0) == pytest.approx(4.0)
    assert key.at(2.0) == pytest.approx(1.0 * 8 + 2.0 * 4 + 3.0 * 2 + 4.0)


def test_sentinel_frames_are_dropped() -> None:
    """Unity brackets the stream with frames at -FLT_MAX and +inf.

    Keeping them means evaluating a cubic across a 3.4e38 gap, which produces
    numbers no float survives — and it happens on the very first sample.
    """
    words = _stream(
        [
            (-3.4028235e38, [(0, (0.0, 0.0, 0.0, 5.0))]),
            (0.0, [(0, (0.0, 0.0, 0.0, 7.0))]),
            (float("inf"), [(0, (0.0, 0.0, 0.0, 9.0))]),
        ]
    )
    curves = decode_streamed(words)
    assert len(curves[0]) == 1
    assert all(math.isfinite(sample_streamed(curves[0], t)) for t in (0.0, 1.0, 100.0))


def test_curves_appear_only_in_frames_where_they_change() -> None:
    """Frame two of the Captain's idle carries 12 keys, not 220."""
    words = _stream(
        [
            (0.0, [(0, (0.0, 0.0, 0.0, 1.0)), (1, (0.0, 0.0, 0.0, 10.0))]),
            (1.0, [(1, (0.0, 0.0, 0.0, 20.0))]),
        ]
    )
    curves = decode_streamed(words)
    assert len(curves[0]) == 1
    assert len(curves[1]) == 2
    # Curve 0 holds its value where it has no key.
    assert sample_streamed(curves[0], 5.0) == pytest.approx(1.0)
    assert sample_streamed(curves[1], 1.0) == pytest.approx(20.0)


def test_sampling_before_the_first_key_holds_it() -> None:
    words = _stream([(1.0, [(0, (0.0, 0.0, 0.0, 3.0))])])
    assert sample_streamed(decode_streamed(words)[0], -5.0) == pytest.approx(3.0)


def test_an_empty_stream_decodes_to_nothing() -> None:
    assert decode_streamed([]) == {}
    assert sample_streamed((), 1.0) == 0.0


def test_a_truncated_stream_raises_rather_than_half_decoding() -> None:
    """Half a clip renders as a unit tearing itself apart, which is far harder
    to recognise as a parse failure than an exception is."""
    words = _stream([(0.0, [(0, (0.0, 0.0, 0.0, 1.0))])])[:-2]
    with pytest.raises(ValueError):
        decode_streamed(words)


# --- the whole clip ---------------------------------------------------------


def _clip(**kwargs) -> Clip:
    base = dict(
        name="test",
        duration=1.0,
        bindings=layout([{"path": 7, "attribute": BIND_POSITION}]),
        streamed={},
        dense=(),
        dense_curves=0,
        dense_frames=0,
        dense_rate=30.0,
        dense_begin=0.0,
        constant=(1.0, 2.0, 3.0),
        streamed_count=0,
    )
    base.update(kwargs)
    return Clip(**base)  # type: ignore[arg-type]


def test_curves_are_addressed_streamed_then_dense_then_constant() -> None:
    """The section order is the whole ballgame: shuffle it and every bone is
    driven by another bone's numbers."""
    clip = _clip(
        bindings=layout([{"path": 7, "attribute": BIND_ROTATION}]),
        streamed={0: [CubicKey(0.0, (0.0, 0.0, 0.0, 11.0))]},
        streamed_count=1,
        dense=(22.0,),
        dense_curves=1,
        dense_frames=1,
        constant=(33.0, 44.0),
    )
    assert clip.value(0, 0.0) == pytest.approx(11.0)
    assert clip.value(1, 0.0) == pytest.approx(22.0)
    assert clip.value(2, 0.0) == pytest.approx(33.0)
    assert clip.value(3, 0.0) == pytest.approx(44.0)


def test_a_constant_curve_holds_for_the_whole_clip() -> None:
    clip = _clip()
    assert clip.value(0, 0.0) == clip.value(0, 99.0) == pytest.approx(1.0)


def test_dense_curves_interpolate_between_samples() -> None:
    clip = _clip(
        bindings=layout([{"path": 7, "attribute": BIND_POSITION}]),
        dense=(0.0, 10.0, 100.0, 0.0, 20.0, 200.0),
        dense_curves=3,
        dense_frames=2,
        dense_rate=1.0,
        constant=(),
    )
    assert clip.value(1, 0.0) == pytest.approx(10.0)
    assert clip.value(1, 0.5) == pytest.approx(15.0)
    assert clip.value(1, 1.0) == pytest.approx(20.0)
    # Past the end it holds, rather than extrapolating off into space.
    assert clip.value(1, 9.0) == pytest.approx(20.0)


def test_a_clip_whose_sections_disagree_with_its_bindings_is_rejected() -> None:
    """They are written by the same exporter and describe the same data, so a
    mismatch means the layout assumption is wrong — and a wrong layout decodes
    cleanly and animates nonsense."""
    tree = {
        "m_Name": "broken",
        "m_MuscleClip": {"m_StopTime": 1.0, "m_Clip": {"data": {
            "m_StreamedClip": {"curveCount": 0, "data": []},
            "m_DenseClip": {"m_CurveCount": 0, "m_FrameCount": 0, "m_SampleArray": []},
            "m_ConstantClip": {"data": [1.0]},
        }}},
        # A quaternion needs four curves; only one is present.
        "m_ClipBindingConstant": {"genericBindings": [{"path": 1, "attribute": BIND_ROTATION}]},
    }
    with pytest.raises(ValueError, match="curves"):
        decode_clip(tree)


def test_moving_paths_ignores_bones_that_only_have_constants() -> None:
    """553 of the Captain's 776 curves never move. Baking a pose per frame for
    all of them triples the output for nothing."""
    clip = _clip(
        bindings=layout(
            [{"path": 1, "attribute": BIND_POSITION}, {"path": 2, "attribute": BIND_POSITION}]
        ),
        streamed={0: [CubicKey(0.0, (0.0, 0.0, 0.0, 1.0))]},
        streamed_count=3,
        constant=(0.0, 0.0, 0.0),
    )
    assert clip.moving_paths() == {1}


def test_a_pose_names_every_bound_bone() -> None:
    clip = _clip(
        bindings=layout(
            [{"path": 5, "attribute": BIND_POSITION}, {"path": 5, "attribute": BIND_ROTATION}],
        ),
        constant=(1.0, 2.0, 3.0, 0.0, 0.0, 0.0, 1.0),
    )
    pose = clip.pose(0.0)
    assert pose[5][BIND_POSITION] == pytest.approx((1.0, 2.0, 3.0))
    assert pose[5][BIND_ROTATION] == pytest.approx((0.0, 0.0, 0.0, 1.0))


# --- transforms -------------------------------------------------------------


def test_matrix_multiply_applies_the_right_hand_side_first() -> None:
    translate = from_trs((10.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), (1.0, 1.0, 1.0))
    scale = from_trs((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0), (2.0, 2.0, 2.0))
    # Scale first, then translate: (1,0,0) -> (2,0,0) -> (12,0,0)
    assert transform_point(multiply(translate, scale), (1.0, 0.0, 0.0)) == pytest.approx(
        (12.0, 0.0, 0.0)
    )


def test_inverse_handles_non_uniform_scale() -> None:
    """The rigid-body shortcut silently skews these — the game scales bones."""
    m = from_trs((1.0, 2.0, 3.0), (0.2, 0.3, 0.1, 0.927), (2.0, 0.5, 3.0))
    round_trip = multiply(m, inverse(m))
    assert round_trip == pytest.approx(IDENTITY, abs=1e-9)


def test_a_singular_matrix_raises_rather_than_returning_nonsense() -> None:
    with pytest.raises(ValueError):
        inverse((0.0,) * 16)


def test_mirroring_a_rotation_matches_mirroring_its_matrix() -> None:
    """The sign rule ``(x, -y, -z, w)`` is not obvious and is easy to get half
    right; a half-right version animates smoothly and bends joints backwards.

    Cross-checked against conjugating the matrix, which is the definition.
    """
    rotation = (0.183, 0.365, 0.548, 0.730)
    position = (1.0, 2.0, 3.0)
    scale = (1.0, 1.0, 1.0)

    by_quat = from_trs(mirror_x_point(position), mirror_x_quat(rotation), scale)
    by_matrix = mirror_x_matrix(from_trs(position, rotation, scale))
    assert by_quat == pytest.approx(by_matrix, abs=1e-6)


def test_mirroring_twice_is_the_identity() -> None:
    m = from_trs((1.0, 2.0, 3.0), (0.2, 0.3, 0.1, 0.927), (1.0, 2.0, 3.0))
    assert mirror_x_matrix(mirror_x_matrix(m)) == pytest.approx(m, abs=1e-12)
