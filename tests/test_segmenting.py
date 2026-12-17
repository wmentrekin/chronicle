import numpy as np

from chronicle.transcribe.segmenting import (
    SourceFile,
    Turn,
    locate,
    merge_turns,
    quietest_point,
    speaker_labels,
    split_at_file_boundaries,
    split_turn,
)


def test_merge_turns_joins_short_gaps_from_same_speaker_only():
    raw = [(0.0, 2.0, 0), (2.5, 4.0, 0), (4.2, 6.0, 1), (8.0, 9.0, 1), (9.0, 9.0, 0)]
    assert merge_turns(raw, max_gap=1.0) == [Turn(0, 0.0, 4.0), Turn(1, 4.2, 6.0), Turn(1, 8.0, 9.0)]


def test_merge_turns_sorts_input():
    assert merge_turns([(5.0, 6.0, 1), (0.0, 1.0, 0)]) == [Turn(0, 0.0, 1.0), Turn(1, 5.0, 6.0)]


def test_speaker_labels_follow_first_appearance_and_apply_names():
    turns = [Turn(3, 0, 1), Turn(1, 1, 2), Turn(3, 2, 3), Turn(0, 3, 4)]
    labels = speaker_labels(turns, ["Grandma", " Wyatt "])
    assert labels == {
        3: ("Speaker 1", "Grandma"),
        1: ("Speaker 2", "Wyatt"),
        0: ("Speaker 3", "Speaker 3"),
    }


def test_split_at_file_boundaries_keeps_each_turn_in_one_file():
    sources = [SourceFile("a.wav", 0.0, 10.0), SourceFile("b.wav", 10.0, 10.0)]
    turns = [Turn(0, 8.0, 12.0), Turn(1, 12.0, 15.0)]
    assert split_at_file_boundaries(turns, sources) == [Turn(0, 8.0, 10.0), Turn(0, 10.0, 12.0), Turn(1, 12.0, 15.0)]


def test_locate_maps_session_time_to_file_time():
    sources = [SourceFile("a.wav", 0.0, 10.0), SourceFile("b.wav", 10.0, 5.0)]
    assert locate(3.0, sources) == (0, 3.0)
    assert locate(12.5, sources) == (1, 2.5)
    assert locate(99.0, sources) == (1, 89.0)


def test_split_turn_without_audio_cuts_on_the_limit():
    assert split_turn(Turn(0, 0.0, 130.0), None, 16_000, max_len=60) == [(0.0, 60.0), (60.0, 120.0), (120.0, 130.0)]
    assert split_turn(Turn(0, 5.0, 20.0), None, 16_000, max_len=60) == [(5.0, 20.0)]


def test_split_turn_prefers_a_quiet_moment():
    sr = 1_000
    audio = np.ones(100 * sr, dtype=np.float32) * 0.5
    audio[52 * sr:int(52.3 * sr)] = 0.0  # a pause at 52 s, inside the search window
    pieces = split_turn(Turn(0, 0.0, 100.0), audio, sr, max_len=60, search=15)
    assert 52.0 <= pieces[0][1] <= 52.3
    assert pieces[1][0] == pieces[0][1]
    assert all(end - start <= 60 for start, end in pieces)


def test_quietest_point_handles_tiny_windows():
    assert quietest_point(np.zeros(10, dtype=np.float32), 16_000, 0.0, 0.0001) == 0.0001
