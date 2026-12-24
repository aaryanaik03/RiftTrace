import json
import traceback
from datetime import datetime, timezone

import pandas as pd
import pytest

from src.data import event_parser


def test_envelope_records_preserve_order_empty_envelopes_and_repeated_sequences():
    first_event = {"kind": "start", "payload": {"team": "fictional-a"}}
    second_event = {"kind": "reversal", "reversal": True}
    third_event = {"kind": "score", "value": 3}
    envelopes = [
        {
            "feed_series": "series-a",
            "feed_time": "2026-04-03T11:12:13Z",
            "feed_order": 1,
            "additional_context": {"origin": ["synthetic"]},
            "events": [first_event, second_event],
        },
        {
            "feed_series": "series-a",
            "feed_time": "2026-04-03T11:12:14+00:00",
            "feed_order": 1,
            "events": [],
        },
        {
            "feed_series": "series-a",
            "feed_time": "2026-04-03T11:12:15Z",
            "feed_order": 1,
            "events": [third_event],
        },
    ]

    records = list(
        event_parser.iter_envelope_records(
            envelopes,
            series_id_field="feed_series",
            timestamp_field="feed_time",
            sequence_field="feed_order",
        )
    )

    assert len(records) == 3
    assert [record.envelope_position for record in records] == [0, 1, 2]
    assert [record.sequence_number for record in records] == [1, 1, 1]
    assert [len(record.events) for record in records] == [2, 0, 1]
    assert [record.envelope_series_id for record in records] == [
        "series-a",
        "series-a",
        "series-a",
    ]
    assert [
        item.event_position
        for record in records
        for item in record.events
    ] == [0, 1, 0]
    assert [
        item.event
        for record in records
        for item in record.events
    ] == [first_event, second_event, third_event]
    assert records[0].events[0].event is first_event
    assert records[0].events[1].event is second_event
    assert records[0].envelope is envelopes[0]
    assert records[0].envelope["events"][0] is first_event
    assert records[0].envelope["additional_context"] is envelopes[0]["additional_context"]
    assert records[0].events[1].event["reversal"] is True
    assert records[0].events[0].envelope_series_id == "series-a"
    assert records[0].events[0].original_timestamp == "2026-04-03T11:12:13Z"
    assert records[0].events[0].timestamp_utc == datetime(
        2026, 4, 3, 11, 12, 13, tzinfo=timezone.utc
    )
    assert records[0].events[0].sequence_number == 1
    assert records[0].events[0].envelope_position == 0
    assert records[0].events[0].event_position == 0


def test_envelope_records_keep_original_and_parsed_utc_timestamps():
    aware_timestamp = datetime.fromisoformat("2026-04-03T12:12:13+01:00")
    envelopes = [
        {
            "sid": "series-b",
            "time": "2026-04-03T11:12:13Z",
            "seq": 1,
            "events": [],
        },
        {"sid": "series-b", "time": aware_timestamp, "seq": 2, "events": []},
        {
            "sid": "series-b",
            "time": datetime(2026, 4, 3, 11, 12, 13),
            "seq": 3,
            "events": [],
        },
        {"sid": "series-b", "time": "not-a-timestamp", "seq": 4, "events": []},
        {"sid": "series-b", "time": None, "seq": 5, "events": []},
        {"sid": "series-b", "seq": 6, "events": []},
    ]

    records = list(
        event_parser.iter_envelope_records(
            envelopes,
            series_id_field="sid",
            timestamp_field="time",
            sequence_field="seq",
        )
    )

    assert records[0].original_timestamp == "2026-04-03T11:12:13Z"
    assert records[0].timestamp_utc == datetime(2026, 4, 3, 11, 12, 13, tzinfo=timezone.utc)
    assert records[1].original_timestamp is aware_timestamp
    assert records[1].timestamp_utc == datetime(2026, 4, 3, 11, 12, 13, tzinfo=timezone.utc)
    assert records[2].timestamp_utc == datetime(2026, 4, 3, 11, 12, 13, tzinfo=timezone.utc)
    assert records[3].original_timestamp == "not-a-timestamp"
    assert records[3].timestamp_utc is None
    assert records[4].original_timestamp is None
    assert records[4].timestamp_utc is None
    assert records[5].original_timestamp is None
    assert records[5].timestamp_utc is None


def test_missing_events_field_is_rejected_but_empty_events_are_preserved():
    missing_events = {
        "sid": "fictional-series-marker",
        "time": "2026-04-03T11:12:13Z",
        "seq": 1,
        "private_extra": "must-not-be-echoed",
    }
    empty_events = {
        "sid": "series-empty",
        "time": "2026-04-03T11:12:13Z",
        "seq": 2,
        "events": [],
        "private_extra": "preserved",
    }

    with pytest.raises(ValueError) as error:
        list(
            event_parser.iter_envelope_records(
                [missing_events],
                series_id_field="sid",
                timestamp_field="time",
                sequence_field="seq",
            )
        )

    assert str(error.value) == (
        "Envelope at position 0 is missing its configured events field."
    )
    assert "fictional-series-marker" not in str(error.value)
    assert "must-not-be-echoed" not in str(error.value)

    record = next(
        event_parser.iter_envelope_records(
            [empty_events],
            series_id_field="sid",
            timestamp_field="time",
            sequence_field="seq",
        )
    )
    assert record.envelope is empty_events
    assert record.events == ()
    assert record.envelope["private_extra"] == "preserved"


def test_record_representations_do_not_include_source_values_or_event_payloads():
    record = next(
        event_parser.iter_envelope_records(
            [
                {
                    "sid": "private-series-marker",
                    "time": "2026-04-03T11:12:13Z",
                    "seq": "private-sequence-marker",
                    "events": [{"private-payload-marker": "hidden"}],
                }
            ],
            series_id_field="sid",
            timestamp_field="time",
            sequence_field="seq",
        )
    )

    assert "private-series-marker" not in repr(record)
    assert "private-sequence-marker" not in repr(record)
    assert "private-payload-marker" not in repr(record.events[0])
    assert record.events[0].event["private-payload-marker"] == "hidden"


def test_malformed_envelopes_and_events_raise_sanitized_errors():
    with pytest.raises(ValueError) as envelope_error:
        list(
            event_parser.iter_envelope_records(
                [{"sid": "do-not-echo"}],
                series_id_field="sid",
                timestamp_field="time",
                sequence_field="seq",
            )
        )
    assert "do-not-echo" not in str(envelope_error.value)
    assert envelope_error.value.__cause__ is None

    with pytest.raises(ValueError) as event_error:
        list(
            event_parser.iter_envelope_records(
                [
                    {
                        "sid": "series-c",
                        "time": None,
                        "seq": 1,
                        "events": [{"private-payload-marker": "do-not-echo"}, None],
                    }
                ],
                series_id_field="sid",
                timestamp_field="time",
                sequence_field="seq",
            )
        )
    assert "do-not-echo" not in str(event_error.value)
    assert event_error.value.__cause__ is None
    assert event_error.value.__context__ is None


def test_source_iterator_errors_are_sanitized_without_chained_raw_input(monkeypatch):
    sensitive_line = '{"private-json-marker":"never-expose-this"}'

    def broken_reader(series_id):
        try:
            raise json.JSONDecodeError("Invalid JSON", sensitive_line, 1)
        except json.JSONDecodeError as error:
            raise ValueError("Invalid JSON at line 7") from error
        yield  # Make this a generator, like the existing envelope reader.

    monkeypatch.setattr(event_parser, "read_series_envelopes", broken_reader)
    envelopes = event_parser.read_series_envelopes("synthetic-series")

    with pytest.raises(ValueError) as error:
        list(
            event_parser.iter_envelope_records(
                envelopes,
                series_id_field="sid",
                timestamp_field="time",
                sequence_field="seq",
            )
        )

    assert str(error.value) == "Unable to read envelope input at line 7."
    assert error.value.__cause__ is None
    assert error.value.__context__ is None
    formatted_error = "".join(
        traceback.format_exception(
            type(error.value), error.value, error.value.__traceback__
        )
    )
    assert "private-json-marker" not in formatted_error
    assert "never-expose-this" not in formatted_error


def test_existing_public_event_helpers_keep_their_legacy_behavior(monkeypatch):
    envelopes = [
        {"events": [{"type": "start"}, "ignored", {"type": "score"}]},
        {"events": [{"type": "start"}]},
    ]
    monkeypatch.setattr(event_parser, "read_series_envelopes", lambda series_id: iter(envelopes))

    assert list(event_parser.iter_series_events("synthetic-series")) == [
        {"type": "start"},
        {"type": "score"},
        {"type": "start"},
    ]
    assert event_parser.classify_event_types("synthetic-series") == {"start": 2, "score": 1}
    assert event_parser.inspect_series_structure("synthetic-series") == {
        "series_id": "synthetic-series",
        "envelopes": 2,
        "total_events": 3,
        "event_types": 2,
    }


def _mock_series_index(monkeypatch, tmp_path, series_ids, files):
    for relative_path in set(files):
        (tmp_path / relative_path).touch()

    index = pd.DataFrame({"series_id": series_ids, "file": files})
    monkeypatch.setattr(event_parser, "load_series_index", lambda: index)
    monkeypatch.setattr(event_parser, "GRID_ROOT", tmp_path)


@pytest.mark.parametrize(
    ("indexed_id", "caller_id"),
    [(42, 42), (42, "42"), ("42", 42), ("42", "42")],
)
def test_get_series_file_matches_integer_and_string_ids(
    monkeypatch, tmp_path, indexed_id, caller_id
):
    _mock_series_index(monkeypatch, tmp_path, [indexed_id], ["feed.zst"])

    assert event_parser.get_series_file(caller_id) == tmp_path / "feed.zst"


def test_get_series_file_keeps_leading_zero_ids_distinct(monkeypatch, tmp_path):
    _mock_series_index(
        monkeypatch,
        tmp_path,
        ["42", "042"],
        ["feed-42.zst", "feed-042.zst"],
    )

    assert event_parser.get_series_file("42") == tmp_path / "feed-42.zst"
    assert event_parser.get_series_file("042") == tmp_path / "feed-042.zst"


def test_get_series_file_rejects_distinct_index_representations_with_same_text(
    monkeypatch, tmp_path
):
    _mock_series_index(
        monkeypatch,
        tmp_path,
        [42, "42"],
        ["integer-feed.zst", "string-feed.zst"],
    )

    with pytest.raises(ValueError, match="ambiguous ID representations"):
        event_parser.get_series_file(42)


def test_get_series_file_preserves_first_match_for_identical_index_ids(
    monkeypatch, tmp_path
):
    _mock_series_index(
        monkeypatch,
        tmp_path,
        [42, 42],
        ["first-feed.zst", "second-feed.zst"],
    )

    assert event_parser.get_series_file("42") == tmp_path / "first-feed.zst"


@pytest.mark.parametrize("caller_id", [None, pd.NA, float("nan"), "", "   "])
def test_get_series_file_rejects_missing_caller_ids(monkeypatch, caller_id):
    monkeypatch.setattr(
        event_parser,
        "load_series_index",
        lambda: pytest.fail("Missing caller IDs must be rejected before index loading."),
    )

    with pytest.raises(ValueError, match="must not be missing"):
        event_parser.get_series_file(caller_id)


@pytest.mark.parametrize("caller_id", [42.0, 42.5])
def test_get_series_file_explicitly_rejects_float_caller_ids(monkeypatch, caller_id):
    monkeypatch.setattr(
        event_parser,
        "load_series_index",
        lambda: pytest.fail("Float caller IDs must be rejected before index loading."),
    )

    with pytest.raises(TypeError, match="floating-point"):
        event_parser.get_series_file(caller_id)