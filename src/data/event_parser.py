
import json
import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from numbers import Integral
from pathlib import Path
import pandas as pd
from compression import zstd

from src.data.grid_loader import GRID_ROOT, load_series_index


@dataclass(frozen=True, repr=False)
class EventRecord:
    """An event with its original envelope context and source positions."""

    envelope_series_id: object
    original_timestamp: object
    timestamp_utc: object
    sequence_number: object
    envelope_position: int
    event_position: int
    event: dict

    def __repr__(self):
        return (
            "EventRecord("
            f"envelope_position={self.envelope_position}, "
            f"event_position={self.event_position})"
        )


@dataclass(frozen=True, repr=False)
class EnvelopeRecord:
    """An envelope and its ordered events, including empty envelopes."""

    envelope_series_id: object
    original_timestamp: object
    timestamp_utc: object
    sequence_number: object
    envelope_position: int
    envelope: dict
    events: tuple

    def __repr__(self):
        return (
            "EnvelopeRecord("
            f"envelope_position={self.envelope_position}, "
            f"event_count={len(self.events)})"
        )


def _parse_utc_timestamp(value):
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        timestamp_text = value.strip()
        if not timestamp_text:
            return None
        if timestamp_text.endswith(("Z", "z")):
            timestamp_text = f"{timestamp_text[:-1]}+00:00"
        try:
            parsed = datetime.fromisoformat(timestamp_text)
        except ValueError:
            return None
    else:
        return None

    try:
        if parsed.utcoffset() is None:
            return parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    except Exception:
        return None


def _new_envelope_iterator(envelopes):
    try:
        return iter(envelopes), True
    except Exception:
        return None, False


def _next_envelope(iterator):
    try:
        return "value", next(iterator), None
    except StopIteration:
        return "end", None, None
    except Exception as error:
        line_number = None
        try:
            match = re.fullmatch(r"Invalid JSON at line ([1-9][0-9]*)", str(error))
            if match:
                line_number = int(match.group(1))
        except Exception:
            pass
        return "error", None, line_number


def iter_envelope_records(
    envelopes,
    *,
    series_id_field,
    timestamp_field,
    sequence_field,
    events_field="events",
):
    """Yield ordered envelope records from an iterable of envelope mappings.

    Source field names for envelope metadata are explicit so this API does not
    assume a source schema. Each record retains its original envelope mapping
    by reference. Missing event lists and malformed entries fail with fixed
    messages that do not include source values.
    """

    field_names = (series_id_field, timestamp_field, sequence_field, events_field)
    if any(not isinstance(name, str) or not name.strip() for name in field_names):
        raise ValueError("Configured envelope field names must be non-empty strings.")
    if len(set(field_names)) != len(field_names):
        raise ValueError("Configured envelope field names must be distinct.")

    envelope_iterator, iterator_created = _new_envelope_iterator(envelopes)
    if not iterator_created:
        raise ValueError("Envelope input could not be read.")

    envelope_position = 0
    while True:
        status, envelope, source_line_number = _next_envelope(envelope_iterator)
        if status == "end":
            break
        if status == "error":
            if source_line_number is None:
                raise ValueError("Unable to read envelope input.")
            raise ValueError(
                f"Unable to read envelope input at line {source_line_number}."
            )

        if not isinstance(envelope, dict):
            raise ValueError(
                f"Envelope at position {envelope_position} must be a dictionary."
            )
        if any(
            field_name not in envelope
            for field_name in (series_id_field, sequence_field)
        ):
            raise ValueError(
                f"Envelope at position {envelope_position} is missing a configured metadata field."
            )

        if events_field not in envelope:
            raise ValueError(
                f"Envelope at position {envelope_position} is missing its configured events field."
            )
        event_values = envelope[events_field]
        if not isinstance(event_values, list):
            raise ValueError(
                f"Envelope events at position {envelope_position} must be a list."
            )

        series_id = envelope[series_id_field]
        original_timestamp = envelope.get(timestamp_field)
        timestamp_utc = _parse_utc_timestamp(original_timestamp)
        sequence_number = envelope[sequence_field]
        event_records = []

        for event_position, event in enumerate(event_values):
            if not isinstance(event, dict):
                raise ValueError(
                    f"Envelope at position {envelope_position} contains a non-dictionary event at position {event_position}."
                )
            event_records.append(
                EventRecord(
                    envelope_series_id=series_id,
                    original_timestamp=original_timestamp,
                    timestamp_utc=timestamp_utc,
                    sequence_number=sequence_number,
                    envelope_position=envelope_position,
                    event_position=event_position,
                    event=event,
                )
            )

        yield EnvelopeRecord(
            envelope_series_id=series_id,
            original_timestamp=original_timestamp,
            timestamp_utc=timestamp_utc,
            sequence_number=sequence_number,
            envelope_position=envelope_position,
            envelope=envelope,
            events=tuple(event_records),
        )
        envelope_position += 1


def get_series_file(series_id):
    """Find a series file using exact string representations of supported IDs."""

    if _is_missing_identifier(series_id):
        raise ValueError("Series ID must not be missing.")
    if isinstance(series_id, bool) or not isinstance(series_id, (str, Integral)):
        raise TypeError(
            "Series ID must be a string or integer; floating-point and other types are unsupported."
        )

    series_id_text = str(series_id)
    series = load_series_index()
    matching_positions = []
    matching_representations = set()

    for position, indexed_id in enumerate(series["series_id"]):
        if _is_missing_identifier(indexed_id):
            continue
        if str(indexed_id) == series_id_text:
            matching_positions.append(position)
            matching_representations.add((type(indexed_id), repr(indexed_id)))

    if len(matching_representations) > 1:
        raise ValueError("Series index contains ambiguous ID representations.")
    if not matching_positions:
        raise ValueError("Series ID was not found.")

    relative_path = series.iloc[matching_positions[0]]["file"]
    file_path = GRID_ROOT / relative_path

    if not file_path.exists():
        raise FileNotFoundError(file_path)

    return file_path


def _is_missing_identifier(value):
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def read_series_envelopes(series_id):
    """Read JSON envelopes from a compressed GRID event file."""

    file_path = get_series_file(series_id)

    with zstd.open(file_path, "rt", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                yield json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON at line {line_number}"
                ) from error


def iter_series_events(series_id):
    """Yield individual events from all envelopes."""

    for envelope in read_series_envelopes(series_id):
        events = envelope.get("events", [])

        if isinstance(events, list):
            for event in events:
                if isinstance(event, dict):
                    yield event


def inspect_series_structure(series_id):
    """Return a summary without displaying raw event contents."""

    event_counts = Counter()
    envelope_count = 0
    total_events = 0

    for envelope in read_series_envelopes(series_id):
        envelope_count += 1

        for event in envelope.get("events", []):
            if not isinstance(event, dict):
                continue

            event_counts[event.get("type", "Unknown")] += 1
            total_events += 1

    return {
        "series_id": series_id,
        "envelopes": envelope_count,
        "total_events": total_events,
        "event_types": len(event_counts),
    }

def classify_event_types(series_id):
    """Count event categories without exposing raw event records."""

    event_counts = Counter()

    for event in iter_series_events(series_id):
        event_type = event.get("type", "Unknown")
        event_counts[event_type] += 1

    return dict(event_counts)