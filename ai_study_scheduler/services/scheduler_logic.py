"""Deterministic scheduling, availability, validation, and task-weight logic."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta

from models.schemas import (
    StudentProfile,
    StudySession,
    StudyTask,
    Subject,
    Subtask,
    new_id,
)


def time_to_minutes(hhmm: str) -> int:
    h, m = map(int, hhmm.split(":"))
    return h * 60 + m


def minutes_to_time(minutes: int) -> str:
    h, m = divmod(minutes, 60)
    return f"{h:02d}:{m:02d}"


@dataclass
class MinuteSlot:
    session_date: str
    start_min: int
    end_min: int

    @property
    def duration(self) -> int:
        return self.end_min - self.start_min


def subtract_intervals(
    base: list[tuple[int, int]], blocked: list[tuple[int, int]]
) -> list[tuple[int, int]]:
    """Subtract blocked [start, end) intervals from base intervals."""
    result = list(base)
    for b_start, b_end in blocked:
        next_res: list[tuple[int, int]] = []
        for a_start, a_end in result:
            if b_end <= a_start or b_start >= a_end:
                next_res.append((a_start, a_end))
            else:
                if a_start < b_start:
                    next_res.append((a_start, b_start))
                if b_end < a_end:
                    next_res.append((b_end, a_end))
        result = next_res
    return sorted((s, e) for s, e in result if e > s)


def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged = [ordered[0]]
    for s, e in ordered[1:]:
        prev_s, prev_e = merged[-1]
        if s <= prev_e:
            merged[-1] = (prev_s, max(prev_e, e))
        else:
            merged.append((s, e))
    return merged


def get_daily_cap_minutes(profile: StudentProfile, day: date) -> int:
    is_weekend = day.weekday() >= 5
    hours = profile.weekend_daily_hours if is_weekend else profile.weekday_daily_hours
    return max(0, int(round(hours * 60)))


def compute_available_slots(
    profile: StudentProfile, start_date: date, end_date: date
) -> dict[str, list[MinuteSlot]]:
    """Compute net available study slots per ISO date after commitments & blocks."""
    slots_by_date: dict[str, list[MinuteSlot]] = {}
    cur = start_date
    while cur <= end_date:
        iso = cur.isoformat()
        day_name = cur.strftime("%A")

        base_windows = [
            (time_to_minutes(w.start), time_to_minutes(w.end))
            for w in profile.weekly_availability.get(day_name, [])
            if time_to_minutes(w.end) > time_to_minutes(w.start)
        ]
        for ow in profile.one_time_available:
            if ow.date == iso:
                s, e = time_to_minutes(ow.start), time_to_minutes(ow.end)
                if e > s:
                    base_windows.append((s, e))

        merged = merge_intervals(base_windows)

        blocked: list[tuple[int, int]] = []
        for c in profile.commitments:
            if c.day_of_week == day_name:
                cs, ce = time_to_minutes(c.start), time_to_minutes(c.end)
                if ce > cs:
                    blocked.append((cs, ce))
        for uw in profile.one_time_unavailable:
            if uw.date == iso:
                us, ue = time_to_minutes(uw.start), time_to_minutes(uw.end)
                if ue > us:
                    blocked.append((us, ue))

        net = subtract_intervals(merged, blocked)
        slots_by_date[iso] = [MinuteSlot(iso, s, e) for s, e in net]
        cur += timedelta(days=1)
    return slots_by_date


def normalize_subtask_weights(subtasks: list[Subtask]) -> list[Subtask]:
    """Assign workload-based percentage weights summing to exactly 100.00%."""
    if not subtasks:
        return subtasks
    total_mins = sum(max(1, s.estimated_minutes) for s in subtasks)
    raw_weights = [round((max(1, s.estimated_minutes) / total_mins) * 100.0, 2) for s in subtasks]
    diff = round(100.0 - sum(raw_weights), 2)
    if raw_weights:
        max_idx = max(range(len(raw_weights)), key=lambda i: raw_weights[i])
        raw_weights[max_idx] = round(raw_weights[max_idx] + diff, 2)
    for sub, w in zip(subtasks, raw_weights):
        sub.weight_pct = w
    return subtasks


def compute_task_progress(subtasks: list[Subtask]) -> tuple[float, str]:
    """Compute (progress_pct, status) from completed subtasks."""
    if not subtasks:
        return 0.0, "pending"
    pct = round(sum(s.weight_pct for s in subtasks if s.completed), 2)
    pct = min(100.0, max(0.0, pct))
    if pct >= 99.99:
        return 100.0, "completed"
    if pct > 0.0:
        return pct, "in_progress"
    return 0.0, "pending"


def score_task_urgency(task: StudyTask, subject: Subject | None, ref_date: date) -> float:
    """Higher score = scheduled earlier."""
    try:
        dl = date.fromisoformat(task.deadline)
    except ValueError:
        dl = ref_date + timedelta(days=14)
    days_left = max(0, (dl - ref_date).days)
    urgency = max(0.0, 14.0 - days_left) * 1.5
    confidence_penalty = (6 - (subject.confidence if subject else 3)) * 1.2
    return round(task.priority * 2.5 + task.difficulty * 1.5 + confidence_penalty + urgency, 2)


def validate_schedule(
    sessions: list[StudySession],
    profile: StudentProfile,
    tasks: list[StudyTask],
) -> tuple[bool, list[str]]:
    """Validate no overlaps, availability compliance, daily caps, and deadlines."""
    errors: list[str] = []
    if not sessions:
        return True, errors

    dates = [date.fromisoformat(s.session_date) for s in sessions]
    slots_by_date = compute_available_slots(profile, min(dates), max(dates))
    task_map = {t.id: t for t in tasks}
    current = datetime.now()
    current_minute = current.hour * 60 + current.minute

    by_date: dict[str, list[StudySession]] = {}
    for sess in sessions:
        by_date.setdefault(sess.session_date, []).append(sess)

        if (
            sess.status == "scheduled"
            and sess.session_date == current.date().isoformat()
            and time_to_minutes(sess.start_time) < current_minute
        ):
            errors.append(
                f"Session '{sess.title}' starts before the current time on {sess.session_date}."
            )

        # Deadline check
        parent = task_map.get(sess.task_id)
        if parent and sess.session_date > parent.deadline:
            errors.append(
                f"Session '{sess.title}' on {sess.session_date} exceeds task deadline {parent.deadline}."
            )

        # Availability check
        s_min = time_to_minutes(sess.start_time)
        e_min = time_to_minutes(sess.end_time)
        day_slots = slots_by_date.get(sess.session_date, [])
        fits_slot = any(sl.start_min <= s_min and e_min <= sl.end_min for sl in day_slots)
        if not fits_slot:
            errors.append(
                f"Session '{sess.title}' ({sess.session_date} {sess.start_time}-{sess.end_time}) "
                "falls outside available study windows."
            )

    for iso, day_sessions in by_date.items():
        ordered = sorted(day_sessions, key=lambda x: x.start_time)
        total_day_mins = sum(s.duration_minutes for s in ordered)
        cap = get_daily_cap_minutes(profile, date.fromisoformat(iso))
        if total_day_mins > cap:
            errors.append(
                f"Total scheduled time on {iso} ({total_day_mins}m) exceeds daily cap ({cap}m)."
            )
        for i in range(len(ordered) - 1):
            if ordered[i].end_time > ordered[i + 1].start_time:
                errors.append(
                    f"Overlapping sessions on {iso}: '{ordered[i].title}' and '{ordered[i + 1].title}'."
                )

    return len(errors) == 0, errors


def build_schedule_for_tasks(
    profile: StudentProfile,
    tasks: list[StudyTask],
    subjects: list[Subject],
    start_date: date | None = None,
    existing_locked_sessions: list[StudySession] | None = None,
) -> tuple[list[StudySession], list[str]]:
    """Greedily pack remaining task minutes into valid, non-overlapping study slots."""
    current = datetime.now()
    today = start_date or current.date()
    subject_map = {s.id: s for s in subjects}
    locked = existing_locked_sessions or []

    # Determine horizon
    deadlines = [today + timedelta(days=14)]
    for t in tasks:
        try:
            deadlines.append(date.fromisoformat(t.deadline))
        except ValueError:
            pass
    horizon_end = max(max(deadlines), today + timedelta(days=7))
    slots_by_date = compute_available_slots(profile, today, horizon_end)
    if today == current.date():
        current_minute = current.hour * 60 + current.minute + int(bool(current.second or current.microsecond))
        slots_by_date[today.isoformat()] = [
            MinuteSlot(slot.session_date, max(slot.start_min, current_minute), slot.end_min)
            for slot in slots_by_date.get(today.isoformat(), [])
            if slot.end_min > max(slot.start_min, current_minute)
        ]

    # Subtract locked sessions from available slots & track used daily minutes
    used_daily_mins: dict[str, int] = {}
    locked_intervals_by_date: dict[str, list[tuple[int, int]]] = {}
    completed_mins_by_task: dict[str, int] = {}
    for ls in locked:
        used_daily_mins[ls.session_date] = used_daily_mins.get(ls.session_date, 0) + ls.duration_minutes
        locked_intervals_by_date.setdefault(ls.session_date, []).append(
            (time_to_minutes(ls.start_time), time_to_minutes(ls.end_time))
        )
        if ls.status == "completed":
            completed_mins_by_task[ls.task_id] = (
                completed_mins_by_task.get(ls.task_id, 0) + ls.duration_minutes
            )

    for iso, day_slots in slots_by_date.items():
        if iso in locked_intervals_by_date:
            base = [(sl.start_min, sl.end_min) for sl in day_slots]
            net = subtract_intervals(base, locked_intervals_by_date[iso])
            slots_by_date[iso] = [MinuteSlot(iso, s, e) for s, e in net]

    # Sort incomplete tasks by urgency/priority
    pending_tasks = [t for t in tasks if t.status != "completed"]
    pending_tasks.sort(
        key=lambda t: score_task_urgency(t, subject_map.get(t.subject_id or ""), today),
        reverse=True,
    )

    generated: list[StudySession] = []
    warnings: list[str] = []
    pref_len = profile.preferred_session_minutes
    brk = profile.break_minutes

    for task in pending_tasks:
        done_by_pct = int(round(task.estimated_minutes * (task.progress_pct / 100.0)))
        done_mins = max(done_by_pct, completed_mins_by_task.get(task.id, 0))
        remaining = max(0, task.estimated_minutes - done_mins)
        if remaining == 0:
            continue

        cur = today
        try:
            task_dl = date.fromisoformat(task.deadline)
        except ValueError:
            task_dl = horizon_end

        while remaining > 0 and cur <= min(task_dl, horizon_end):
            iso = cur.isoformat()
            cap = get_daily_cap_minutes(profile, cur)
            already_used = used_daily_mins.get(iso, 0)
            day_budget = cap - already_used

            if day_budget >= 15:
                new_day_slots: list[MinuteSlot] = []
                for sl in slots_by_date.get(iso, []):
                    cursor = sl.start_min
                    while remaining > 0 and day_budget >= 15 and (sl.end_min - cursor) >= 15:
                        chunk = min(pref_len, remaining, day_budget, sl.end_min - cursor)
                        if chunk < 15:
                            break
                        generated.append(
                            StudySession(
                                id=new_id("sess"),
                                student_id=profile.id,
                                task_id=task.id,
                                subject_id=task.subject_id,
                                title=task.title,
                                session_date=iso,
                                start_time=minutes_to_time(cursor),
                                end_time=minutes_to_time(cursor + chunk),
                                duration_minutes=chunk,
                                priority=task.priority,
                                status="scheduled",
                            )
                        )
                        remaining -= chunk
                        day_budget -= chunk
                        used_daily_mins[iso] = used_daily_mins.get(iso, 0) + chunk
                        cursor += chunk + brk
                    if cursor < sl.end_min:
                        new_day_slots.append(MinuteSlot(iso, cursor, sl.end_min))
                slots_by_date[iso] = new_day_slots
            cur += timedelta(days=1)

        if remaining > 0:
            warnings.append(
                f"Could not fit {remaining}m of '{task.title}' before deadline {task.deadline}. "
                "Consider increasing availability or reducing workload."
            )

    return generated, warnings
