---
name: scm-grounding-delay
description: How to establish the delay in whole days from the notice text, quote it so that code can check it, account for every other duration in the notice, and when to use duration_to_days, sum_durations and days_between. Load before stating a delay or calling an arithmetic tool.
---

# Establishing and grounding the delay

The delay is a claim about the text. It is checked by plain code against the
notice, so it must be anchored to the notice's own words.

## 1. Find every duration in the notice

List, for yourself, every number of days, weeks or hours and every pair of
dates in the notice. Exactly one of the following is true:

| What the notice does | `basis` | Tool | Delay |
| --- | --- | --- | --- |
| states the delay as a number of days (digits or words) | `stated_days` | none | that number |
| states it in weeks, or weeks and days | `stated_weeks` | `duration_to_days` | the tool's `total_days` |
| states it in hours | `stated_hours` | `duration_to_days` | the tool's `total_days` |
| gives two or more durations that it says all count towards the delay | `sum_of_durations` | `sum_durations` | the tool's `total_days` |
| gives an old date and a new date for the same milestone | `date_shift` | `days_between` | the tool's `total_days` |
| withdraws one figure and confirms another | `corrected_figure` | none | the confirmed figure |
| states no delay | escalate `no_delay_stated` | | |
| gives two different delays and confirms neither | escalate `conflicting_delays` | | |
| gives the delay only as a range (from one number to another) | escalate `conflicting_delays` | | |
| gives a date written only in numbers whose day and month could be either way round | escalate `other` | | |

A range has no single delay: do not pick the upper end, the lower end or the
middle. An all-numeric date is safe only when one of its first two numbers
is above 12, or both are equal; otherwise say in the escalation which date
is ambiguous.

How figures may be written. Code recognises a whole number in digits or
words directly before days, weeks or hours; a plain adjective in between
(working, calendar, business, full, ...; working days count as days here);
a number restated in brackets; "a" or "an" for one; a fortnight (pass
`weeks: 2` to `duration_to_days`, basis `stated_weeks`); and the
abbreviations d, h, wk(s), hr(s) after digits. Dates may be ISO, day-first
or month-first with the month as a word or its abbreviation. A fraction of a
day, a month or a year as a unit, or a vague amount ("a few days") is not a
figure code can check: escalate rather than convert it yourself.

Never multiply, divide, add or subtract yourself. If `duration_to_days`
refuses hours that are not whole days, escalate with code `other`; never
round. For dates, pass ISO dates to `days_between`; a date written without a
year takes the year of the notice's `event_date` (or the next year if the
date would otherwise fall before it).

## 2. Quote it

`delay.quote` is ONE contiguous span copied verbatim from the notice: no
ellipsis, no paraphrase, no joining of separate sentences. It must contain
every figure the delay rests on, with its unit:

- `stated_days`: the one "N days" figure and nothing else that is a duration;
- `stated_weeks` / `stated_hours`: the week and day figures / the hour figure
  you pass to `duration_to_days`, and only those;
- `sum_of_durations`: all the durations you pass to `sum_durations`;
- `date_shift`: both dates, and exactly two;
- `corrected_figure`: the confirmed "N days" figure (the withdrawn one may be
  inside the same span).

The tool arguments must be exactly the numbers and units in the quote.

## 3. Account for every other duration

Every other number of days, weeks or hours in the notice that is not inside
your quote goes in `delay.other_durations`, each with a verbatim `quote`, a
`role` and a one-sentence `note`:

- `superseded`: a figure the notice itself withdraws in favour of the delay.
  Allowed only with basis `corrected_figure`.
- `unrelated`: a duration about something else (an earlier incident, a
  routine lead time, a different entity).
- `equivalent`: the same delay stated a second time in another unit, next to
  the figure you quoted (the weeks figure followed by the same length in
  days). It must convert to exactly your `delay_days`; if it does not, the
  two figures disagree and that is a conflict.

If you are tempted to label a duration `unrelated` only because it would
otherwise conflict with your delay, stop: that is a conflict, and conflicts
are escalated.

## What code cannot check, and who does

Code checks that the figures are in the text and match the tool calls. It
cannot tell which of two figures the notice confirms, or whether a duration
really is unrelated. The Risk Assessor re-reads your quote against the notice
and may challenge it, and the human reviewer sees the quote and every other
duration you listed. Write the `note` for them.
