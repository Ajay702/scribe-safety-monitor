# Scribe safety monitor

Independent monitoring of ambient AI scribe notes, for the NHS organisations that deploy them and must keep a DCB0160
safety case. It checks a weekly sample of notes against their consultation transcripts, files what it finds under a
live hazard log, and raises an alert when the error rate rises, for example after a silent supplier model update.

Unofficial demo for [Assuric](https://assuric.com), built only from public information. Not affiliated with or endorsed
by Assuric. No real patients: all consultations come from public research corpora (see Data).

Open `site/index.html` in a browser. It works offline and needs no keys.

## Why this feature

- NHS England's guidance on AI-enabled ambient scribing asks deploying organisations for DCB0160 documentation,
  including a hazard log and ongoing monitoring of the product's output
  ([guidance](https://www.england.nhs.uk/long-read/guidance-on-the-use-of-ai-enabled-ambient-scribing-products-in-health-and-care-settings/)).
  The MHRA set out the regulatory status of these products in July 2026
  ([MHRA](https://www.gov.uk/government/news/mhra-clarifies-regulatory-status-of-ambient-voice-technologies-used-in-the-nhs)).
- A 2026 audit of three deployed scribes found a verified failure in about one note in three
  ([Fox et al., arXiv 2608.31017](https://arxiv.org/abs/2608.31017)).
- Assuric's public pages cover hazard logs, safety cases and post-market surveillance of incidents and complaints. I
  couldn't find anything that measures what a scribe actually writes, week by week. That measurement is the hard part,
  and it's what this demo does.

## What it does

1. **Checks a note.** The transcript becomes a numbered list of facts, each graded critical, supporting or
   peripheral. The note is then checked fact by fact (present, partly there, missing, contradicted), and a second pass
   lists what the note says that the transcript doesn't support (added, flipped yes/no, wrong side, wrong timing,
   patient report written as an examination finding).
   Why two stages: on this benchmark, single-prompt judges barely beat chance at noticing what is *missing*. Listing
   the facts first turns "notice an absence" into "look up fact F7".
2. **Keeps the hazard log live.** Each finding maps to one of eight scribe hazards. Likelihood is re-derived from the
   audited rate and risk from the 5x5 matrix commonly used with DCB0129/0160. Each hazard shows the same rate from the
   published audit for context.
3. **Watches the trend.** A Bernoulli CUSUM over every audited note, with the alert line set for about a 5% chance of
   a false alert in a normal year. A planning table shows how many notes a week buy how fast a rise is noticed.
4. **Drafts the monthly monitoring report** for the CSO.

## Measured results

On 149 [OmissionBench](https://huggingface.co/datasets/ComposoAI/OmissionBench) pairs from 55 consultations (a
verified clean note and the same note with exactly one planted error), stratified by error type, using Claude Sonnet
5.5. 95% intervals are from a bootstrap over consultations.

| | This monitor | Best single-prompt judge (benchmark authors) |
|---|---|---|
| Planted omissions ranked worse than the clean twin | **0.73** (0.61-0.84) | 0.63 |
| Planted additions or changes ranked worse | **0.93** (0.86-0.99) | 0.94 |
| Notes with a serious planted error flagged | **88%** (81-94%) | |
| Verified clean notes flagged | **14.5%** (6-24%) | |

- By error type: fact fully removed 0.87, fact changed 0.98, fact added 0.88, **fact partly removed 0.53** (near
  chance: when a fragment of a fact survives, the checker usually accepts it).
- Monitoring, replayed with the checker's real hits and misses: at 40 audited notes a week, a rise from 31% to 60% of
  notes with an error is noticed in a median of 3 weeks (9 in 10 within 5).
- The benchmark authors' two-stage pipeline (0.79) and coverage recipe (0.81) do better on omissions. They used a
  different model, and the coverage recipe gives up a lot on additions (0.71). This is not a like-for-like comparison.

## Run it

```bash
python3 -m unittest discover tests           # unit tests (stdlib only)
python3 -m scribe_monitor.build               # rebuild site/ from results/ (no model calls)
python3 -m scribe_monitor.evaluate --metrics-only
python3 -m scribe_monitor.evaluate --pairs 150 --workers 4   # re-run the checker (about 260 model calls; cached in cache/)
```

Model calls go through the `claude` CLI, or through the Anthropic API when `ANTHROPIC_API_KEY` is set
(`scribe_monitor/llm.py`). Styles: `npx tailwindcss@3.4.17 -i in.css -o scribe_monitor/tailwind.css --content scribe_monitor/template.html --minify`.

Code map: `checker.py` (fact list, keyed check, findings), `hazards.py` (hazard log, risk matrix, census prior),
`monitor.py` (Wilson interval, sample size, CUSUM, replay), `evaluate.py` (sample, metrics, bootstrap), `build.py` +
`template.html` (the dashboard).

## How it would fit Assuric

Each finding becomes a pending item for the CSO on the matching hazard in Assuric's hazard log, and the monthly report
attaches to the DCB0160 safety case as monitoring evidence. Notes and transcripts would come from the deploying
organisation's own scribe exports, sampled at random. Nothing enters the hazard log until a person accepts it.

## Honest limits

- The checker misses many partial omissions, and it never graded a "patient report written as an exam finding" error
  as critical, although the published audit found those in about 13% of notes. Both need work.
- 150 of the 495 pairs, one model, one run. Model answers vary run to run, which this demo doesn't measure.
- The benchmark's notes are acted or written consultations in UK primary care and US ambulatory care. Real notes,
  other specialties and structured record fields may behave differently.
- The supplier-update replay is a simulation. The likelihood bands are an editable local choice, not a national standard.
- An aid for a qualified Clinical Safety Officer, not a medical device and not clinical advice.

## Data and licence

Code: MIT. Data in `data/` is from OmissionBench (Composo, CC BY 4.0, doi:10.57967/hf/10258), redistributed unchanged
with its `LICENSE`, `ATTRIBUTION.md` and `NOTICE`. OmissionBench is built on PriMock57 (Babylon Health, CC BY 4.0) and
ACI-Bench (Yim et al. 2023, CC BY 4.0). See `data/ATTRIBUTION.md` for what the authors changed.
