# Where this work goes, and by when

Checked 11 December 2026. Dates are from each venue's own call for papers; anything that moves is
the venue's to move, so the link is given with each one.

The preprint and the four-page version are two different submissions with two different audiences.
Nothing below asks for new results: everything listed is submittable with what the repository holds
today, and the derivation and RBD arms strengthen rather than enable it.

## Live deadlines, nearest first

| Date | Venue | What it takes | Why this one |
| --- | --- | --- | --- |
| **20 Jan 2027** | World Sleep 2027, fast-track abstract ([call](https://worldsleepcongress.com/abstracts)) | One abstract | Submissions are open now, 1 Dec 2026 to 15 Jul 2027, with fast-track review for anything in by 20 January. The sleep field's own audience, which is where the "held-out people are not a new device" result actually lands. |
| **24 Jan 2027** | IEEE EMBC 2027, full contributed paper ([call](https://embc.embs.org/2027/papers/)) | 5 pages: 4 of content, 1 of references | From EMBC 2027 the limit is four pages of technical content, which is exactly what `paper/workshop.tex` already is. Indexed in IEEE Xplore. Singapore, 11-15 July 2027. |
| **3 Feb 2027** | AHLI CHIL 2027, full paper ([call](https://chil.ahli.cc/submit/call-for-papers/)) | Full paper, OpenReview | The strongest venue on this list for machine learning in health, and the one whose reviewers will care most about a pre-registered negative result. Chicago, 28-30 June 2027. |
| **8 Feb - 15 Mar 2027** | SLEEP 2027 late-breaking abstract ([call](https://www.sleepmeeting.org/late-breaking-abstracts/)) | One abstract, data dated | Late-breaking requires data found between December 2026 and March 2027. The decomposition arms are exactly that, and the dates are in the pre-registration. |

**Register before you can submit.** CHIL asks that every author have an OpenReview account by
**15 January 2027**, because approval can take two weeks. That is the one date on this page that is
easy to miss and impossible to recover from.

The SLEEP 2027 main abstract deadline was 7 December 2026 and has passed. ERS Sleep and Breathing
2027 closed the same day. Neither is recoverable; the late-breaking route above is.

## The preprint

Post it before any of the above, so that every submission can cite a public version.

- **arXiv** is the fastest and is reachable: q-bio.NC or eess.SP. The one obstacle is endorsement —
  a first-time submitter to an archive may need another arXiv author to endorse them. arXiv grants
  it automatically to submitters from known academic institutions, so **register with the Essex
  address, not a personal one**; if it is still requested, an Essex supervisor who has posted to
  q-bio is the person to ask, and the request is one email with a six-character code back.
- **medRxiv** takes several days of screening and asks for an institutional affiliation. Worth
  starting in parallel rather than instead.

The Zenodo archive already exists and is citable whatever happens here: concept DOI
10.5281/zenodo.25105386, v1.0.0 at 10.5281/zenodo.25105387.

## What each submission is

- **The abstracts** (World Sleep, SLEEP late-breaking) carry one result each: the ranking failure
  for the first, the decomposition for the second.
- **EMBC** is the four-page paper: the pre-registered external test and the recorder result.
- **CHIL** is the full paper, with the decomposition, the scorer analysis and the pre-registration
  discipline as the methodological contribution.

## What is ready now, as of 16 December 2026

| Piece | State |
| --- | --- |
| Preprint source package | `submission/goldilocks-arxiv.tar.gz`, builds standalone, 9 pages; form entries and the endorsement question in `submission/README.md` |
| World Sleep abstract | `paper/abstracts/world_sleep_2027.md`, figures filled from the results, about 300 words, length limit to confirm on the site |
| SLEEP late-breaking abstract | `paper/abstracts/sleep_2027_late_breaking.md`, 330 words, to trim to the form's limit |
| EMBC paper | `paper/embc.tex`, about 2.8 pages of content plus references in a geometry-matched build; compile on Overleaf with the real class, see `paper/README_embc.md` |
| CHIL paper | `paper/main.tex` is the full paper; it needs CHIL's own style file, which exists only once their call opens |

## Order of work

1. Post the preprint. Everything else cites it.
2. World Sleep abstract, because it is the shortest and the deadline is first.
3. EMBC from `paper/workshop.tex`, which needs a template change and a reference trim, not a rewrite.
4. CHIL from `paper/main.tex`, with the derivation arm folded in if it has finished by then.
