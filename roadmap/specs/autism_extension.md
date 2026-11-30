# Scoping note: person-level markers beyond ADHD

**Status: scoping note, 30 November 2026.** No work has started, and nothing here is a treatment claim.

## Why it is in the roadmap at all

Everything in this project is about one idea: a group average hides the person. The sleep paper is a
small version of that argument (a model that is best on average over one dataset is not best for a new
recorder), and the ADHD plan is the clinical version (a dose that looks right in a trial may cost one
child their sleep).

Autism research has two well-studied examples of the same idea, where a subgroup defined by a
measurable marker behaves differently from the average:

- **SLC7A5.** Rare homozygous mutations in this amino-acid transporter at the blood-brain barrier were
  found in people with autistic traits and motor delay, and deleting the mouse equivalent produced an
  abnormal brain amino-acid profile and behavioural changes that improved when branched-chain amino
  acids were given directly into the brain (Tarlungeanu et al., *Cell* 2016).
- **Folate receptor alpha autoantibodies.** These interfere with folate transport into the brain and
  have been reported in a large share of children with autism; a systematic review and meta-analysis
  of folinic acid (leucovorin) treatment reported improvements in communication, with the authors
  calling for confirmation (Rossignol and Frye, *J Pers Med* 2021; Frye et al., *Mol Psychiatry* 2013).

Both are reasons to ask who a person is before asking what works for them. Neither says anything
about autism in general, and the second in particular is an active research area where reported
prevalence varies a great deal between studies.

## What this project could honestly contribute

Not biology. The transferable part is method:

1. **Hold out the group, not the row.** The exposure model showed how a result can look good until
   whole source studies are held out. Any marker-to-outcome claim should be validated the same way.
2. **Report the spread between people, not the mean.** The sleep work reports per-person metrics with
   person-level bootstrap intervals throughout; a subgroup claim needs the same.
3. **Pre-register before opening the data.** The external test here was fixed and tagged first, and
   that is why its negative results are believable.

## What it is not

- Not a claim that either marker explains autism.
- Not a treatment recommendation; leucovorin and amino-acid supplementation are clinical questions for
  clinicians and trials.
- Not something to start before the sleep and attention work is finished. It is listed so the thread
  is not lost, and so that if a collaboration ever appears, the method is already written down.

## References

- Tarlungeanu DC, Deliu E, Dotter CP, et al. (2016). Impaired amino acid transport at the blood brain
  barrier is a cause of autism spectrum disorder. *Cell* 167(6):1481-1494.e18.
  doi:10.1016/j.cell.2016.11.013
- Frye RE, Sequeira JM, Quadros EV, James SJ, Rossignol DA (2013). Cerebral folate receptor
  autoantibodies in autism spectrum disorder. *Molecular Psychiatry* 18(3):369-381.
  doi:10.1038/mp.2011.175
- Rossignol DA, Frye RE (2021). Cerebral folate deficiency, folate receptor alpha autoantibodies and
  leucovorin (folinic acid) treatment in autism spectrum disorders: a systematic review and
  meta-analysis. *Journal of Personalized Medicine* 11(11):1141. doi:10.3390/jpm11111141
