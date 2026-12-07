# Step 1: literature check (December 2026)

Working name: Recode. Question: when the statistical agency changes how a sensitive attribute is collected and coded
(the 2020 Census/ACS race question and coding; the 2024 revision of OMB SPD 15, due by March 2029), how much do
measured fairness gaps of a fixed model change for that reason alone, and do fairness guarantees obtained under the
old coding survive the new coding?

## The coding change itself (demography literature)

- NASEM, "Assessing the 2020 Census: Final Report" (2023): changes to question format, data capture and coding
  contributed to a large rise in the multiracial population and a fall of White alone (72.4% in 2010 to 61.6% in 2020).
- Mechanism: write-ins of Latin American origin are coded as Some Other Race; respondents who checked White and wrote a
  non-White origin are reclassified as multiracial.
- Starr and Pao (AAPOR 2024; Princeton SPIA 2025) using ACS 2019 vs 2021: White-alone Hispanic fell by about two
  thirds; White and Some Other Race rose about eightfold. The ACS adopted the same design, so it has the same break.
- Related: Lowe et al. 2026 (Black Latino), "Becoming (Non)-White" (Popul. Res. Policy Rev. 2025), RSF Journal 11(1).
- OMB SPD 15 revision (Federal Register, 29 March 2024): combined race/ethnicity question, MENA removed from White and
  made a minimum category; full compliance by 28 March 2029. A second, announced coding break.
- Our own ACS sample (10 states): share RAC1P == 1 is 0.78 in 2014-2019 and 0.67 in 2021-2023.

## Fairness literature

- Racial categories in fairness research are inconsistent (14 schemas in FAccT 2018-2020; arXiv 2309.06607);
  sensitivity of COMPAS metrics to which subgroups count as non-White (FAccT 2024). Static data, no coding break.
- Noisy protected groups: Wang et al. NeurIPS 2020 (arXiv 2002.09343), DRO over a TV ball of group distributions;
  AUC fairness under noisy groups (arXiv 2505.18532); comparison study (arXiv 2307.03306). They treat random label
  noise on a fixed population, not a systematic, dated change of definition between training and deployment.
- Fairness under temporal shift on ACS: Ding et al. 2021 (Retiring Adult); our FairDrift E0 found DPD stable over years
  for a fixed definition.
- Audits with incomplete demographics (arXiv 2506.23033), auditing after model updates (arXiv 2609.09788, omits 2020).
- Encoding of protected categorical attributes (arXiv 2201.11358): encoding as model input, not group definition.

## Gap

Not found: a measurement of how the 2020 race recoding changes fairness metrics of ML models on census-derived data,
separating the coding effect from real change, and an analysis of whether fairness constraints fitted under the old
coding hold under the new one. Not found either: guidance for the 2029 SPD 15 transition for fairness audits.

## Sources

- https://www.nationalacademies.org/read/27150/chapter/13
- https://spia.princeton.edu/news/2025/03/03/research-record-multiracial-complication-2020-census-and-fictitious-multiracial
- https://aapor.confex.com/aapor/2024/mediafile/Handout/Paper2827/AAPOR_starr_pao_10May2024.pdf
- https://www.rsfjournal.org/content/11/1/44
- https://link.springer.com/article/10.1007/s11113-025-09936-4
- https://journals.sagepub.com/doi/10.1177/23326492251360333
- https://www.federalregister.gov/documents/2024/03/29/2024-06469/revisions-to-ombs-statistical-policy-directive-no-15-standards-for-maintaining-collecting-and
- https://arxiv.org/abs/2309.06607
- https://arxiv.org/abs/2002.09343
- https://arxiv.org/abs/2505.18532
- https://arxiv.org/abs/2307.03306
- https://arxiv.org/abs/2108.04884
- https://arxiv.org/abs/2506.23033
- https://arxiv.org/abs/2609.09788
- https://arxiv.org/abs/2201.11358
