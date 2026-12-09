# Outcome of E5 (robustness)

Full output: `results/summary/e5.txt`.

- H13 (survey weights): SUPPORTED. Weighted coding effect Delta(2021): ACSIncome +0.047 (CI [+0.042, +0.054]; the
  weighted White-alone gap rises from 0.119 to 0.160 while the non-Hispanic White gap falls from 0.176 to 0.169);
  ACSPublicCoverage -0.025 (CI [-0.031, -0.018]; White-alone gap 0.032 -> 0.016). Both have the same sign as the
  unweighted E1 estimates (+0.022, -0.021) and are at least as large.
- H14 (MENA gap beyond nativity): SUPPORTED. Among foreign-born persons, TPR(MENA) - TPR(non-MENA non-Hispanic White
  alone) = -0.150 (CI [-0.221, -0.111]; at least 277 and 625 positives). Reported only: among US-born persons the gap is
  -0.239. The E5b re-runs reproduce the E4 TPRs exactly.
