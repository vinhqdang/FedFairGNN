"""Build supplement.tex from the specification documents and the summary outputs."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent

SPECS = [("E0 premise", "02_premise_experiment.md"), ("E1 generality", "04_e1_generality.md"),
         ("E2 interventions", "05_e2_constraints.md"), ("E3 2029 coding", "08_e3_mena2029.md"),
         ("E4 confirmatory", "10_e4_confirmatory.md"),
         ("E5 robustness", "12_e5_robustness.md")]
SUMMARIES = [("E0", "e0.txt"), ("E1", "e1.txt"), ("E2", "e2.txt"), ("E3", "e3.txt"), ("E4", "e4.txt"), ("E5", "e5.txt")]

HEAD = r"""\documentclass[10pt]{article}
\usepackage[margin=0.8in]{geometry}
\usepackage{times}
\usepackage{fvextra}
\usepackage{url}
\usepackage[hidelinks]{hyperref}
\title{Supplementary Material\\[4pt]\large Same Model, Different Gap: How Changes in U.S. Race Coding Shift Fairness Audits and Hide a Group}
\author{Anonymous submission}
\date{}
\begin{document}
\maketitle
\tableofcontents
"""

DATA = r"""
\section{Data, harmonisation and models}
\begin{itemize}
\item Source: ACS 1-year person PUMS files 2019, 2021, 2022, 2023 (no standard 1-year file for 2020), downloaded
per state with folktables; DC downloaded directly from the Census Bureau site because folktables does not list it.
\item Tasks and filters: folktables 0.0.12 definitions of ACSIncome, ACSEmployment, ACSPublicCoverage, ACSTravelTime,
ACSMobility, ACSIncomePovertyRatio, ACSHealthInsurance, applied through their own preprocessing and target functions.
\item Inputs: the folktables feature list of each task minus every race and Hispanic-origin variable (HISP and all
columns starting with RAC). The detailed ancestry codes ANC1P and ANC2P are never inputs. The ancestry recode ANC and
place of birth POBP stay inputs where folktables uses them.
\item Harmonisation: RELSHIPP (2019 onward) is read as RELP; the 2023 state column STATE is read as ST; JWTRNS is read
as JWTR. Occupation codes (OCCP) use the 2018 revision in all years used. Travel-time PUMA codes change to the 2020
geography from the 2022 files; only 2021 values enter the travel-time hypotheses.
\item Sampling: at most 20,000 persons per task, state and year after the task filter (E0: 50,000 on 10 states),
sample seed 0 (E4: sample seed 1); 70/30 train/test split per state and year with the run seed. Survey weights are
used only in E5a: w = PWGTP x N\_f / n, with N\_f the persons passing the task filter and n the persons sampled.
\item Models: scikit-learn HistGradientBoostingClassifier with default settings; logistic regression (max\_iter 2000)
on one-hot categorical and standardised numeric features fitted on 2019 training data. Interventions: Fairlearn 0.15
ExponentiatedGradient with DemographicParity(difference\_bound=0.01) on the logistic-regression pipeline;
Kamiran--Calders reweighing on HGB; ThresholdOptimizer (demographic parity, prefit HGB on 80\% of the 2019 training
data, thresholds fitted on the other 20\%, group read in the deployment year).
\item Group definitions: D1 RAC1P=1; D2 RACWHT=1; D3 RAC1P=1 and HISP=1; B1 RAC1P=2; B2 RACBLK=1;
M: ANC1P or ANC2P in \{400, 402, 404, 406, 411, 416, 417, 419, 421, 423, 425, 427, 429, 435, 442, 465, 483, 484, 495,
496, 499\}; M+ adds 431 (Armenian) and 434 (Turkish); W29 = D3 and not M.
\item Compute: CPU only. One national HGB run takes about 1--3 minutes.
\end{itemize}
"""


def md_to_verbatim(path):
    return path.read_text(encoding="utf-8")


def main():
    parts = [HEAD, DATA]
    parts.append("\\section{Pre-specified experiment documents}\n"
                 "The documents below were committed to the project repository before the corresponding runs. "
                 "They are reproduced verbatim (Markdown source).\n")
    for title, name in SPECS:
        parts.append(f"\\subsection{{{title}}}\n\\begin{{Verbatim}}[fontsize=\\footnotesize,breaklines=true]\n")
        parts.append(md_to_verbatim(ROOT / "docs" / name))
        parts.append("\\end{Verbatim}\n")
    parts.append("\\section{Full result summaries}\nOutputs of the summary scripts, verbatim.\n")
    for title, name in SUMMARIES:
        parts.append(f"\\subsection{{{title}}}\n\\begin{{Verbatim}}[fontsize=\\scriptsize,breaklines=true]\n")
        text = (ROOT / "results" / "summary" / name).read_text(encoding="utf-8")
        parts.append(re.sub(r"out=\S+/(results/e\d)\)", r"out=\1)", text))
        parts.append("\\end{Verbatim}\n")
    parts.append("\\end{document}\n")
    (HERE / "supplement.tex").write_text("".join(parts), encoding="utf-8")
    print("ok")


if __name__ == "__main__":
    main()
