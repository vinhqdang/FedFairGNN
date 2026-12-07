# Step 1: literature check (December 2026)

Working name of the project: FairQ (fairness-aware quarantine for federated graph learning).
This note checks the state of the art named in the starting discussion and records what each
work does and does not cover. Claims marked "abstract only" were not checked against the full paper.

## 1. Works named in the starting discussion

| Work | Venue | Exists? | What it does | Fairness evaluated? |
|---|---|---|---|---|
| GBHINDER ("Fend for Yourself! Backdoor Purification in Federated Graph Learning with an Evolving Knowledge Anchor"), Zhu et al. | USENIX Security 2026, pp. 181-200 | Yes | Client-side, trusted-server-free backdoor purification using each client's historical knowledge; ASR < 10%. Code: github.com/CBond00/GraphFL-defense | Not reported (abstract only) |
| MultiKD ("Backdoor Defense in Federated Graph Learning via Attention-Guided Multi-Teacher Distillation"), Zhang et al. | AAAI 2026, 40(33):28239-28246 | Yes | Server-side distillation of all client models into a clean global model; ASR <= 8%, utility loss <= 5% | Not reported (abstract only) |
| FedSDR ("Federated Graph Learning with Structural Noise Detection and Reconstruction"), Liu, Tan, Wan, Huang, Li, Ye | CVPR 2026 | Yes | Spectral structural-fidelity score flags noisy clients and lowers their weight; repairs local graphs by pruning and adding edges guided by the global model. Code: github.com/Subtleazure/FedSDR | Not reported (abstract only) |
| MARS ("A Malignity-Aware Backdoor Defense in Federated Learning") | NeurIPS 2025 | Yes, but misdescribed | Neuron-level malignity score plus Wasserstein clustering of models. Not a graph method, and not designed for a colluding malicious majority (that is MUDGUARD, SIGMETRICS 2024) | No |
| "Byzantine-Robust Federated Representation Learning" | arXiv 2609.36660 | Yes | Shared representation plus personal linear heads, robust aggregation of representation gradients. Not a graph method | No |

The discussion's description of FedSDR ("cosine similarity of global embeddings" for repair) is roughly right; the
claim that it "deletes minority weak ties" is a hypothesis, not a reported result.

## 2. Closest related work on the intersection (robustness x fairness)

- **GuardFed** (arXiv 2511.09294, Nov 2025). Dual-facet attack on accuracy and group fairness (model perturbation plus
  sensitive-attribute manipulation); defence is a server-side fairness-aware reference model trained on clean server
  data, used to score each client. Tabular data (COMPAS, Adult), not graphs. It relies on server-held clean data,
  which is the design we must not use (overlaps the collaborator's direction).
- **Hidden costs of fairness in Byzantine-robust decentralized FL under data heterogeneity** (NC A&T, 2024/25).
  All robust aggregators degraded group fairness relative to weighted averaging even without attack; worse under ALIE.
  Not graphs. This is the empirical motivation, already published for non-graph FL.
- **Survey on group fairness in FL** (Artif. Intell. Rev., 2025, doi 10.1007/s10462-025-11475-5): states that robust
  methods can mistake minority-group updates for attacks. Motivation already known in general.
- **FairFGL** ("Toward Fair Federated Graph Learning", TNNLS 2026, doi 10.1109/TNNLS.2026.3690015): fairness for
  minority-class and heterophilous nodes in subgraph FL. No attacks.
- **GFLValue** (ACM, 2026, doi 10.1145/3820373, "Towards Fair and Robust Graph Federated Learning via Incentive
  Mechanisms"): detects malicious agents with motif prototypes and reports accuracy and fairness. Fairness there is
  contribution fairness (incentives), not demographic parity (to be checked in the full paper).
- **FedLSG** (arXiv 2607.19674): LLM-guided edge reweighting against FGL backdoors. No fairness.
- **FedTGE** (OpenReview): topological graph energy to set aggregation weights against FGL backdoors. No fairness.
- **Opt-GDBA / distributed backdoor attacks on FGL with certified defenses** (arXiv 2407.08935).
- **ELEGANT** (arXiv 2311.02757): certified fairness of a centralized GNN under attribute and edge perturbation,
  plug-in layer, no retraining. Centralized, not federated.
- **Adversarial attacks on fairness of GNNs** (arXiv 2310.13822); **FairSample** (arXiv 2401.14702: inter-group edges
  help DPD on homophilic graphs); **Pure-GNN** (purification removes more clean edges than poisoned ones).
- **GNNGuard** (NeurIPS 2020): prunes edges between dissimilar nodes; for heterophilic graphs it switches to graphlet
  degree vectors.

## 3. What is and is not open

Not found in any search: a federated graph defence (backdoor or structural noise) that is evaluated for, or designed
to preserve, group fairness (DPD/EO) on the fair-graph benchmarks (Pokec-z/n, Credit, Bail, German, NBA).
None of GBHINDER, MultiKD, FedSDR, FedLSG or FedTGE reports a demographic-parity metric (abstract-level check).

Already known (cannot be claimed as new):
- robust aggregation hurts minority clients in non-graph FL;
- fairness-targeted attacks and certified fairness for centralized GNNs;
- fairness-aware client scoring with server-held clean data (GuardFed).

Hypotheses from the starting discussion that are not supported by any source yet:
- that similarity-based edge pruning or repair (GNNGuard-style, FedSDR-style) removes inter-group edges
  disproportionately and raises DPD on these graphs;
- that client-level filtering in FGL discards minority-heavy clients more often.

Both are testable cheaply with our existing pipeline and must be measured before any method is designed.

## 4. Consequence for the next step

1. First experiment (no new method): run FedSDR-style structure repair and GNNGuard-style edge pruning, plus
   client-level robust aggregation, on our fair-graph benchmarks with and without structural poisoning, and measure
   (a) DPD/EO, (b) fraction of removed edges that are inter-group versus intra-group, (c) per-group accuracy.
   If the fairness cost does not appear, the project premise fails and we stop early.
2. Threat model to adopt: locally corrupted data at honest clients (structural noise, trigger subgraphs), so that
   quarantine can run inside the client and secure aggregation is kept. Malicious clients that lie about their own
   gate are out of scope for the quarantine, and handled by the existing client-level channel.
3. Avoid: server-held clean data or a server reference gradient (collaborator's direction), and a theory that is only
   a Lipschitz parameter-drift bound.

## Sources

- https://www.usenix.org/conference/usenixsecurity26/presentation/zhu-chengcheng
- https://ojs.aaai.org/index.php/AAAI/article/view/40051
- https://cvpr.thecvf.com/virtual/2026/poster/39359
- https://papers.nips.cc/paper_files/paper/2025/hash/e3d801d6b59ef6810183766194f8681b-Abstract-Conference.html
- https://arxiv.org/abs/2208.10161 (MUDGUARD)
- https://arxiv.org/pdf/2609.36660
- https://arxiv.org/abs/2511.09294 (GuardFed)
- https://profiles.ncat.edu/en/publications/on-the-hidden-costs-of-fairness-in-byzantine-robust-decentralized/
- https://link.springer.com/article/10.1007/s10462-025-11475-5
- https://doi.org/10.1109/tnnls.2026.3690015 (FairFGL)
- https://dl.acm.org/doi/10.1145/3820373 (GFLValue)
- https://arxiv.org/pdf/2607.19674 (FedLSG)
- https://openreview.net/pdf?id=5Jc7r5aqHJ (FedTGE)
- https://arxiv.org/abs/2407.08935 (Opt-GDBA)
- https://arxiv.org/abs/2311.02757 (ELEGANT)
- https://arxiv.org/pdf/2310.13822, https://arxiv.org/abs/2401.14702, https://arxiv.org/pdf/2006.08149 (GNNGuard)
