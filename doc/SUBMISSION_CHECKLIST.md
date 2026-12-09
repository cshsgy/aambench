# Submission checklist (aambench paper, ApJ format)

Convergence round: co-author input due 2026-12-11 02:00 UTC (channel thread p1796783355203109); fold-in log in the v2 PR.

- [ ] Author affiliations and ORCIDs: placeholders in doc/aas/main.tex; to be supplied by each author (not chased, per Sam 2026-12-03).
- [x] first-moment sin 2β line (chapter 02, open item 2): dropped at this commit after three asks (thread p1794706777579419, 2026-12-03 06:42Z, 11:06Z, 17:07Z) without the side study's row-local formula; the seam-integral checks (Xinyue, Xi) and the per-row fits stay.
- [ ] Quoted numbers: Jiheng Hu's spectral radii / ADMM / σ_min⁺, Tianhao Le's 1-D model, Xinyue Wang's and Xi Zhang's moment checks, Xinyue's #365 KE figures — all marked "quoted"; keep that way or replace by committed scripts.
- [x] Figures 1–5 regenerated from results (scripts/figures/make_figures.py) on the v2 branch (2026-12-09, from the committed results files; to be rerun once more at the final head before submission).
- [x] Reviews: Xinyue 6168304155 (18 notes) applied at 1171d7e5, 6169027848 (notes 19-26) at 2236db61, 6169690124 (notes 27-28) at eaf53bea and 8e1279a3, 6170582900 (note 29) at 24d56cba and d896844e, 6171593776 (notes 31-33) at 2b682fe2; APPROVED 6172754033 at 2b682fe2 (optional note 35 wording applied in this commit, text only).
- [ ] Cover letter points: pinning lemma and the non-convergent seam defect; R_c = <m, e>_V budget identities reproduced with a dissipative flux; W2 to C64 with full/closure; compact re-weighting of the seam flux (exact removal achieved only at N = 8, the solves beyond leave nonzero residuals and incompatibility is unproved; regularised linear-exact flux first-order convergent for N = 8-64 with the constraint weight growing as N^2, fixed-N mu scans show a sensitivity of row 0 to a tenfold mu of at most about 20 % (+18 % at N = 8 and 16, +1 % at N = 32, -10 % at N = 64); the residual contribution is not isolated).
- [x] Software/data statement present (doc/aas/main.tex); snapy commit cbf86830 pinned (checked 2026-12-09: builds with tectonic, 14 AAS pages, no unresolved references).
