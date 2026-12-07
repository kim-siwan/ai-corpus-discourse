# RFI demand scoring — hw4/coding/pilot_30_coded.csv

coded 30 (last P30, prefix ok), x excluded 0, unsure 4

## Random sample (n = 20, demands = 6)

| model | P | R | F1 | F1 95% CI (by document) | TP | FP | FN | F1 without unsure |
|---|---|---|---|---|---|---|---|---|
| hw2 | 1.00 | 0.17 | 0.29 | 0.0–0.667 | 1 | 0 | 5 | 0.33 |
| ft_all_seed2 | 1.00 | 0.83 | 0.91 | 0.667–1.0 | 5 | 0 | 1 | 1.00 |

Paired (random sample): sentences only one model gets right; exact McNemar p.

| pair | only first | only second | p |
|---|---|---|---|
| hw2 vs ft_all_seed2 | 0 | 4 | 0.125 |

## Hard groups (error analysis only; selected with HW2 / FT-all predictions)

| group | n | demands | hw2 right | ft_all_seed2 right |
|---|---|---|---|---|
| hard | 10 | 10 | 3 | 7 |

## Errors (15 sentences wrong for at least one model)

- **P02** [hard] gold y; wrong: hw2; p_policy hw2 0.15, ft_all_seed2 0.95 — That should include both optimizing currently operating facilities and reducing downtime for facilities currently offline.
- **P04** [random] gold y; wrong: hw2; p_policy hw2 0.37, ft_all_seed2 0.98 — 9 • Work with Congress to Address State AI Laws: The administration should consider a federal AI law that preempts the growing number of state AI laws.
- **P05** [hard] gold y; wrong: hw2; p_policy hw2 0.04, ft_all_seed2 0.69 — ● Require that high-impact systems integrate logging features that support post-hoc incident investigation by authorized government agencies or third-party auditors.
- **P06** [hard] gold y (unsure); wrong: ft_all_seed2; p_policy hw2 0.48, ft_all_seed2 0.38 — AI security certifications are required, and compliance with ISO/IEC 42001 AI Management Systems is enforced to ensure that AI models meet cybersecurity best practices (ISO, 2024).
- **P07** [hard] gold y; wrong: hw2; p_policy hw2 0.03, ft_all_seed2 0.86 — Guidehouse Page 3 Federal AI Action Plan Response to Request for Information March 15, 2025 the federal government should establish pre-vetted AI contract vehicles that allow agencies to fast-track integration of proven AI tools, with a “Fast Track” program that enables agencies to experiment and deploy AI solutions they have already tested within their own or other agencies’ regulatory sandboxes.
- **P09** [random] gold y; wrong: hw2; p_policy hw2 0.07, ft_all_seed2 0.95 — Both AI developers and health care entities that use AI tools must be accountable for issues that negatively impact the care delivery process.
- **P10** [random] gold y; wrong: hw2; p_policy hw2 0.01, ft_all_seed2 0.95 — Programs must be built with intentional flexibility, where changes are not seen as setbacks but as necessary adaptations to new information.
- **P13** [random] gold y; wrong: hw2; p_policy hw2 0.02, ft_all_seed2 0.73 — DARPA and/or Intelligence Advanced Research Projects Activity (IARPA) should fund high-risk, highreward projects aimed at fundamental advances in AI robustness and reliability.
- **P14** [hard] gold y; wrong: hw2; p_policy hw2 0.16, ft_all_seed2 0.97 — To meet the President’s goals, the AI Plan should also include economic development initiatives that encourage and streamline private investment in energy infrastructure that can support AI.
- **P17** [hard] gold y; wrong: hw2; p_policy hw2 0.14, ft_all_seed2 0.85 — Instead of restricting AI training through excessive copyright barriers, policymakers should focus on investment and leveraging the skills of authors in contributing to AI training, equipping individuals with the skills and resources necessary to work alongside AI to facilitate its development.
- **P20** [random] gold y (unsure); wrong: hw2, ft_all_seed2; p_policy hw2 0.10, ft_all_seed2 0.26 — Additionally, establishing • Standardization of AI risk evaluation clear guidelines for converting existing AI- criteria across agencies to create enabled contracts to outcome-based consistent expectations for vendors and models will help agencies adopt this model accelerate procurement of proven effectively while minimizing risks.
- **P22** [hard] gold y; wrong: ft_all_seed2; p_policy hw2 0.64, ft_all_seed2 0.41 — However, leaders will require adequate resources and personnel to achieve this.
- **P26** [hard] gold y; wrong: hw2; p_policy hw2 0.03, ft_all_seed2 0.84 — • Mandate Faster Studies and Cost Transparency – Require ISOs and utilities to complete interconnection studies within 12-18 months.
- **P27** [hard] gold y; wrong: hw2; p_policy hw2 0.18, ft_all_seed2 0.49 — As adversaries continue to evolve and find new ways to target victims, organizations must increase their emphasis on cybersecurity practices that leverage the most effective technologies - and that includes AI.
- **P29** [hard] gold y; wrong: ft_all_seed2; p_policy hw2 0.67, ft_all_seed2 0.05 — To achieve this goal, a pragmatic approach to security is required.
