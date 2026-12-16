# Exercises: 13.4 Feature flags and experiments

1. **Easy: ship dark.** Put a new checkout path behind a release flag with OpenFeature, enabled only for your internal organisation.
2. **Medium: progressive rollout.** Roll the flag out to 5, 25 and 100 percent of organisations with an alert on checkout error rate, and practise turning it off within a minute.
3. **Medium: flag hygiene.** Write a scheduled job or lint rule that lists flags at 100 percent for over 30 days with their owners.
4. **Hard: experiment.** Design an experiment on the pricing page: hypothesis, primary and guardrail metrics, randomisation by organisation, a power calculation, and a sample ratio mismatch check; run it on synthetic data.
