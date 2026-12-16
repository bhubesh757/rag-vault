# Incident Runbook: Orion Fleet Offline

Use this runbook when more than 20% of Orion AMR robots show as offline in the Fleet Console.

## Severity

A fleet outage affecting a customer site is a SEV-1 incident.
A single offline robot is a SEV-3 incident and is handled by customer support.

## Steps

1. Page the on-call fleet engineer through PagerDuty.
2. Check the Fleet Console status page for network or certificate errors.
3. Restart the site gateway if the robots lost their connection to the gateway.
4. If the gateway certificate expired, rotate it with the fleet-cert tool and restart the gateway.
5. Post an update to the customer every 30 minutes until the fleet is back online.

## After the incident

Write a blameless postmortem within 5 business days.
The postmortem must list the root cause, the timeline and the follow-up actions.
