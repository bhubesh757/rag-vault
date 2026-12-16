# Fleet Console Deployment Runbook

Deployments to production happen on Tuesdays and Thursdays between 09:00 and 11:00 UTC.
Every deployment needs a green canary for 30 minutes before full rollout.
Roll back with the release tool if the error rate exceeds 2% during the canary.
The on-call engineer approves database migrations.
