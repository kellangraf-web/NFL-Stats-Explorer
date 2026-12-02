# CLAUDE.md

## Git commit identity (automated commits)

- Any commit made by automation (GitHub Actions workflows, setup scripts, bots) must use GitHub's official Actions bot identity:
  ```
  git config user.name  "github-actions[bot]"
  git config user.email "41898282+github-actions[bot]@users.noreply.github.com"
  ```
- Never invent an identity like `<name>@users.noreply.github.com` (e.g. `tally@…`, `tally-bot@…`). GitHub links that email to whoever owns the username `<name>`, so a stranger's account shows up as the commit author.
- Commits made by a person use their own identity: `kellangraf-web <kellangraf-web@users.noreply.github.com>`.

## Scheduling

- Scheduled workflows are started by the `github-job-scheduler` Cloudflare Worker via `workflow_dispatch`, not GitHub cron. Do not add a `schedule:` block to a workflow (it would run the job twice); change the Worker's `JOBS` table instead.
- Every scheduled workflow must keep `workflow_dispatch:`, and any workflow that pushes commits should have a `concurrency:` group so two copies never run at once.
