# Scheduling the nightly run

The pipeline is a one-shot process: it runs, prints what it did, and exits.
Scheduling is left to cron or systemd rather than reimplemented, because both
already handle the parts a sleep loop gets wrong — catching up after downtime,
surviving a restart, and not needing a process alive to do nothing.

```bash
python -m evalmine.pipeline.nightly \
  --jsonl /var/log/llm/traffic.jsonl \
  --otel  /var/log/llm/traces.json \
  --sample-size 200 --label-limit 50
```

Every stage is idempotent, so running it twice in a night is harmless: ingestion
deduplicates by content hash, and labelling skips cases it has already produced.

The seed defaults to the date, so each night samples a different slice of traffic
and each night is still reproducible from the day it ran.

## cron

```cron
# 03:15 every day. Output goes to the log; a failure is visible in the exit code.
15 3 * * *  cd /opt/evalmine && EVALMINE_POSTGRES_DSN=postgresql://... \
              .venv/bin/python -m evalmine.pipeline.nightly \
              --jsonl /var/log/llm/traffic.jsonl >> /var/log/evalmine.log 2>&1
```

## systemd timer

`evalmine-nightly.service`:

```ini
[Unit]
Description=evalmine nightly mining run
After=network-online.target postgresql.service

[Service]
Type=oneshot
WorkingDirectory=/opt/evalmine
Environment=EVALMINE_POSTGRES_DSN=postgresql://...
ExecStart=/opt/evalmine/.venv/bin/python -m evalmine.pipeline.nightly \
          --jsonl /var/log/llm/traffic.jsonl
```

`evalmine-nightly.timer`:

```ini
[Unit]
Description=Run evalmine nightly

[Timer]
OnCalendar=*-*-* 03:15:00
# Catches up after the machine was off, which cron does not.
Persistent=true
RandomizedDelaySec=15m

[Install]
WantedBy=timers.target
```

## Docker Compose

```bash
docker compose run --rm nightly
```

The `nightly` service runs the same one-shot command inside the stack. It uses
`--offline` so the container needs no model host; drop that flag to use local
models.

## Why not a cron daemon in the container

It would be closer to the wording of the brief, and it would be untestable: an
acceptance run cannot verify a schedule without waiting for the clock. A one-shot
process is executed directly by `scripts/acceptance_phase5.sh`, so the pipeline
it schedules is verified every time rather than discovered broken some morning.
