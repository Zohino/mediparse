FROM ghcr.io/prefix-dev/pixi:0.73.0@sha256:702f3a3c966aa63a0a57906466ec33ce9a463b532446f5584498fa429d069fd8 AS builder

WORKDIR /app

COPY pyproject.toml pixi.lock README.md LICENSE ./
RUN pixi install --locked -e test --skip mediparse

COPY src/ src/

RUN pixi install --locked -e test \
    && pixi shell-hook -e test -s bash > /shell-hook \
    && echo 'exec "$@"' >> /shell-hook

RUN pixi run --locked -e test mediparse-morphodita-model

FROM docker.io/library/debian:trixie-slim@sha256:918311b7b6c4c6f68b232ba516584925f6c78ad82b6fd534b98979df6438e483 AS runtime

WORKDIR /app

COPY --from=builder /app/.pixi/envs/test /app/.pixi/envs/test
COPY --from=builder /shell-hook /shell-hook
COPY --from=builder /app/src/ src/
COPY --from=builder /app/resources/morphodita/ resources/morphodita/
COPY pyproject.toml ./
COPY config/transformer_pilot.json config/refinement.json config/stage_classical.json config/stage_embeddings.json config/stage_networks.json config/stage_transformers.json config/matrix.json config/training.json config/split.json config/decision_rule.json config/section_headers.json config/synthetic_plan.json config/mimic_tables.json config/diagnosis_candidates.json config/input_corpus.json config/verbalization_template.md config/
COPY resources/synthetic/ resources/synthetic/
COPY resources/icd/ resources/icd/
COPY results/mimic/manifest.json results/mimic/
COPY translation/corpus.py translation/prepare.py translation/note_parts.py translation/markers.py translation/collect.py translation/defects.py translation/translate.py translation/records.py translation/progress.py translation/job-env.sh translation/translate-job.sh translation/pilot-job.sh translation/
COPY scripts/eda-canary.sh scripts/check-pr-record.sh scripts/verify-mimic.sh scripts/pytest-parallel.sh scripts/metacentrum-submit.sh scripts/metacentrum-fetch.sh scripts/
COPY workflow/ workflow/
COPY tests/ tests/

ARG MEDIPARSE_COMMIT=
ARG MEDIPARSE_DIRTY=

RUN mkdir -m 1777 .snakemake build logs

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/tmp \
    USER=mediparse

ENV MEDIPARSE_COMMIT=$MEDIPARSE_COMMIT \
    MEDIPARSE_DIRTY=$MEDIPARSE_DIRTY

ENTRYPOINT ["/bin/bash", "/shell-hook"]
CMD ["snakemake", "--forceall", "smoketest"]
