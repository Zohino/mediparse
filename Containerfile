FROM ghcr.io/prefix-dev/pixi:0.73.0@sha256:702f3a3c966aa63a0a57906466ec33ce9a463b532446f5584498fa429d069fd8 AS builder

WORKDIR /app

COPY pyproject.toml pixi.lock README.md LICENSE ./
RUN pixi install --locked -e test --skip mediparse

# Vrstva s otiskem archivu se cachuje nezávisle na změnách src/.
ADD --checksum=sha256:4dcc33862cd4a2919c1079cd843d0e68b8ebbe01ea8895bb02179805e03774e7 https://lindat.mff.cuni.cz/repository/server/api/core/bitstreams/a5d20e52-fc3d-4bc4-9df9-5b4c36839dcc/content /tmp/morphodita.zip

COPY src/ src/

RUN pixi install --locked -e test \
    && pixi shell-hook -e test -s bash > /shell-hook \
    && echo 'exec "$@"' >> /shell-hook

RUN pixi run --locked -e test mediparse-morphodita-model --archive /tmp/morphodita.zip

FROM docker.io/library/debian:trixie-slim@sha256:918311b7b6c4c6f68b232ba516584925f6c78ad82b6fd534b98979df6438e483 AS runtime

WORKDIR /app

COPY --from=builder /app/.pixi/envs/test /app/.pixi/envs/test
COPY --from=builder /shell-hook /shell-hook
COPY --from=builder /app/src/ src/
COPY --from=builder /app/resources/morphodita/ resources/morphodita/
COPY pyproject.toml ./
COPY config/ext_notes.json config/assertion_rules.json config/transformer_pilot.json config/refinement.json config/stage_classical.json config/stage_embeddings.json config/stage_networks.json config/stage_transformers.json config/matrix.json config/training.json config/training_synthetic.json config/split.json config/cost_model.json config/measurement_protocol.json config/extraction_entities.json config/extraction_terms.json config/extraction_categories.json config/section_headers.json config/synthetic_plan.json config/mimic_tables.json config/diagnosis_candidates.json config/input_corpus.json config/verbalization_template.md config/
COPY config/ext_notes.json config/assertion_rules.json config/transformer_pilot.json config/refinement.json config/stage_classical.json config/stage_embeddings.json config/stage_networks.json config/stage_transformers.json config/matrix.json config/training.json config/training_synthetic.json config/split.json config/quality_intervals.json config/measurement_protocol.json config/extraction_entities.json config/extraction_terms.json config/extraction_categories.json config/section_headers.json config/synthetic_plan.json config/mimic_tables.json config/diagnosis_candidates.json config/input_corpus.json config/verbalization_template.md config/
COPY resources/synthetic/ resources/synthetic/
COPY resources/icd/ resources/icd/
COPY results/mimic/manifest.json results/mimic/
COPY results/refinement/classical_manifest.json results/refinement/embeddings_manifest.json results/refinement/networks_manifest.json results/refinement/
COPY results/screening/classical_trials_manifest.json results/screening/embeddings_trials_manifest.json results/screening/networks_trials_manifest.json results/screening/
COPY results/eda/17-entity-mentions/shoda-entit.json results/eda/17-entity-mentions/
COPY results/eda/8-mentions/shoda-poolu.json results/eda/8-mentions/
COPY results/extraction_reference/manifest.json results/extraction_reference/
COPY translation/corpus.py translation/prepare.py translation/note_parts.py translation/markers.py translation/collect.py translation/defects.py translation/translate.py translation/records.py translation/progress.py translation/job-env.sh translation/translate-job.sh translation/pilot-job.sh translation/
COPY scripts/eda-canary.sh scripts/check-pr-record.sh scripts/verify-mimic.sh scripts/pytest-parallel.sh scripts/metacentrum-submit.sh scripts/metacentrum-fetch.sh scripts/metacentrum-job-env.sh scripts/metacentrum-experiment-job.sh scripts/metacentrum-stage4-job.sh scripts/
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
