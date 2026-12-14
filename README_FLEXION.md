# FlexChat - Flexion's Open WebUI Fork

FlexChat is Flexion's deployment of [Open WebUI](https://github.com/open-webui/open-webui).
This repository (`flexion/open-webui`) is the fork; the `flex` branch is what gets built
into the FlexChat image. Infrastructure lives in
[flexion/flexion-open-webui-infra](https://github.com/flexion/flexion-open-webui-infra)
(AWS CDK, ECS Fargate) and the LLM gateway in
[flexion/flexion-bifrost-infra](https://github.com/flexion/flexion-bifrost-infra).

> **The Bedrock Access Gateway is retired.** FlexChat no longer talks to
> `flexion/bedrock-access-gateway` (archived). All model traffic, chat and
> embeddings, goes through the **Bifrost** LLM gateway's OpenAI-compatible API.

| Item | Value |
|---|---|
| Production URL | `https://chat.cloud.flexion.us` (dev: `https://dev.chat.cloud.flexion.us`) |
| Upstream base of `flex` | `v0.14.0` (once the sync stack #37, #39, #36, #40 has merged; see [Keeping up with upstream](#keeping-up-with-upstream)) |
| LLM gateway | `https://llm.cloud.flexion.us/v1` (prod), `https://dev.llm.cloud.flexion.us/v1` (dev) |

## Architecture

```
  Browser (Google Workspace SSO)
        │ HTTPS
        ▼
┌────────────────────────────────────────┐
│ flexion-open-webui-infra (AWS ECS)     │
│  ALB :443 ─► Fargate task (ARM64,      │
│              2 vCPU / 4 GiB, 1 task,   │
│              UVICORN_WORKERS=4)        │
│              FlexChat image from ECR   │
│              /app/backend/data on EFS  │
│              (SQLite webui.db + files) │
└───────────────┬────────────────────────┘
                │ OpenAI-compatible API, one shared Bifrost virtual key
                │ + X-OpenWebUI-User-Email / X-OpenWebUI-Chat-Id headers
                │   (ENABLE_FORWARD_USER_INFO_HEADERS=true)
                ▼
┌────────────────────────────────────────┐
│ Bifrost gateway (flexion-bifrost-infra)│
│  llm.cloud.flexion.us/v1               │
│  virtual-key auth, budgets/rate limits,│
│  per-user attribution via              │
│  client.logging_headers                │
└──────┬──────────────────────┬──────────┘
       ▼                      ▼
  AWS Bedrock             GCP Vertex AI
  (Claude, Titan embed,   (Gemini, keyless
   OpenAI via Mantle, …)   workload identity)
```

Key points (verified against `cdk-infra/bin/cdk-infra.ts`,
`cdk-infra/lib/constructs/open-webui-service.ts` and `.github/workflows/cdk-deploy.yml`
in the infra repo, and `lib/bifrost-config.ts` in the Bifrost repo):

- **One connection.** `OPENAI_API_BASE_URL` is the Bifrost `/v1` endpoint and
  `OPENAI_API_KEY` is a Bifrost virtual key (`sk-bf-…`, held in Secrets Manager).
  Each environment has its own gateway and key (GitHub vars/secrets
  `OPENAI_API_BASE_URL_{DEV,PROD}` / `OPENAI_API_KEY_{DEV,PROD}`).
- **Per-user attribution.** All FlexChat traffic shares that one key, so
  `ENABLE_FORWARD_USER_INFO_HEADERS=true` makes Open WebUI send
  `X-OpenWebUI-User-*` and `X-OpenWebUI-Chat-Id` headers, and Bifrost records
  `x-openwebui-user-email` / `x-openwebui-chat-id` in each log entry. Do **not** set
  `FORWARD_USER_INFO_HEADER_JWT_SECRET`: it replaces those plain headers with a single
  signed JWT header that Bifrost does not log.
- **Model IDs are provider-prefixed** (Bifrost form), e.g. `bedrock/claude-haiku-5-5`
  (the default `DEFAULT_MODELS`), `vertex/gemini-…`. Bifrost's curated catalog and
  aliases decide what appears in the model list.
- **Gemini is served by Bifrost through Vertex AI.** The Gemini pipe functions in
  `functions/pipes/` and the infra's `GEMINI_API_KEY` / `GOOGLE_GEMINI_API_KEY` wiring
  are legacy paths slated for retirement.
- **Embeddings** go through the same gateway: `RAG_EMBEDDING_ENGINE=openai`,
  `RAG_EMBEDDING_MODEL=bedrock/amazon.titan-embed-text-v2:0` (same Titan v2 model the old
  gateway served, so existing vectors stay valid).
- **Auth** is Google Workspace OAuth only (`ENABLE_LOGIN_FORM=false`), with access and
  admin rights derived from Google Groups (see [Google Groups OAuth](#google-groups-oauth)).
- **Migrations** do not run at boot in AWS (`ENABLE_DB_MIGRATIONS=false`); CD runs them
  as a separate, gated ECS task before the service moves to the new image.

## Local development

### Prerequisites

- Python 3.11+ and Node 22 (same as upstream; see upstream's
  [development docs](https://docs.openwebui.com/getting-started/advanced-topics/development))
- A **Bifrost virtual key** for the dev gateway (see below), or a local Bifrost
- Docker, only if you want to build the production image

### Getting a Bifrost virtual key

Use your own personal key; never reuse FlexChat's shared service key from Secrets Manager.

- **Flexcamp personal key.** The Bifrost key broker
  (`https://dev.llm.cloud.flexion.us/broker`, `https://llm.cloud.flexion.us/broker`)
  exchanges a Google Workspace ID token for a personal virtual key named
  `flexcamp-<email>`. The broker only accepts ID tokens issued for the **Flexcamp**
  OAuth client, so in practice you get your key through Flexcamp rather than by calling
  the broker by hand. Contract: `docs/key-broker-api.md` in flexion-bifrost-infra.
- **Integration key.** The broker also issues labelled per-person *integration keys*
  (`POST /broker/v1/integration-keys`) that are independent of your managed key; useful
  for a long-lived local FlexChat. Same Google ID-token requirement.
- **Ask a Bifrost admin** to create a virtual key in the Bifrost admin UI
  (Governance → Virtual Keys) if neither works for you.

Broker-issued keys allow the `bedrock` and `vertex` providers. A key is a secret: keep
it in your local `.env` only, never commit it.

### Option A: run from source against the dev gateway (recommended)

```bash
# Backend
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

export OPENAI_API_BASE_URL=https://dev.llm.cloud.flexion.us/v1
export OPENAI_API_KEY=sk-bf-...            # your personal virtual key
export ENABLE_OLLAMA_API=false
export ENABLE_FORWARD_USER_INFO_HEADERS=true
export DEFAULT_MODELS=bedrock/claude-haiku-5-5
export WEBUI_SECRET_KEY=local-dev-only
./dev.sh                                    # uvicorn --reload on :8080

# Frontend (second terminal, repo root)
npm ci
npm run dev                                 # Vite on :5173, proxies to :8080
```

Open `http://localhost:5173` and create the first account (the first user becomes
admin). Local login uses the normal email/password form; Google OAuth is only configured
in the deployed environments.

### Option B: build and run the production image

```bash
docker build -t flexchat:local .
docker run --rm -p 3000:8080 \
  -e OPENAI_API_BASE_URL=https://dev.llm.cloud.flexion.us/v1 \
  -e OPENAI_API_KEY=sk-bf-... \
  -e ENABLE_OLLAMA_API=false \
  -e ENABLE_FORWARD_USER_INFO_HEADERS=true \
  -e DEFAULT_MODELS=bedrock/claude-haiku-5-5 \
  -v flexchat-data:/app/backend/data \
  flexchat:local
```

FlexChat is then at `http://localhost:3000`. The repo's `docker-compose.yaml` is
upstream's (it starts Ollama and has no gateway settings); it is not FlexChat's setup.
The Docker build needs a large Node heap (the Dockerfile sets 8 GB); give Docker enough
memory.

### Option C: a local Bifrost

To work offline from the shared gateway, or on gateway-side behaviour, run Bifrost
locally (`maximhq/bifrost`, pinned at the version in flexion-bifrost-infra's
`lib/environments.ts`) with your own provider credentials, create a virtual key in its
UI, and point `OPENAI_API_BASE_URL` at `http://localhost:<port>/v1`. To see per-user
attribution, set `client.logging_headers` to
`["x-openwebui-user-email", "x-openwebui-chat-id"]` as `lib/bifrost-config.ts` does.

### Running the tests

```bash
cd backend
PYTHONPATH=. WEBUI_SECRET_KEY=x DATA_DIR=$(mktemp -d) python -m pytest -q open_webui/test
```

Fork-owned tests: `open_webui/test/test_oauth_google_groups.py`,
`open_webui/test/test_model_curation.py`, `open_webui/test/test_model_recommendation.py`,
`open_webui/test/test_flexion_default_system_prompt.py` and
`open_webui/test/migrations/test_flex0001_dup_email_repair.py`.

## Environment variables

What the deployed service sets (from `open-webui-service.ts` and `bin/cdk-infra.ts`),
plus what matters locally. Secrets are injected from Secrets Manager, never as plain env.

| Variable | Deployed value | Notes |
|---|---|---|
| `OPENAI_API_BASE_URL` | `https://llm.cloud.flexion.us/v1` (dev: `https://dev.llm.cloud.flexion.us/v1`) | Bifrost |
| `OPENAI_API_KEY` | Bifrost virtual key (secret) | |
| `ENABLE_FORWARD_USER_INFO_HEADERS` | `true` | Per-user attribution in Bifrost logs |
| `DEFAULT_MODELS` | `bedrock/claude-haiku-5-5` unless the `DEFAULT_MODELS` GitHub var overrides it | |
| `ENABLE_OLLAMA_API` | `false` | |
| `EMBEDDING_ENGINE` (legacy `RAG_EMBEDDING_ENGINE`) | `openai` | Infra currently sets the legacy name |
| `EMBEDDING_MODEL` (legacy `RAG_EMBEDDING_MODEL`) | `bedrock/amazon.titan-embed-text-v2:0` | Infra currently sets the legacy name |
| `EMBEDDING_OPENAI_API_BASE_URL` / `EMBEDDING_OPENAI_API_KEY` (legacy `RAG_OPENAI_API_BASE_URL` / `RAG_OPENAI_API_KEY`) | unset; fall back to `OPENAI_API_BASE_URL` / `OPENAI_API_KEY` | |
| `SYSTEM_MODEL` / `SYSTEM_MODEL_EXTERNAL` (legacy `TASK_MODEL` / `TASK_MODEL_EXTERNAL`) | unset | Model for titles, tags, follow-ups and the Model Helper |
| `ENABLE_LOGIN_FORM` | `false` | Google SSO only |
| `ENABLE_OAUTH_SIGNUP`, `ENABLE_OAUTH_ROLE_MANAGEMENT` | `true` | |
| `OAUTH_ROLES_CLAIM` / `OAUTH_EMAIL_CLAIM` | `groups` / `email` | |
| `OAUTH_ALLOWED_ROLES` / `OAUTH_ADMIN_ROLES` | Google group emails (GitHub vars) | Users in neither are denied |
| `OAUTH_MERGE_ACCOUNTS_BY_EMAIL`, `OAUTH_UPDATE_PICTURE_ON_LOGIN` | `true` | |
| `GOOGLE_CLIENT_ID` / `GOOGLE_CLIENT_SECRET` | GitHub var / secret | |
| `GOOGLE_OAUTH_SCOPE` | `openid email profile https://www.googleapis.com/auth/cloud-identity.groups.readonly` | The groups scope turns on the Cloud Identity groups lookup |
| `OPENID_PROVIDER_URL` | Google's discovery URL | |
| `WEBUI_URL` | `https://<domain>` | OAuth redirects |
| `WEBUI_SECRET_KEY` | generated secret, retained | Shared with the migration task |
| `ENABLE_DB_MIGRATIONS` | `false` | CD runs migrations as a separate task |
| `ENABLE_PERSISTENT_CONFIG` | `false` | Env vars win on every restart |
| `DEFAULT_USER_ROLE` | `user` | |
| `BYPASS_MODEL_ACCESS_CONTROL` | `true` | Every user sees every gateway model |
| `ENABLE_API_KEYS`, `USER_PERMISSIONS_FEATURES_API_KEYS` | `true` | Personal API keys for all users |
| `UVICORN_WORKERS` | `4` | |
| `ENV` | `dev` outside prod | Enables `/docs` in dev |
| Security headers (`CONTENT_SECURITY_POLICY`, `XFRAME_OPTIONS`, `CORS_ALLOW_ORIGIN`, …) | see `open-webui-service.ts` | |

**About the variable names.** Upstream v0.14 renamed the retrieval and task-model
variables: `RAG_EMBEDDING_*` → `EMBEDDING_*`, `RAG_OPENAI_API_*` → `EMBEDDING_OPENAI_API_*`,
`TASK_MODEL*` → `SYSTEM_MODEL*`, `RAG_TOP_K` → `RETRIEVAL_TOP_K`, and so on. v0.14 still reads
the old names as fallbacks, so existing deployments keep working. Prefer the new names
and set only one of each pair. (On `flex` versions before v0.14 only the legacy names are read.)

## Flexion customizations

Everything `flex` changes relative to its upstream base (`git diff v0.14.0 origin/flex --stat`).
These must survive every upstream sync; `scripts/upstream-sync.sh verify` checks that
mechanically (see below).

### Backend

| File | What it does |
|---|---|
| `backend/open_webui/utils/oauth.py` | **Google Groups OAuth.** When the provider is Google and `GOOGLE_OAUTH_SCOPE` includes `cloud-identity.groups.readonly`, `get_user_role` fetches the user's transitive *security* groups from the Cloud Identity API and uses them as roles against `OAUTH_ALLOWED_ROLES` / `OAUTH_ADMIN_ROLES`. Docs: [`docs/oauth-google-groups.md`](docs/oauth-google-groups.md). |
| `backend/open_webui/utils/oauth.py` (fail-closed) | When Google is the provider, the Cloud Identity scope is set and role management is on, an empty or failed groups lookup denies sign-in (403, `GoogleGroupsFetchError` for a failed lookup) instead of falling back to the ID-token claims. `OAUTH_ALLOWED_ROLES='*'` still admits everyone, and the token-exchange path (`token_claims`) is unchanged. |
| `backend/open_webui/test/test_oauth_google_groups.py` | Tests for the above. |
| `backend/open_webui/routers/models.py` | **Provider icons by model ID.** `get_model_profile_image` serves a provider logo from `static/static/providers/` based on the model ID (strips region prefixes like `us.`, applies aliases like `gpt-` → OpenAI), configured by `providers.json`. |
| `backend/open_webui/routers/system_model.py`, `utils/task.py`, `constants.py` | **Model Helper backend.** `POST /api/v1/system_model/model_recommendation/completions` asks the system model to recommend 1-3 models for a described task (`TASKS.MODEL_RECOMMENDATION`, `model_recommendation_template()`). v0.14 turned `routers/tasks.py` into the task-management feature and moved the generation endpoints to `system_model.py`; `tasks.py` is upstream's (listed in `.github/upstream-sync-accept-upstream.txt`). |
| `backend/open_webui/migrations/versions/flex0001_dup_email_repair.py` | **Fork-owned Alembic migration** (#35). Merges duplicate `user` rows that share a case-folded email onto one keeper, so upstream's unique-email index can build. A no-op on a clean DB; a restore guard for pre-2026-09-03 backups. Tested in `test/migrations/test_flex0001_dup_email_repair.py`. |
| `backend/open_webui/routers/openai.py` (`curate_model_list`) | **Curated model list.** A connection's `OPENAI_API_CONFIGS` `model_ids` restricts the picker to those ids in that order, keeping the gateway's metadata. `model_names` sets display names. `model_meta` sets per-model `description`, `capabilities` and `defaultFeatureIds` (sent as `info.meta`, so `DEFAULT_MODEL_METADATA` fills in the rest and a workspace model with the same id replaces it). Infra uses `model_meta` to start chats on tool-capable models with web search and code execution on, and to describe each model in the picker. Tests: `test/test_model_curation.py`. |
| `backend/open_webui/utils/flexion_defaults.py`, hook in `utils/middleware.py` | **Org-wide default system prompt.** Upstream merges `DEFAULT_MODEL_PARAMS` into each request but drops its `system` key, so a default system prompt reached no model. This applies it to every model without its own (a workspace model's prompt wins), before the user's own system prompt. Tests: `test/test_flexion_default_system_prompt.py`. |
| `backend/open_webui/migrations/versions/3c9b0ca343fd_add_knowledge_directory_table.py` | `down_revision` re-pointed to `flex0001_dup_email_repair` so the graph has one head. **Do not restore upstream's value during a sync** (two heads = boot crash loop). |

### Frontend

| File | What it does |
|---|---|
| `src/lib/components/chat/ModelHelperModal.svelte`, `src/lib/apis/index.ts` (`generateModelRecommendation`) | **Model Helper UI.** The Navbar button that opens the modal (`Navbar.svelte`) was lost in the v0.11.3 sync and is restored by the v0.14.0 sync; it is guarded by an enforced marker in `.github/upstream-sync-flex-markers.txt`. |
| `src/lib/components/chat/Placeholder.svelte` | "Welcome To FlexChat" heading on the new-chat screen. |
| `static/static/providers/` | Provider logos plus `providers.json` (icon map, region prefixes, model-prefix aliases). |

### Build and repo

| File | What it does |
|---|---|
| `Dockerfile` | `NODE_OPTIONS=--max-old-space-size=8192` for the Vite build (4096 OOM'd); strips IPv6 CIDR entries from `no_proxy`/`NO_PROXY` before `pip install` (OrbStack injects ranges httpx can't parse). |
| `.github/workflows/publish-flex-image.yml` | Manual workflow that builds `flex` on an ARM runner and pushes `open-webui-<env>:<version>` to ECR. |
| `.github/workflows/upstream-sync.yml`, `upstream-sync-verify.yml` | The merge-based sync (1st and 15th of each month, or manual) runs `scripts/upstream-sync.sh merge` + `verify` and opens a PR into `flex` (draft unless clean). Upstream Sync Verify re-runs the self-test and `verify` on every push to an `upstream-sync/*` PR. This replaced the old rebase-based sync, which silently dropped Flexion features. |
| `scripts/upstream-sync.sh`, `scripts/test-upstream-sync.sh`, `.github/upstream-sync-accept-upstream.txt`, `.github/upstream-sync-flex-markers.txt` | The sync tooling: the script, its throwaway-repo self-test, the accept-upstream list and the Flexion feature markers (see below). |
| `.github/workflows/*.disabled` | Upstream workflows (Docker Hub/GHCR publish, PyPI release, formatting) switched off for the fork. |
| `functions/` | Reference copies of Open WebUI functions installed through Admin → Functions (not loaded automatically): `actions/transcribe-audio.py`, `filters/cameron-walls-transcription.py`, `pipes/advising-agent-answers.py`, and two Gemini pipes (`pipes/gemini.pipe.py`, `pipes/maintained-gemini-pipe.py`) that are being retired in favour of Gemini through Bifrost. |
| `docs/oauth-google-groups.md`, `README_FLEXION.md` | Fork docs. |

`OPENAI_API_CONFIGS` from env is **not** a fork patch any more: upstream reads it natively.

## Keeping up with upstream

`flex` tracks upstream release tags by **merging** them (never rebasing or squashing a sync
PR: merge it with *Create a merge commit* so the release tag stays a real ancestor). The
tooling is `scripts/upstream-sync.sh` (PR #36). `flex` owns `.github/workflows/` in full; a sync
never takes upstream's versions of those files.

```bash
git remote add upstream https://github.com/open-webui/open-webui.git   # once
git fetch upstream --tags --prune --force
git fetch origin

# 1. Branch from flex
git switch -c upstream-sync/vX.Y.Z-$(date +%Y%m%d) origin/flex

# 2. Merge the release tag. Conflicts in .github/workflows keep flex's version,
#    lock files take upstream's; everything else is left as conflict markers
bash scripts/upstream-sync.sh merge vX.Y.Z

# 3. Resolve the remaining markers by hand, keeping Flexion intent, then commit
git add -A && git commit

# 4. Prove no Flexion change was silently replaced by upstream's version
bash scripts/upstream-sync.sh verify
```

How `verify` works: for every path Flexion changed relative to the previous upstream
base, it fails if the path was deleted, or if the merge result is byte-identical to
upstream's version at the new tag (the signature of a silently dropped change). When
taking upstream's version is genuinely right (lock files; a change upstream now ships
natively), add the path to `.github/upstream-sync-accept-upstream.txt` **with a reason**,
in the same PR. `verify` also fails on a Flexion-deleted file the merge brings back
(`RESURRECTED`), follows upstream renames, rejects committed conflict markers and any
change to `.github/workflows/`, and reads the target tag and `flex` tip from trailers on the
merge commit.

For what the byte-identity rule cannot see (a file that kept only part of its Flexion change,
or a feature an earlier sync already lost), `.github/upstream-sync-flex-markers.txt` lists
`path<TAB>literal` pairs, one per user-visible Flexion feature; `verify` fails if a literal is
missing. An optional `pending: <note>` field makes a marker warn-only while a feature is being
restored; drop it in the PR that restores the feature. Add a marker with each new Flexion
feature. Try a list without committing it with `UPSTREAM_SYNC_MARKERS_FILE=/path/to/list`.
`bash scripts/test-upstream-sync.sh` self-tests `merge` and `verify` in throwaway repos; run it after
changing the script.

Then:

1. Push the branch and open a PR to `flex`, including the conflict-resolution log the
   script writes (under `$(git rev-parse --git-path upstream-sync)`).
2. Run the backend tests and a frontend build; check the fork features by hand (Google
   sign-in allowed **and** denied, provider icons, Model Helper, Gemini, RAG).
3. Check for new Alembic revisions: anything that rewrites data needs a backup and a
   rehearsal against a copy of the prod database before prod.
4. After merge, publish the image with **Publish flex image to ECR**
   (`version=vX.Y.Z`, `environment=dev`, then `prod` once dev is verified) and bump the
   image tag in flexion-open-webui-infra. Merging to that repo's `main` deploys to prod.

The rebase runbook that used to live here is obsolete; do not rebase `flex`.

Stacked sync branches: when a sync branch sits on top of other unmerged PRs, `verify` picks the
nearest merge commit carrying an `Upstream-Sync-Target` trailer, which can be an older sync's.
Run it after the lower PRs have merged into `flex` (or against the newest merge commit)
so it checks what you intend.

## Ownership

<!-- TODO: fill in once leadership names an owner. -->

| Role | Who |
|---|---|
| Service owner (accountable) | _TBD_ |
| Maintainers (at least two) | _TBD_ |
| Bifrost gateway / virtual keys | _TBD_ (flexion-bifrost-infra) |
| AWS account / infra | _TBD_ (flexion-open-webui-infra) |
| Escalation channel | _TBD_ |

A `CODEOWNERS` file should follow once maintainers are named.

## Troubleshooting

- **No models in the list.** Check `OPENAI_API_BASE_URL` ends in `/v1` and the key is a
  valid `sk-bf-…` virtual key (`curl -H "Authorization: Bearer $OPENAI_API_KEY"
  $OPENAI_API_BASE_URL/models`). A 401/400 from Bifrost means a missing, malformed or
  deactivated key; an empty list means the key's provider/model allowlist excludes
  everything.
- **A model is listed but fails.** Use the provider-prefixed ID Bifrost lists
  (e.g. `bedrock/…`); raw Bedrock IDs without an inference profile 400.
- **Usage isn't attributed per user in Bifrost.** Check
  `ENABLE_FORWARD_USER_INFO_HEADERS=true` and that `FORWARD_USER_INFO_HEADER_JWT_SECRET` is unset.
- **Google sign-in denied.** The user must be in a group listed in
  `OAUTH_ALLOWED_ROLES` or `OAUTH_ADMIN_ROLES`; groups come from Cloud Identity security
  groups (see [`docs/oauth-google-groups.md`](docs/oauth-google-groups.md)).
- **Docker build OOMs.** Give Docker more memory; the frontend build needs ~8 GB heap.

## Related documentation

- [Open WebUI documentation](https://docs.openwebui.com/)
- flexion-open-webui-infra: `README.md`, `cdk-infra/DEPLOYMENT.md`, `docs/UPGRADING.md`
- flexion-bifrost-infra: `README.md`, `docs/key-broker-api.md`, `docs/vertex-gemini.md`
