---
name: "trustyai-nemo-guardrails"
description: "Answers questions about the TrustyAI fork of NeMo Guardrails from a running server's admin discoverability endpoints (/admin/info, /admin/info/rails, /admin/info/actions). Use for fork-specific endpoints, rail catalog names and surfaces, declared built-in rail actions, or NemoGuardrails CRD integration. Trigger keywords - TrustyAI fork, what's different in this fork, capability manifest, /admin/info, /admin/info/rails, /admin/info/actions, rail catalog, NemoGuardrails CRD."
license: "Apache-2.0"
---

# TrustyAI NeMo Guardrails

Use this skill for questions about how the **TrustyAI fork** of NeMo Guardrails
differs from upstream, or about fork-specific endpoints and their behavioral
contracts. Answer from a running server's live admin discoverability endpoints,
not from memory or static docs. Those endpoints are generated from the actual
route table plus `default_rail_catalog().manifests` and are the source of truth
for what this deployment actually serves.

For general NeMo Guardrails product-usage questions (installation,
`config.yml`, Colang, rail catalog, etc.) that aren't specific to this fork,
use `guardrails-developer-guide` instead.

## Scope

This skill covers **Claude Code only**. It is not published to any platform
skill registry — it ships as a plugin checked into this repository and is
picked up automatically by any skill-discovering client that has the repo
checked out, per `AGENTS.md`'s "Agent Skills" section. No per-developer
install step is required beyond having the repo cloned.

## Admin Discoverability Endpoints

These paths are served by the fork-only RHAI-517 server module
(`nemoguardrails/server/manifest.py`, from PR #69). They live under `/admin/*`
so the operator admin kube-rbac-proxy (Service port 444) gates them. If a
checkout or image predates that change, the paths 404 — treat that as a
version mismatch, not as a reason to invent fields.

| Path | Returns |
| --- | --- |
| `GET /admin/info` | Fork capability document: identity, TrustyAI-tagged endpoints (each with `path` / `method` / `description` / `deprecated`), documentation pointers, CRD integration metadata, built-in rails, and declared built-in rail actions. Does **not** include per-config payloads. |
| `GET /admin/info/rails` | Built-in rails from `default_rail_catalog().manifests`: each entry is a rail manifest `name` plus its `surfaces` (same as `rails` on the parent). Not Colang flow inventories and not a filesystem walk of `.co` files. |
| `GET /admin/info/actions` | Declared built-in rail actions derived from each catalog manifest's `actions.refs` (same as `actions` on the parent). Not a union of live ActionDispatchers across mounted configs, and does not call `_get_rails()`. |

For **which config ids are mounted**, use upstream `GET /v1/rails/configs`
on the main `/v1` surface (Service port 443 when auth is enabled). That list
is not part of `/admin/info`.

## Access Model (intended vs today)

**Intended (external / workstation agents):** the TrustyAI operator exposes an
**admin Route** (or equivalent) to Service port 444. Agents call that URL for
`/admin/info*` with a bearer token that can `create`
`nemoguardrails.trustyai.opendatahub.io/<cr-name>`. The main app Route stays
on the public listener only and must not be used for `/admin/*`.

**Today:** many deployments still have **no admin Route**. The public Route
fronts only the main API. Operand `NetworkPolicy` behavior depends on
placement:

- **Default same-namespace placement + auth:** admits the listeners the
  Service publishes, including the admin listener (8444 / Service port 444)
  for callers in that namespace.
- **AI Gateway shared-infra placement:** public listener only; the admin
  listener is **not** granted.

Either way, cluster-internal `*.svc:444` URLs do not help a **workstation**
agent. Until an admin Route exists, prefer a **local `nemoguardrails server`**
for live JSON, or fall back to `CLAUDE.md` — do not treat in-cluster admin
URLs as reachable from outside the cluster.

## Finding The Endpoints

1. **Admin Route URL (preferred when present).** Read the CR annotation and
   use it only if it is a reachable external/admin hostname (not a bare
   `*.svc` name from a workstation):

   ```text
   oc get nemoguardrails <cr-name> -n <namespace> \
     -o jsonpath='{.metadata.annotations.trustyai\.opendatahub\.io/nemo-guardrails-manifest-url}'
   ```

   If the value is still `https://…svc:444/…` (or similar cluster-DNS only),
   the operator has not exposed admin yet — skip to (2). When auth is enabled,
   send `Authorization: Bearer <token>` with `create` on that CR. Never disable
   TLS verification.

2. **Local `nemoguardrails server`.** Fetch
   `http://<host>:<port>/admin/info` (and `/admin/info/rails`,
   `/admin/info/actions`). No proxy or token. Use this for workstation agents
   when no admin Route is available.

3. **Do not rely on port-forward to Service port 444** as the primary path
   for workstation agents. It can work on some clusters (especially
   same-namespace installs) and hang or fail on others. If the user already
   has a working forward, you may use it; if it fails once, stop and use (2)
   or the fallback below.

## Handling Failures

A failed fetch is not a dead end. Tell the user which step failed, quote the
error, and use the guidance below.

- **No admin Route / only `*.svc:444` from a workstation.** Expected until the
  operator exposes admin. Use a local server or `CLAUDE.md`.
- **Connection refused, DNS failure, timeout, or port-forward hang against
  `:444`.** From a workstation, assume admin is not externally reachable (no
  admin Route; annotation may still be cluster-DNS only), not that the pod is
  necessarily down. In-cluster callers may still reach `:444` on
  same-namespace + auth installs. Prefer local server or `CLAUDE.md` for
  workstation agents.
- **404 on an admin URL.** Image may predate these endpoints, or the request
  hit the main port (443), which returns 404 outside `/v1/*`. Don't second-guess
  with the checkout's path constants; the deployment may be on a different
  version.
- **401.** Token missing, malformed, or expired — ask the user to `oc login`
  and retry.
- **403.** Token valid but not authorized — ask
  `oc auth can-i create nemoguardrails.trustyai.opendatahub.io/<cr-name> -n <namespace>`.
  View-only users cannot read admin endpoints. Retrying the same token will not
  help.
- **TLS error.** Never disable certificate verification. Report the error
  verbatim.
- **Annotation missing.** Older operator — check
  `security.opendatahub.io/enable-auth` and whether an admin Route exists at
  all.
- **Admin still unreachable.** Fall back to the "Key fork changes" section of
  `CLAUDE.md`, and say this is best-effort and may be out of date. Never invent
  fork-specific behavior. Do not invent
  `spec.networkPolicy.additionalIngress` peers to open the admin listener
  unless a maintainer has documented that as supported.
- **Empty or sparse `rails` / `actions`.** Treat that as a build/catalog fact
  (for example modules removed by `scripts/filter_guardrails.py`), not as a
  mounted-config load failure. Rails and actions come from
  `default_rail_catalog().manifests` and do not depend on `rails_config_path`.

## Using The Content

1. Start with `GET /admin/info` for fork identity, endpoints, docs, rails, and
   actions. Use `/admin/info/rails` or `/admin/info/actions` when only that
   slice is needed.
2. Interpret `rails` as catalog rail manifest names with `surfaces` (for
   example `self_check.input_check` → `["self check input"]`). Do not expect a
   `flows` field on rail entries.
3. Interpret `actions` as declared built-in `ActionRef.name` values from the
   catalog (`source` is `built-in`). Do not expect custom config-local actions
   here; those are outside this fork-level catalog.
4. For mounted config ids, call `GET /v1/rails/configs` on the main `/v1`
   surface, not `/admin/info`.
5. Prefer the live JSON as the field contract. Optionally read
   `nemoguardrails/server/schemas/manifest.py` when that file exists in the
   checkout (`CapabilityManifest`, `ManifestRailModule`, `ManifestAction`,
   `ManifestEndpoint`, etc.), and tell the user the checkout may not match
   the deployment. If the schema file is missing, stay with the live response
   plus this skill — do not invent older shapes such as per-config summaries,
   rail `flows`, or ActionDispatcher-derived actions. Do **not** expect
   `/openapi.json` on the admin port: kube-rbac-proxy-admin only allows
   `/admin/*`. On a local unproxied server, `/openapi.json` on that process is
   fine if needed.
6. Quote the response field values directly (exact endpoint paths,
   `deprecated` flags, rail/action names, and behavioral contract text)
   instead of paraphrasing from memory or static docs.

## Related Skills

- Use `guardrails-developer-guide` for upstream/general product-usage
  questions.
- Use `guardrails-developer-create-guardrails` when the user wants to build a
  guardrails configuration rather than ask about this fork's own behavior.
