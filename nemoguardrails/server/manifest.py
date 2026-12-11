# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""TrustyAI admin discoverability endpoints under /admin/*.

Fork capability (`/admin/info`, `/admin/info/rails`, `/admin/info/actions`) and
per-config inspection (`/admin/configs`, `/admin/config/{id}`) live here so the
operator admin kube-rbac-proxy (Service port 444) gates them. `api.py` only
needs `include_router(router)`.
"""

from __future__ import annotations

import inspect
import logging
import os
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Dict, List, Optional

from fastapi import APIRouter, FastAPI, HTTPException, Request

from nemoguardrails import RailsConfig, __version__
from nemoguardrails.manifests import RailCatalog, default_rail_catalog
from nemoguardrails.server.schemas.manifest import (
    AdminConfigDetail,
    CapabilityManifest,
    ManifestAction,
    ManifestDocumentationPointer,
    ManifestEnabledFlows,
    ManifestEndpoint,
    ManifestIdentity,
    ManifestRailModule,
    TrustyAINemoCRDVersion,
)

log = logging.getLogger(__name__)

MANIFEST_PATH = "/admin/info"
MANIFEST_RAILS_PATH = "/admin/info/rails"
MANIFEST_ACTIONS_PATH = "/admin/info/actions"
ADMIN_CONFIGS_PATH = "/admin/configs"
ADMIN_CONFIG_PATH = "/admin/config/{config_id}"

_MANIFEST_ATTR = "_fork_capability_manifest"

FORK_MANIFEST_TAG = "TrustyAI"

_FORK_NAME = "NeMo-Guardrails (TrustyAI fork)"
_FORK_UPSTREAM_DELTA_SUMMARY = (
    "Forwards X-* request headers to the configured LLM provider (see "
    "integration.request_headers) and serves the fork-only endpoints listed in "
    "`endpoints`. /v1/guardrail/checks is deprecated in favor of upstream /v1/checks."
)
_FORK_DOCUMENTATION = [
    ManifestDocumentationPointer(
        url="https://github.com/trustyai-explainability/NeMo-Guardrails/blob/develop/CLAUDE.md",
        description=(
            "Contributor notes on TrustyAI fork changes. May lag behind "
            "this manifest, which is generated from the running server."
        ),
    ),
    ManifestDocumentationPointer(
        url="https://github.com/trustyai-explainability/NeMo-Guardrails/tree/develop/docs",
        description=(
            "TrustyAI fork product documentation (getting started, configuration, "
            "deployment, evaluation). May lag behind this manifest for "
            "admin discoverability endpoints."
        ),
    ),
    ManifestDocumentationPointer(
        url="https://docs.nvidia.com/nemo/guardrails/_mcp/server",
        description=(
            "Upstream NVIDIA NeMo Guardrails documentation MCP server. Covers "
            "general/upstream behavior only -- it does not include this fork's "
            "admin discoverability endpoints, TrustyAI CRD integration, or header "
            "forwarding behavior described in this manifest."
        ),
    ),
]
_FORK_INTEGRATION = TrustyAINemoCRDVersion(
    # Operator/CRD-owned knobs only; process env like MAIN_MODEL_* is not CRD config.
    config_schema={},
    request_headers={
        "Authorization": "Used for cluster/proxy authentication; never forwarded to the LLM provider.",
        "X-Authorization": "Sent to the LLM provider as Authorization when the model has no static API key.",
        "X-*": (
            "Forwarded to the LLM provider, except X-Forwarded-*, X-Real-*, X-Request-Id, and X-Remote-* proxy headers."
        ),
    },
)


def _iter_routes(routes):
    """Recursively flatten a FastAPI/Starlette route tree."""
    for route in routes:
        nested = getattr(route, "routes", None)
        if nested is None:
            original_router = getattr(route, "original_router", None)
            nested = getattr(original_router, "routes", None)
        if nested:
            yield from _iter_routes(nested)
        else:
            yield route


def _route_description(route) -> str:
    """Extract a one-line behavioral contract from FastAPI route metadata."""
    summary = getattr(route, "summary", None)
    if summary:
        return summary
    doc = inspect.getdoc(getattr(route, "endpoint", None))
    if doc:
        return doc.split("\n", maxsplit=1)[0].strip()
    return getattr(route, "description", None) or ""


def _discover_fork_endpoints(routes) -> list[ManifestEndpoint]:
    """List TrustyAI-tagged HTTP routes for the endpoint catalog."""
    endpoints: list[ManifestEndpoint] = []
    for route in _iter_routes(routes):
        if FORK_MANIFEST_TAG not in (getattr(route, "tags", None) or []):
            continue
        path = getattr(route, "path", None)
        if not path:
            continue
        description = _route_description(route)
        deprecated = bool(getattr(route, "deprecated", False))
        for method in sorted(getattr(route, "methods", None) or []):
            endpoints.append(
                ManifestEndpoint(
                    path=path,
                    method=method,
                    description=description,
                    deprecated=deprecated,
                )
            )
    return endpoints


def _discover_library_rails(catalog: Optional[RailCatalog] = None) -> list[ManifestRailModule]:
    """Discover built-in rails from the engine-neutral rail catalog.

    Uses ``default_rail_catalog().manifests`` -- the same source IORails and the
    rail-compilation path use -- rather than walking or parsing Colang files.
    """
    catalog = default_rail_catalog() if catalog is None else catalog
    return [
        ManifestRailModule(
            name=name,
            surfaces=sorted({surface.name for surface in manifest.surfaces}),
        )
        for name, manifest in sorted(catalog.manifests.items())
    ]


def _discover_catalog_actions(catalog: Optional[RailCatalog] = None) -> list[ManifestAction]:
    """Discover declared built-in rail actions from the engine-neutral rail catalog.

    Derives action names from each manifest's ``actions.refs`` -- the same
    declarations ``ActionDispatcher`` registers as lazy manifest actions --
    without constructing LLMRails or walking mounted configs.
    """
    catalog = default_rail_catalog() if catalog is None else catalog
    by_name: dict[str, ManifestAction] = {}
    for manifest in catalog.manifests.values():
        refs = manifest.actions.refs if manifest.actions is not None else ()
        for action_ref in refs:
            by_name.setdefault(
                action_ref.name,
                ManifestAction(name=action_ref.name, source="built-in"),
            )
    return [by_name[name] for name in sorted(by_name)]


def _config_path(app, config_id: str) -> str:
    """Resolve a catalog config id to its on-disk path (matches `_get_rails`)."""
    if app.single_config_mode:
        return app.rails_config_path
    return os.path.join(app.rails_config_path, config_id)


def _enabled_flows_from_config(config: RailsConfig) -> ManifestEnabledFlows:
    """Derive enabled flow lists from the live RailsConfig object."""
    return ManifestEnabledFlows(
        input=sorted(config.rails.input.flows),
        output=sorted(config.rails.output.flows),
        retrieval=sorted(config.rails.retrieval.flows),
        actions=sorted(config.rails.actions.instant_actions or []),
        tool_input=sorted(config.rails.tool_input.flows),
        tool_output=sorted(config.rails.tool_output.flows),
    )


def _read_config_files(full_path: str) -> Dict[str, str]:
    """Read text files under a config directory as relative-path -> content."""
    files: Dict[str, str] = {}
    if not os.path.isdir(full_path):
        return files

    for root, dirs, filenames in os.walk(full_path):
        dirs[:] = [d for d in sorted(dirs) if d not in {"__pycache__", ".git"}]
        for name in sorted(filenames):
            if name.endswith((".pyc", ".pyo")):
                continue
            path = os.path.join(root, name)
            rel = os.path.relpath(path, full_path)
            try:
                with open(path, encoding="utf-8", errors="replace") as handle:
                    files[rel] = handle.read()
            except OSError as exc:
                log.warning(
                    "Skipping config file %r in admin dump: failed to read (%s)",
                    path,
                    type(exc).__name__,
                )
    return files


async def _load_rails(app, config_id: str):
    """Load LLMRails via the server's shared cache (`_get_rails`)."""
    # Local import: api.py imports this module late; avoid a circular import.
    from nemoguardrails.server.api import _get_rails

    try:
        return await _get_rails([config_id])
    except ValueError as exc:
        message = str(exc)
        not_found = any(
            fragment in message
            for fragment in (
                "No valid rails configuration found",
                "Invalid config path",
                "Invalid configuration ids",
                "Access to the specified path is not allowed",
                "Invalid config_id",
            )
        )
        if not_found:
            raise HTTPException(
                status_code=404,
                detail=f"No guardrail configuration with id '{config_id}' found",
            ) from exc
        raise HTTPException(status_code=400, detail=message) from exc


async def _v1_config_ids() -> list[str]:
    """Config ids from the existing ``/v1/rails/configs`` handler (unchanged)."""
    # Local import: api.py imports this module late; avoid a circular import.
    from nemoguardrails.server.api import get_rails_configs

    try:
        return [entry["id"] for entry in await get_rails_configs()]
    except OSError:
        # Missing mount path: /v1 raises on listdir; admin catalogs stay empty.
        return []


async def _require_catalog_config_id(config_id: str) -> None:
    """404 unless ``config_id`` is returned by ``get_rails_configs``."""
    if config_id not in await _v1_config_ids():
        raise HTTPException(
            status_code=404,
            detail=f"No guardrail configuration with id '{config_id}' found",
        )


async def _build_config_detail(app, config_id: str) -> AdminConfigDetail:
    """Build admin config detail from the live server RailsConfig + on-disk files."""
    rails = await _load_rails(app, config_id)
    full_path = _config_path(app, config_id)
    rails_config_dump: Dict[str, Any] = rails.config.model_dump(mode="json")
    return AdminConfigDetail(
        rails_config=rails_config_dump,
        rails=_enabled_flows_from_config(rails.config),
        files=_read_config_files(full_path),
    )


def _get_manifest_document(app) -> Optional[CapabilityManifest]:
    return getattr(app, _MANIFEST_ATTR, None)


def build_manifest(app) -> CapabilityManifest:
    """Build the fork capability document (no per-config payloads)."""
    endpoints = _discover_fork_endpoints(app.routes)
    if not endpoints:
        log.warning(
            "No routes tagged with %r were found; the manifest endpoint catalog will be empty.",
            FORK_MANIFEST_TAG,
        )

    catalog = default_rail_catalog()
    return CapabilityManifest(
        identity=ManifestIdentity(
            name=_FORK_NAME,
            version=__version__,
            upstream_delta_summary=_FORK_UPSTREAM_DELTA_SUMMARY,
        ),
        endpoints=endpoints,
        documentation=_FORK_DOCUMENTATION,
        integration=_FORK_INTEGRATION,
        rails=_discover_library_rails(catalog=catalog),
        actions=_discover_catalog_actions(catalog=catalog),
    )


def init_manifest(app) -> CapabilityManifest:
    """Attach fork manifest state to `app` at startup / in tests."""
    document = build_manifest(app)
    setattr(app, _MANIFEST_ATTR, document)
    return document


def reset_manifest(app) -> None:
    """Clear fork manifest state on `app` (tests)."""
    setattr(app, _MANIFEST_ATTR, None)


@asynccontextmanager
async def _manifest_lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Build the manifest once at startup; nested inside `api.py`'s lifespan."""
    init_manifest(app)
    yield


router = APIRouter(tags=[FORK_MANIFEST_TAG], lifespan=_manifest_lifespan)


@router.get(
    MANIFEST_PATH,
    response_model=CapabilityManifest,
    summary="Fork / server capability manifest (rails + actions).",
)
def get_manifest(request: Request):
    """Return fork-level capabilities: identity, endpoints, docs, rails, and actions."""
    document = _get_manifest_document(request.app)
    if document is None:
        document = init_manifest(request.app)
    document.endpoints = _discover_fork_endpoints(request.app.routes)
    return document


@router.get(
    MANIFEST_RAILS_PATH,
    response_model=List[ManifestRailModule],
    summary="Built-in rails available in this server build.",
)
def get_manifest_rails(request: Request):
    """Return the library rail catalog for this build."""
    document = _get_manifest_document(request.app)
    if document is None:
        document = init_manifest(request.app)
    return document.rails


@router.get(
    MANIFEST_ACTIONS_PATH,
    response_model=List[ManifestAction],
    summary="Built-in rail actions declared in this server build.",
)
def get_manifest_actions(request: Request):
    """Return declared built-in rail actions from the engine-neutral rail catalog."""
    document = _get_manifest_document(request.app)
    if document is None:
        document = init_manifest(request.app)
    return document.actions


@router.get(
    ADMIN_CONFIGS_PATH,
    response_model=Dict[str, AdminConfigDetail],
    summary="Map of all mounted configs (parsed RailsConfig + files).",
)
async def get_admin_configs(request: Request):
    """Return config_id -> AdminConfigDetail for every mounted config."""
    details: Dict[str, AdminConfigDetail] = {}
    for config_id in await _v1_config_ids():
        try:
            details[config_id] = await _build_config_detail(request.app, config_id)
        except HTTPException as exc:
            if exc.status_code == 404:
                log.warning("Skipping missing config %r in /admin/configs", config_id)
                continue
            raise
    return details


@router.get(
    ADMIN_CONFIG_PATH,
    response_model=AdminConfigDetail,
    summary="Single mounted config (parsed RailsConfig + files).",
)
async def get_admin_config(config_id: str, request: Request):
    """Return AdminConfigDetail for one config id (must be in the /v1 catalog)."""
    await _require_catalog_config_id(config_id)
    return await _build_config_detail(request.app, config_id)

