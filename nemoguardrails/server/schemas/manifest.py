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

"""Schemas for TrustyAI admin discoverability endpoints (fork-specific)."""

from typing import Any, Dict, List

from pydantic import BaseModel, Field


class ManifestEndpoint(BaseModel):
    """A single fork-specific HTTP endpoint entry in the manifest catalog."""

    path: str = Field(description="URL path of the endpoint.")
    method: str = Field(description="HTTP method for the endpoint.")
    description: str = Field(description="Behavioral contract describing what the endpoint does.")
    deprecated: bool = Field(
        default=False,
        description="Whether FastAPI marks this route as deprecated (clients should prefer a successor).",
    )


class ManifestIdentity(BaseModel):
    """Fork identity and version information."""

    name: str = Field(description="Name identifying this as the TrustyAI fork of NeMo Guardrails.")
    version: str = Field(description="Installed nemoguardrails package version.")
    upstream_delta_summary: str = Field(description="Summary of how this fork diverges from upstream NeMo Guardrails.")


class ManifestDocumentationPointer(BaseModel):
    """A single documentation reference, labeled by scope."""

    url: str = Field(description="Documentation URL.")
    description: str = Field(
        description="What this documentation covers, including whether it is fork-specific or upstream."
    )


class ManifestRailModule(BaseModel):
    """A built-in rail from the engine-neutral rail catalog in this build.

    Sourced from `default_rail_catalog().manifests` (the same catalog IORails and
    LLMRails use), not from walking Colang files. Modules removed at build time by
    `scripts/filter_guardrails.py` simply lack a `rail.py` on disk and do not appear.
    """

    name: str = Field(description="Rail catalog manifest name, e.g. 'self_check.input_check' or 'jailbreak_detection'.")
    surfaces: List[str] = Field(
        default_factory=list,
        description=(
            "Surface names this rail exposes across engines. For LLMRails these are typically "
            "referenced from rails.*.flows; for IORails they are the configured surface names."
        ),
    )


class ManifestAction(BaseModel):
    """A built-in rail action declared in the engine-neutral rail catalog."""

    name: str = Field(
        description="Action name from a rail manifest ActionRef (same name ActionDispatcher registers).",
    )
    source: str = Field(
        default="built-in",
        description="Source classification; catalog-derived actions are always 'built-in'.",
    )


class ManifestEnabledFlows(BaseModel):
    """Rail flows enabled on a config, grouped by rail type."""

    input: List[str] = Field(default_factory=list, description="Flows from rails.input.flows.")
    output: List[str] = Field(default_factory=list, description="Flows from rails.output.flows.")
    retrieval: List[str] = Field(default_factory=list, description="Flows from rails.retrieval.flows.")
    actions: List[str] = Field(
        default_factory=list,
        description="Flows from rails.actions.instant_actions.",
    )
    tool_input: List[str] = Field(default_factory=list, description="Flows from rails.tool_input.flows.")
    tool_output: List[str] = Field(default_factory=list, description="Flows from rails.tool_output.flows.")


class AdminConfigDetail(BaseModel):
    """Full admin view of one mounted guardrails config.

    Returned by ``GET /admin/configs`` (as map values) and ``GET /admin/config/{id}``.
    """

    rails_config: Dict[str, Any] = Field(
        description="JSON dump of the parsed RailsConfig object used by the live server.",
    )
    rails: ManifestEnabledFlows = Field(
        default_factory=ManifestEnabledFlows,
        description="Enabled rail flow names derived from the same RailsConfig.",
    )
    files: Dict[str, str] = Field(
        default_factory=dict,
        description="Raw text contents of files under the config directory (relative path -> content).",
    )


class TrustyAINemoCRDVersion(BaseModel):
    """Stores a snapshot of the TrustyAI NemoGuardrails CRD."""

    crd: str = Field(
        default="trustyai.opendatahub.io/v1alpha1",
        description="NemoGuardrails CRD API group/version managing this deployment.",
    )
    config_schema: dict[str, str] = Field(
        default_factory=dict,
        description="Configuration environment variables and what they control.",
    )
    request_headers: dict[str, str] = Field(
        default_factory=dict,
        description="Request headers this deployment forwards to, or opts out of, the LLM provider.",
    )


class CapabilityManifest(BaseModel):
    """Fork / server capability document for GET /admin/info.

    Covers identity, endpoints, documentation, rails, and actions. Does not
    include per-config payloads.
    """

    identity: ManifestIdentity
    endpoints: List[ManifestEndpoint] = Field(
        default_factory=list,
        description="Catalog of TrustyAI HTTP endpoints with behavioral contracts.",
    )
    documentation: List[ManifestDocumentationPointer] = Field(default_factory=list)
    integration: TrustyAINemoCRDVersion
    rails: List[ManifestRailModule] = Field(
        default_factory=list,
        description="Built-in rails from the engine-neutral rail catalog present in this build.",
    )
    actions: List[ManifestAction] = Field(
        default_factory=list,
        description=(
            "Declared built-in rail actions from `default_rail_catalog().manifests` "
            "(each manifest's `actions.refs`), not from loading mounted configs."
        ),
    )
