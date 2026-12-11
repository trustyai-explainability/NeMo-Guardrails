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

"""Tests for TrustyAI admin discoverability endpoints (/admin/info*, /admin/config*)."""

from urllib.parse import urlparse

import pytest

pytest.importorskip("openai", reason="openai is required for server tests")
from fastapi.testclient import TestClient

from nemoguardrails import utils
from nemoguardrails.server import api
from nemoguardrails.server import manifest as manifest_module
from nemoguardrails.server.manifest import (
    ADMIN_CONFIGS_PATH,
    MANIFEST_ACTIONS_PATH,
    MANIFEST_PATH,
    MANIFEST_RAILS_PATH,
    build_manifest,
    init_manifest,
    reset_manifest,
)

client = TestClient(api.app)


@pytest.fixture(scope="function", autouse=True)
def setup_manifest():
    """Generate the manifest the same way the manifest router lifespan does at startup."""
    init_manifest(api.app)
    yield
    reset_manifest(api.app)
    api.llm_rails_instances.clear()


def test_manifest_returns_200_with_rails_and_actions():
    """GET /admin/info returns fork capability including rails and actions."""
    assert MANIFEST_PATH == "/admin/info"

    response = client.get(MANIFEST_PATH)

    assert response.status_code == 200
    body = response.json()
    identity = body["identity"]
    assert identity["name"] == "NeMo-Guardrails (TrustyAI fork)"
    assert identity["version"]
    assert identity["upstream_delta_summary"]
    assert "rails" in body
    assert "actions" in body
    assert "configs" not in body


def test_manifest_lists_guardrail_checks_with_behavioral_contract():
    """The endpoint catalog includes /v1/guardrail/checks with method, contract, and deprecation."""
    response = client.get(MANIFEST_PATH)

    endpoints = {e["path"]: e for e in response.json()["endpoints"]}
    assert "/v1/guardrail/checks" in endpoints
    assert endpoints["/v1/guardrail/checks"]["method"] == "POST"
    assert endpoints["/v1/guardrail/checks"]["description"]
    assert endpoints["/v1/guardrail/checks"]["deprecated"] is True


def test_manifest_excludes_upstream_and_actions_server_endpoints():
    """Upstream and actions-server endpoints are not listed."""
    response = client.get(MANIFEST_PATH)

    paths = {e["path"] for e in response.json()["endpoints"]}
    assert "/v1/checks" not in paths
    assert "/v1/actions/list" not in paths
    assert "/v1/actions/run" not in paths
    assert "/v1/runtime/rails" not in paths


def test_manifest_documentation_pointers_distinguish_fork_from_upstream():
    """Documentation pointers are present and label upstream vs. fork-specific scope."""
    response = client.get(MANIFEST_PATH)

    docs = response.json()["documentation"]
    assert any("CLAUDE.md" in d["url"] for d in docs)
    assert any(d["url"].endswith("/docs") or "/tree/develop/docs" in d["url"] for d in docs)
    upstream_entry = next(d for d in docs if urlparse(d["url"]).hostname == "docs.nvidia.com")
    assert "upstream" in upstream_entry["description"].lower()


def test_manifest_integration_metadata_present():
    """TrustyAI integration points (CRD, headers) are populated; env knobs are not CRD schema."""
    response = client.get(MANIFEST_PATH)

    integration = response.json()["integration"]
    assert integration["crd"] == "trustyai.opendatahub.io/v1alpha1"
    assert integration["config_schema"] == {}
    assert "never forwarded" in integration["request_headers"]["Authorization"]
    assert "X-Authorization" in integration["request_headers"]


def test_manifest_delta_summary_flags_deprecated_checks_endpoint():
    """The identity summary must not present the deprecated endpoint as current."""
    summary = client.get(MANIFEST_PATH).json()["identity"]["upstream_delta_summary"]

    assert "/v1/guardrail/checks is deprecated" in summary
    assert "/v1/checks" in summary


def test_manifest_does_not_leak_env_var_values(monkeypatch):
    """The manifest must not echo process env values into the response body."""
    monkeypatch.setenv("MAIN_MODEL_BASE_URL", "http://internal-secret-host:1234")
    init_manifest(api.app)

    response = client.get(MANIFEST_PATH)

    assert "internal-secret-host" not in response.text


def test_manifest_lists_catalog_rails_and_surfaces():
    """The rails catalog lists built-in rail manifests with their surface names."""
    response = client.get(MANIFEST_PATH)

    rails = {r["name"]: r["surfaces"] for r in response.json()["rails"]}
    assert rails["self_check.input_check"] == ["self check input"]
    assert rails["self_check.facts"] == ["self check facts"]
    assert rails["self_check.output_check"] == ["self check output"]
    assert rails["jailbreak_detection"] == ["jailbreak detection heuristics", "jailbreak detection model"]
    assert "flows" not in response.json()["rails"][0]


def test_manifest_rails_subpath_matches_parent():
    """GET /admin/info/rails returns the same rails catalog as the parent document."""
    parent = client.get(MANIFEST_PATH)
    rails = client.get(MANIFEST_RAILS_PATH)

    assert rails.status_code == 200
    assert rails.json() == parent.json()["rails"]


def test_manifest_actions_subpath_returns_catalog_actions():
    """GET /admin/info/actions returns declared built-in actions from the rail catalog."""
    parent = client.get(MANIFEST_PATH)
    response = client.get(MANIFEST_ACTIONS_PATH)

    assert response.status_code == 200
    actions = response.json()
    assert actions == parent.json()["actions"]
    assert isinstance(actions, list)
    assert len(actions) > 0
    by_name = {action["name"]: action for action in actions}
    assert "self_check_input" in by_name
    assert by_name["self_check_input"]["source"] == "built-in"
    assert all(action["source"] == "built-in" for action in actions)


def test_admin_configs_map_matches_rails_configs_ids(monkeypatch):
    """GET /admin/configs covers the same ids as /v1/rails/configs."""
    monkeypatch.setattr(api.app, "single_config_mode", False)
    monkeypatch.setattr(api.app, "rails_config_path", utils.get_examples_data_path("bots"))
    init_manifest(api.app)

    admin = client.get(ADMIN_CONFIGS_PATH)
    configs_response = client.get("/v1/rails/configs")

    assert admin.status_code == 200
    configs = admin.json()
    assert set(configs.keys()) == {c["id"] for c in configs_response.json()}
    detail = configs["abc"]
    assert "rails_config" in detail
    assert "files" in detail
    assert "rails" in detail
    assert "config.yml" in detail["files"] or any(name.endswith("config.yml") for name in detail["files"])
    assert detail["rails"]["input"] == ["self check input"]
    assert detail["rails"]["output"] == ["self check output"]


def test_admin_config_by_id_returns_detail(monkeypatch):
    """GET /admin/config/{id} returns RailsConfig dump + files for one config."""
    monkeypatch.setattr(api.app, "single_config_mode", False)
    monkeypatch.setattr(api.app, "rails_config_path", utils.get_examples_data_path("bots"))
    init_manifest(api.app)

    response = client.get("/admin/config/abc")

    assert response.status_code == 200
    detail = response.json()
    assert isinstance(detail["rails_config"], dict)
    assert "models" in detail["rails_config"]
    assert detail["files"]
    assert detail["rails"]["input"] == ["self check input"]


def test_admin_config_unknown_id_returns_404(monkeypatch):
    """Unknown config id returns 404."""
    monkeypatch.setattr(api.app, "single_config_mode", False)
    monkeypatch.setattr(api.app, "rails_config_path", utils.get_examples_data_path("bots"))
    init_manifest(api.app)

    response = client.get("/admin/config/does-not-exist")

    assert response.status_code == 404


def test_admin_configs_reflect_single_config_mode(monkeypatch):
    """In single-config mode, /admin/configs returns the one configured id."""
    single_config_path = utils.get_examples_data_path("bots/hello_world")
    monkeypatch.setattr(api.app, "single_config_mode", True)
    monkeypatch.setattr(api.app, "single_config_id", "hello_world")
    monkeypatch.setattr(api.app, "rails_config_path", single_config_path)
    init_manifest(api.app)

    response = client.get(ADMIN_CONFIGS_PATH)

    assert response.status_code == 200
    assert set(response.json().keys()) == {"hello_world"}
    # By-id must use the same catalog membership as /v1/rails/configs.
    assert client.get("/admin/config/hello_world").status_code == 200
    assert client.get("/admin/config/abc").status_code == 404


def test_build_manifest_tolerates_no_fork_endpoints(monkeypatch, caplog):
    """No tagged routes yields an empty endpoint catalog and a warning, not a startup failure."""
    monkeypatch.setattr(manifest_module, "_discover_fork_endpoints", lambda routes: [])

    with caplog.at_level("WARNING", logger="nemoguardrails.server.manifest"):
        document = build_manifest(api.app)

    assert document.endpoints == []
    assert "TrustyAI" in caplog.text


def test_discover_library_rails_and_actions_use_injected_catalog():
    """Rails and actions discovery read from an injected RailCatalog, not live configs."""
    from nemoguardrails.manifests import (
        ActionRef,
        RailActions,
        RailCatalog,
        RailDirection,
        RailManifest,
        RailManifestRecord,
        RailMetadata,
        RailSpec,
        RailSurface,
    )

    action_a = ActionRef(name="demo_action_a", target="module:demo_action_a")
    action_b = ActionRef(name="demo_action_b", target="module:demo_action_b")
    catalog = RailCatalog(
        [
            RailManifestRecord(
                source="test.demo",
                manifest=RailManifest(
                    name="demo.rail",
                    metadata=RailMetadata(display_name="Demo"),
                    spec=RailSpec(
                        actions=RailActions(refs=(action_a, action_b)),
                        surfaces=(
                            RailSurface(name="demo surface b", direction=RailDirection.OUTPUT, action=action_b),
                            RailSurface(name="demo surface a", direction=RailDirection.INPUT, action=action_a),
                        ),
                    ),
                ),
            )
        ]
    )

    rails = manifest_module._discover_library_rails(catalog=catalog)
    actions = manifest_module._discover_catalog_actions(catalog=catalog)

    assert len(rails) == 1
    assert rails[0].name == "demo.rail"
    assert rails[0].surfaces == ["demo surface a", "demo surface b"]
    assert [(action.name, action.source) for action in actions] == [
        ("demo_action_a", "built-in"),
        ("demo_action_b", "built-in"),
    ]


def test_manifest_actions_do_not_initialize_configs(monkeypatch):
    """Action discovery must not construct LLMRails / call `_get_rails`."""

    async def fail_get_rails(*_args, **_kwargs):
        raise AssertionError("_get_rails must not be called during action discovery")

    monkeypatch.setattr(api, "_get_rails", fail_get_rails)
    init_manifest(api.app)

    response = client.get(MANIFEST_ACTIONS_PATH)

    assert response.status_code == 200
    assert any(action["name"] == "self_check_input" for action in response.json())


def test_manifest_is_wired_through_app_lifespan():
    """Manifest is built by router lifespan, not only by the test fixture."""
    reset_manifest(api.app)
    with TestClient(api.app) as lifespan_client:
        response = lifespan_client.get(MANIFEST_PATH)
        assert response.status_code == 200
        assert response.json()["endpoints"]


def test_admin_routes_are_under_admin_prefix():
    """Admin discoverability routes are all under /admin (admin-proxy surface)."""
    admin_paths = {
        path
        for route in manifest_module._iter_routes(api.app.routes)
        if (path := getattr(route, "path", None)) and path.startswith("/admin")
    }
    assert MANIFEST_PATH in admin_paths
    assert MANIFEST_RAILS_PATH in admin_paths
    assert MANIFEST_ACTIONS_PATH in admin_paths
    assert ADMIN_CONFIGS_PATH in admin_paths
    assert "/admin/config/{config_id}" in admin_paths
    assert not any(path.startswith("/v1/runtime") for path in admin_paths)


def test_admin_info_tolerates_missing_rails_config_path(monkeypatch):
    """Admin discoverability does not depend on mounted configs being present."""
    monkeypatch.setattr(api.app, "rails_config_path", "/nonexistent/path")
    monkeypatch.setattr(api.app, "single_config_mode", False)
    init_manifest(api.app)

    with TestClient(api.app) as live_client:
        manifest = live_client.get(MANIFEST_PATH)
        assert manifest.status_code == 200
        body = manifest.json()
        assert "configs" not in body
        # Catalog rails/actions are independent of mounted configs.
        assert any(rail["name"] == "self_check.input_check" for rail in body["rails"])
        assert any(action["name"] == "self_check_input" for action in body["actions"])
        # /admin/configs must not 500 when the mount path is missing.
        configs = live_client.get(ADMIN_CONFIGS_PATH)
        assert configs.status_code == 200
        assert configs.json() == {}
