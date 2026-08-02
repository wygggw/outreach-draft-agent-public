"""Sales portal proxy tests."""

from collections.abc import Callable
from subprocess import CompletedProcess

import httpx
from fastapi.testclient import TestClient

from scripts.run_sales_portal import create_sales_portal, resolve_api_key


def make_portal(
    handler: Callable[[httpx.Request], httpx.Response],
) -> TestClient:
    app = create_sales_portal(
        api_base_url="http://agent.internal",
        api_key="portal-secret-key",
        transport=httpx.MockTransport(handler),
    )
    return TestClient(app)


def test_portal_serves_runtime_config_without_exposing_api_key() -> None:
    with make_portal(lambda _request: httpx.Response(200)) as client:
        response = client.get("/")

    assert response.status_code == 200
    assert 'window.OUTREACH_API_BASE="/agent-api"' in response.text
    assert "portal-secret-key" not in response.text
    assert "发件人与我方资料" in response.text
    assert "联系人资料" in response.text
    assert "目标公司资料" in response.text
    assert 'id="senderName"' in response.text
    assert 'id="senderTitle"' in response.text
    assert 'id="senderCompanyName"' in response.text
    assert 'id="productName"' in response.text
    assert 'id="senderFiles"' in response.text
    assert 'sender: {' in response.text
    assert 'name: value("senderName")' in response.text
    assert 'sender_company: {' in response.text
    assert 'product: {' in response.text
    assert 'sender: { name: "Alex Morgan"' not in response.text
    assert '<select id="language">' in response.text
    assert 'id="customLanguage"' not in response.text
    assert 'id="customCampaign"' in response.text
    assert 'window.prefillOutreachSender' in response.text
    assert "当前页面来自已经停用的旧 4173 端口" in response.text
    assert "发送前确认" in response.text
    assert "...(result.warnings || [])" not in response.text
    assert "...(result.assumptions || [])" in response.text
    assert "模型服务暂时不可用，系统已自动重试但仍未成功" in response.text
    assert "userFacingGenerationErrors" in response.text
    assert 'value="Simplified Chinese"' in response.text
    assert 'value="German"' in response.text
    assert 'value="Portuguese"' in response.text
    assert 'value="Traditional Chinese"' not in response.text
    assert 'value="Spanish"' not in response.text
    assert 'value="French"' not in response.text
    assert 'value="Italian"' not in response.text
    assert 'value="Japanese"' not in response.text
    assert 'value="Korean"' not in response.text


def test_portal_proxy_injects_api_key_server_side() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/research/status"
        assert request.headers["X-API-Key"] == "portal-secret-key"
        return httpx.Response(
            200,
            json={"enabled": False, "provider": "disabled"},
            headers={"X-Request-ID": "portal-test"},
        )

    with make_portal(handler) as client:
        response = client.get("/agent-api/v1/research/status")

    assert response.status_code == 200
    assert response.json()["enabled"] is False
    assert response.headers["X-Request-ID"] == "portal-test"


def test_portal_rejects_unlisted_upstream_route() -> None:
    with make_portal(lambda _request: httpx.Response(200)) as client:
        response = client.get("/agent-api/openapi.json")

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "portal_route_not_found"


def test_local_portal_can_reuse_the_running_container_key(
    monkeypatch,
) -> None:
    monkeypatch.delenv("OUTREACH_API_KEY", raising=False)
    monkeypatch.setenv("OUTREACH_DOCKER_CONTAINER", "local-agent")
    inspection = '[{"Config":{"Env":["APP_ENV=production","APP_API_KEY=local-key"]}}]'
    monkeypatch.setattr(
        "scripts.run_sales_portal.subprocess.run",
        lambda *args, **kwargs: CompletedProcess(args, 0, inspection, ""),
    )

    assert resolve_api_key() == "local-key"
