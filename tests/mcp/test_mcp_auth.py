"""Tests for the opt-in GitHub OAuth layer of the HTTP MCP server."""

import asyncio
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastmcp.server.auth import AccessToken
from fastmcp.server.auth.oauth_proxy import OAuthProxy

from fli.mcp.auth import (
    CLAUDE_REDIRECT_URIS,
    GITHUB_USER_URL,
    AllowlistedGitHubProvider,
    AuthConfigError,
    IdentityGitHubTokenVerifier,
    build_auth_from_env,
)

FULL_ENV = {
    "FLI_MCP_GITHUB_CLIENT_ID": "client-id",
    "FLI_MCP_GITHUB_CLIENT_SECRET": "client-secret",
    "FLI_MCP_BASE_URL": "https://flights.example.com/",
    "FLI_MCP_GITHUB_ALLOWED_USERS": "Alice, 12345",
}


@pytest.fixture(autouse=True)
def _fastmcp_home(tmp_path, monkeypatch):
    """Keep the OAuth proxy's on-disk store out of the real home directory."""
    import fastmcp

    monkeypatch.setattr(fastmcp.settings, "home", tmp_path)


def test_no_client_id_means_no_auth():
    assert build_auth_from_env({}) is None


@pytest.mark.parametrize(
    "missing",
    ["FLI_MCP_GITHUB_CLIENT_SECRET", "FLI_MCP_BASE_URL", "FLI_MCP_GITHUB_ALLOWED_USERS"],
)
def test_half_configured_env_refuses_to_start(missing):
    env = {k: v for k, v in FULL_ENV.items() if k != missing}
    with pytest.raises(AuthConfigError, match=missing):
        build_auth_from_env(env)


def test_plain_http_base_url_is_rejected():
    with pytest.raises(AuthConfigError, match="https"):
        build_auth_from_env({**FULL_ENV, "FLI_MCP_BASE_URL": "http://flights.example.com"})


def test_full_env_builds_provider_with_claude_redirects():
    provider = build_auth_from_env(FULL_ENV)
    assert isinstance(provider, AllowlistedGitHubProvider)
    assert str(provider.base_url).rstrip("/") == "https://flights.example.com"
    assert provider._allowed_client_redirect_uris == CLAUDE_REDIRECT_URIS


def test_redirect_uris_can_be_overridden():
    provider = build_auth_from_env(
        {**FULL_ENV, "FLI_MCP_ALLOWED_REDIRECT_URIS": "http://localhost:*"}
    )
    assert provider._allowed_client_redirect_uris == ["http://localhost:*"]


@pytest.mark.parametrize(
    ("claims", "allowed"),
    [
        ({"sub": "1", "login": "alice"}, True),  # login, case-insensitive
        ({"sub": "12345", "login": "renamed"}, True),  # numeric id
        ({"sub": "2", "login": "mallory"}, False),
        ({"sub": "", "login": ""}, False),
        ({}, False),
    ],
)
def test_allowlist(claims, allowed):
    provider = build_auth_from_env(FULL_ENV)
    assert provider.is_allowed(claims) is allowed


def _token(login: str, sub: str) -> AccessToken:
    return AccessToken(token="t", client_id=sub, scopes=[], claims={"sub": sub, "login": login})


@pytest.mark.parametrize(
    ("upstream", "expect_token"),
    [
        (_token("alice", "1"), True),
        (_token("mallory", "2"), False),
        (None, False),
    ],
)
def test_load_access_token_enforces_allowlist(upstream, expect_token):
    provider = build_auth_from_env(FULL_ENV)
    with patch.object(OAuthProxy, "load_access_token", AsyncMock(return_value=upstream)):
        result = asyncio.run(provider.load_access_token("jwt"))
    assert (result is not None) is expect_token


def test_http_app_requires_auth_but_keeps_health_public(monkeypatch):
    from starlette.testclient import TestClient

    from fli.mcp.server import mcp

    monkeypatch.setattr(mcp, "auth", build_auth_from_env(FULL_ENV))
    with TestClient(mcp.http_app()) as client:
        assert client.get("/health").status_code == 200

        anon = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
        assert anon.status_code == 401
        assert "resource_metadata" in anon.headers.get("www-authenticate", "")

        bogus = client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            headers={"Authorization": "Bearer not-a-real-token"},
        )
        assert bogus.status_code == 401

        meta = client.get("/.well-known/oauth-authorization-server").json()
        assert meta["registration_endpoint"].startswith("https://flights.example.com")
        assert "read:user" in meta.get("scopes_supported", [])


def _verify(status: int, headers: dict[str, str] | None = None, body: object = None):
    """Run the verifier against a fake GitHub ``/user`` response."""

    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == GITHUB_USER_URL
        assert request.headers["authorization"] == "Bearer gh-token"
        return httpx.Response(status, headers=headers or {}, json=body)

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            verifier = IdentityGitHubTokenVerifier(
                required_scopes=["read:user"], http_client=client
            )
            return await verifier.verify_token("gh-token")

    return asyncio.run(run())


USER_BODY = {"id": 12345, "login": "Alice", "name": "Alice A"}


@pytest.mark.parametrize(
    "headers",
    [
        {},  # expiring tokens: GitHub may send no scopes header at all
        {"x-oauth-scopes": ""},
        {"x-oauth-scopes": "read:user"},
        {"x-oauth-scopes": "repo, user"},  # `user` includes `read:user`
    ],
)
def test_verifier_accepts_token_when_github_identifies_the_user(headers):
    token = _verify(200, headers, USER_BODY)
    assert token is not None
    assert token.claims["sub"] == "12345"
    assert token.claims["login"] == "Alice"
    # The transport rejects a token whose scopes lack the required ones.
    assert "read:user" in token.scopes


def test_verifier_rejects_token_whose_reported_scopes_lack_the_profile():
    assert _verify(200, {"x-oauth-scopes": "repo, gist"}, USER_BODY) is None


@pytest.mark.parametrize("status", [401, 403, 500])
def test_verifier_rejects_token_github_does_not_accept(status):
    assert _verify(status, {}, {"message": "Bad credentials"}) is None


def test_verifier_rejects_unexpected_body():
    assert _verify(200, {}, ["not", "a", "user"]) is None


def test_verifier_returns_none_when_github_is_unreachable():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("boom", request=request)

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            return await IdentityGitHubTokenVerifier(http_client=client).verify_token("t")

    assert asyncio.run(run()) is None


def test_refresh_sends_no_scope_to_github():
    provider = build_auth_from_env(FULL_ENV)
    assert provider._prepare_scopes_for_upstream_refresh(["read:user"]) == []


def test_authorize_refuses_a_client_whose_redirect_is_not_claude(monkeypatch):
    from starlette.testclient import TestClient

    from fli.mcp.server import mcp

    monkeypatch.setattr(mcp, "auth", build_auth_from_env(FULL_ENV))
    redirect = "https://evil.example/cb"
    with TestClient(mcp.http_app(), base_url="https://flights.example.com") as client:
        registered = client.post(
            "/register",
            json={"redirect_uris": [redirect], "token_endpoint_auth_method": "none"},
        ).json()
        response = client.get(
            "/authorize",
            params={
                "client_id": registered["client_id"],
                "redirect_uri": redirect,
                "response_type": "code",
                "code_challenge": "a" * 43,
                "code_challenge_method": "S256",
                "state": "s",
            },
            follow_redirects=False,
        )
    assert response.status_code == 400
    assert "does not match allowed patterns" in response.text
