"""Optional GitHub OAuth for the HTTP MCP server.

The HTTP server is unauthenticated by default. Setting
``FLI_MCP_GITHUB_CLIENT_ID`` turns on OAuth via FastMCP's ``GitHubProvider``,
an OAuth proxy that supports dynamic client registration, which is what
Claude.ai custom connectors use. GitHub authenticates *any* GitHub user, so
an allowlist (``FLI_MCP_GITHUB_ALLOWED_USERS``) is mandatory: a token whose
user is not on it is rejected as if it were invalid.

Environment variables:

- ``FLI_MCP_GITHUB_CLIENT_ID`` / ``FLI_MCP_GITHUB_CLIENT_SECRET``: the GitHub
  OAuth app's credentials. Its callback URL must be ``<base_url>/auth/callback``.
- ``FLI_MCP_BASE_URL``: the public URL of the server, e.g.
  ``https://flights.example.com`` (no ``/mcp`` suffix).
- ``FLI_MCP_GITHUB_ALLOWED_USERS``: comma-separated GitHub logins or numeric
  user ids. Numeric ids survive a username change; logins match case-insensitively.
- ``FLI_MCP_JWT_SIGNING_KEY`` (optional): signs the tokens issued to clients.
  Derived from the client secret when unset; set it to rotate tokens
  independently of the GitHub app.
- ``FLI_MCP_ALLOWED_REDIRECT_URIS`` (optional): comma-separated redirect URI
  patterns MCP clients may register. Defaults to Claude's connector callbacks.
"""

from __future__ import annotations

import contextlib
import logging
import os
from collections.abc import Mapping

import httpx
from fastmcp.server.auth import AccessToken
from fastmcp.server.auth.oauth_proxy import OAuthProxy
from fastmcp.server.auth.providers.github import GitHubTokenVerifier

logger = logging.getLogger(__name__)

CLAUDE_REDIRECT_URIS = [
    "https://claude.ai/api/mcp/auth_callback",
    "https://claude.com/api/mcp/auth_callback",
]

# Least privilege: only reading the user's public profile is needed to learn who they are.
GITHUB_SCOPES = ["read:user"]

# Scopes GitHub may report for a token that can read the profile (`user` includes `read:user`).
_PROFILE_SCOPES = {"read:user", "user"}

GITHUB_AUTHORIZE_URL = "https://github.com/login/oauth/authorize"
GITHUB_TOKEN_URL = "https://github.com/login/oauth/access_token"
GITHUB_USER_URL = "https://api.github.com/user"


class AuthConfigError(ValueError):
    """Raised when the OAuth environment variables are incomplete or inconsistent."""


def _split(value: str | None) -> list[str]:
    return [item.strip() for item in (value or "").split(",") if item.strip()]


class IdentityGitHubTokenVerifier(GitHubTokenVerifier):
    """Verify a GitHub token by asking GitHub who it belongs to.

    FastMCP's own verifier rejects a token unless the ``X-OAuth-Scopes``
    response header lists the required scope. GitHub documents that header
    for classic non-expiring tokens only, and from 2027-01-05 every new OAuth
    app issues expiring ones, so a missing header must not lock the owner
    out. Here a successful ``GET /user`` is the proof of identity (the
    allowlist in ``AllowlistedGitHubProvider`` is the access control); the
    header is enforced only when GitHub actually sends it.
    """

    async def verify_token(self, token: str) -> AccessToken | None:
        """Return the token's GitHub user, or ``None`` if GitHub rejects the token."""
        is_cached, cached = self._cache.get(token)
        if is_cached:
            return cached

        try:
            async with (
                contextlib.nullcontext(self._http_client)
                if self._http_client is not None
                else httpx.AsyncClient(timeout=self.timeout_seconds)
            ) as client:
                response = await client.get(
                    GITHUB_USER_URL,
                    headers={
                        "Authorization": f"Bearer {token}",
                        "Accept": "application/vnd.github+json",
                        "User-Agent": "fli-mcp",
                    },
                )
        except httpx.RequestError as e:
            logger.warning("Could not reach GitHub to verify a token: %s", e)
            return None

        if response.status_code != 200:
            logger.debug("GitHub rejected the token: HTTP %d", response.status_code)
            return None

        user = response.json()
        if not isinstance(user, dict) or "id" not in user:
            return None

        reported = {
            scope.strip()
            for scope in response.headers.get("x-oauth-scopes", "").split(",")
            if scope.strip()
        }
        if reported and not reported & _PROFILE_SCOPES:
            logger.warning("GitHub token lacks a profile scope (has: %s)", sorted(reported))
            return None

        result = AccessToken(
            token=token,
            client_id=str(user["id"]),
            # The transport's scope check compares against required_scopes; the
            # successful profile read above is what shows the token has them.
            scopes=sorted(reported | set(self.required_scopes or [])),
            expires_at=None,
            claims={
                "sub": str(user["id"]),
                "login": user.get("login"),
                "name": user.get("name"),
            },
        )
        self._cache.set(token, result)
        return result


class AllowlistedGitHubProvider(OAuthProxy):
    """GitHub OAuth proxy that only accepts tokens of allowlisted GitHub users."""

    def __init__(
        self,
        *,
        allowed_users: list[str],
        client_id: str,
        client_secret: str,
        base_url: str,
        required_scopes: list[str] | None = None,
        **kwargs,
    ) -> None:
        """Store the allowlist, split into numeric ids and lower-cased logins."""
        if not allowed_users:
            raise AuthConfigError("allowed_users must name at least one GitHub user")
        self._allowed_ids = {u for u in allowed_users if u.isdigit()}
        self._allowed_logins = {u.lower() for u in allowed_users if not u.isdigit()}
        super().__init__(
            upstream_authorization_endpoint=GITHUB_AUTHORIZE_URL,
            upstream_token_endpoint=GITHUB_TOKEN_URL,
            upstream_client_id=client_id,
            upstream_client_secret=client_secret,
            token_verifier=IdentityGitHubTokenVerifier(
                required_scopes=required_scopes or GITHUB_SCOPES
            ),
            base_url=base_url,
            issuer_url=base_url,
            **kwargs,
        )

    def _prepare_scopes_for_upstream_refresh(self, scopes: list[str]) -> list[str]:
        """Send no ``scope`` on refresh: GitHub keeps the original grant and accepts no change."""
        return []

    def is_allowed(self, claims: Mapping[str, object]) -> bool:
        """Return whether the token's GitHub user is on the allowlist."""
        user_id = str(claims.get("sub") or "")
        login = str(claims.get("login") or "").lower()
        return (bool(user_id) and user_id in self._allowed_ids) or (
            bool(login) and login in self._allowed_logins
        )

    async def load_access_token(self, token: str) -> AccessToken | None:  # type: ignore[override]
        """Validate the token, then reject it unless its user is allowlisted."""
        access = await super().load_access_token(token)
        if access is None:
            return None
        if not self.is_allowed(access.claims or {}):
            logger.warning(
                "Rejected MCP token for GitHub user %r (not in FLI_MCP_GITHUB_ALLOWED_USERS)",
                (access.claims or {}).get("login"),
            )
            return None
        return access


def build_auth_from_env(env: Mapping[str, str] | None = None) -> AllowlistedGitHubProvider | None:
    """Build the GitHub OAuth provider from the environment, or ``None`` if not configured.

    Raises:
        AuthConfigError: OAuth is half-configured (client id set but something
            else required missing). Failing loudly beats starting unauthenticated.

    """
    env = os.environ if env is None else env
    client_id = env.get("FLI_MCP_GITHUB_CLIENT_ID", "").strip()
    if not client_id:
        return None

    client_secret = env.get("FLI_MCP_GITHUB_CLIENT_SECRET", "").strip()
    base_url = env.get("FLI_MCP_BASE_URL", "").strip().rstrip("/")
    allowed_users = _split(env.get("FLI_MCP_GITHUB_ALLOWED_USERS"))

    missing = [
        name
        for name, value in (
            ("FLI_MCP_GITHUB_CLIENT_SECRET", client_secret),
            ("FLI_MCP_BASE_URL", base_url),
            ("FLI_MCP_GITHUB_ALLOWED_USERS", allowed_users),
        )
        if not value
    ]
    if missing:
        raise AuthConfigError(
            "FLI_MCP_GITHUB_CLIENT_ID is set, so GitHub OAuth is enabled, but "
            f"{', '.join(missing)} {'is' if len(missing) == 1 else 'are'} missing."
        )
    if not base_url.startswith("https://") and not base_url.startswith("http://localhost"):
        raise AuthConfigError(
            f"FLI_MCP_BASE_URL must be an https:// URL (got {base_url!r}); "
            "OAuth tokens must not travel over plain HTTP."
        )

    redirect_uris = _split(env.get("FLI_MCP_ALLOWED_REDIRECT_URIS")) or CLAUDE_REDIRECT_URIS
    jwt_signing_key = env.get("FLI_MCP_JWT_SIGNING_KEY", "").strip() or None

    return AllowlistedGitHubProvider(
        allowed_users=allowed_users,
        client_id=client_id,
        client_secret=client_secret,
        base_url=base_url,
        required_scopes=GITHUB_SCOPES,
        allowed_client_redirect_uris=redirect_uris,
        jwt_signing_key=jwt_signing_key,
    )
