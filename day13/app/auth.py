"""API-key authentication dependency for FastAPI.

Keeping authentication in a dedicated module lets routes declare
`Depends(verify_api_key)` cleanly and keeps security logic separate
from RAG business logic.
"""

from __future__ import annotations

import os
import secrets
from typing import Optional

from fastapi import Depends, HTTPException, Security, status
from fastapi.security import APIKeyHeader

API_KEY_HEADER_NAME = "X-API-Key"

# Using FastAPI's APIKeyHeader registers the security scheme in OpenAPI (/docs),
# enabling the interactive "Authorize" button in Swagger UI.
# auto_error=False lets us return consistent, explicit 401 responses.
api_key_header = APIKeyHeader(
    name=API_KEY_HEADER_NAME,
    auto_error=False,
    description="Required API key passed in the `X-API-Key` header for protected endpoints.",
)


def get_expected_api_key() -> str:
    """Read the server's configured API key from the environment.

    Never hardcode a secret fallback. If API_KEY is not configured, fail closed
    with HTTP 500 so protected routes cannot be accessed unintentionally.
    """
    expected = os.getenv("API_KEY", "").strip()
    if not expected:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=(
                "Server authentication is not configured. "
                "Set the API_KEY environment variable."
            ),
        )
    return expected


def verify_api_key(
    provided_key: Optional[str] = Security(api_key_header),
    expected_key: str = Depends(get_expected_api_key),
) -> str:
    """Validate the incoming `X-API-Key` header using constant-time comparison.

    Raises HTTP 401 when the header is missing or does not match `API_KEY`.
    Never logs or echoes the key value in error responses.
    """
    if not provided_key or not secrets.compare_digest(provided_key.strip(), expected_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Missing or invalid {API_KEY_HEADER_NAME} header.",
            headers={"WWW-Authenticate": "ApiKey"},
        )
    return provided_key
