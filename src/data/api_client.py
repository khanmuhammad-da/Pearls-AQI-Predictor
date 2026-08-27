from typing import Any

import requests


class APIClient:
    """Generic HTTP client used by external data providers."""

    def __init__(self, timeout: int = 30):
        self.timeout = timeout

    def get(
        self,
        url: str,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Send a GET request and return the JSON response."""

        try:
            response = requests.get(
                url,
                params=params,
                timeout=self.timeout,
            )

            response.raise_for_status()

        except requests.exceptions.Timeout as exc:
            raise RuntimeError(
                f"API request timed out after {self.timeout} seconds."
            ) from exc

        except requests.exceptions.HTTPError as exc:
            raise RuntimeError(
                f"API returned HTTP {response.status_code}: "
                f"{response.text[:500]}"
            ) from exc

        except requests.exceptions.RequestException as exc:
            raise RuntimeError(
                f"API request failed: {exc}"
            ) from exc

        try:
            return response.json()

        except ValueError as exc:
            raise RuntimeError(
                "API returned an invalid JSON response."
            ) from exc