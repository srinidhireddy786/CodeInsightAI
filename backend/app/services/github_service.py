"""Secure GitHub API client and safe tarball extraction service."""

from __future__ import annotations

import io
import logging
import shutil
import tarfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import httpx

from backend.app.config import get_settings
from backend.app.utils.security import (
    is_ignored_repo_path,
    parse_github_url,
    redact_secret,
    safe_resolve_path,
)

logger = logging.getLogger(__name__)

GITHUB_API_BASE = "https://api.github.com"


class GitHubServiceError(RuntimeError):
    """User-friendly GitHub API or repository access error."""


class GitHubService:
    """Communicates with GitHub REST API safely without exposing credentials."""

    def _headers(self, token: Optional[str] = None) -> Dict[str, str]:
        settings = get_settings()
        effective_token = (token or settings.github_token or "").strip()
        headers = {
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "CodeInsight-AI-Analyzer",
        }
        if effective_token:
            headers["Authorization"] = f"Bearer {effective_token}"
        return headers

    def _handle_http_error(self, exc: httpx.HTTPStatusError, token: Optional[str], context: str) -> None:
        status = exc.response.status_code
        remaining = exc.response.headers.get("X-RateLimit-Remaining")
        if status == 404:
            raise GitHubServiceError(
                f"{context}: Repository or branch not found. If it is a private repository, provide a valid GitHub token."
            ) from exc
        if status == 401:
            raise GitHubServiceError(
                f"{context}: GitHub authentication failed. Check your GitHub personal access token."
            ) from exc
        if status == 403 and remaining == "0":
            raise GitHubServiceError(
                f"{context}: GitHub API rate limit exceeded. Configure GITHUB_TOKEN in .env or wait before retrying."
            ) from exc
        if status == 403:
            raise GitHubServiceError(
                f"{context}: Access forbidden by GitHub (rate limit or insufficient permissions)."
            ) from exc
        msg = redact_secret(exc.response.text[:200], token)
        raise GitHubServiceError(f"{context}: GitHub API error ({status}): {msg}") from exc

    def fetch_repository_info(
        self,
        url: str,
        branch: Optional[str] = None,
        token: Optional[str] = None,
    ) -> dict:
        """Validate URL and fetch repository metadata, branch list, and head commit SHA."""
        owner, repo, url_branch = parse_github_url(url)
        settings = get_settings()
        headers = self._headers(token)
        effective_token = token or settings.github_token

        try:
            with httpx.Client(timeout=settings.github_request_timeout, follow_redirects=True) as client:
                repo_resp = client.get(f"{GITHUB_API_BASE}/repos/{owner}/{repo}", headers=headers)
                repo_resp.raise_for_status()
                repo_data = repo_resp.json()

                default_branch = repo_data.get("default_branch") or "main"
                selected_branch = branch or url_branch or default_branch

                branches_resp = client.get(
                    f"{GITHUB_API_BASE}/repos/{owner}/{repo}/branches?per_page=30",
                    headers=headers,
                )
                branches = [default_branch]
                if branches_resp.status_code == 200:
                    branches = [b["name"] for b in branches_resp.json() if "name" in b] or [default_branch]

                commit_resp = client.get(
                    f"{GITHUB_API_BASE}/repos/{owner}/{repo}/commits/{selected_branch}",
                    headers=headers,
                )
                commit_resp.raise_for_status()
                latest_sha = commit_resp.json().get("sha")
        except httpx.HTTPStatusError as exc:
            self._handle_http_error(exc, effective_token, f"Connecting {owner}/{repo}")
        except httpx.RequestError as exc:
            safe_err = redact_secret(str(exc), effective_token)
            raise GitHubServiceError(f"Network error contacting GitHub: {safe_err}") from exc

        return {
            "owner": owner,
            "name": repo_data.get("name") or repo,
            "full_name": repo_data.get("full_name") or f"{owner}/{repo}",
            "url": f"https://github.com/{owner}/{repo}",
            "description": repo_data.get("description"),
            "default_branch": default_branch,
            "selected_branch": selected_branch,
            "branches": branches,
            "language": repo_data.get("language"),
            "stars": int(repo_data.get("stargazers_count") or 0),
            "is_private": bool(repo_data.get("private")),
            "latest_commit_sha": latest_sha,
        }

    def download_repository_files(
        self,
        owner: str,
        repo: str,
        branch: str,
        target_dir: Path,
        token: Optional[str] = None,
    ) -> Tuple[List[str], int]:
        """Download branch tarball and safely extract supported source files into target_dir.

        Returns (extracted_relative_paths, skipped_files_count).
        """
        settings = get_settings()
        headers = self._headers(token)
        effective_token = token or settings.github_token
        tarball_url = f"{GITHUB_API_BASE}/repos/{owner}/{repo}/tarball/{branch}"

        try:
            with httpx.Client(timeout=max(60, settings.github_request_timeout), follow_redirects=True) as client:
                resp = client.get(tarball_url, headers=headers)
                resp.raise_for_status()
                archive_bytes = resp.content
        except httpx.HTTPStatusError as exc:
            self._handle_http_error(exc, effective_token, f"Downloading {owner}/{repo}@{branch}")
        except httpx.RequestError as exc:
            safe_err = redact_secret(str(exc), effective_token)
            raise GitHubServiceError(f"Failed to download repository archive: {safe_err}") from exc

        if target_dir.exists():
            shutil.rmtree(target_dir, ignore_errors=True)
        target_dir.mkdir(parents=True, exist_ok=True)

        extracted_paths: List[str] = []
        skipped_count = 0
        total_bytes = 0

        try:
            with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:gz") as tar:
                for member in tar.getmembers():
                    # Security: skip symlinks, hardlinks, directories, devices
                    if not member.isfile():
                        continue
                    if member.issym() or member.islnk():
                        skipped_count += 1
                        continue

                    # GitHub tarballs wrap files in "<owner>-<repo>-<shortsha>/..."
                    parts = Path(member.name).parts
                    if len(parts) <= 1:
                        continue
                    rel_path = "/".join(parts[1:])

                    if is_ignored_repo_path(rel_path):
                        skipped_count += 1
                        continue

                    if member.size <= 0 or member.size > settings.max_file_size_bytes:
                        skipped_count += 1
                        continue

                    if len(extracted_paths) >= settings.max_repo_files:
                        skipped_count += 1
                        continue

                    if total_bytes + member.size > settings.max_repo_total_bytes:
                        skipped_count += 1
                        continue

                    try:
                        dest = safe_resolve_path(target_dir, rel_path)
                    except ValueError:
                        skipped_count += 1
                        continue

                    extracted_file = tar.extractfile(member)
                    if extracted_file is None:
                        skipped_count += 1
                        continue

                    raw_content = extracted_file.read()
                    # Double-check binary guard via null bytes
                    if b"\x00" in raw_content[:4096]:
                        skipped_count += 1
                        continue

                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(raw_content)
                    extracted_paths.append(rel_path)
                    total_bytes += len(raw_content)
        except tarfile.TarError as exc:
            raise GitHubServiceError(f"Failed to extract GitHub archive safely: {exc}") from exc

        extracted_paths.sort()
        return extracted_paths, skipped_count


_github_service: Optional[GitHubService] = None


def get_github_service() -> GitHubService:
    global _github_service
    if _github_service is None:
        _github_service = GitHubService()
    return _github_service
