#!/usr/bin/env python3
"""Watch vllm-project/vllm-ascend open PRs for A5 CANN upgrades and trigger deep-build CI.

Design goals:
- Read-only public GitHub API access to the upstream repo (no cross-repo secrets).
- Never trust a registry host from a PR: only the validated CANN tag is extracted
  from added ``+FROM`` lines in ``Dockerfile.a5`` / ``Dockerfile.a5.openEuler`` diffs,
  and the build image is always reconstructed against the trusted HK SWR mirror.
- Only ready (non-draft) PRs targeting ``main`` or ``releases/*`` from trusted
  contributors with a CANN baseline ``>= manifest.json`` are eligible.
- Idempotent and loop-safe: validates Python/ABI/aarch64 wheel tags on Ascend PyPI,
  handles partial publication safely, skips tags not yet mirrored to HK SWR, skips
  tags with an active CI run, and does not auto-retry failures on the current commit.
"""

from __future__ import annotations

import argparse
import base64
import html
import http.client
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "build"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import common  # noqa: E402
import parse_cann_image  # noqa: E402
import select_packages  # noqa: E402

UPSTREAM_OWNER = "vllm-project"
UPSTREAM_REPO = "vllm-ascend"
TARGET_REPO = "vllm-ascend/deep-build"
TARGET_WORKFLOW = "ci.yml"
TARGET_REF = "main"

WATCHED_DOCKERFILES = frozenset({"Dockerfile.a5", "Dockerfile.a5.openEuler"})
DEEP_BUILD_INSTALL_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])(?:deep-jit-cache-a5|deep-gemm-ascend)\s*(?:===|==|>=|<=|~=)\s*[^\s\"'#]+"
)
PIP_INSTALL_CMD_RE = re.compile(
    r"^(?:RUN\s+)?(?:[A-Za-z0-9_./*|-]+\)\s+)?"
    r"(?:[A-Za-z_][A-Za-z0-9_]*=(?:\"[^\"]*\"|'[^']*'|\S+)\s+)*"
    r"(?:python3?(?:\.\d+)?\s+-m\s+)?pip3?\s+install\b"
)
MAX_DOCKERFILE_BYTES = 256 * 1024
TRUSTED_AUTHOR_ASSOCIATIONS = frozenset({"OWNER", "MEMBER", "COLLABORATOR", "CONTRIBUTOR"})

TRUSTED_CANN_REPOS = frozenset(
    {
        "swr.cn-north-12.myhuaweicloud.com/atlas_inference/cann",
        "swr.ap-southeast-1.myhuaweicloud.com/base_image/ascend-ci/atlas_inference/cann",
    }
)
HK_SWR_HOST = "swr.ap-southeast-1.myhuaweicloud.com"
HK_SWR_REPO = "base_image/ascend-ci/atlas_inference/cann"
HK_SWR_AUTH_URL = (
    f"https://{HK_SWR_HOST}/swr/auth/v2/registry/auth/"
    f"?service=dockyard&scope=repository:{HK_SWR_REPO}:pull"
)
HK_SWR_IMAGE_PREFIX = f"{HK_SWR_HOST}/{HK_SWR_REPO}"
SUPPORTED_UBUNTU_OS = "ubuntu22.04"

PYPI_BASE_URL = "https://repo.huaweicloud.com/ascend/repos/pypi"
HTTP_TIMEOUT = 20

ACTIVE_RUN_STATUSES = frozenset({"queued", "in_progress", "waiting", "pending", "requested"})
FAILED_RUN_CONCLUSIONS = frozenset({"failure", "timed_out", "startup_failure", "action_required"})
PUBLISH_JOB_NAME = "Publish wheels to Huawei OBS"

# Match added FROM lines in unified diffs: `+FROM [--platform=...] <image> [AS stage]`
ADDED_FROM_RE = re.compile(r"^\+FROM\s+(?:--\S+\s+)*(\S+)", re.IGNORECASE)
UBUNTU_OS_RE = re.compile(r"-ubuntu(?P<os_ver>\d+\.\d+)-py\d+\.\d+$")
OPENEULER_TAG_RE = re.compile(
    r"^(?P<version>\d+\.\d+\.\d+(?:-[0-9A-Za-z]+(?:\.[0-9A-Za-z]+)*)?)"
    r"(?:(?P<sep>[_-])(?P<build>\d{8,14}))?"
    r"-(?P<arch>\d{2,4})-openeuler(?:\d+\.\d+)?-py(?P<python>\d+\.\d+)$"
)
HREF_WHL_RE = re.compile(r"""href=["']([^"'#?]+\.whl)(?:[#?][^"']*)?["']""", re.IGNORECASE)
MANYLINUX_AARCH64_RE = re.compile(r"^manylinux_2_(\d+)_aarch64$")

PACKAGE_TO_INPUT = {pkg: flag for flag, pkg in select_packages.OPERATOR_PACKAGES}
PACKAGE_TO_INPUT[select_packages.CACHE_PACKAGE] = select_packages.CACHE_FLAG

GRAPHQL_OPEN_PRS = """
query($owner: String!, $name: String!, $cursor: String) {
  repository(owner: $owner, name: $name) {
    pullRequests(
      states: OPEN
      first: 100
      orderBy: {field: UPDATED_AT, direction: DESC}
      after: $cursor
    ) {
      nodes {
        number
        title
        url
        updatedAt
        isDraft
        authorAssociation
        baseRefName
        files(first: 100) {
          pageInfo { hasNextPage }
          nodes { path }
        }
      }
      pageInfo { hasNextPage endCursor }
    }
  }
}
"""


class WatcherError(RuntimeError):
    """Raised on unrecoverable upstream/API errors."""


def _http_request(
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    json_body: dict | None = None,
    timeout: int = HTTP_TIMEOUT,
) -> tuple[int, bytes]:
    req_headers = {"User-Agent": "deep-build-watch-vllm-ascend"}
    if headers:
        req_headers.update(headers)
    data = None
    if json_body is not None:
        data = json.dumps(json_body).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        try:
            body = exc.read()
        except (TimeoutError, OSError, http.client.HTTPException):
            body = b""
        return exc.code, body
    except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as exc:
        raise WatcherError(f"HTTP {method} {url} failed: {exc}") from exc


def _github_headers(token: str) -> dict[str, str]:
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _github_graphql(query: str, variables: dict, token: str) -> dict:
    if not token:
        raise WatcherError("GITHUB_TOKEN is required for GitHub GraphQL queries")
    status, body = _http_request(
        "https://api.github.com/graphql",
        method="POST",
        headers=_github_headers(token),
        json_body={"query": query, "variables": variables},
    )
    if status != 200:
        raise WatcherError(f"GitHub GraphQL failed with HTTP {status}: {body.decode('utf-8', 'replace')[:300]}")
    payload = json.loads(body.decode("utf-8"))
    if payload.get("errors"):
        raise WatcherError(f"GitHub GraphQL errors: {payload['errors']}")
    return payload["data"]


def _github_rest_json(
    path: str,
    token: str,
    *,
    method: str = "GET",
    json_body: dict | None = None,
) -> tuple[int, dict | list | None]:
    url = f"https://api.github.com/{path.lstrip('/')}"
    status, body = _http_request(url, method=method, headers=_github_headers(token), json_body=json_body)
    if not body:
        return status, None
    try:
        return status, json.loads(body.decode("utf-8"))
    except json.JSONDecodeError:
        return status, None


def is_supported_base_branch(base_ref: str) -> bool:
    """Allow only ``main`` and ``releases/*`` branches."""
    return base_ref == "main" or base_ref.startswith("releases/")


def _cann_sort_key(version: str, build: str) -> tuple:
    """Return a total-order comparison key for a CANN ``(version, build)`` pair.

    Ordering rules:
    - Higher numeric ``(major, minor, patch)`` wins.
    - Final release > prerelease (e.g. ``9.3.0`` > ``9.3.0-rc.1`` > ``9.3.0-beta.2`` > ``9.3.0-beta.1``).
    - Formal release without timestamp > nightly build timestamp for the same version.
    """
    core = common.cann_version_core(version)
    if "-" in version:
        pre_raw = version.split("-", 1)[1].lower()
        pre_parts: list[tuple[int, int | str]] = []
        for token in re.split(r"[.-]", pre_raw):
            if token.isdigit():
                pre_parts.append((0, int(token)))
            else:
                pre_parts.append((1, token))
        release_rank = 0
        pre_key = tuple(pre_parts)
    else:
        release_rank = 1
        pre_key = ()
    build_key = (0, build) if build else (1, "")
    return (core, release_rank, pre_key, build_key)


def is_cann_at_least_baseline(version: str, build: str, manifest: dict) -> bool:
    """Return True if ``(version, build)`` is not a downgrade below ``manifest.json``."""
    target = manifest["target"]
    base_ver = target["cann"]
    base_build = target.get("cann_build") or ""
    return _cann_sort_key(version, build) >= _cann_sort_key(base_ver, base_build)


def extract_added_from_images(patch: str) -> list[str]:
    """Return image references from added ``+FROM`` lines in a unified diff patch."""
    images: list[str] = []
    for line in patch.splitlines():
        if line.startswith("+++"):
            continue
        match = ADDED_FROM_RE.match(line)
        if match:
            images.append(match.group(1))
    return images


def normalize_cann_build_image(
    image_ref: str,
    *,
    expected_arch: str = "950",
    expected_python: str = "3.12",
) -> tuple[str, dict[str, str]] | None:
    """Validate an image reference from a Dockerfile and map it to the trusted HK SWR build image.

    Returns ``(hk_swr_image, baseline)`` or ``None`` if the image does not point at
    a trusted Ascend CANN repository or is not a supported A5/Ubuntu 22.04/Python tag.
    """
    ref_no_digest = image_ref.split("@", 1)[0].strip()
    repo, sep, tag = ref_no_digest.rpartition(":")
    if not sep or repo not in TRUSTED_CANN_REPOS or not tag:
        return None

    ubuntu_tag = tag
    oe_match = OPENEULER_TAG_RE.match(tag)
    if oe_match:
        ver = oe_match.group("version")
        build = oe_match.group("build")
        sep_char = oe_match.group("sep") or "_"
        arch = oe_match.group("arch")
        py = oe_match.group("python")
        prefix = f"{ver}{sep_char}{build}" if build else ver
        ubuntu_tag = f"{prefix}-{arch}-{SUPPORTED_UBUNTU_OS}-py{py}"
    else:
        os_match = UBUNTU_OS_RE.search(tag)
        if not os_match or f"ubuntu{os_match.group('os_ver')}" != SUPPORTED_UBUNTU_OS:
            return None

    try:
        baseline = parse_cann_image.parse_tag(ubuntu_tag)
    except parse_cann_image.ImageTagError:
        return None

    if baseline["arch"] != expected_arch or baseline["python"] != expected_python:
        return None

    hk_image = f"{HK_SWR_IMAGE_PREFIX}:{ubuntu_tag}"
    baseline["image"] = hk_image
    baseline["tag"] = ubuntu_tag
    baseline["suffix"] = parse_cann_image.make_suffix(baseline["version"], baseline["build"])
    return hk_image, baseline


def expected_wheel_specs(manifest: dict, cann_suffix: str) -> dict[str, tuple[str, str]]:
    """Return ``{pypi_project: (dist_name, version)}`` for all 6 packages."""
    specs: dict[str, tuple[str, str]] = {}
    for project, spec in manifest["packages"].items():
        rev = common.effective_patch_rev(manifest, spec)
        version = common.format_version(spec["base_version"], spec["commit"], rev, suffix=cann_suffix)
        specs[project] = (project.replace("-", "_"), version)

    cache_spec = manifest["cache_package"]
    cache_project = cache_spec["name"]
    cache_ver = common.cache_version(manifest, suffix=cann_suffix)
    specs[cache_project] = (cache_project.replace("-", "_"), cache_ver)
    return specs


def _is_compatible_aarch64_platform(plat: str, max_glibc_minor: int) -> bool:
    if plat in ("linux_aarch64", "manylinux2014_aarch64"):
        return True
    match = MANYLINUX_AARCH64_RE.match(plat)
    return bool(match and int(match.group(1)) <= max_glibc_minor)


def _is_compatible_py_none(py: str, *, py_major: int, py_minor: int) -> bool:
    if py in (f"py{py_major}", f"cp{py_major}{py_minor}"):
        return True
    match = re.fullmatch(rf"py{py_major}(\d+)", py)
    return bool(match and int(match.group(1)) <= py_minor)


def _is_compatible_tag_tuple(
    py: str,
    abi: str,
    plat: str,
    *,
    py_major: int,
    py_minor: int,
    max_glibc_minor: int,
) -> bool:
    cp_exact = f"cp{py_major}{py_minor}"

    if plat == "any":
        return abi == "none" and _is_compatible_py_none(py, py_major=py_major, py_minor=py_minor)

    if not _is_compatible_aarch64_platform(plat, max_glibc_minor):
        return False

    if abi == cp_exact:
        return py == cp_exact
    if abi == "abi3":
        # Stable ABI (PEP 384) was introduced in Python 3.2.
        match = re.fullmatch(rf"cp{py_major}(\d+)", py)
        return bool(match and 2 <= int(match.group(1)) <= py_minor)
    if abi == "none":
        return _is_compatible_py_none(py, py_major=py_major, py_minor=py_minor)
    return False


def is_compatible_wheel(
    filename: str,
    *,
    dist_name: str,
    version: str,
    python_version: str = "3.12",
    max_glibc: str = "2.35",
) -> bool:
    """Return True if ``filename`` matches ``(dist_name, version)`` and a valid A5 aarch64 PEP 427 tag tuple."""
    if not filename.endswith(".whl"):
        return False
    parts = filename[:-4].split("-")
    # PEP 427: {dist}-{ver}(-{build})?-{py}-{abi}-{plat}
    if len(parts) not in (5, 6):
        return False
    whl_dist, whl_ver = parts[0], parts[1]
    py_tag, abi_tag, plat_tag = parts[-3], parts[-2], parts[-1]
    if whl_dist != dist_name or whl_ver != version:
        return False

    py_major, py_minor = (int(x) for x in python_version.split(".")[:2])
    max_glibc_minor = int(max_glibc.split(".")[1])
    for py in py_tag.split("."):
        for abi in abi_tag.split("."):
            for plat in plat_tag.split("."):
                if _is_compatible_tag_tuple(
                    py,
                    abi,
                    plat,
                    py_major=py_major,
                    py_minor=py_minor,
                    max_glibc_minor=max_glibc_minor,
                ):
                    return True
    return False


def parse_simple_index_wheels(html_text: str) -> list[str]:
    """Extract unquoted wheel basenames from a PEP 503 / directory HTML index."""
    wheels: list[str] = []
    for raw_href in HREF_WHL_RE.findall(html_text):
        decoded = urllib.parse.unquote(html.unescape(raw_href))
        wheels.append(decoded.rsplit("/", 1)[-1])
    return wheels


def fetch_pypi_index(
    project: str,
    *,
    pypi_base_url: str = PYPI_BASE_URL,
    cache: dict[str, list[str]] | None = None,
    http_get=_http_request,
) -> list[str]:
    """Fetch and cache the list of wheel filenames published under ``project``."""
    if cache is not None and project in cache:
        return cache[project]
    url = f"{pypi_base_url.rstrip('/')}/{project}/"
    status, body = http_get(url)
    if status == 404:
        wheels: list[str] = []
    elif status == 200:
        wheels = parse_simple_index_wheels(body.decode("utf-8", "replace"))
    else:
        raise WatcherError(f"PyPI index check failed for {url}: HTTP {status}")
    if cache is not None:
        cache[project] = wheels
    return wheels


def find_missing_wheels(
    manifest: dict,
    cann_suffix: str,
    *,
    pypi_base_url: str = PYPI_BASE_URL,
    index_cache: dict[str, list[str]] | None = None,
    http_get=_http_request,
) -> list[str]:
    """Return package names missing a compatible wheel for ``cann_suffix`` on PyPI."""
    expected = expected_wheel_specs(manifest, cann_suffix)
    py_ver = manifest["target"]["python"]
    max_glibc = manifest["target"]["max_glibc"]
    missing: list[str] = []
    for project, (dist_name, version) in expected.items():
        wheels = fetch_pypi_index(project, pypi_base_url=pypi_base_url, cache=index_cache, http_get=http_get)
        if not any(
            is_compatible_wheel(whl, dist_name=dist_name, version=version, python_version=py_ver, max_glibc=max_glibc)
            for whl in wheels
        ):
            missing.append(project)
    return missing


def fetch_swr_token(*, http_req=_http_request) -> str:
    """Fetch an anonymous Registry v2 pull Bearer token for HK SWR."""
    status, body = http_req(HK_SWR_AUTH_URL)
    if status != 200:
        raise WatcherError(f"HK SWR auth failed: HTTP {status}")
    token = json.loads(body.decode("utf-8")).get("token", "")
    if not token:
        raise WatcherError("HK SWR auth response contained no token")
    return token


def swr_tag_exists(tag: str, *, swr_token: str | None = None, http_req=_http_request) -> bool:
    """Return True if ``tag`` exists in the HK SWR CANN mirror."""
    token = swr_token or fetch_swr_token(http_req=http_req)
    accept = ", ".join(
        (
            "application/vnd.docker.distribution.manifest.list.v2+json",
            "application/vnd.docker.distribution.manifest.v2+json",
            "application/vnd.oci.image.index.v1+json",
            "application/vnd.oci.image.manifest.v1+json",
        )
    )
    manifest_url = f"https://{HK_SWR_HOST}/v2/{HK_SWR_REPO}/manifests/{urllib.parse.quote(tag, safe='')}"
    m_status, _ = http_req(
        manifest_url,
        method="HEAD",
        headers={"Authorization": f"Bearer {token}", "Accept": accept},
    )
    if m_status == 200:
        return True
    if m_status == 404:
        return False
    raise WatcherError(f"HK SWR manifest check for {tag} failed: HTTP {m_status}")


def _parse_iso_utc(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))


def list_pr_files(
    owner: str,
    repo: str,
    pr_number: int,
    token: str,
    *,
    max_pages: int = 30,
    rest_fn=_github_rest_json,
) -> list[dict]:
    """Return all changed file entries for a PR (GitHub caps PR diffs at 3,000 files)."""
    entries: list[dict] = []
    for page in range(1, max_pages + 1):
        status, payload = rest_fn(f"repos/{owner}/{repo}/pulls/{pr_number}/files?per_page=100&page={page}", token)
        if status != 200 or not isinstance(payload, list):
            raise WatcherError(f"Failed to list files for PR #{pr_number} (page {page}): HTTP {status}")
        entries.extend(payload)
        if len(payload) < 100:
            break
    return entries


def list_candidate_prs(
    *,
    owner: str,
    repo: str,
    token: str,
    max_pages: int = 15,
    lookback_days: int = 3,
    now: datetime | None = None,
    graphql_fn=_github_graphql,
    rest_fn=_github_rest_json,
) -> tuple[list[dict], bool, list[str]]:
    """Find recently updated ready open PRs from trusted contributors touching A5 Dockerfiles.

    Returns ``(candidates, truncated, warnings)``, where ``truncated`` is True if ``max_pages``
    was reached before passing the ``lookback_days`` cutoff.
    """
    cutoff = (now or datetime.now(timezone.utc)) - timedelta(days=lookback_days)
    candidates: list[dict] = []
    cursor: str | None = None
    reached_cutoff = False
    has_next = False

    warnings: list[str] = []
    for _ in range(max_pages):
        data = graphql_fn(GRAPHQL_OPEN_PRS, {"owner": owner, "name": repo, "cursor": cursor}, token)
        pr_conn = data["repository"]["pullRequests"]
        nodes = pr_conn.get("nodes") or []
        for pr in nodes:
            updated_at = _parse_iso_utc(pr["updatedAt"])
            if updated_at < cutoff:
                reached_cutoff = True
                break
            if pr.get("isDraft"):
                continue
            if not is_supported_base_branch(pr.get("baseRefName") or ""):
                continue
            if pr.get("authorAssociation") not in TRUSTED_AUTHOR_ASSOCIATIONS:
                continue
            files_conn = pr.get("files") or {}
            paths = {f["path"] for f in (files_conn.get("nodes") or [])}
            touches_a5 = bool(paths & WATCHED_DOCKERFILES)
            if not touches_a5 and (files_conn.get("pageInfo") or {}).get("hasNextPage"):
                # Rare >100-file PR: fetch once via REST and cache on the PR dict; isolate per-PR errors.
                try:
                    rest_files = list_pr_files(owner, repo, pr["number"], token, rest_fn=rest_fn)
                except WatcherError as exc:
                    warnings.append(f"PR #{pr['number']}: {exc}")
                    continue
                pr["_rest_files"] = rest_files
                touches_a5 = any(entry.get("filename") in WATCHED_DOCKERFILES for entry in rest_files)
            if touches_a5:
                candidates.append(pr)
        page_info = pr_conn.get("pageInfo") or {}
        has_next = bool(page_info.get("hasNextPage"))
        if reached_cutoff or not has_next:
            break
        cursor = page_info.get("endCursor")

    truncated = has_next and not reached_cutoff
    return candidates, truncated, warnings


def dockerfile_uses_deep_build(content: str) -> bool:
    """Return True if a Dockerfile installs a pinned deep-build wheel inside a ``pip install`` command."""
    # Collapse Dockerfile backslash continuations while dropping full-line comments.
    logical_lines: list[str] = []
    buf = ""
    for raw_line in content.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        code = stripped.split(" #", 1)[0].rstrip()
        if code.endswith("\\"):
            buf = f"{buf} {code[:-1].rstrip()}" if buf else code[:-1].rstrip()
        else:
            logical_lines.append(f"{buf} {code}".strip() if buf else code)
            buf = ""
    if buf:
        logical_lines.append(buf)

    for line in logical_lines:
        for segment in re.split(r"&&|\|\||[;|]", line):
            seg = segment.strip()
            if PIP_INSTALL_CMD_RE.match(seg) and DEEP_BUILD_INSTALL_RE.search(seg):
                return True
    return False


def fetch_pr_file_content(
    owner: str,
    repo: str,
    pr_number: int,
    filename: str,
    token: str,
    *,
    blob_sha: str | None = None,
    rest_fn=_github_rest_json,
) -> str:
    """Fetch a Dockerfile's text content, preferring the immutable Git blob SHA from the PR diff."""
    if blob_sha:
        status, payload = rest_fn(f"repos/{owner}/{repo}/git/blobs/{urllib.parse.quote(blob_sha, safe='')}", token)
    else:
        quoted_path = urllib.parse.quote(filename, safe="/")
        ref = urllib.parse.quote(f"refs/pull/{pr_number}/head", safe="")
        status, payload = rest_fn(f"repos/{owner}/{repo}/contents/{quoted_path}?ref={ref}", token)
    if status != 200 or not isinstance(payload, dict) or "content" not in payload:
        raise WatcherError(f"Failed to fetch {filename} for PR #{pr_number}: HTTP {status}")
    size = payload.get("size")
    if isinstance(size, int) and size > MAX_DOCKERFILE_BYTES:
        raise WatcherError(f"Refusing to decode oversized {filename} ({size} bytes) for PR #{pr_number}")
    encoding = payload.get("encoding")
    if encoding != "base64":
        raise WatcherError(f"Unexpected encoding {encoding!r} for {filename} in PR #{pr_number}")
    return base64.b64decode(payload["content"]).decode("utf-8", "replace")


def extract_pr_cann_targets(
    owner: str,
    repo: str,
    pr: dict,
    token: str,
    *,
    manifest: dict,
    rest_fn=_github_rest_json,
    file_content_fn=None,
) -> tuple[dict[str, dict], list[str]]:
    """Return ``({hk_swr_image: baseline}, warnings)`` for added ``+FROM`` lines in watched A5 Dockerfiles."""
    pr_number = pr["number"]
    expected_python = manifest["target"]["python"]
    files = pr.get("_rest_files")
    if files is None:
        files = list_pr_files(owner, repo, pr_number, token, rest_fn=rest_fn)
    get_content = file_content_fn or (
        lambda fname, blob_sha=None: fetch_pr_file_content(
            owner, repo, pr_number, fname, token, blob_sha=blob_sha, rest_fn=rest_fn
        )
    )

    found: dict[str, dict] = {}
    warnings: list[str] = []
    for entry in files:
        filename = entry.get("filename", "")
        if filename not in WATCHED_DOCKERFILES:
            continue
        patch = entry.get("patch")
        if patch is None:
            warnings.append(f"PR #{pr_number} ({filename}): diff patch unavailable from GitHub API")
            continue
        file_targets: dict[str, dict] = {}
        for raw_image in extract_added_from_images(patch):
            normalized = normalize_cann_build_image(raw_image, expected_python=expected_python)
            if normalized is None:
                continue
            hk_image, baseline = normalized
            if not is_cann_at_least_baseline(baseline["version"], baseline["build"], manifest):
                warnings.append(
                    f"PR #{pr_number} ({filename}): skipped downgrade `{baseline['suffix']}` below manifest baseline"
                )
                continue
            file_targets[hk_image] = baseline
        if not file_targets:
            continue
        try:
            content = get_content(filename, entry.get("sha")) if file_content_fn is None else get_content(filename)
        except WatcherError as exc:
            warnings.append(str(exc))
            continue
        if not dockerfile_uses_deep_build(content):
            print(f"[watch] PR #{pr_number} ({filename}): does not install deep-build wheels -> skip")
            continue
        found.update(file_targets)
    return found, warnings


def _run_image_without_digest(run: dict) -> str:
    raw = (run.get("display_title") or run.get("name") or "").split(" · ", 1)[0].strip()
    return raw.split("@", 1)[0]


def get_run_publish_job_conclusion(
    target_repo: str,
    run_id: int,
    token: str,
    *,
    rest_fn=_github_rest_json,
) -> str | None:
    """Return the conclusion of ``Publish wheels to Huawei OBS`` for ``run_id``, or None."""
    status, payload = rest_fn(f"repos/{target_repo}/actions/runs/{run_id}/jobs?per_page=20", token)
    if status != 200 or not isinstance(payload, dict):
        return None
    for job in payload.get("jobs") or []:
        if job.get("name") == PUBLISH_JOB_NAME:
            return job.get("conclusion")
    return None


def classify_existing_ci_runs(
    runs: list[dict],
    *,
    build_image: str,
    target_ref: str,
    current_head_sha: str,
    now: datetime | None = None,
    success_cooldown_minutes: int = 60,
    publish_job_conclusion_fn=None,
) -> tuple[str | None, dict | None]:
    """Inspect recent ``ci.yml`` workflow_dispatch runs for ``build_image``.

    Returns ``(reason, matching_run)`` if a new dispatch should be skipped, or
    ``(None, None)`` if it is safe to dispatch.
    """
    now_dt = now or datetime.now(timezone.utc)
    cooldown_cutoff = now_dt - timedelta(minutes=success_cooldown_minutes)
    canonical_image = build_image.split("@", 1)[0]

    matching = [
        run
        for run in runs
        if run.get("head_branch") == target_ref and _run_image_without_digest(run) == canonical_image
    ]

    for run in matching:
        if run.get("status") in ACTIVE_RUN_STATUSES:
            return "already-running", run

    # Bounded mirror-propagation cooldown across SHAs: if a publishing build just
    # succeeded (even on the previous main commit), wait before dispatching again.
    for run in matching:
        if run.get("conclusion") != "success":
            continue
        updated = run.get("updated_at") or run.get("created_at")
        in_cooldown = bool(updated and _parse_iso_utc(updated) >= cooldown_cutoff)
        if not in_cooldown:
            continue
        pub_conclusion = None
        if publish_job_conclusion_fn is not None and run.get("id") is not None:
            pub_conclusion = publish_job_conclusion_fn(run["id"])
        if pub_conclusion == "skipped":
            # Manual dry build (`publish_obs=false`) — safe to dispatch a publishing build.
            continue
        if pub_conclusion == "success":
            return "published-awaiting-mirror", run
        # Jobs API failed or unavailable: fail safe across SHAs during cooldown.
        return "recent-success-cooldown", run

    if current_head_sha:
        for run in matching:
            if run.get("head_sha") != current_head_sha:
                continue
            if run.get("conclusion") in FAILED_RUN_CONCLUSIONS:
                return "failed-at-current-sha", run
    return None, None


def get_target_head_sha(target_repo: str, target_ref: str, token: str, *, rest_fn=_github_rest_json) -> str:
    status, payload = rest_fn(f"repos/{target_repo}/git/ref/heads/{target_ref}", token)
    if status != 200 or not isinstance(payload, dict):
        raise WatcherError(f"Failed to resolve {target_repo}@{target_ref} head SHA: HTTP {status}")
    return payload["object"]["sha"]


def list_recent_ci_runs(
    target_repo: str,
    workflow: str,
    target_ref: str,
    token: str,
    *,
    max_pages: int = 3,
    rest_fn=_github_rest_json,
) -> list[dict]:
    runs: list[dict] = []
    for page in range(1, max_pages + 1):
        status, payload = rest_fn(
            f"repos/{target_repo}/actions/workflows/{workflow}/runs"
            f"?event=workflow_dispatch&branch={urllib.parse.quote(target_ref, safe='')}&per_page=100&page={page}",
            token,
        )
        if status != 200 or not isinstance(payload, dict):
            raise WatcherError(f"Failed to list {target_repo}/{workflow} runs (page {page}): HTTP {status}")
        page_runs = payload.get("workflow_runs") or []
        runs.extend(page_runs)
        if len(page_runs) < 100:
            break
    return runs


def build_dispatch_inputs(build_image: str, missing_wheels: list[str]) -> dict[str, str] | None:
    """Return ``ci.yml`` workflow_dispatch inputs for ``missing_wheels``, or None for unsafe partial state.

    - All 6 missing -> build all packages + jit_cache (`overwrite=false`).
    - Only a subset of operator wheels missing (cache already present) -> build only the missing operators.
    - ``deep-jit-cache-a5`` missing while some operator wheels already exist -> return ``None``
      because ``jit_cache=true`` rebuilds all 5 operators and would collide under ``overwrite=false``.
    """
    missing_set = set(missing_wheels)
    all_set = set(select_packages.ALL_PACKAGES)
    if missing_set == all_set:
        return {
            "build_image": build_image,
            "publish_obs": "true",
            "overwrite": "false",
        }
    if select_packages.CACHE_PACKAGE in missing_set:
        return None
    inputs: dict[str, str] = {
        "build_image": build_image,
        "publish_obs": "true",
        "overwrite": "false",
        select_packages.CACHE_FLAG: "false",
    }
    for flag, pkg in select_packages.OPERATOR_PACKAGES:
        inputs[flag] = "true" if pkg in missing_set else "false"
    return inputs


def dispatch_ci_build(
    target_repo: str,
    workflow: str,
    ref: str,
    inputs: dict[str, str],
    token: str,
    *,
    rest_fn=_github_rest_json,
) -> None:
    status, payload = rest_fn(
        f"repos/{target_repo}/actions/workflows/{workflow}/dispatches",
        token,
        method="POST",
        json_body={"ref": ref, "inputs": inputs},
    )
    if status != 204:
        raise WatcherError(f"Failed to dispatch {workflow} for {inputs.get('build_image')}: HTTP {status} ({payload})")


def format_summary(
    results: list[dict],
    *,
    scanned_prs: int,
    dry_run: bool,
    warnings: list[str] | None = None,
) -> str:
    lines = [
        "## vllm-ascend A5 CANN PR Watcher",
        "",
        f"- Scanned trusted ready open PRs touching `Dockerfile.a5*`: **{scanned_prs}**",
        f"- Mode: **{'dry-run' if dry_run else 'live'}**",
        "",
    ]
    if warnings:
        lines.append("### Warnings")
        for msg in warnings:
            lines.append(f"- {msg}")
        lines.append("")

    if not results:
        lines.append("No eligible open PRs with A5 CANN `FROM` upgrades found.")
        return "\n".join(lines) + "\n"

    lines.extend(
        [
            "| CANN Suffix | PRs | Missing Wheels | Action | Detail |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for row in results:
        prs_md = ", ".join(f"[#{p['number']}]({p['url']})" for p in row["prs"])
        missing_md = ", ".join(row["missing_wheels"]) if row["missing_wheels"] else "none"
        lines.append(
            f"| `{row['suffix']}` | {prs_md} | {missing_md} | `{row['action']}` | {row['detail']} |"
        )
    return "\n".join(lines) + "\n"


def run_watch(
    *,
    upstream_owner: str = UPSTREAM_OWNER,
    upstream_repo: str = UPSTREAM_REPO,
    target_repo: str = TARGET_REPO,
    target_workflow: str = TARGET_WORKFLOW,
    target_ref: str = TARGET_REF,
    token: str,
    dry_run: bool = False,
    max_pages: int = 15,
    lookback_days: int = 3,
    max_dispatches: int = 2,
    manifest: dict | None = None,
) -> tuple[int, list[dict], list[str]]:
    manifest = manifest or common.load_manifest()
    warnings: list[str] = []

    candidate_prs, truncated, scan_warnings = list_candidate_prs(
        owner=upstream_owner,
        repo=upstream_repo,
        token=token,
        max_pages=max_pages,
        lookback_days=lookback_days,
    )
    for msg in scan_warnings:
        print(f"[watch] WARNING: {msg}")
        warnings.append(msg)
    if truncated:
        msg = f"PR scan hit --max-pages={max_pages} before reaching --lookback-days={lookback_days}; older PRs may be missed"
        print(f"[watch] WARNING: {msg}")
        warnings.append(msg)
    print(f"[watch] Found {len(candidate_prs)} trusted ready open PR(s) touching Dockerfile.a5*")

    # Map hk_swr_image -> {"baseline": dict, "prs": list[dict]}
    targets: dict[str, dict] = {}
    for pr in candidate_prs:
        try:
            pr_targets, pr_warnings = extract_pr_cann_targets(
                upstream_owner,
                upstream_repo,
                pr,
                token,
                manifest=manifest,
            )
        except WatcherError as exc:
            msg = f"PR #{pr['number']}: {exc}"
            print(f"[watch] WARNING: {msg}")
            warnings.append(msg)
            continue
        for msg in pr_warnings:
            print(f"[watch] WARNING: {msg}")
            warnings.append(msg)
        for hk_image, baseline in pr_targets.items():
            entry = targets.setdefault(hk_image, {"baseline": baseline, "prs": []})
            entry["prs"].append({"number": pr["number"], "url": pr["url"], "title": pr["title"]})

    if not targets:
        print("[watch] No eligible added A5 CANN FROM upgrades found.")
        return len(candidate_prs), [], warnings

    current_head_sha = get_target_head_sha(target_repo, target_ref, token)
    recent_runs = list_recent_ci_runs(target_repo, target_workflow, target_ref, token)
    pypi_cache: dict[str, list[str]] = {}
    swr_token: str | None = None

    results: list[dict] = []
    dispatched_count = 0

    for hk_image, info in sorted(targets.items()):
        baseline = info["baseline"]
        suffix = baseline["suffix"]
        tag = baseline["tag"]
        prs = info["prs"]
        pr_label = ", ".join(f"#{p['number']}" for p in prs)

        missing = find_missing_wheels(manifest, suffix, index_cache=pypi_cache)
        if not missing:
            print(f"[watch] {suffix} ({pr_label}): all 6 wheels already published on PyPI -> skip")
            results.append(
                {
                    "image": hk_image,
                    "suffix": suffix,
                    "prs": prs,
                    "missing_wheels": [],
                    "action": "already-published",
                    "detail": "All 6 wheels present on Ascend PyPI",
                }
            )
            continue

        dispatch_inputs = build_dispatch_inputs(hk_image, missing)
        if dispatch_inputs is None:
            msg = f"{suffix} ({pr_label}): partial publication with missing cache wheel requires manual review"
            print(f"[watch] WARNING: {msg}")
            warnings.append(msg)
            results.append(
                {
                    "image": hk_image,
                    "suffix": suffix,
                    "prs": prs,
                    "missing_wheels": missing,
                    "action": "partial-publication",
                    "detail": "Cache missing while operator wheels exist; manual `--overwrite` decision needed",
                }
            )
            continue

        skip_reason, matched_run = classify_existing_ci_runs(
            recent_runs,
            build_image=hk_image,
            target_ref=target_ref,
            current_head_sha=current_head_sha,
            publish_job_conclusion_fn=lambda run_id: get_run_publish_job_conclusion(target_repo, run_id, token),
        )
        if skip_reason is not None:
            run_url = (matched_run or {}).get("html_url", "")
            detail = f"[run {(matched_run or {}).get('id', '')}]({run_url})" if run_url else skip_reason
            print(f"[watch] {suffix} ({pr_label}): {skip_reason} ({run_url}) -> skip")
            results.append(
                {
                    "image": hk_image,
                    "suffix": suffix,
                    "prs": prs,
                    "missing_wheels": missing,
                    "action": skip_reason,
                    "detail": detail,
                }
            )
            continue

        if dispatched_count >= max_dispatches:
            print(f"[watch] {suffix} ({pr_label}): reached max_dispatches={max_dispatches} -> defer")
            results.append(
                {
                    "image": hk_image,
                    "suffix": suffix,
                    "prs": prs,
                    "missing_wheels": missing,
                    "action": "deferred",
                    "detail": f"Reached max_dispatches={max_dispatches} for this cycle",
                }
            )
            continue

        if swr_token is None:
            swr_token = fetch_swr_token()
        if not swr_tag_exists(tag, swr_token=swr_token):
            print(f"[watch] {suffix} ({pr_label}): tag {tag} not yet in HK SWR -> skip")
            results.append(
                {
                    "image": hk_image,
                    "suffix": suffix,
                    "prs": prs,
                    "missing_wheels": missing,
                    "action": "not-in-swr",
                    "detail": f"`{tag}` not yet mirrored to HK SWR",
                }
            )
            continue

        if dry_run:
            print(f"[watch] [dry-run] {suffix} ({pr_label}): would dispatch {target_workflow} for {hk_image}")
            action = "dry-run-dispatch"
            detail = f"Would dispatch `{target_workflow}` (`publish_obs=true, overwrite=false`)"
        else:
            dispatch_ci_build(target_repo, target_workflow, target_ref, dispatch_inputs, token)
            print(f"[watch] {suffix} ({pr_label}): dispatched {target_workflow} for {hk_image}")
            action = "dispatched"
            detail = f"Dispatched `{target_workflow}` (`publish_obs=true, overwrite=false`)"
        dispatched_count += 1
        results.append(
            {
                "image": hk_image,
                "suffix": suffix,
                "prs": prs,
                "missing_wheels": missing,
                "action": action,
                "detail": detail,
            }
        )

    return len(candidate_prs), results, warnings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--upstream", default=f"{UPSTREAM_OWNER}/{UPSTREAM_REPO}", help="Upstream owner/repo to watch")
    parser.add_argument("--target-repo", default=os.environ.get("GITHUB_REPOSITORY") or TARGET_REPO)
    parser.add_argument("--target-workflow", default=TARGET_WORKFLOW)
    parser.add_argument("--target-ref", default=TARGET_REF)
    parser.add_argument("--max-pages", type=int, default=15, help="Max GraphQL pages (100 PRs/page) to scan")
    parser.add_argument("--lookback-days", type=int, default=3, help="Ignore open PRs not updated within N days")
    parser.add_argument("--max-dispatches", type=int, default=2, help="Max CI builds to dispatch per run")
    parser.add_argument("--dry-run", action="store_true", help="Inspect and report without dispatching CI")
    parser.add_argument("--summary-file", type=Path, default=None, help="Optional Markdown summary output file")
    args = parser.parse_args(argv)

    token = (os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or "").strip()
    if not token:
        parser.exit(2, "error: GITHUB_TOKEN (or GH_TOKEN) is required\n")

    if "/" not in args.upstream:
        parser.exit(2, f"error: --upstream must be 'owner/repo', got {args.upstream!r}\n")
    up_owner, up_repo = args.upstream.split("/", 1)

    scanned_prs, results, warnings = run_watch(
        upstream_owner=up_owner,
        upstream_repo=up_repo,
        target_repo=args.target_repo,
        target_workflow=args.target_workflow,
        target_ref=args.target_ref,
        token=token,
        dry_run=args.dry_run,
        max_pages=args.max_pages,
        lookback_days=args.lookback_days,
        max_dispatches=args.max_dispatches,
    )

    summary_path = args.summary_file or (
        Path(os.environ["GITHUB_STEP_SUMMARY"]) if os.environ.get("GITHUB_STEP_SUMMARY") else None
    )
    if summary_path is not None:
        summary = format_summary(results, scanned_prs=scanned_prs, dry_run=args.dry_run, warnings=warnings)
        with summary_path.open("a", encoding="utf-8") as fh:
            fh.write(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
