"""
Upload MonoFace swapper models (.onnx) from a local directory to a GitHub Release.

Usage:
    set GITHUB_TOKEN=ghp_your_token_here
    python upload_models_to_github.py

Optional flags:
    --repo Waseemmd01938/MonoFace
    --tag models-v1.0
    --source-dir "D:\\waseem\\ML\\QuantFs\\optimized_models"
    --overwrite
"""

import argparse
import glob
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List


DEFAULT_REPO = "Waseemmd01938/MonoFace"
DEFAULT_TAG = "models-v1.0"
DEFAULT_SOURCE_DIR = r"D:\waseem\ML\QuantFs\optimized_models"


def _api_request(
    url: str,
    token: str,
    method: str = "GET",
    data: bytes = None,
    content_type: str = "application/json",
    timeout: int = 60,
) -> Dict[str, Any]:
    headers = {
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {token}",
        "User-Agent": "MonoFace-Release-Uploader",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if data is not None:
        headers["Content-Type"] = content_type
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8")
            return json.loads(body) if body else {}
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", "ignore")
        scopes = e.headers.get("X-OAuth-Scopes", "")
        accepted_perms = e.headers.get("X-Accepted-GitHub-Permissions", "")
        details = f"HTTP {e.code} on {method} {url}: {err_body}"
        if scopes:
            details += f" | X-OAuth-Scopes={scopes}"
        if accepted_perms:
            details += f" | Accepted-Permissions={accepted_perms}"
        raise RuntimeError(details) from e


def get_or_create_release(repo: str, tag: str, token: str) -> Dict[str, Any]:
    tag_url = f"https://api.github.com/repos/{repo}/releases/tags/{urllib.parse.quote(tag)}"
    try:
        release = _api_request(tag_url, token=token, method="GET")
        print(f"[RELEASE] Found existing release '{tag}' (id={release['id']}).")
        return release
    except RuntimeError as e:
        if "HTTP 404" not in str(e):
            raise

    create_url = f"https://api.github.com/repos/{repo}/releases"
    payload = json.dumps({
        "tag_name": tag,
        "name": f"MonoFace Optimized Swapper Models ({tag})",
        "body": "Pre-converted FP16 / INT8 and standard face-swapping ONNX models for MonoFace Studio Pro.",
        "draft": False,
        "prerelease": False,
    }).encode("utf-8")
    release = _api_request(create_url, token=token, method="POST", data=payload)
    print(f"[RELEASE] Created release '{tag}' (id={release['id']}).")
    return release


def upload_asset(upload_url_template: str, file_path: str, token: str) -> None:
    filename = os.path.basename(file_path)
    base_upload_url = upload_url_template.split("{", 1)[0]
    upload_url = f"{base_upload_url}?name={urllib.parse.quote(filename)}"
    file_size = os.path.getsize(file_path)

    print(f"[UPLOAD] Uploading '{filename}' ({file_size / (1024 * 1024):.1f} MB)...")
    headers = {
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/octet-stream",
        "Content-Length": str(file_size),
        "User-Agent": "MonoFace-Release-Uploader",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    with open(file_path, "rb") as f:
        req = urllib.request.Request(upload_url, data=f, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=1200) as resp:
            result = json.loads(resp.read().decode("utf-8"))
            print(f"[UPLOAD] Uploaded '{filename}' -> {result.get('browser_download_url')}")


def _load_token_from_dotenv() -> str:
    env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if not os.path.isfile(env_path):
        return ""
    try:
        with open(env_path, "r", encoding="utf-8") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                if line.startswith("export "):
                    line = line[len("export "):].strip()
                key, val = line.split("=", 1)
                key = key.strip()
                if key in ("GITHUB_TOKEN", "GH_TOKEN"):
                    cleaned = val.strip().strip('"').strip("'")
                    if cleaned:
                        return cleaned
    except Exception:
        pass
    return ""


def main() -> int:
    parser = argparse.ArgumentParser(description="Upload MonoFace ONNX swapper models to GitHub Releases")
    parser.add_argument("--repo", default=DEFAULT_REPO, help="GitHub repository owner/name")
    parser.add_argument("--tag", default=DEFAULT_TAG, help="Release tag name")
    parser.add_argument("--source-dir", default=DEFAULT_SOURCE_DIR, help="Local directory containing .onnx models")
    parser.add_argument("--token", default="", help="GitHub Personal Access Token (or set GITHUB_TOKEN / .env)")
    parser.add_argument("--overwrite", action="store_true", help="Delete and re-upload assets that already exist on the release")
    args = parser.parse_args()

    token = args.token or os.environ.get("GITHUB_TOKEN", "") or os.environ.get("GH_TOKEN", "") or _load_token_from_dotenv()
    if not token:
        print("[ERROR] Missing GitHub token. Set GITHUB_TOKEN in .env, env var, or pass --token.", file=sys.stderr)
        return 1

    if not os.path.isdir(args.source_dir):
        print(f"[ERROR] Source directory does not exist: {args.source_dir}", file=sys.stderr)
        return 1

    onnx_files: List[str] = sorted(glob.glob(os.path.join(args.source_dir, "*.onnx")))
    if not onnx_files:
        print(f"[ERROR] No .onnx files found in: {args.source_dir}", file=sys.stderr)
        return 1

    release = get_or_create_release(args.repo, args.tag, token)
    existing_assets = {asset["name"]: asset for asset in release.get("assets", [])}
    upload_url_template = release["upload_url"]

    for file_path in onnx_files:
        filename = os.path.basename(file_path)
        local_size = os.path.getsize(file_path)
        if filename in existing_assets:
            asset = existing_assets[filename]
            if not args.overwrite and asset.get("size") == local_size:
                print(f"[SKIP] '{filename}' already uploaded with matching size ({local_size} bytes).")
                continue
            print(f"[DELETE] Removing existing asset '{filename}' before re-upload...")
            del_url = f"https://api.github.com/repos/{args.repo}/releases/assets/{asset['id']}"
            _api_request(del_url, token=token, method="DELETE")

        upload_asset(upload_url_template, file_path, token)

    print("[DONE] All ONNX models processed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
