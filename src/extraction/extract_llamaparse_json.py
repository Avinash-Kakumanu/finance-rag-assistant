#!/usr/bin/env python3
"""Submit PDF files to LlamaParse v2 and save the complete extraction response."""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen


UPLOAD_URL = "https://api.cloud.llamaindex.ai/api/v2/parse/upload"
RESULT_URL = "https://api.cloud.llamaindex.ai/api/v2/parse"
DEFAULT_ENV_FILE = Path(__file__).resolve().parents[1] / ".env.llamaparse"
RESPONSE_FIELDS = {
    "job",
    "result_content_metadata",
    "text",
    "markdown",
    "items",
    "metadata",
    "forms",
    "markdown_full",
    "text_full",
    "images_content_metadata",
    "job_metadata",
    "raw_parameters",
    "debug",
}
EXPAND_FIELDS = "markdown,items,metadata,usage,job_metadata"
TERMINAL_STATUSES = {"COMPLETED", "FAILED", "CANCELLED"}


def load_api_key(env_file: Path) -> str:
    """Read the API key from the environment, falling back to an env file."""
    api_key = os.environ.get("LLAMA_CLOUD_API_KEY")
    if api_key:
        return api_key

    if not env_file.is_file():
        raise FileNotFoundError(
            "LLAMA_CLOUD_API_KEY is unset and the configured env file "
            f"does not exist: {env_file}"
        )

    for raw_line in env_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        if name.strip() == "LLAMA_CLOUD_API_KEY":
            api_key = value.strip().strip("\"'")
            if api_key:
                return api_key

    raise RuntimeError(f"LLAMA_CLOUD_API_KEY was not found in {env_file}")


def make_upload_body(pdf_path: Path, configuration: dict[str, str]) -> tuple[bytes, str]:
    """Build the multipart request expected by the LlamaParse v2 upload API."""
    boundary = f"----LlamaParseUpload{uuid.uuid4().hex}"
    mime_type = mimetypes.guess_type(pdf_path.name)[0] or "application/pdf"
    body = bytearray()

    body.extend(f"--{boundary}\r\n".encode("ascii"))
    body.extend(
        (
            f'Content-Disposition: form-data; name="file"; '
            f'filename="{pdf_path.name}"\r\n'
        ).encode("utf-8")
    )
    body.extend(f"Content-Type: {mime_type}\r\n\r\n".encode("ascii"))
    body.extend(pdf_path.read_bytes())
    body.extend(b"\r\n")

    body.extend(f"--{boundary}\r\n".encode("ascii"))
    body.extend(b'Content-Disposition: form-data; name="configuration"\r\n')
    body.extend(b"Content-Type: application/json\r\n\r\n")
    body.extend(json.dumps(configuration, separators=(",", ":")).encode("utf-8"))
    body.extend(b"\r\n")
    body.extend(f"--{boundary}--\r\n".encode("ascii"))
    return bytes(body), boundary


def request_json(
    url: str,
    api_key: str,
    *,
    method: str = "GET",
    body: bytes | None = None,
    content_type: str | None = None,
    timeout: float = 180,
) -> dict[str, Any]:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Accept": "application/json",
    }
    if content_type:
        headers["Content-Type"] = content_type

    request = Request(url, data=body, headers=headers, method=method)
    try:
        with urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read())
    except HTTPError as error:
        detail = error.read().decode("utf-8", "replace")
        raise RuntimeError(
            f"LlamaParse request failed (HTTP {error.code}): {detail}"
        ) from error
    except URLError as error:
        raise RuntimeError(f"LlamaParse request failed: {error.reason}") from error

    if not isinstance(payload, dict):
        raise RuntimeError("LlamaParse returned a JSON response that is not an object")
    return payload


def validate_response_shape(result: dict[str, Any]) -> None:
    """Fail explicitly if the response no longer matches the saved extract schema."""
    missing = RESPONSE_FIELDS.difference(result)
    if missing:
        raise RuntimeError(
            "LlamaParse response is missing fields present in the saved extract "
            f"schema: {', '.join(sorted(missing))}"
        )

    job = result.get("job")
    if not isinstance(job, dict) or str(job.get("status", "")).upper() != "COMPLETED":
        raise RuntimeError("LlamaParse response does not contain a completed job")

    for name in ("items", "markdown", "metadata", "job_metadata"):
        if not isinstance(result.get(name), dict):
            raise RuntimeError(
                f"LlamaParse response field {name!r} is not an object"
            )

    for name in ("items", "markdown", "metadata"):
        pages = result[name].get("pages")
        if not isinstance(pages, list):
            raise RuntimeError(
                f"LlamaParse response field {name!r} does not contain a pages list"
            )


def extract_pdf(
    pdf_path: Path,
    api_key: str,
    *,
    tier: str,
    version: str,
    poll_interval: float,
    timeout: float,
) -> dict[str, Any]:
    configuration = {"tier": tier, "version": version}
    body, boundary = make_upload_body(pdf_path, configuration)
    created = request_json(
        UPLOAD_URL,
        api_key,
        method="POST",
        body=body,
        content_type=f"multipart/form-data; boundary={boundary}",
    )
    job_id = created.get("id")
    if not isinstance(job_id, str) or not job_id:
        raise RuntimeError("LlamaParse upload response did not contain a job id")

    result_url = (
        f"{RESULT_URL}/{quote(job_id, safe='')}"
        f"?expand={EXPAND_FIELDS}"
    )
    deadline = time.monotonic() + timeout

    while True:
        result = request_json(result_url, api_key, timeout=120)
        job = result.get("job") or {}
        status = str(job.get("status", "")).upper()
        if status in TERMINAL_STATUSES:
            if status != "COMPLETED":
                raise RuntimeError(
                    f"LlamaParse job {job_id} ended as {status}: "
                    f"{job.get('error_message')}"
                )
            validate_response_shape(result)
            return result

        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"LlamaParse job {job_id} did not finish before timeout"
            )
        time.sleep(poll_interval)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdfs", nargs="+", type=Path, help="PDF file(s) to extract")
    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help="Directory for JSON outputs; existing files are not overwritten",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=DEFAULT_ENV_FILE,
        help="Env file used if LLAMA_CLOUD_API_KEY is not set",
    )
    parser.add_argument(
        "--tier",
        choices=("fast", "cost_effective", "agentic", "agentic_plus"),
        default="cost_effective",
    )
    parser.add_argument(
        "--version",
        default="latest",
        help="LlamaParse parser version; defaults to latest",
    )
    parser.add_argument("--poll-interval", type=float, default=5.0)
    parser.add_argument("--timeout", type=float, default=900.0)
    args = parser.parse_args()

    if args.poll_interval <= 0 or args.timeout <= 0:
        parser.error("--poll-interval and --timeout must be positive")

    for pdf_path in args.pdfs:
        if not pdf_path.is_file():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")
        if pdf_path.suffix.lower() != ".pdf":
            parser.error(f"Input is not a .pdf file: {pdf_path}")

    api_key = load_api_key(args.env_file)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for pdf_path in args.pdfs:
        output_path = args.output_dir / f"{pdf_path.stem}-llamaparse.json"
        if output_path.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing extraction: {output_path}"
            )

        result = extract_pdf(
            pdf_path,
            api_key,
            tier=args.tier,
            version=args.version,
            poll_interval=args.poll_interval,
            timeout=args.timeout,
        )
        output_path.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        job = result["job"]
        page_count = len(result["items"]["pages"])
        credits = (job.get("usage") or {}).get("credits", "not reported")
        print(
            f"{pdf_path.name}: status={job['status']}, tier={job.get('tier')}, "
            f"pages={page_count}, credits={credits}"
        )
        print(f"Saved {output_path}")


if __name__ == "__main__":
    main()
