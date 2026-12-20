import os
import json
import asyncio
import secrets
import hashlib
import hmac
import re
import time
from urllib.parse import urlparse
from typing import Optional
from typing_extensions import TypedDict, NotRequired
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI, Body, UploadFile, File, Header, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, HTMLResponse, JSONResponse
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings

# ---------- Settings (read from environment variables) ----------
PIKA_BASE = "https://api.dev.pika.art"
PIKA_API_KEY = os.environ.get("PIKA_API_KEY")
STUDIO_PASSWORD = os.environ.get("STUDIO_PASSWORD")
MCP_SECRET_PATH = os.environ.get("MCP_SECRET_PATH", "").strip("/")
DOWNLOAD_HOSTS = {
    h.strip().lower()
    for h in os.environ.get("DOWNLOAD_HOSTS", "").split(",")
    if h.strip()
}
MAX_IMAGE_BYTES = 20 * 1024 * 1024
REFERENCE_MODEL = os.environ.get(
    "PIKA_REFERENCE_MODEL",
    "bytedance/seedream-5.0-flash/image-to-image",
)

for _name, _val in [
    ("PIKA_API_KEY", PIKA_API_KEY),
    ("STUDIO_PASSWORD", STUDIO_PASSWORD),
]:
    if not _val:
        raise RuntimeError(f"Environment variable {_name} is not set.")

mcp = FastMCP(
    "Kling Image Animator",
    stateless_http=True,
    transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
)


class OpenAIFile(TypedDict):
    download_url: str
    file_id: str
    mime_type: NotRequired[str]
    file_name: NotRequired[str]


# ---------- Helpers ----------
def validate_https_url(url: str):
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.hostname:
        raise ValueError("A valid HTTPS image URL is required.")
    if parsed.username or parsed.password:
        raise ValueError("Embedded credentials are not allowed.")


def detect_image_type(content: bytes) -> str:
    if content.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if content.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if content.startswith(b"RIFF") and content[8:12] == b"WEBP":
        return "image/webp"
    raise ValueError("Unsupported image. Use PNG, JPEG or WebP.")


def require_password(x_studio_password: Optional[str] = Header(None)):
    """Blocks protected REST requests that don't send the correct X-Studio-Password header."""
    if not x_studio_password or not secrets.compare_digest(x_studio_password, STUDIO_PASSWORD):
        raise HTTPException(status_code=401, detail="Wrong or missing studio password.")


async def wait_and_get_url(request_id: str) -> str:
    headers = {"X-API-Key": PIKA_API_KEY}
    async with httpx.AsyncClient(timeout=60, follow_redirects=True) as client:
        for _ in range(150):
            r = await client.get(f"{PIKA_BASE}/v1/media/jobs/{request_id}", headers=headers)
            r.raise_for_status()
            job = r.json()
            if job.get("status") == "completed":
                cr = await client.get(f"{PIKA_BASE}/v1/media/jobs/{request_id}/content", headers=headers)
                cr.raise_for_status()
                return cr.json().get("url")
            if job.get("status") == "failed":
                raise RuntimeError(str(job.get("error")))
            await asyncio.sleep(3)
    raise TimeoutError("Pika job timed out.")


async def upload_reference_bytes(content: bytes) -> str:
    if not content:
        raise ValueError("Image is empty.")
    if len(content) > MAX_IMAGE_BYTES:
        raise ValueError("Image exceeds 20 MB.")

    content_type = detect_image_type(content)
    headers = {"X-API-Key": PIKA_API_KEY, "Content-Type": "application/json"}

    async with httpx.AsyncClient(timeout=90, follow_redirects=False) as client:
        response = await client.post(
            f"{PIKA_BASE}/v1/media/uploads",
            headers=headers,
            json={"content_type": content_type, "size_bytes": len(content)},
        )
        response.raise_for_status()
        data = response.json()

        upload_url = data["upload_url"]
        image_url = data.get("url") or data.get("file_url") or data.get("image_url")
        if not image_url:
            raise RuntimeError("Pika did not return an image URL.")

        upload_headers = data.get("headers") or data.get("upload_headers") or {}
        upload_headers.setdefault("Content-Type", content_type)

        result = await client.put(upload_url, content=content, headers=upload_headers)
        result.raise_for_status()
        return image_url


async def fetch_chatgpt_image(reference_image: OpenAIFile) -> bytes:
    url = reference_image["download_url"]
    validate_https_url(url)

    allowed_hosts = {
        "files.oaiusercontent.com",
        "cdn.openai.com",
        "oaisdmntpreastus2.blob.core.windows.net",
        "oaisdmntpreastus3.blob.core.windows.net",
    }
    allowed_hosts.update(
        host.strip().lower()
        for host in os.environ.get("OPENAI_FILE_HOSTS", "").split(",")
        if host.strip()
    )

    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.port not in (None, 443):
        raise ValueError("ChatGPT attachment URLs must use the standard HTTPS port.")
    managed_host = re.fullmatch(r"sdmntpre[a-z0-9]{1,40}\.oaiusercontent\.com", host)
    if host not in allowed_hosts and not managed_host:
        raise ValueError(f"File download host is not authorized: {host}")

    content = bytearray()
    async with httpx.AsyncClient(timeout=90, follow_redirects=False) as client:
        async with client.stream("GET", url) as response:
            response.raise_for_status()
            async for chunk in response.aiter_bytes():
                content.extend(chunk)
                if len(content) > MAX_IMAGE_BYTES:
                    raise ValueError("Reference image exceeds 20 MB.")

    result = bytes(content)
    detect_image_type(result)
    return result


# ---------- MCP Tools ----------
@mcp.tool()
async def generate_image(
    prompt: str,
    aspect_ratio: str = "16:9",
    reference_image_urls: Optional[list[str]] = None,
    frame_type: str = "start",
    previous_frame_url: Optional[str] = None,
) -> str:
    """Generate a start or end frame image using Seedream models with optional character/photo references."""
    headers = {"X-API-Key": PIKA_API_KEY, "Content-Type": "application/json"}

    if reference_image_urls:
        if frame_type not in ("start", "end"):
            raise ValueError("Frame type must be 'start' or 'end'.")
        if aspect_ratio not in ("9:16", "16:9", "1:1", "4:3", "3:4", "3:2", "2:3", "21:9"):
            raise ValueError("Unsupported aspect ratio.")

        image_urls = list(reference_image_urls)
        if frame_type == "end":
            if not previous_frame_url:
                raise ValueError("An approved start frame URL is required for end-frame generation.")
            image_urls.insert(0, previous_frame_url)

        image_urls = list(dict.fromkeys(image_urls))
        if len(image_urls) > 10:
            raise ValueError("A maximum of 10 references is supported.")
        for url in image_urls:
            validate_https_url(url)

        identity_instruction = (
            "Create one cinematic photographic frame, not a character sheet or collage. "
            "Preserve the established character's facial identity, skin tone, hair, age, physique, "
            "costume, and distinguishing features. Use the supplied images as visual reference. "
        )
        if frame_type == "end":
            identity_instruction += (
                "The first reference is the approved start frame. Maintain scene continuity, "
                "lighting, wardrobe, environment, and character identity while implementing "
                "the requested change in action. "
            )

        payload = {
            "prompt": f"{identity_instruction}\n\n{prompt.strip()}",
            "image_urls": image_urls,
            "aspect_ratio": aspect_ratio,
        }
        async with httpx.AsyncClient(timeout=60, follow_redirects=False) as client:
            r = await client.post(
                f"{PIKA_BASE}/v1/media/{REFERENCE_MODEL}",
                headers=headers,
                json=payload,
            )
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text}")
        request_id = r.json().get("id")
        if not request_id:
            raise RuntimeError("Pika did not return a job ID.")
        url = await wait_and_get_url(request_id)
        return json.dumps({
            "status": "completed",
            "image_url": url,
            "frame_type": frame_type,
            "aspect_ratio": aspect_ratio,
            "model": REFERENCE_MODEL,
        })

    candidates = [
        ("bytedance/seedream-5.0-lite/text-to-image", {"prompt": prompt.strip(), "aspect_ratio": aspect_ratio}),
        ("bytedance/seedream-4.5/text-to-image", {"prompt": prompt.strip(), "aspect_ratio": aspect_ratio}),
    ]
    errors = []
    async with httpx.AsyncClient(timeout=60) as client:
        for path, payload in candidates:
            r = await client.post(f"{PIKA_BASE}/v1/media/{path}", headers=headers, json=payload)
            if r.status_code == 200 and "application/json" in r.headers.get("content-type", ""):
                data = r.json()
                if data.get("id"):
                    url = await wait_and_get_url(data["id"])
                    return json.dumps({"status": "completed", "image_url": url})
            errors.append(f"{path} -> {r.status_code}: {r.text[:120]}")
    raise RuntimeError(" | ".join(errors))


@mcp.tool()
async def generate_video(
    prompt: str,
    start_image_url: str,
    end_image_url: Optional[str] = None,
    duration: int = 5,
    resolution: str = "720p",
    audio: str = "off",
    model: str = "kling",
) -> str:
    """Animate 1 or 2 frame URLs into a 5s or 10s Kling or Pika video."""
    return await _generate_video(prompt, start_image_url, end_image_url, duration, resolution, audio, model, return_receipt=True)


async def _generate_video(
    prompt: str,
    start_image_url: str,
    end_image_url: Optional[str] = None,
    duration: int = 5,
    resolution: str = "720p",
    audio: str = "off",
    model: str = "kling",
    *,
    return_receipt: bool = False,
) -> str:
    dur = 10 if duration == 10 else 5
    res = "1080p" if resolution == "1080p" else "720p"
    headers = {"X-API-Key": PIKA_API_KEY, "Content-Type": "application/json"}
    async with httpx.AsyncClient(timeout=60, follow_redirects=True) as client:
        if model.lower() == "pika":
            ep = f"{PIKA_BASE}/v1/media/pika/pikaframes/image-to-video"
            body = {
                "image_urls": [start_image_url, end_image_url] if end_image_url else [start_image_url],
                "prompt": prompt.strip(),
                "duration": dur,
                "resolution": res,
            }
        else:
            ep = f"{PIKA_BASE}/v1/media/kling/kling-3.0/image-to-video"
            body = {
                "image_url": start_image_url,
                "prompt": prompt.strip(),
                "duration": dur,
                "resolution": res,
                "audio": "on" if audio == "on" else "off",
            }
            if end_image_url:
                body["last_frame_url"] = end_image_url
            # Never silently submit a start-only render for a two-frame request.
        try:
            r = await client.post(ep, headers=headers, json=body)
        except httpx.TimeoutException as exc:
            raise RuntimeError("Pika submission unconfirmed; check Pika API History before retrying.") from exc
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text}")
        request_id = r.json()["id"]
    if return_receipt:
        # Return the provider receipt before polling so ChatGPT can hand it to Zapier.
        if not isinstance(request_id, str) or not _VIDEO_JOB_ID.fullmatch(request_id):
            raise RuntimeError("Pika did not return a usable job ID; check History before retrying.")
        return json.dumps({
            "status": "submitted",
            "request_id": request_id,
            "status_token": _video_status_token(request_id),
            "zapier_status_ticket": _make_zapier_ticket(request_id),
        })
    video_url = await wait_and_get_url(request_id)
    return json.dumps({"status": "completed", "request_id": request_id, "video_url": video_url, "download_url": video_url})


_VIDEO_JOB_ID = re.compile(r"media_[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")


def _video_status_token(request_id: str) -> str:
    if not PIKA_API_KEY:
        raise RuntimeError("Pika connection is not configured.")
    return hmac.new(
        PIKA_API_KEY.encode(),
        ("kling-video-status-v1:" + request_id).encode(),
        hashlib.sha256,
    ).hexdigest()


@mcp.tool()
async def check_generation_status(request_id: str, status_token: Optional[str] = None) -> str:
    """Check an existing video job. A status token can be supplied from the generation receipt."""
    if not _VIDEO_JOB_ID.fullmatch(request_id):
        raise ValueError("Invalid video job ID.")
    if status_token is not None and (not re.fullmatch(r"[0-9a-f]{64}", status_token) or not hmac.compare_digest(status_token, _video_status_token(request_id))):
        raise ValueError("Use the status token returned with this job ID.")
    headers = {"X-API-Key": PIKA_API_KEY}
    async with httpx.AsyncClient(timeout=60, follow_redirects=True) as client:
        r = await client.get(f"{PIKA_BASE}/v1/media/jobs/{request_id}", headers=headers)
        r.raise_for_status()
        job = r.json()
        status = job.get("status")
        if status == "completed":
            cr = await client.get(f"{PIKA_BASE}/v1/media/jobs/{request_id}/content", headers=headers)
            cr.raise_for_status()
            return json.dumps({"status": "completed", "url": cr.json().get("url")})
        return json.dumps({"status": status, "error": job.get("error")})


@mcp.tool(meta={"openai/fileParams": ["reference_image"]})
async def import_character_reference(
    character_name: str,
    reference_image: OpenAIFile,
) -> str:
    """Import a character reference image uploaded in ChatGPT to Pika and return its usable URL."""
    content = await fetch_chatgpt_image(reference_image)
    image_url = await upload_reference_bytes(content)
    return json.dumps({
        "status": "completed",
        "character_name": character_name,
        "reference_image_url": image_url,
        "file_id": reference_image["file_id"],
        "bytes_transferred": len(content),
    })


# ---------- FastAPI Web App ----------
@asynccontextmanager
async def lifespan(app: FastAPI):
    async with mcp.session_manager.run():
        yield


app = FastAPI(title="Kling Image Animator", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


async def _zapier_job_status(request_id: str) -> str:
    headers = {"X-API-Key": PIKA_API_KEY}
    endpoint = f"{PIKA_BASE}/v1/media/jobs/{request_id}"
    async with httpx.AsyncClient(timeout=12, follow_redirects=False) as client:
        response = await client.get(endpoint, headers=headers)
        response.raise_for_status()
        status = response.json().get("status")
        if status not in {"queued", "running", "completed", "failed", "cancelled", "canceled"}:
            raise RuntimeError("Pika returned an unrecognized job status.")
        result = {"status": status, "request_id": request_id}
        if status == "completed":
            response = await client.get(f"{endpoint}/content", headers=headers)
            response.raise_for_status()
            url = response.json().get("url")
            if not isinstance(url, str) or not url.startswith("https://"):
                raise RuntimeError("Pika did not return a video download URL.")
            result.update(video_url=url, download_url=url)
    return json.dumps(result)


_ZAPIER_TICKET_SECONDS = 45 * 60

def _zapier_ticket_signature(request_id: str, expiry: int) -> str:
    return hmac.new(
        PIKA_API_KEY.encode(),
        f"zapier-video-status-v1:{request_id}:{expiry}".encode(),
        hashlib.sha256,
    ).hexdigest()


def _make_zapier_ticket(request_id: str) -> str:
    expiry = int(time.time()) + _ZAPIER_TICKET_SECONDS
    return f"v1.{expiry}.{_zapier_ticket_signature(request_id, expiry)}"


def _valid_zapier_ticket(request_id: str, ticket: str) -> bool:
    if not PIKA_API_KEY:
        return False
    now = int(time.time())
    match = re.fullmatch(r"v1\.([0-9]{10})\.([a-f0-9]{64})", ticket)
    if not match:
        return False
    expiry = int(match[1])
    return now < expiry <= now + _ZAPIER_TICKET_SECONDS and hmac.compare_digest(
        match[2], _zapier_ticket_signature(request_id, expiry)
    )


@app.get("/api/video/status/{request_id}")
async def rest_video_status(request_id: str, authorization: str = Header(default="")):
    no_store = {"Cache-Control": "no-store"}
    match = re.fullmatch(r"(?i:Bearer) (v1\.[0-9]{10}\.[a-f0-9]{64})", authorization)
    if not _VIDEO_JOB_ID.fullmatch(request_id) or not match or not _valid_zapier_ticket(request_id, match[1]):
        return JSONResponse({"error": "Invalid or expired retrieval ticket."},
                            status_code=403, headers=no_store)
    try:
        payload = json.loads(await _zapier_job_status(request_id))
    except httpx.TimeoutException:
        return JSONResponse({"error": "Pika status lookup timed out."},
                            status_code=504, headers=no_store)
    except httpx.HTTPStatusError as exc:
        code = 404 if exc.response.status_code == 404 else 502
        return JSONResponse({"error": "Pika did not return a video result."},
                            status_code=code, headers=no_store)
    except (httpx.HTTPError, ValueError, RuntimeError, TypeError, KeyError):
        return JSONResponse({"error": "Pika did not return a video result."},
                            status_code=502, headers=no_store)
    return JSONResponse(payload, headers=no_store)


@app.get("/api/reference-health")
async def reference_health():
    """Unauthenticated health probe (returns status metadata only, never secrets)."""
    return {
        "status": "ready",
        "api_key_configured": bool(PIKA_API_KEY),
        "auth_required": True,
        "reference_model": REFERENCE_MODEL,
        "file_ingestion": True,
        "max_image_mb": 20,
        "tools": [
            "import_character_reference",
            "generate_image",
            "generate_video",
            "check_generation_status",
        ],
    }


@app.post("/api/upload", dependencies=[Depends(require_password)])
async def upload_existing_image(file: UploadFile = File(...)):
    """2-step Pika presigned upload for saved photos/character references."""
    content = await file.read()
    image_url = await upload_reference_bytes(content)
    return {"status": "completed", "image_url": image_url}


@app.post("/api/image", dependencies=[Depends(require_password)])
async def rest_generate_image(data: dict = Body(...)):
    """Generate a Seedream frame or restyle an uploaded photo via reference_image_urls."""
    ref_urls = data.get("reference_image_urls")
    if isinstance(ref_urls, str):
        ref_urls = [ref_urls] if ref_urls.strip() else None
    elif ref_urls is not None:
        ref_urls = [u for u in ref_urls if isinstance(u, str) and u.strip()] or None

    res = await generate_image(
        prompt=data["prompt"],
        aspect_ratio=data.get("aspect_ratio", "16:9"),
        reference_image_urls=ref_urls,
        frame_type=data.get("frame_type", "start"),
        previous_frame_url=data.get("previous_frame_url") or None,
    )
    return json.loads(res)


@app.post("/api/video", dependencies=[Depends(require_password)])
async def rest_generate_video(data: dict = Body(...)):
    """Animate 1 or 2 frame URLs into a Kling 3.0 or Pikaframes video."""
    res = await _generate_video(
        prompt=data["prompt"],
        start_image_url=data["start_image_url"],
        end_image_url=data.get("end_image_url") or None,
        duration=int(data.get("duration", 5)),
        resolution=data.get("resolution", "720p"),
        audio=data.get("audio", "off"),
        model=data.get("model", "kling"),
    )
    return json.loads(res)


@app.get("/download", dependencies=[Depends(require_password)])
async def download_video(url: str):
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.hostname:
        raise HTTPException(status_code=400, detail="A valid HTTPS URL is required.")
    if DOWNLOAD_HOSTS and parsed.hostname.lower() not in DOWNLOAD_HOSTS:
        raise HTTPException(status_code=400, detail="This download host is not in DOWNLOAD_HOSTS.")

    async def stream():
        async with httpx.AsyncClient(timeout=120) as client:
            async with client.stream("GET", url) as r:
                r.raise_for_status()
                async for chunk in r.aiter_bytes():
                    yield chunk

    return StreamingResponse(
        stream(),
        media_type="video/mp4",
        headers={"Content-Disposition": "attachment; filename=video.mp4"},
    )


@app.get("/studio", response_class=HTMLResponse)
async def studio_ui():
    return """<!DOCTYPE html>
<html>
<head>
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Kling & Seedream Studio</title>
<style>
body { font-family: sans-serif; background: #111; color: #eee; padding: 16px; max-width: 600px; margin: auto; }
input, textarea, select, button { width: 100%; padding: 10px; margin: 6px 0 14px; border-radius: 6px; border: 1px solid #333; background: #222; color: #fff; box-sizing: border-box; }
button { background: #2563eb; font-weight: bold; border: none; cursor: pointer; }
button.sec { background: #374151; margin-top: 4px; }
button:disabled { background: #555; }
.card { background: #1a1a1a; padding: 14px; border-radius: 8px; margin-bottom: 20px; border: 1px solid #2a2a2a; }
img, video { width: 100%; border-radius: 6px; margin-top: 10px; }
</style>
</head>
<body>
<h2>Kling & Seedream Studio</h2>
<div class="card">
<h3>Option A: Upload Saved Image</h3>
<input type="file" id="fileInput" accept="image/*">
<button id="upBtn" onclick="upImg()">Upload & Get Public URL</button>
<div id="upOut"></div>
</div>
<div class="card">
<h3>Option B: Generate / Restyle Frame</h3>
<textarea id="imgPrompt" rows="3" placeholder="Paste Start or End Frame prompt here..."></textarea>
<input id="refUrl" placeholder="Optional Reference Image URL (for Seedream restyling)">
<select id="frameType"><option value="start">Start Frame</option><option value="end">End Frame (uses Start URL below)</option></select>
<select id="aspect"><option value="16:9">16:9</option><option value="9:16">9:16</option><option value="1:1">1:1</option></select>
<button id="imgBtn" onclick="genImg()">Generate Frame</button>
<div id="imgOut"></div>
</div>
<div class="card">
<h3>Animate Video (Kling 3.0 / Pika)</h3>
<input id="startUrl" placeholder="Start Image URL (Required)">
<input id="endUrl" placeholder="End Image URL (Optional)">
<textarea id="vidPrompt" rows="3" placeholder="Motion prompt..."></textarea>
<select id="model"><option value="kling">Kling 3.0</option><option value="pika">Pikaframes</option></select>
<select id="dur"><option value="5">5 Seconds</option><option value="10">10 Seconds</option></select>
<select id="res"><option value="720p">720p</option><option value="1080p">1080p</option></select>
<select id="audio"><option value="off">Audio Off</option><option value="on">Audio On (Kling)</option></select>
<button id="vidBtn" onclick="genVid()">Generate Video</button>
<div id="vidOut"></div>
</div>
<script>
let PW = null;
function pw() {
  if (!PW) PW = prompt('Enter the studio password:');
  return PW || '';
}
function authHeaders(extra) {
  return Object.assign({ 'X-Studio-Password': pw() }, extra || {});
}
function renderFrameResult(targetId, url) {
  document.getElementById(targetId).innerHTML =
    '<p style="word-break:break-all;font-size:12px;color:#9ca3af;">' + url
    all;font-size:12px;color:#9ca3af;">' + url + '</p>' +
    '<img src="' + url + '">' +
    '<button class="sec" onclick="document.getElementById(\\'refUrl\\').value=\\'' + url + '\\'">Use as Reference</button>' +
    '<button class="sec" onclick="document.getElementById(\\'startUrl\\').value=\\'' + url + '\\'">Set as Start Frame</button>' +
    '<button class="sec" onclick="document.getElementById(\\'endUrl\\').value=\\'' + url + '\\'">Set as End Frame</button>';
}
async function upImg() {
  const file = document.getElementById('fileInput').files[0];
  if (!file) return alert('Pick an image first');
  const btn = document.getElementById('upBtn'); btn.disabled = true; btn.innerText = 'Uploading...';
  try {
    const fd = new FormData(); fd.append('file', file);
    const r = await fetch('/api/upload', { method: 'POST', headers: authHeaders(), body: fd });
    const d = await r.json();
    if (!r.ok) throw new Error(JSON.stringify(d));
    renderFrameResult('upOut', d.image_url);
  } catch(e) { alert('Upload Error: ' + e); }
  btn.disabled = false; btn.innerText = 'Upload & Get Public URL';
}
async function genImg() {
  const btn = document.getElementById('imgBtn'); btn.disabled = true; btn.innerText = 'Generating Frame...';
  try {
    const refUrl = document.getElementById('refUrl').value.trim();
    const frameType = document.getElementById('frameType').value;
    const startUrl = document.getElementById('startUrl').value.trim();
    const payload = {
      prompt: document.getElementById('imgPrompt').value,
      aspect_ratio: document.getElementById('aspect').value,
      frame_type: frameType
    };
    if (refUrl) payload.reference_image_urls = [refUrl];
    if (frameType === 'end' && startUrl) payload.previous_frame_url = startUrl;
    const r = await fetch('/api/image', {
      method: 'POST',
      headers: authHeaders({'Content-Type': 'application/json'}),
      body: JSON.stringify(payload)
    });
    const d = await r.json();
    if (!r.ok) throw new Error(JSON.stringify(d));
    renderFrameResult('imgOut', d.image_url);
  } catch(e) { alert('Error: ' + e); }
  btn.disabled = false; btn.innerText = 'Generate Frame';
}
async function genVid() {
  const btn = document.getElementById('vidBtn'); btn.disabled = true; btn.innerText = 'Generating Video (1-3 mins)...';
  try {
    const r = await fetch('/api/video', {
      method: 'POST',
      headers: authHeaders({'Content-Type': 'application/json'}),
      body: JSON.stringify({
        start_image_url: document.getElementById('startUrl').value,
        end_image_url: document.getElementById('endUrl').value,
        prompt: document.getElementById('vidPrompt').value,
        model: document.getElementById('model').value,
        duration: document.getElementById('dur').value,
        resolution: document.getElementById('res').value,
        audio: document.getElementById('audio').value
      })
    });
    const d = await r.json();
    if (!r.ok) throw new Error(JSON.stringify(d));
    document.getElementById('vidOut').innerHTML =
      '<video controls src="' + d.video_url + '"></video>' +
      '<button onclick="downloadVid(\\'' + d.video_url + '\\')">Download MP4</button>';
  } catch(e) { alert('Error: ' + e); }
  btn.disabled = false; btn.innerText = 'Generate Video';
}
async function downloadVid(url) {
  try {
    const r = await fetch('/download?url=' + encodeURIComponent(url), { headers: authHeaders() });
    if (!r.ok) throw new Error('Download failed (' + r.status + ')');
    const blob = await r.blob();
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob); a.download = 'video.mp4'; a.click();
  } catch(e) { alert(e); }
}
</script>
</body>
</html>"""


# If MCP_SECRET_PATH is set, mount MCP at /<MCP_SECRET_PATH>; otherwise mount at /
# so existing mcp.json URLs (e.g. https://kling-image-animator.onrender.com/mcp) keep working.
app.mount(f"/{MCP_SECRET_PATH}" if MCP_SECRET_PATH else "/", mcp.streamable_http_app())
