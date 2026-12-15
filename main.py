import os
import json
import asyncio
import hashlib
import hmac
import re
import time
from typing_extensions import TypedDict, NotRequired
from typing import Optional
from contextlib import asynccontextmanager
import httpx
from fastapi import FastAPI, Body, Header, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, HTMLResponse, JSONResponse
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings

PIKA_BASE = "https://api.dev.pika.art"
PIKA_API_KEY = os.environ.get("PIKA_API_KEY")

mcp = FastMCP(
    "Kling Image Animator",
    stateless_http=True,
    transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
)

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

@mcp.tool()
async def generate_image(
    prompt: str,
    aspect_ratio: str = "16:9",
    reference_image_urls: Optional[list[str]] = None,
    frame_type: str = "start",
    previous_frame_url: Optional[str] = None,
) -> str:
    """Generate a start or end frame image using low-cost Seedream models (~$0.018-$0.03) with optional character references and automatic polling."""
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
            errors.append(f"{path} -> {r.status_code} (loc={r.headers.get('location')}): {r.text[:120]}")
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
    return json.dumps({"status": "completed", "video_url": video_url, "download_url": video_url})


# Only the two explicitly approved pre-token Lily jobs can be checked by ID alone.
# Store hashes, not the job IDs or any credentials, in the repository.
_LEGACY_VIDEO_STATUS_HASHES = {
    "82c45cc78c4416681a8061126780e9b51726c9252f6f1de075f5cca29f656dd7",
    "d4add400480dfb73930d6c810c705f4cf9c6b4fda0a93d749072e82ea540a9c7",
}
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
    """Read an existing video job. Use the request_id and status_token from Animate; this never starts a render."""
    if not _VIDEO_JOB_ID.fullmatch(request_id):
        raise ValueError("Invalid video job ID.")
    legacy = hashlib.sha256(request_id.encode()).hexdigest() in _LEGACY_VIDEO_STATUS_HASHES
    token_matches = (
        status_token is not None
        and re.fullmatch(r"[0-9a-f]{64}", status_token) is not None
        and hmac.compare_digest(status_token, _video_status_token(request_id))
    )
    if not (legacy or token_matches):
        raise ValueError("Use the status token returned with this job ID.")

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


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with mcp.session_manager.run():
        yield

app = FastAPI(title="Kling Image Animator", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

@app.post("/api/upload")
async def upload_existing_image(file: UploadFile = File(...)):
    """Transfer an uploaded PNG, JPEG or WebP through the shared Pika uploader."""
    try:
        content = await file.read(MAX_IMAGE_BYTES + 1)
    finally:
        await file.close()

    if len(content) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds 20 MiB.")
    if not content:
        raise HTTPException(status_code=400, detail="Image is empty.")

    try:
        image_url = await upload_reference_bytes(content)
    except ValueError as exc:
        raise HTTPException(status_code=415, detail="Use a PNG, JPEG or WebP image.") from exc
    except (httpx.HTTPError, RuntimeError, KeyError, TypeError) as exc:
        raise HTTPException(status_code=502, detail="Pika could not accept the reference image.") from exc

    return {"status": "completed", "image_url": image_url}

# A Zapier ticket is job-scoped and short-lived; the MCP token stays separate.
_ZAPIER_TICKET_SECONDS = 45 * 60
_ZAPIER_SMOKE_ID = "media_08d6f247-fc1f-4fe4-a734-efd58304191f"
_ZAPIER_SMOKE_HASH = "1cad98d357e3acf6de8ebcb2571c1643dd2c53e213e820f1e86efa67446b8c93"
_ZAPIER_SMOKE_EXPIRY = 1797305510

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
    # Temporary acceptance test, only for the previously delivered Dragonfire clip.
    if request_id == _ZAPIER_SMOKE_ID and now < _ZAPIER_SMOKE_EXPIRY:
        if hmac.compare_digest(hashlib.sha256(ticket.encode()).hexdigest(), _ZAPIER_SMOKE_HASH):
            return True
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
    match = re.fullmatch(r"(?i:Bearer) ((?:v1\.[0-9]{10}\.)?[a-f0-9]{64})", authorization)
    if not _VIDEO_JOB_ID.fullmatch(request_id) or not match or not _valid_zapier_ticket(request_id, match[1]):
        return JSONResponse({"error": "Invalid or expired retrieval ticket."},
                            status_code=403, headers=no_store)
    try:
        payload = json.loads(await check_generation_status(request_id, _video_status_token(request_id)))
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


@app.post("/api/image")
async def rest_generate_image(data: dict = Body(...)):
    res = await generate_image(
        prompt=data["prompt"],
        aspect_ratio=data.get("aspect_ratio", "16:9"),
    )
    return json.loads(res)

@app.post("/api/video")
async def rest_generate_video(data: dict = Body(...)):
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
<h3>Option B: Generate Frame (Seedream 5.0 Lite)</h3>
<textarea id="imgPrompt" rows="3" placeholder="Paste Start or End Frame prompt here..."></textarea>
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
function renderFrameResult(targetId, url) {
  document.getElementById(targetId).innerHTML = '<p style="word-break:break-all;font-size:12px;color:#9ca3af;">' + url + '</p><img src="' + url + '"><button class="sec" onclick="document.getElementById(\'startUrl\').value=\'' + url + '\'">Set as Start Frame</button><button class="sec" onclick="document.getElementById(\'endUrl\').value=\'' + url + '\'">Set as End Frame</button>';
}
async function upImg() {
  const file = document.getElementById('fileInput').files[0];
  if (!file) return alert('Pick an image first');
  const btn = document.getElementById('upBtn'); btn.disabled = true; btn.innerText = 'Uploading...';
  try {
    const fd = new FormData(); fd.append('file', file);
    const r = await fetch('/api/upload', { method: 'POST', body: fd });
    const d = await r.json();
    if (!r.ok) throw new Error(JSON.stringify(d));
    renderFrameResult('upOut', d.image_url);
  } catch(e) { alert('Upload Error: ' + e); }
  btn.disabled = false; btn.innerText = 'Upload & Get Public URL';
}
async function genImg() {
  const btn = document.getElementById('imgBtn'); btn.disabled = true; btn.innerText = 'Generating Frame...';
  try {
    const r = await fetch('/api/image', { method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ prompt: document.getElementById('imgPrompt').value, aspect_ratio: document.getElementById('aspect').value }) });
    const d = await r.json();
    if (!r.ok) throw new Error(JSON.stringify(d));
    renderFrameResult('imgOut', d.image_url);
  } catch(e) { alert('Error: ' + e); }
  btn.disabled = false; btn.innerText = 'Generate Frame';
}
async function genVid() {
  const btn = document.getElementById('vidBtn'); btn.disabled = true; btn.innerText = 'Generating Video (1-3 mins)...';
  try {
    const r = await fetch('/api/video', { method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        start_image_url: document.getElementById('startUrl').value,
        end_image_url: document.getElementById('endUrl').value,
        prompt: document.getElementById('vidPrompt').value,
        model: document.getElementById('model').value,
        duration: document.getElementById('dur').value,
        resolution: document.getElementById('res').value,
        audio: document.getElementById('audio').value
      }) });
    const d = await r.json();
    if (!r.ok) throw new Error(JSON.stringify(d));
    document.getElementById('vidOut').innerHTML = '<video controls src="' + d.video_url + '"></video><a href="/download?url=' + encodeURIComponent(d.video_url) + '"><button>Download MP4</button></a>';
  } catch(e) { alert('Error: ' + e); }
  btn.disabled = false; btn.innerText = 'Generate Video';
}
</script>
</body>
</html>"""

@app.get("/download")
async def download_video(url: str):
    async def stream():
        async with httpx.AsyncClient(timeout=120) as client:
            async with client.stream("GET", url) as r:
                async for chunk in r.aiter_bytes():
                    yield chunk
    return StreamingResponse(stream(), media_type="video/mp4", headers={"Content-Disposition": "attachment; filename=video.mp4"})
# ============================================================
# CJ WEST PRODUCTIONS — CHARACTER REFERENCE INTEGRATION
# Insert immediately BEFORE:
# app.mount("/", mcp.streamable_http_app())
# ============================================================

from typing import TypedDict, NotRequired
from urllib.parse import urlparse

MAX_IMAGE_BYTES = 20 * 1024 * 1024

REFERENCE_MODEL = os.environ.get(
    "PIKA_REFERENCE_MODEL",
    "bytedance/seedream-5.0-flash/image-to-image"
)


class OpenAIFile(TypedDict):
    download_url: str
    file_id: str
    mime_type: NotRequired[str]
    file_name: NotRequired[str]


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

    if (
        content.startswith(b"RIFF")
        and content[8:12] == b"WEBP"
    ):
        return "image/webp"

    raise ValueError(
        "Unsupported image. Use PNG, JPEG or WebP."
    )


async def upload_reference_bytes(
    content: bytes
) -> str:

    if not content:
        raise ValueError("Image is empty.")

    if len(content) > MAX_IMAGE_BYTES:
        raise ValueError("Image exceeds 20 MB.")

    content_type = detect_image_type(content)

    headers = {
        "X-API-Key": PIKA_API_KEY,
        "Content-Type": "application/json",
    }

    async with httpx.AsyncClient(
        timeout=90,
        follow_redirects=False
    ) as client:

        response = await client.post(
            f"{PIKA_BASE}/v1/media/uploads",
            headers=headers,
            json={
                "content_type": content_type,
                "size_bytes": len(content),
            },
        )

        response.raise_for_status()
        data = response.json()

        upload_url = data["upload_url"]

        image_url = (
            data.get("url")
            or data.get("file_url")
            or data.get("image_url")
        )

        if not image_url:
            raise RuntimeError(
                "Pika did not return an image URL."
            )

        upload_headers = (
            data.get("headers")
            or data.get("upload_headers")
            or {}
        )

        upload_headers.setdefault(
            "Content-Type",
            content_type
        )

        result = await client.put(
            upload_url,
            content=content,
            headers=upload_headers,
        )

        result.raise_for_status()

        return image_url


async def fetch_chatgpt_image(
    reference_image: OpenAIFile
) -> bytes:

    url = reference_image["download_url"]
    validate_https_url(url)

    # Restrict downloads to trusted file-hosting domains.
    # Configure additional exact hosts in Render if needed.
    allowed_hosts = {
        "files.oaiusercontent.com",
        "cdn.openai.com",
        "oaisdmntpreastus2.blob.core.windows.net",
        "oaisdmntpreastus3.blob.core.windows.net",
    }
    allowed_hosts.update(
        host.strip().lower()
        for host in os.environ.get(
            "OPENAI_FILE_HOSTS", ""
        ).split(",")
        if host.strip()
    )

    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.port not in (None, 443):
        raise ValueError("ChatGPT attachment URLs must use the standard HTTPS port.")
    # ChatGPT's managed attachment storage uses region-specific hosts in
    # OpenAI's documented oaiusercontent.com domain. Match only this one family.
    managed_host = re.fullmatch(r"sdmntpre[a-z0-9]{1,40}\.oaiusercontent\.com", host)
    if host not in allowed_hosts and not managed_host:
        raise ValueError(
            f"File download host is not authorized: {host}"
        )

    content = bytearray()

    async with httpx.AsyncClient(
        timeout=90,
        follow_redirects=False
    ) as client:

        async with client.stream("GET", url) as response:

            response.raise_for_status()

            async for chunk in response.aiter_bytes():

                content.extend(chunk)

                if len(content) > MAX_IMAGE_BYTES:
                    raise ValueError(
                        "Reference image exceeds 20 MB."
                    )

    result = bytes(content)
    detect_image_type(result)

    return result


@mcp.tool(
    meta={
        "openai/fileParams": ["reference_image"]
    }
)
async def import_character_reference(
    character_name: str,
    reference_image: OpenAIFile,
) -> str:
    """
    Import the actual character reference image uploaded
    or selected by the user inside ChatGPT.

    Transfer the image to Pika and return its usable URL.

    This operation does not generate an image or video.
    Never invent a download URL.
    """

    content = await fetch_chatgpt_image(
        reference_image
    )

    image_url = await upload_reference_bytes(
        content
    )

    return json.dumps({
        "status": "completed",
        "character_name": character_name,
        "reference_image_url": image_url,
        "file_id": reference_image["file_id"],
        "bytes_transferred": len(content),
    })
@app.get("/api/reference-health")
async def reference_health():

        return {
        "status": "ready",
        "api_key_configured": bool(PIKA_API_KEY),
        "reference_model": REFERENCE_MODEL,
        "file_ingestion": True,
        "max_image_mb": 20,
        "tools": [
            "import_character_reference",
            "generate_image",
            "generate_video",
        ],
    }

        
# ============================================================
# END CHARACTER REFERENCE INTEGRATION
# Keep your original app.mount(...) below this block.
# ============================================================

# Optional MCP App. Opening the picker does not upload or generate anything.
REFERENCE_PICKER_ORIGIN = "https://kling-image-animator.onrender.com"
REFERENCE_PICKER_URI = "ui://kling-image-animator/reference-picker.html"

@mcp.tool(meta={"ui": {"resourceUri": REFERENCE_PICKER_URI}})
async def open_reference_uploader() -> str:
    """Open a picker to upload a character reference, start frame or end frame.
    This only opens the interface. The user chooses the image and explicitly
    uploads it. It never generates an image or video.
    """
    return "Choose an image and its frame role in the Reference Uploader. No generation is started."

@mcp.resource(
    REFERENCE_PICKER_URI,
    name="Kling Reference Uploader",
    mime_type="text/html;profile=mcp-app",
    meta={"ui": {"csp": {"connectDomains": [REFERENCE_PICKER_ORIGIN]}}},
)
def reference_picker() -> str:
    return r"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Kling Reference Uploader</title>
<style>
  :root {color-scheme:light dark}
  body {margin:0;padding:14px;font:16px system-ui,sans-serif}
  label {display:block;margin-top:12px;font-weight:600}
  input,select,button {display:block;margin-top:6px;max-width:100%;min-height:38px;font:inherit}
  p {margin:8px 0}
</style>
<h2>Upload a Kling reference</h2>
<p>This sends the selected image to Pika. It does not start a render.</p>
<label for="role">Use as</label>
<select id="role">
<option value="start_image_url">Start frame</option>
<option value="end_image_url">End frame</option>
<option value="character_reference_url">Character reference</option>
</select>
<label for="file">Choose a PNG, JPEG or WebP (up to 20 MiB)</label>
<input id="file" type="file" accept="image/png,image/jpeg,image/webp">
<button id="upload" type="button" disabled>Upload to Pika</button>
<button id="retry" type="button" hidden>Send to chat again</button>
<p id="status" role="status" aria-live="polite">Connecting to this chat…</p>
<script>
"use strict";
const picker = document.getElementById("file");
const role = document.getElementById("role");
const upload = document.getElementById("upload");
const retry = document.getElementById("retry");
const status = document.getElementById("status");
const host = window.parent;
const pending = new Map();
const frames = {};
const labels = {start_image_url:"Start frame",end_image_url:"End frame",character_reference_url:"Character reference"};
function rpc(method, params) {
  const id = crypto.randomUUID();
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => {
      pending.delete(id);
      reject(new Error("Chat did not respond."));
    }, 10000);
    pending.set(id, {resolve,reject,timer});
    host.postMessage({jsonrpc:"2.0",id,method,params},"*");
  });
}
addEventListener("message", event => {
  if (event.source !== host) return;
  const m = event.data;
  if (!m || m.jsonrpc !== "2.0") return;
  if (m.method === "ui/resource-teardown" && m.id != null) {
    host.postMessage({jsonrpc:"2.0",id:m.id,result:{}},"*");
    return;
  }
  if (m.method || !pending.has(m.id)) return;
  const p = pending.get(m.id);
  pending.delete(m.id);
  clearTimeout(p.timer);
  if (m.error) p.reject(new Error("Chat could not accept the update."));
  else p.resolve(m.result);
});
let ready = false;
let busy = false;
function resize() {
  host.postMessage({jsonrpc:"2.0",method:"ui/notifications/size-changed",params:{height:document.documentElement.scrollHeight}},"*");
}
async function connect() {
  if (window === host) {
    status.textContent = "Open this picker from a chat with the Kling connector.";
    return;
  }
  try {
    await rpc("ui/initialize",{
      appCapabilities:{},appInfo:{name:"Kling Reference Uploader",version:"1.0.0"},
      protocolVersion:"2026-01-26"
    });
    host.postMessage({jsonrpc:"2.0",method:"ui/notifications/initialized",params:{}},"*");
    ready = true;
    upload.disabled = false;
    status.textContent = "Choose an image and tap Upload to Pika.";
    resize();
  } catch {
    status.textContent = "This chat did not open the interactive picker.";
  }
}
async function sendFrames() {
  await rpc("ui/update-model-context", {content:[{type:"text",text:
    "The user uploaded these Kling reference assets to Pika. The keys are frame roles and the values are URLs for future tool arguments. Do not start any generation based on the upload alone.\n" + JSON.stringify(frames)
  }]});
}
function done() {
  retry.hidden = true;
  status.textContent = Object.keys(frames).map(k=>labels[k]).join(", ") + " ready in this chat. No render started.";
}
retry.addEventListener("click", async () => {
  if (busy) return;
  busy=true; retry.disabled=true; upload.disabled=true;
  try {await sendFrames(); done();}
  catch {status.textContent="Uploaded to Pika, but this chat did not accept the image reference.";}
  finally {busy=false; retry.disabled=false; upload.disabled=!ready; resize();}
});
upload.addEventListener("click", async () => {
  if (!ready || busy) return;
  const f=picker.files[0];
  const key=role.value;
  if (!f) {status.textContent="Choose an image first."; return;}
  if (!Object.hasOwn(labels,key) || f.size===0 || f.size>20*1024*1024) {
    status.textContent="Choose a non-empty image up to 20 MiB.";
    return;
  }
  busy=true; upload.disabled=true; retry.disabled=true;
  status.textContent="Uploading to Pika…";
  const data=new FormData();
  data.append("file",f);
  const controller=new AbortController();
  const timer=setTimeout(()=>controller.abort(),95000);
  try {
    const result=await fetch("https://kling-image-animator.onrender.com/api/upload", {
      method:"POST",body:data,credentials:"omit",redirect:"error",signal:controller.signal
    });
    if (!result.ok) throw new Error("The upload did not complete.");
    const {image_url:url}=await result.json();
    if (typeof url!=="string") throw new Error("Missing image URL.");
    const parsed=new URL(url);
    if (parsed.protocol!=="https:" || parsed.username || parsed.password) throw new Error("Invalid image URL.");
    frames[key]=url;
    picker.value="";
    try {await sendFrames(); done();}
    catch {
      retry.hidden=false;
      status.textContent="Uploaded to Pika. Tap Send to chat again to retry the handoff without reuploading.";
    }
  } catch {
    status.textContent="The upload could not be confirmed. Check the image and try again.";
  } finally {clearTimeout(timer);busy=false;upload.disabled=!ready;retry.disabled=false;resize();}
});
connect();
</script>
</html>"""

app.mount("/", mcp.streamable_http_app())


