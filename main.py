import os
import json
import asyncio
from typing_extensions import TypedDict, NotRequired
from typing import Optional
from contextlib import asynccontextmanager
import httpx
from fastapi import FastAPI, Body, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, HTMLResponse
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
            r = await client.post(ep, headers=headers, json=body)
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
                body["tail_image_url"] = end_image_url
            r = await client.post(ep, headers=headers, json=body)
            if r.status_code == 422 and end_image_url:
                body.pop("tail_image_url", None)
                r = await client.post(ep, headers=headers, json=body)
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text}")
        video_url = await wait_and_get_url(r.json()["id"])
    return json.dumps({"status": "completed", "video_url": video_url, "download_url": video_url})

@asynccontextmanager
async def lifespan(app: FastAPI):
    async with mcp.session_manager.run():
        yield

app = FastAPI(title="Kling Image Animator", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

@app.post("/api/upload")
async def upload_existing_image(file: UploadFile = File(...)):
    """2-step Pika presigned upload for saved ChatGPT character/frame images."""
    content = await file.read()
    content_type = file.content_type or "image/png"
    headers = {"X-API-Key": PIKA_API_KEY, "Content-Type": "application/json"}
    async with httpx.AsyncClient(timeout=60) as client:
        r1 = await client.post(
            f"{PIKA_BASE}/v1/media/uploads",
            headers=headers,
            json={"content_type": content_type, "size_bytes": len(content)},
        )
        r1.raise_for_status()
        up_data = r1.json()
        upload_url = up_data["upload_url"]
        public_url = up_data.get("url") or up_data.get("file_url") or up_data.get("image_url")
        r2 = await client.put(upload_url, content=content, headers={"Content-Type": content_type})
        r2.raise_for_status()
        return {"status": "completed", "image_url": public_url}

@app.post("/api/image")
async def rest_generate_image(data: dict = Body(...)):
    res = await generate_image(
        prompt=data["prompt"],
        aspect_ratio=data.get("aspect_ratio", "16:9"),
    )
    return json.loads(res)

@app.post("/api/video")
async def rest_generate_video(data: dict = Body(...)):
    res = await generate_video(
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
    }
    allowed_hosts.update(
        host.strip().lower()
        for host in os.environ.get(
            "OPENAI_FILE_HOSTS", ""
        ).split(",")
        if host.strip()
    )

    host = (urlparse(url).hostname or "").lower()
    if host not in allowed_hosts:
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


@mcp.tool()
async def generate_keyframe(
    prompt: str,
    reference_image_urls: list[str],
    aspect_ratio: str = "9:16",
    frame_type: str = "start",
    previous_frame_url: Optional[str] = None,
    confirmed: bool = False,
) -> str:
    """
    Generate a cinematic keyframe using actual character
    reference images.

    For an end frame, include the original character
    references and the approved start frame.

    This is a paid generation operation.
    Require explicit user approval before confirmed=True.

    Never substitute text-only image generation.
    """

    if not confirmed:
        return json.dumps({
            "status": "awaiting_approval",
            "message": (
                "Explicit keyframe generation approval "
                "is required."
            ),
        })

    if not reference_image_urls:
        raise ValueError(
            "At least one character reference is required."
        )

    if frame_type not in ("start", "end"):
        raise ValueError(
            "Frame type must be start or end."
        )

    if aspect_ratio not in (
        "9:16", "16:9", "1:1", "4:3",
        "3:4", "3:2", "2:3", "21:9"
    ):
        raise ValueError("Unsupported aspect ratio.")

    image_urls = list(reference_image_urls)

    if frame_type == "end":

        if not previous_frame_url:
            raise ValueError(
                "An approved start frame is required "
                "for end-frame generation."
            )

        image_urls.insert(0, previous_frame_url)

    image_urls = list(dict.fromkeys(image_urls))

    if len(image_urls) > 10:
        raise ValueError(
            "A maximum of 10 references is supported."
        )

    for url in image_urls:
        validate_https_url(url)

    identity_instruction = (
        "Create one cinematic photographic frame, "
        "not a character sheet or collage. "
        "Preserve the established character's facial "
        "identity, skin tone, hair, age, physique, "
        "costume, and distinguishing features. "
        "Use the supplied images as visual references."
    )

    if frame_type == "end":
        identity_instruction += (
            " The first reference is the approved "
            "start frame. Maintain scene continuity, "
            "lighting, wardrobe, environment, and "
            "character identity while implementing "
            "the requested change in action."
        )

    payload = {
        "prompt": (
            identity_instruction
            + "\n\n"
            + prompt.strip()
        ),
        "image_urls": image_urls,
        "aspect_ratio": aspect_ratio,
        "num_images": 1,
    }

    headers = {
        "X-API-Key": PIKA_API_KEY,
        "Content-Type": "application/json",
    }

    async with httpx.AsyncClient(
        timeout=60,
        follow_redirects=False
    ) as client:

        response = await client.post(
            f"{PIKA_BASE}/v1/media/{REFERENCE_MODEL}",
            headers=headers,
            json=payload,
        )

        response.raise_for_status()

        data = response.json()
        request_id = data.get("id")

        if not request_id:
            raise RuntimeError(
                "Pika did not return a job ID."
            )

    return json.dumps({
        "status": "submitted",
        "request_id": request_id,
        "frame_type": frame_type,
        "aspect_ratio": aspect_ratio,
        "model": REFERENCE_MODEL,
    })


@mcp.tool()
async def check_generation_status(
    request_id: str
) -> str:
    """
    Check a previously submitted generation job.
    Return the finished media URL when available.
    Does not initiate another paid generation.
    """

    headers = {"X-API-Key": PIKA_API_KEY}

    async with httpx.AsyncClient(
        timeout=60,
        follow_redirects=False
    ) as client:

        response = await client.get(
            f"{PIKA_BASE}/v1/media/jobs/{request_id}",
            headers=headers,
        )

        response.raise_for_status()
        job = response.json()

        status = job.get("status")

        if status == "completed":

            result = await client.get(
                f"{PIKA_BASE}/v1/media/jobs/"
                f"{request_id}/content",
                headers=headers,
            )

            result.raise_for_status()

            url = result.json().get("url")

            if not url:
                raise RuntimeError(
                    "Completed job returned no media URL."
                )

            return json.dumps({
                "status": "completed",
                "request_id": request_id,
                "media_url": url,
            })

        return json.dumps({
            "status": status,
            "request_id": request_id,
            "error": job.get("error"),
        })


@mcp.tool()
async def animate_keyframes(
    prompt: str,
    start_image_url: str,
    end_image_url: Optional[str] = None,
    duration: int = 5,
    resolution: str = "720p",
    audio: str = "off",
    confirmed: bool = False,
) -> str:
    """
    Animate approved keyframes with Kling 3.0.

    Requires explicit user approval.
    Never discard the requested end frame.
    Return a job ID for status polling.
    """

    if not confirmed:
        return json.dumps({
            "status": "awaiting_approval",
            "message": (
                "Explicit animation approval is required."
            ),
        })

    validate_https_url(start_image_url)

    if end_image_url:
        validate_https_url(end_image_url)

    if duration not in (5, 10):
        raise ValueError("Duration must be 5 or 10.")

    if resolution not in ("720p", "1080p"):
        raise ValueError("Unsupported resolution.")

    if audio not in ("on", "off"):
        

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
app.mount("/", mcp.streamable_http_app())
