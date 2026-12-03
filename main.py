import os, json, asyncio
from typing import Optional
from contextlib import asynccontextmanager
import httpx
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings


PIKA_BASE = "https://api.dev.pika.art"
PIKA_API_KEY = os.environ.get("PIKA_API_KEY")

mcp = FastMCP("Kling Image Animator", stateless_http=True, transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False))

async def wait_and_get_url(request_id: str) -> str:
    headers = {"X-API-Key": PIKA_API_KEY}
    async with httpx.AsyncClient(timeout=60) as client:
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
async def generate_video(prompt: str, start_image_url: str, end_image_url: Optional[str] = None, duration: int = 5, resolution: str = "720p", audio: str = "off", model: str = "kling") -> str:
    """Animate 1 or 2 frame URLs into a 5s or 10s Kling or Pika video."""
    dur = 10 if duration == 10 else 5
    res = "1080p" if resolution == "1080p" else "720p"
    headers = {"X-API-Key": PIKA_API_KEY, "Content-Type": "application/json"}
    async with httpx.AsyncClient(timeout=60) as client:
        if model.lower() == "pika":
            ep = f"{PIKA_BASE}/v1/media/pika/pikaframes/image-to-video"
            body = {"image_urls": [start_image_url, end_image_url] if end_image_url else [start_image_url], "prompt": prompt.strip(), "duration": dur, "resolution": res}
            r = await client.post(ep, headers=headers, json=body)
        else:
            ep = f"{PIKA_BASE}/v1/media/kling/kling-3.0/image-to-video"
            body = {"image_url": start_image_url, "prompt": prompt.strip(), "duration": dur, "resolution": res, "audio": "on" if audio == "on" else "off"}
            if end_image_url:
                body["tail_image_url"] = end_image_url
            r = await client.post(ep, headers=headers, json=body)
            if r.status_code == 422 and end_image_url:
                body.pop("tail_image_url", None)
                r = await client.post(ep, headers=headers, json=body)
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text}")
        video_url = await wait_and_get_url(r.json()["id"])
    return json.dumps({"status": "completed", "video_url": video_url, "download_url": f"https://onrender.com{video_url}"})

@mcp.tool()
async def generate_video(prompt: str, start_image_url: str, end_image_url: Optional[str] = None, duration: int = 5, resolution: str = "720p", audio: str = "off", model: str = "kling") -> str:
    """Animate 1 or 2 frame URLs into a 5s or 10s Kling or Pika video."""
    dur = 10 if duration == 10 else 5
    res = "1080p" if resolution == "1080p" else "720p"
    headers = {"X-API-Key": PIKA_API_KEY, "Content-Type": "application/json"}
    async with httpx.AsyncClient(timeout=60) as client:
        if model.lower() == "pika":
            ep = f"{PIKA_BASE}/v1/media/pika/pikaframes/image-to-video"
            body = {"image_urls": [start_image_url, end_image_url] if end_image_url else [start_image_url], "prompt": prompt.strip(), "duration": dur, "resolution": res}
            r = await client.post(ep, headers=headers, json=body)
        else:
            ep = f"{PIKA_BASE}/v1/media/kling/kling-3.0/image-to-video"
            body = {"image_url": start_image_url, "prompt": prompt.strip(), "duration": dur, "resolution": res, "audio": "on" if audio == "on" else "off"}
            if end_image_url:
                body["tail_image_url"] = end_image_url
            r = await client.post(ep, headers=headers, json=body)
            if r.status_code == 422 and end_image_url:
                body.pop("tail_image_url", None)
                r = await client.post(ep, headers=headers, json=body)
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text}")
        video_url = await wait_and_get_url(r.json()["id"])
    return json.dumps({"status": "completed", "video_url": video_url, "download_url": f"https://onrender.com{video_url}"})

@asynccontextmanager
async def lifespan(app: FastAPI):
    async with mcp.session_manager.run():
        yield

app = FastAPI(title="Kling Image Animator", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

@app.get("/")
async def health():
    return {"status": "ok"}

@app.get("/download")
async def download_video(url: str):
    async def stream():
        async with httpx.AsyncClient(timeout=120) as client:
            async with client.stream("GET", url) as r:
                async for chunk in r.aiter_bytes():
                    yield chunk
    return StreamingResponse(stream(), media_type="video/mp4", headers={"Content-Disposition": "attachment; filename=video.mp4"})

app.mount("/", mcp.streamable_http_app())
