import os
import asyncio
from typing import List, Optional, Any

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi_mcp import FastApiMCP
from pydantic import BaseModel

app = FastAPI(title="Kling Image Animator")

PIKA_BASE = "https://pika.art"
PIKA_API_KEY = os.environ.get("PIKA_API_KEY")


class ImageRequest(BaseModel):
    prompt: str
    aspect_ratio: str = "16:9"


class GenerateRequest(BaseModel):
    prompt: str
    openaiFileIdRefs: Optional[List[Any]] = []
    start_image_url: Optional[str] = None
    end_image_url: Optional[str] = None
    duration: int = 5
    resolution: str = "720p"
    audio: str = "off"
    model: str = "kling"


@app.get("/")
async def health():
    return {"status": "ok", "service": "kling-image-animator-mcp"}


async def get_openai_file(file_ref):
    if isinstance(file_ref, str):
        if file_ref.startswith("http://") or file_ref.startswith("https://"):
            url = file_ref
        else:
            raise HTTPException(status_code=400, detail="Unsupported OpenAI file reference format.")
    elif isinstance(file_ref, dict):
        url = (
            file_ref.get("download_link")
            or file_ref.get("download_url")
            or file_ref.get("url")
            or file_ref.get("file_url")
        )
        if not url:
            raise HTTPException(status_code=400, detail="Could not find downloadable URL in file reference.")
    else:
        raise HTTPException(status_code=400, detail="Invalid file reference.")

    async with httpx.AsyncClient(timeout=120) as client:
        response = await client.get(url)

    if response.status_code != 200:
        raise HTTPException(status_code=400, detail=f"Could not retrieve uploaded image: HTTP {response.status_code}")

    content_type = response.headers.get("content-type", "image/png").split(";")[0]
    return response.content, content_type


async def upload_to_pika(image_bytes, content_type):
    if not PIKA_API_KEY:
        raise HTTPException(status_code=500, detail="PIKA_API_KEY is not configured.")

    headers = {"X-API-Key": PIKA_API_KEY, "Content-Type": "application/json"}
    upload_request = {"content_type": content_type, "size_bytes": len(image_bytes)}

    async with httpx.AsyncClient(timeout=60) as client:
        response = await client.post(
            f"{PIKA_BASE}/v1/media/uploads",
            headers=headers,
            json=upload_request,
        )
        if response.status_code != 200:
            raise HTTPException(status_code=502, detail=f"Pika upload init failed: HTTP {response.status_code}")

        upload_info = response.json()
        upload_url = upload_info.get("upload_url")
        permanent_url = upload_info.get("url")

        if not upload_url or not permanent_url:
            raise HTTPException(status_code=502, detail="Pika did not return expected upload URLs.")

        put_headers = upload_info.get("headers")
        if not isinstance(put_headers, dict) or not put_headers:
            put_headers = {"Content-Type": content_type}

        put_response = await client.put(upload_url, content=image_bytes, headers=put_headers)
        if put_response.status_code not in (200, 201):
            raise HTTPException(status_code=502, detail=f"Pika image upload failed: HTTP {put_response.status_code}")

    return permanent_url


async def start_image_gen(prompt: str, aspect_ratio: str = "16:9"):
    headers = {"X-API-Key": PIKA_API_KEY, "Content-Type": "application/json"}
    body = {"prompt": prompt, "aspect_ratio": aspect_ratio}

    async with httpx.AsyncClient(timeout=60) as client:
        response = await client.post(
            f"{PIKA_BASE}/v1/media/bytedance/seedream-4.5/text-to-image",
            headers=headers,
            json=body,
        )
    if response.status_code != 200:
        raise HTTPException(status_code=502, detail=f"Image generation failed: {response.text}")

    request_id = response.json().get("id")
    if not request_id:
        raise HTTPException(status_code=502, detail="Pika did not return a job ID.")
    return request_id


async def start_video_gen(
    start_url: str,
    prompt: str,
    end_url: Optional[str] = None,
    duration: int = 5,
    resolution: str = "720p",
    audio: str = "off",
    model: str = "kling",
):
    headers = {"X-API-Key": PIKA_API_KEY, "Content-Type": "application/json"}
    safe_duration = 10 if duration == 10 else 5
    safe_res = "1080p" if resolution == "1080p" else "720p"

    if model.lower() == "pika":
        endpoint = f"{PIKA_BASE}/v1/media/pika/pikaframes/image-to-video"
        urls = [start_url, end_url] if end_url else [start_url]
        body = {
            "image_urls": urls,
            "prompt": prompt,
            "duration": safe_duration,
            "resolution": safe_res,
        }
    else:
        endpoint = f"{PIKA_BASE}/v1/media/kling/kling-3.0/image-to-video"
        body = {
            "image_url": start_url,
            "prompt": prompt,
            "duration": safe_duration,
            "resolution": safe_res,
            "audio": "on" if audio == "on" else "off",
        }
        if end_url:
            body["tail_image_url"] = end_url

    async with httpx.AsyncClient(timeout=60) as client:
        response = await client.post(endpoint, headers=headers, json=body)

    if response.status_code != 200:
        raise HTTPException(status_code=502, detail=f"Video generation failed: {response.text}")

    request_id = response.json().get("id")
    if not request_id:
        raise HTTPException(status_code=502, detail="Pika did not return a job ID.")
    return request_id


async def wait_for_job(request_id: str):
    headers = {"X-API-Key": PIKA_API_KEY}
    async with httpx.AsyncClient(timeout=60) as client:
        for _ in range(150):
            response = await client.get(f"{PIKA_BASE}/v1/media/jobs/{request_id}", headers=headers)
            if response.status_code != 200:
                raise HTTPException(status_code=502, detail=f"Could not check Pika job: {response.text}")

            job = response.json()
            status = job.get("status")
            if status == "completed":
                return
            if status == "failed":
                error = job.get("error") or "Unknown Pika generation error."
                raise HTTPException(status_code=502, detail=f"Pika generation failed: {error}")

            await asyncio.sleep(3)

    raise HTTPException(status_code=504, detail="Pika generation timed out.")


async def get_media_url(request_id: str):
    headers = {"X-API-Key": PIKA_API_KEY}
    async with httpx.AsyncClient(timeout=60) as client:
        response = await client.get(f"{PIKA_BASE}/v1/media/jobs/{request_id}/content", headers=headers)
    if response.status_code != 200:
        raise HTTPException(status_code=502, detail=f"Could not retrieve generated content: {response.text}")

    media_url = response.json().get("url")
    if not media_url:
        raise HTTPException(status_code=502, detail="Pika did not return a media URL.")
    return media_url


async def stream_video(url: str):
    async with httpx.AsyncClient(timeout=120) as client:
        async with client.stream("GET", url) as response:
            if response.status_code != 200:
                raise HTTPException(status_code=502, detail="Could not download the generated video.")
            async for chunk in response.aiter_bytes():
                yield chunk


@app.get("/download")
async def download_video(url: str):
    return StreamingResponse(
        stream_video(url),
        media_type="video/mp4",
        headers={"Content-Disposition": "attachment; filename=generated-video.mp4"},
    )


@app.post("/generate-image", operation_id="generate_image", summary="Generate a start or end frame image using Seedream 4.5")
async def generate_image(request: ImageRequest):
    if not request.prompt.strip():
        raise HTTPException(status_code=400, detail="An image prompt is required.")
    if not PIKA_API_KEY:
        raise HTTPException(status_code=500, detail="PIKA_API_KEY is not configured on the server.")

    request_id = await start_image_gen(request.prompt.strip(), request.aspect_ratio)
    await wait_for_job(request_id)
    image_url = await get_media_url(request_id)
    return {"status": "completed", "image_url": image_url}


@app.post("/generate", operation_id="generate_video", summary="Animate 1 or 2 frames into a 5s or 10s Kling or Pika video")
async def generate(request: GenerateRequest):
    if not request.prompt.strip():
        raise HTTPException(status_code=400, detail="A motion prompt is required.")
    if not PIKA_API_KEY:
        raise HTTPException(status_code=500, detail="PIKA_API_KEY is not configured on the server.")

    start_url = request.start_image_url
    end_url = request.end_image_url
    refs = request.openaiFileIdRefs or []

    if len(refs) > 2:
        raise HTTPException(status_code=400, detail="Provide at most 2 images (start and optional end frame).")

    if len(refs) >= 1 and not start_url:
        img_bytes, ctype = await get_openai_file(refs[0])
        start_url = await upload_to_pika(img_bytes, ctype)

    if len(refs) == 2 and not end_url:
        end_bytes, end_ctype = await get_openai_file(refs[1])
        end_url = await upload_to_pika(end_bytes, end_ctype)

    if not start_url:
        raise HTTPException(status_code=400, detail="At least one start image is required.")

    request_id = await start_video_gen(
        start_url=start_url,
        prompt=request.prompt.strip(),
        end_url=end_url,
        duration=request.duration,
        resolution=request.resolution,
        audio=request.audio,
        model=request.model,
    )

    await wait_for_job(request_id)
    video_url = await get_media_url(request_id)
    return {
        "status": "completed",
        "video_url": video_url,
    return {"status": "completed", "video_url": video_url, "download_url": f"https://onrender.com{video_url}"}


mcp = FastApiMCP(app, include_operations=["generate_image", "generate_video"])
mcp.mount()
