import os, json, asyncio
from typing import List, Optional, Any
import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse, JSONResponse, Response
from pydantic import BaseModel

app = FastAPI(title="Kling Image Animator")
PIKA_BASE = "https://api.dev.pika.art"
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
    return {"status": "ok"}

async def get_openai_file(file_ref):
    if isinstance(file_ref, str) and file_ref.startswith(("http://", "https://")):
        url = file_ref
    elif isinstance(file_ref, dict):
        url = file_ref.get("download_link") or file_ref.get("download_url") or file_ref.get("url") or file_ref.get("file_url")
    else:
        url = None
    if not url:
        raise HTTPException(status_code=400, detail="Invalid file reference.")
    async with httpx.AsyncClient(timeout=120) as client:
        r = await client.get(url)
    if r.status_code != 200:
        raise HTTPException(status_code=400, detail=f"Image fetch failed: {r.status_code}")
    return r.content, r.headers.get("content-type", "image/png").split(";")[0]

async def upload_to_pika(image_bytes, content_type):
    headers = {"X-API-Key": PIKA_API_KEY, "Content-Type": "application/json"}
    async with httpx.AsyncClient(timeout=60) as client:
        r = await client.post(f"{PIKA_BASE}/v1/media/uploads", headers=headers, json={"content_type": content_type, "size_bytes": len(image_bytes)})
        if r.status_code != 200:
            raise HTTPException(status_code=502, detail=f"Upload init failed: {r.status_code}")
        info = r.json()
        put_headers = info.get("headers") if isinstance(info.get("headers"), dict) and info.get("headers") else {"Content-Type": content_type}
        pr = await client.put(info["upload_url"], content=image_bytes, headers=put_headers)
        if pr.status_code not in (200, 201):
            raise HTTPException(status_code=502, detail=f"Upload PUT failed: {pr.status_code}")
    return info["url"]

async def wait_and_get_url(request_id: str):
    headers = {"X-API-Key": PIKA_API_KEY}
    async with httpx.AsyncClient(timeout=60) as client:
        for _ in range(150):
            r = await client.get(f"{PIKA_BASE}/v1/media/jobs/{request_id}", headers=headers)
            if r.status_code != 200:
                raise HTTPException(status_code=502, detail=r.text)
            job = r.json()
            if job.get("status") == "completed":
                cr = await client.get(f"{PIKA_BASE}/v1/media/jobs/{request_id}/content", headers=headers)
                return cr.json().get("url")
            if job.get("status") == "failed":
                raise HTTPException(status_code=502, detail=str(job.get("error")))
            await asyncio.sleep(3)
    raise HTTPException(status_code=504, detail="Timed out.")

@app.get("/mcp")
async def mcp_sse():
    async def event_stream():
        yield ": connected\n\n"
        await asyncio.sleep(30)
    return StreamingResponse(event_stream(), media_type="text/event-stream")

@app.delete("/mcp")
async def mcp_delete():
    return Response(status_code=200)

@app.post("/mcp")
async def mcp_endpoint(request: Request):
    body = await request.json()
    method, req_id = body.get("method"), body.get("id")
    if method == "initialize":
        return JSONResponse({"jsonrpc": "2.0", "id": req_id, "result": {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}}, "serverInfo": {"name": "kling-image-animator", "version": "2.0"}}})
    if req_id is None or (method and method.startswith("notifications/")):
        return Response(status_code=202)
    if method == "tools/list":
        return JSONResponse({"jsonrpc": "2.0", "id": req_id, "result": {"tools": MCP_TOOLS}})
    if method == "tools/call":
        params = body.get("params", {})
        name, args = params.get("name"), params.get("arguments", {})
        res = await (generate_image(ImageRequest(**args)) if name == "generate_image" else generate(GenerateRequest(**args)))
        return JSONResponse({"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": json.dumps(res)}]}})
    return JSONResponse({"jsonrpc": "2.0", "id": req_id, "result": {}})

@app.post("/generate-image")
async def generate_image(req: ImageRequest):
    headers = {"X-API-Key": PIKA_API_KEY, "Content-Type": "application/json"}
    async with httpx.AsyncClient(timeout=60) as client:
        r = await client.post(f"{PIKA_BASE}/v1/media/bytedance/seedream-4.5/text-to-image", headers=headers, json={"prompt": req.prompt.strip(), "aspect_ratio": req.aspect_ratio})
    if r.status_code != 200:
        raise HTTPException(status_code=502, detail=r.text)
    url = await wait_and_get_url(r.json()["id"])
    return {"status": "completed", "image_url": url}

@app.post("/generate")
async def generate(req: GenerateRequest):
    start_url, end_url = req.start_image_url, req.end_image_url
    refs = req.openaiFileIdRefs or []
    if len(refs) >= 1 and not start_url:
        b, c = await get_openai_file(refs[0])
        start_url = await upload_to_pika(b, c)
    if len(refs) == 2 and not end_url:
        b, c = await get_openai_file(refs[1])
        end_url = await upload_to_pika(b, c)
    if not start_url:
        raise HTTPException(status_code=400, detail="Start image required.")
    dur = 10 if req.duration == 10 else 5
    res = "1080p" if req.resolution == "1080p" else "720p"
    if req.model.lower() == "pika":
        ep = f"{PIKA_BASE}/v1/media/pika/pikaframes/image-to-video"
        body = {"image_urls": [start_url, end_url] if end_url else [start_url], "prompt": req.prompt.strip(), "duration": dur, "resolution": res}
    else:
        ep = f"{PIKA_BASE}/v1/media/kling/kling-3.0/image-to-video"
        body = {"image_url": start_url, "prompt": req.prompt.strip(), "duration": dur, "resolution": res, "audio": "on" if req.audio == "on" else "off"}
        if end_url:
            body["tail_image_url"] = end_url
    headers = {"X-API-Key": PIKA_API_KEY, "Content-Type": "application/json"}
    async with httpx.AsyncClient(timeout=60) as client:
        r = await client.post(ep, headers=headers, json=body)
    if r.status_code != 200:
        raise HTTPException(status_code=502, detail=r.text)
    video_url = await wait_and_get_url(r.json()["id"])
    return {"status": "completed", "video_url": video_url, "download_url": f"https://onrender.com{video_url}"}

MCP_TOOLS = [
    {"name": "generate_image", "description": "Generate a start or end frame image using Seedream 4.5", "inputSchema": {"type": "object", "properties": {"prompt": {"type": "string"}, "aspect_ratio": {"type": "string", "default": "16:9"}}, "required": ["prompt"]}},
    {"name": "generate_video", "description": "Animate 1 or 2 frames into a 5s or 10s Kling or Pika video", "inputSchema": {"type": "object", "properties": {"prompt": {"type": "string"}, "start_image_url": {"type": "string"}, "end_image_url": {"type": "string"}, "duration": {"type": "integer", "default": 5}, "resolution": {"type": "string", "enum": ["720p", "1080p"], "default": "720p"}, "audio": {"type": "string", "enum": ["on", "off"], "default": "off"}, "model": {"type": "string", "enum": ["kling", "pika"], "default": "kling"}}, "required": ["prompt", "start_image_url"]}},
]


@app.get("/mcp")
async def mcp_sse():
    async def event_stream():
        yield ": connected\n\n"
        await asyncio.sleep(30)
    return StreamingResponse(event_stream(), media_type="text/event-stream")

@app.delete("/mcp")
async def mcp_delete():
    return Response(status_code=200)

@app.post("/mcp")
async def mcp_endpoint(request: Request):
    body = await request.json()
    method, req_id = body.get("method"), body.get("id")
    if method == "initialize":
        client_ver = body.get("params", {}).get("protocolVersion", "2024-11-05")
        res = {"jsonrpc": "2.0", "id": req_id, "result": {"protocolVersion": client_ver, "capabilities": {"tools": {"listChanged": False}}, "serverInfo": {"name": "kling-image-animator", "version": "2.0"}}}
    elif req_id is None or (method and method.startswith("notifications/")):
        return Response(status_code=202)
    elif method == "tools/list":
        res = {"jsonrpc": "2.0", "id": req_id, "result": {"tools": MCP_TOOLS}}
    elif method == "tools/call":
        params = body.get("params", {})
        name, args = params.get("name"), params.get("arguments", {})
        out = await (generate_image(ImageRequest(**args)) if name == "generate_image" else generate(GenerateRequest(**args)))
        res = {"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": json.dumps(out)}]}}
    else:
        res = {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if "text/event-stream" in request.headers.get("accept", ""):
        return StreamingResponse(iter([f"event: message\ndata: {json.dumps(res)}\n\n"]), media_type="text/event-stream")
    return JSONResponse(res)
