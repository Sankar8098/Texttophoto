"""Optional private LaMa image-inpainting API for TextEdit Studio."""
import io
import os
import secrets
import threading
from pathlib import Path
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, FileResponse
from PIL import Image, ImageDraw, UnidentifiedImageError

app = FastAPI(title='TextEdit Studio AI')
origins = os.environ.get('ALLOWED_ORIGINS', '').split(',')
app.add_middleware(CORSMiddleware, allow_origins=[s.strip() for s in origins if s.strip()], allow_methods=['POST','GET'], allow_headers=['Authorization','Content-Type'])
model = None
lock = threading.Lock()
Image.MAX_IMAGE_PIXELS = 17_000_000

def get_model():
    global model
    if model is None:
        from simple_lama_inpainting import SimpleLama
        import torch
        model = SimpleLama(device=torch.device('cpu'))
    return model

@app.get('/health')
def health():
    return {'status': 'ok', 'model_loaded': model is not None, 'access_configured': bool(os.environ.get('AI_ACCESS_TOKEN'))}

@app.get('/')
def home():
    for path in (Path(__file__).parent / 'index.html', Path(__file__).parent.parent / 'index.html'):
        if path.is_file():
            return FileResponse(path)
    return {'service':'TextEdit Studio AI','health':'/health'}

@app.post('/api/inpaint')
def inpaint(image: UploadFile = File(...), x: int = Form(...), y: int = Form(...), width: int = Form(...), height: int = Form(...), authorization: str = Header(default='')):
    token = os.environ.get('AI_ACCESS_TOKEN', '')
    if not token:
        raise HTTPException(503, 'Configure AI_ACCESS_TOKEN on the server.')
    if not secrets.compare_digest(authorization.encode(), ('Bearer '+token).encode()):
        raise HTTPException(401, 'Invalid access token.')
    raw = image.file.read(20*1024*1024+1)
    if len(raw)>20*1024*1024:
        raise HTTPException(413,'Image exceeds 20 MB.')
    try:
        img = Image.open(io.BytesIO(raw)); img.load(); img=img.convert('RGB')
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        raise HTTPException(400,'Invalid image.')
    w,h=img.size
    if min(x,y)<0 or min(width,height)<1 or x+width>w or y+height>h:
        raise HTTPException(400,'Invalid selected rectangle.')
    if max(w,h)>4096:
        raise HTTPException(413,'Image exceeds 4096 pixels.')
    mask=Image.new('L',img.size,0)
    ImageDraw.Draw(mask).rectangle((x,y,x+width-1,y+height-1),fill=255)
    # Limit model processing size; preserve the original dimensions and untouched pixels.
    scale=min(1,1024/max(w,h)); size=(max(1,round(w*scale)),max(1,round(h*scale)))
    small=img.resize(size,Image.Resampling.LANCZOS) if scale<1 else img
    smask=mask.resize(size,Image.Resampling.NEAREST) if scale<1 else mask
    if not lock.acquire(blocking=False):
        raise HTTPException(429,'AI server is busy. Try again.')
    try:
        output=get_model()(small,smask).convert('RGB')
    except Exception:
        raise HTTPException(503,'LaMa model unavailable or inference failed. Check server setup.')
    finally:
        lock.release()
    if output.size!=img.size: output=output.resize(img.size,Image.Resampling.LANCZOS)
    final=Image.composite(output,img,mask)
    buf=io.BytesIO(); final.save(buf,format='PNG')
    return Response(buf.getvalue(),media_type='image/png',headers={'Cache-Control':'no-store'})
