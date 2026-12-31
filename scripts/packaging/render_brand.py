"""Rasterize the authored vector geometry, without external drawing tools."""
from pathlib import Path
import struct
import zlib
import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "backend" / "inference_engine" / "gui"


def png(image):
    h,w,_ = image.shape
    def chunk(name, data):
        return struct.pack(">I",len(data))+name+data+struct.pack(">I",zlib.crc32(name+data)&0xffffffff)
    return b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",struct.pack(">IIBBBBB",w,h,8,6,0,0,0))+chunk(b"IDAT",zlib.compress(b"".join(b"\0"+row.tobytes() for row in image),9))+chunk(b"IEND",b"")


def render(size):
    ss=3
    coords=(np.arange(size*ss,dtype=np.float32)+.5)*512/(size*ss)
    x,y=np.meshgrid(coords,coords)
    out=np.zeros((size*ss,size*ss,4),dtype=np.uint8)
    def rgb(value):return tuple(bytes.fromhex(value))
    def fill(mask,color):
        out[mask,:3]=rgb(color) if isinstance(color,str) else color[mask]
        out[mask,3]=255
    def rounded_rect(a,b,r):
        dx=np.maximum(abs(x-256)-(256-a-r),0)
        dy=np.maximum(abs(y-256)-(256-a-r),0)
        return dx*dx+dy*dy<=r*r
    def circle(cx,cy,r):return (x-cx)**2+(y-cy)**2<=r*r
    def segment(a,b,r):
        ax,ay=a;bx,by=b;vx=bx-ax;vy=by-ay
        t=np.clip(((x-ax)*vx+(y-ay)*vy)/(vx*vx+vy*vy),0,1)
        return (x-ax-vx*t)**2+(y-ay-vy*t)**2<=r*r
    fill(rounded_rect(16,496,96),"101d30")
    fill(rounded_rect(30,482,82)&~rounded_rect(34,478,78),"30455f")
    parts=((142,360),(142,148),(370,360),(370,148))
    mask=np.logical_or.reduce([segment(a,b,22) for a,b in zip(parts,parts[1:])])
    t=np.clip(((x-142)+(y-148))/(228+212),0,1)[...,None]
    colors=np.array(rgb("55d9ff"))+(np.array(rgb("9af3ab"))-np.array(rgb("55d9ff")))*t
    fill(mask,colors.astype(np.uint8))
    fill(segment((142,360),(87,360),7)|segment((370,148),(425,148),7),"63d7e1")
    fill(circle(87,360,13),"55d9ff");fill(circle(425,148,13),"9af3ab")
    fill(circle(142,148,9),"f2feff");fill(circle(370,360,9),"f2fff6")
    # Average premultiplied samples, then restore straight RGBA.
    f=out.astype(np.float32);f[...,:3]*=f[...,3:]/255.0
    f=f.reshape(size,ss,size,ss,4).mean(axis=(1,3))
    a=f[...,3:]
    f[...,:3]=np.divide(f[...,:3]*255,a,out=np.zeros_like(f[...,:3]),where=a>0)
    return png(np.clip(np.round(f),0,255).astype(np.uint8))


def main():
    (ROOT/"neuraflux-logo.png").write_bytes(render(512))
    sizes=(16,24,32,48,64,128,256)
    blobs=[render(n) for n in sizes]
    offset=6+16*len(sizes)
    entries=[]
    for n,blob in zip(sizes,blobs):
        entries.append(struct.pack("<BBBBHHII",n%256,n%256,0,0,1,32,len(blob),offset));offset+=len(blob)
    (ROOT/"neuraflux-logo.ico").write_bytes(struct.pack("<HHH",0,1,len(sizes))+b"".join(entries+blobs))

if __name__=="__main__":main()
