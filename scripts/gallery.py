"""Просмотр снимков G1 через локальный SSH-туннель."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1] / "logs"
PAGE = """<!doctype html><meta charset=utf-8><title>G1 · Снимки</title>
<style>
body{background:#10161e;color:#edf6ff;font:16px system-ui;margin:3vw}
select,button{background:#243343;color:white;padding:10px;border:0;border-radius:7px;margin:4px}
main{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,420px),1fr));gap:20px}
img{width:100%;cursor:zoom-in;border-radius:8px}figure{margin:0}
h2{color:#72dbcc;font-size:18px;margin-top:32px}figcaption{padding:6px;color:#abbdcb}
dialog{background:#10161e;border:0;color:white;max-width:95vw}
dialog img{max-height:83vh;object-fit:contain;cursor:zoom-out}dialog::backdrop{background:#000e}
</style>
<h1>G1 · Снимки</h1><select id="runs"></select><button id="refresh">Обновить</button>
<div id="grid"></div>
<dialog id="zoom"><button id="prev">←</button><button id="next">→</button>
<button id="closeView">Закрыть</button> <span id="nameView"></span><br><img id="big"></dialog>
<script>
const el=id=>document.getElementById(id), runs=el('runs'), grid=el('grid'), zoom=el('zoom');
let files=[],index=0,previous='';
function show(i){
 index=(i+files.length)%files.length;
 el('big').src=files[index].src;
 el('nameView').textContent=(index+1)+' / '+files.length+'   '+files[index].alt;
 if(!zoom.open)zoom.showModal();
}
el('prev').onclick=()=>show(index-1);
el('next').onclick=()=>show(index+1);
el('closeView').onclick=el('big').onclick=()=>zoom.close();
document.onkeydown=e=>{
 if(zoom.open && ['ArrowLeft','ArrowRight'].includes(e.key))show(index+(e.key==='ArrowRight'?1:-1));
};
async function load(){
 if(zoom.open)return;
 const data=await (await fetch('/list')).json(), active=runs.value;
 const names=Object.keys(data);
 if(!names.length){grid.textContent='Пока нет снимков';return}
 runs.replaceChildren(...names.map(n=>new Option(n,n)));
 if(names.includes(active))runs.value=active;
 const paths=data[runs.value], key=JSON.stringify(paths);
 if(key===previous)return;
 previous=key;grid.replaceChildren();files=[];
 for(const [title,match] of [
 ['Плоскости и ориентация',p=>p.includes('/inspection/')&&!p.includes('/segmentation/')],
 ['Маски YOLO',p=>p.includes('/segmentation/')],
 ['Кадры сеанса',p=>!p.includes('/inspection/')&&!p.includes('/segmentation/')]]){
  const group=paths.filter(match);if(!group.length)continue;
  const heading=document.createElement('h2'), row=document.createElement('main');
  heading.textContent=title+' · '+group.length;grid.append(heading,row);
  for(const path of group){
   const fig=document.createElement('figure'), cap=document.createElement('figcaption');
   const image=new Image(), i=files.length;
   image.loading='lazy';image.src='/image/'+path;image.alt=path.split('/').pop();
   image.onclick=()=>show(i);files.push(image);cap.textContent=image.alt;
   fig.append(image,cap);row.append(fig);
  }
 }
}
runs.onchange=el('refresh').onclick=load;load();setInterval(load,5000);
</script>"""


class Gallery(BaseHTTPRequestHandler):
    def do_GET(self):
        """
        Вход: self (Gallery) — запрос страницы, списка или снимка.
        Выход: None — ответ HTTP.
        Описание функции: разрешает чтение только JPEG внутри записей G1.
        """
        path = unquote(urlsplit(self.path).path)
        if path == "/":
            data, mime = PAGE.encode(), "text/html; charset=utf-8"
        elif path == "/list":
            runs = {}
            for run in sorted(ROOT.glob("robot-*"), reverse=True):
                if run.is_symlink():
                    continue
                photos = sorted((str(p.relative_to(ROOT)) for p in run.rglob("*.jpg")
                                 if not p.is_symlink()), reverse=True)
                if photos:
                    runs[run.name] = photos
            data, mime = json.dumps(runs).encode(), "application/json"
        elif path.startswith("/image/robot-"):
            file = (ROOT / path[7:]).resolve()
            if (not file.is_relative_to(ROOT) or file.suffix != ".jpg"
                    or not file.is_file() or not file.relative_to(ROOT).parts[0].startswith("robot-")):
                return self.send_error(404)
            data, mime = file.read_bytes(), "image/jpeg"
        else:
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", 8766), Gallery).serve_forever()
