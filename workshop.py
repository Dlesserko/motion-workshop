"""Serve the local viewer and evaluate requested hand movements."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import sys
import json
from urllib.parse import urlsplit
from pathlib import Path
import threading
import traceback
import webbrowser
import torch
from manual import Arm,move
from train import ROOT,train,compact

MIME={'.html':'text/html; charset=utf-8','.css':'text/css; charset=utf-8','.js':'text/javascript; charset=utf-8'}
ASSETS={'viewer.html','viewer.js','viewer.css','geometry.js','view3d.js','vendor/three.min.js',
        'results/recording.js','results/paths.js','report.html'}
arm=Arm()
state=dict(running=False,error='',progress=0.,message='',stage=None,run=0)
lock=threading.Lock()

def notify(progress,message,stage):
    with lock:state.update(progress=progress,message=message,stage=stage)

def job():
    try:
        train(notify)
    except Exception as exc:
        traceback.print_exc()
        with lock: state.update(running=False,error=str(exc),message='')
    else:
        with lock:state.update(running=False,progress=1.,message='Training complete.')

class Handler(BaseHTTPRequestHandler):
    def log_message(self,*a):pass
    def reply(self,code,content,kind='application/json; charset=utf-8'):
        if not isinstance(content,bytes):content=compact(content).encode()
        self.send_response(code)
        self.send_header('Content-Type',kind)
        self.send_header('Content-Length',str(len(content)))
        self.send_header('Cache-Control','no-store')
        self.end_headers()
        try:self.wfile.write(content)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError): pass
    def do_GET(self):
        path=urlsplit(self.path).path.removeprefix('/') or 'viewer.html'
        if path=='api/live':
            with lock:msg=state.copy()
            return self.reply(200,msg)
        if path not in ASSETS:return self.reply(404,dict(error='File not found.'))
        f=ROOT/path
        if not f.is_file():return self.reply(404,dict(error='Missing file '+path))
        self.reply(200,f.read_bytes(),MIME[f.suffix])
    def do_POST(self):
        try:
            if self.headers.get_content_type()!='application/json':
                return self.reply(415,dict(error='Expected a JSON request.'))
            expected='127.0.0.1:'+str(self.server.server_port)
            if self.headers.get('Host')!=expected or self.headers.get('Origin','http://'+expected)!='http://'+expected:
                return self.reply(403,dict(error='Send this request from the local Motion Workshop page.'))
            size=int(self.headers.get('Content-Length',0))
            if not 0<size<=8192:raise ValueError('Invalid request length.')
            body=json.loads(self.rfile.read(size))
            if self.path=='/api/move':
                return self.reply(200,move(arm,body['initial'],body['goal']))
            if self.path=='/api/train':
                with lock:
                    if state['running']:return self.reply(409,dict(error='Training is already in progress.'))
                    state.update(running=True,error='',progress=0.,message='Initializing CUDA…',stage=None,run=state['run']+1)
                threading.Thread(target=job,daemon=False).start()
                return self.reply(202,{'ok':True})
            self.reply(404,dict(error='Unknown command.'))
        except (ValueError,TypeError,RuntimeError,KeyError,OverflowError) as err:
            self.reply(400,dict(error=str(err)))

def serve():
    torch.set_num_threads(2)
    with ThreadingHTTPServer(('127.0.0.1',0),Handler) as server:
        url='http://127.0.0.1:'+str(server.server_port)+'/viewer.html'
        print('Motion Workshop · '+url,flush=True)
        print('Keep this window open to use the live viewer. Press Ctrl+C to exit.',flush=True)
        if '--no-browser' not in sys.argv:webbrowser.open(url)
        try:server.serve_forever()
        except KeyboardInterrupt:pass

if __name__=='__main__':serve()

