"""Local, portable web interface for the frozen CD/polyphenol prediction model.

Run: python run_web.py [--port 8767] [--no-browser] [--check]
Only binds to 127.0.0.1. No model fitting and no network chemistry services.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import re
import secrets
import sys
import threading
import traceback
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlsplit
import webbrowser
import zipfile

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ.setdefault('PYTHONDONTWRITEBYTECODE', '1')
os.environ.setdefault('OMP_NUM_THREADS', '2')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
sys.dont_write_bytecode = True
MAX_UPLOAD = 2 * 1024 * 1024
DEPENDENCIES = {'rdkit': '2024.3.6', 'numpy': '2.3.5', 'pandas': '3.0.3',
                'scikit-learn': '1.9.0', 'scipy': '1.17.1', 'joblib': '1.5.3',
                'matplotlib': '3.11.1', 'threadpoolctl': '3.6.0'}
DOWNLOADS = {'predictions.csv', 'features.csv', 'fingerprints.json',
             'features.provenance.json', 'run.json', 'input.sdf', 'bundle.zip', 'molecule.svg'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def environment_check():
    problems = []
    for name, expected in DEPENDENCIES.items():
        try:
            actual = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            actual = 'missing'
        if actual != expected:
            problems.append(f'{name}: expected {expected}, found {actual}')
    if problems:
        raise RuntimeError('Web environment mismatch. Run install_web.bat or install requirements-web.txt:\n' + '\n'.join(problems))
    from src.workflow import check_model
    check_model()
    from webapp.features import prepare_sdf
    return prepare_sdf


class WebServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, output_dir, prepare_fn):
        super().__init__(address, Handler)
        self.output_dir = output_dir
        self.prepare_fn = prepare_fn
        self.token = secrets.token_urlsafe(32)
        self.jobs = {}
        self.compute_lock = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    server: WebServer

    def log_message(self, *args):
        # Do not expose user filenames, SDF content, or session tokens in stdout.
        pass

    def send_bytes(self, payload, mime='application/json; charset=utf-8', status=200, filename=None):
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(payload)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Referrer-Policy', 'no-referrer')
        self.send_header('Content-Security-Policy', "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
        if filename:
            self.send_header('Content-Disposition', f'attachment; filename="{filename}"')
        self.end_headers()
        self.wfile.write(payload)

    def json(self, obj, status=200):
        self.send_bytes(json.dumps(obj, ensure_ascii=False, allow_nan=False).encode('utf-8'), status=status)

    def guard(self, write=False):
        port = self.server.server_port
        allowed = {f'127.0.0.1:{port}', f'localhost:{port}'}
        if self.headers.get('Host', '') not in allowed:
            self.json({'error': '仅允许通过本机 localhost 或 127.0.0.1 访问。'}, 403)
            return False
        origin = self.headers.get('Origin')
        if (origin and origin not in {f'http://{x}' for x in allowed}) or self.headers.get('Sec-Fetch-Site') == 'cross-site':
            self.json({'error': '请求来源不匹配，请从本机页面重试。'}, 403)
            return False
        if write and not secrets.compare_digest(self.headers.get('X-Session-Token', ''), self.server.token):
            self.json({'error': '页面会话已失效，请刷新后重试。'}, 403)
            return False
        return True

    def do_GET(self):
        if not self.guard():
            return
        path = urlsplit(self.path).path
        static = {'/': ('index.html', 'text/html; charset=utf-8'),
                  '/app.js': ('app.js', 'text/javascript; charset=utf-8'),
                  '/style.css': ('style.css', 'text/css; charset=utf-8')}
        if path in static:
            name, mime = static[path]
            self.send_bytes((ROOT / 'webapp' / name).read_bytes(), mime)
        elif path == '/api/info':
            manifest = json.loads((ROOT / 'models/model_manifest.json').read_text(encoding='utf-8'))
            self.json({'token': self.server.token, 'ready': True, 'model_version': manifest['model_version'],
                       'family': manifest['family'], 'alpha': manifest['alpha'], 'max_bytes': MAX_UPLOAD,
                       'rdkit_version': importlib.metadata.version('rdkit')})
        elif path == '/example.sdf':
            self.send_bytes((ROOT / 'webapp/examples/morin.sdf').read_bytes(), 'chemical/x-mdl-sdfile', filename='morin.sdf')
        elif path.startswith('/api/download/'):
            parts = path.split('/')
            if len(parts) != 5 or not re.fullmatch(r'[a-f0-9]{32}', parts[3]) or parts[4] not in DOWNLOADS:
                self.json({'error': '找不到该文件。'}, 404)
                return
            job = self.server.jobs.get(parts[3])
            if not job:
                self.json({'error': '会话已结束，请重新上传文件。'}, 404)
                return
            file = job['directory'] / parts[4]
            if not file.is_file():
                self.json({'error': '文件尚未生成，请先完成对应步骤。'}, 404)
                return
            mime = 'image/svg+xml' if file.suffix == '.svg' else 'text/csv; charset=utf-8' if file.suffix == '.csv' else 'application/octet-stream'
            self.send_bytes(file.read_bytes(), mime, filename=None if file.suffix == '.svg' else file.name)
        else:
            self.json({'error': '页面不存在。'}, 404)

    def do_POST(self):
        if not self.guard(write=True):
            return
        if not self.server.compute_lock.acquire(blocking=False):
            self.json({'error': '当前有计算正在进行，请稍后重试。'}, 409)
            return
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if length <= 0 or length > MAX_UPLOAD:
                # Drain modestly oversized uploads before responding. Otherwise
                # Windows can reset the connection while the client is writing,
                # hiding the useful 413 response behind a network error.
                if MAX_UPLOAD < length <= MAX_UPLOAD + 65536:
                    self.connection.settimeout(5)
                    self.rfile.read(length)
                self.json({'error': '请上传非空 SDF 文件，大小不超过 2 MB。'}, 413)
                return
            self.connection.settimeout(30)
            body = self.rfile.read(length)
            if len(body) != length:
                raise ValueError('文件传输不完整，请重新上传。')
            url = urlsplit(self.path)
            if url.path == '/api/prepare':
                name = parse_qs(url.query).get('filename', ['molecule.sdf'])[0]
                if not name.lower().endswith('.sdf') or len(name) > 255:
                    raise ValueError('请选择扩展名为 .sdf 的文件。')
                name = name.replace('\\', '/').split('/')[-1]
                if any(ord(c) < 32 for c in name):
                    raise ValueError('文件名含控制字符，请重命名后上传。')
                job_id = secrets.token_hex(16)
                directory = self.server.output_dir / job_id
                directory.mkdir(parents=True)
                meta = self.server.prepare_fn(body, name, directory, ROOT)
                (directory / 'input.sdf').write_bytes(body)
                self.server.jobs[job_id] = {'directory': directory, 'meta': meta, 'predicted': False}
                self.json({'job_id': job_id, **meta})
            elif url.path == '/api/predict':
                data = json.loads(body)
                if not isinstance(data, dict):
                    raise ValueError('请求格式错误，请从网页重新生成特征。')
                job_id = data.get('job_id', '')
                if not isinstance(job_id, str) or not re.fullmatch(r'[a-f0-9]{32}', job_id):
                    raise ValueError('请先上传 SDF 并生成特征。')
                job = self.server.jobs.get(job_id)
                if not job:
                    raise ValueError('未找到本次输入，请重新生成特征。')
                directory = job['directory']
                if not job['predicted']:
                    from src.workflow import predict
                    from threadpoolctl import threadpool_limits
                    with threadpool_limits(limits=2):
                        predict(directory / 'features.csv', directory / 'fingerprints.json', directory / 'model_output.csv')
                    # Present a concise candidate table. Preserve the complete
                    # original-function output separately for local auditing.
                    with (directory / 'model_output.csv').open(encoding='utf-8-sig', newline='') as stream:
                        model_rows = list(csv.DictReader(stream))
                    columns = ['candidate_id', 'guest_id', 'composition', 'parent_smiles', 'predicted_value',
                               'key_prediction_metric', 'model_version', 'run_version', 'rank_by_predicted_score']
                    with (directory / 'predictions.csv').open('w', encoding='utf-8-sig', newline='') as stream:
                        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction='ignore')
                        writer.writeheader()
                        writer.writerows(model_rows)
                    manifest = json.loads((ROOT / 'models/model_manifest.json').read_text(encoding='utf-8'))
                    record = {'model_version': manifest['model_version'], 'model_sha256': manifest['model_sha256'],
                              'created_utc': datetime.now(timezone.utc).isoformat(), 'entrypoint': 'src.workflow.predict',
                              'original_model_output_sha256': sha(directory / 'model_output.csv'),
                              'dependencies': {n: importlib.metadata.version(n) for n in DEPENDENCIES},
                              'input_and_output_hashes': {n: sha(directory / n) for n in ['input.sdf', 'features.csv', 'fingerprints.json', 'features.provenance.json', 'predictions.csv']},
                              'scope': 'Predicted Vina scores for original alpha/beta/gamma CD. No fitting, docking or MD performed.'}
                    write_json(directory / 'run.json', record)
                    with zipfile.ZipFile(directory / 'bundle.zip', 'w', compression=zipfile.ZIP_DEFLATED) as archive:
                        for name in ['input.sdf', 'features.csv', 'fingerprints.json', 'features.provenance.json', 'predictions.csv', 'run.json', 'molecule.svg']:
                            file = directory / name
                            if file.exists():
                                archive.write(file, name)
                    job['predicted'] = True
                with (directory / 'predictions.csv').open(encoding='utf-8-sig', newline='') as stream:
                    rows = list(csv.DictReader(stream))
                self.json({'job_id': job_id, 'predictions': rows})
            else:
                self.json({'error': '操作不存在。'}, 404)
        except (ValueError, UnicodeError) as exc:
            self.json({'error': str(exc)}, 400)
        except Exception:
            # Keep detailed errors in the local terminal, never return personal paths to the page.
            traceback.print_exc()
            self.json({'error': '本次计算未完成。请检查启动窗口中的错误；确认模型文件完整、环境版本正确后重试。'}, 500)
        finally:
            self.server.compute_lock.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8767)
    parser.add_argument('--no-browser', action='store_true')
    parser.add_argument('--check', action='store_true', help='Check dependencies and frozen model integrity, then exit')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'web_outputs')
    args = parser.parse_args()
    try:
        prepare_fn = environment_check()
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if args.check:
        print('PASS: web dependencies and frozen model/data/code hashes')
        return 0
    if not 1024 <= args.port <= 65535:
        parser.error('port must be between 1024 and 65535')
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    try:
        server = WebServer(('127.0.0.1', args.port), output, prepare_fn)
    except OSError:
        print(f'Port {args.port} is already in use. Choose another with --port 8768.', file=sys.stderr)
        return 1
    url = f'http://127.0.0.1:{server.server_port}'
    print(f'CD/polyphenol predictor: {url}\nKeep this window open. Ctrl+C stops the server.', flush=True)
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
