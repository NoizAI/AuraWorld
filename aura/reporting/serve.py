"""Read-only report server with byte ranges for seeking real proxy videos."""
import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re


class ReportHandler(SimpleHTTPRequestHandler):
    def list_directory(self, path):
        self.send_error(403, "Directory listing disabled")
        return None

    def translate_path(self, path):
        target = Path(super().translate_path(path))
        root = Path(self.directory).resolve()
        # Older report directories may contain links to an entire data root.
        if target != root and (not target.parent.resolve().is_relative_to(root)
                               or (target.is_symlink() and target.is_dir())):
            return str(root / '.unpublished')
        return str(target)

    def send_head(self):
        self._remaining = None
        value = self.headers.get('Range')
        path = Path(self.translate_path(self.path))
        if not value or self.headers.get('If-Range') or not path.is_file():
            return super().send_head()
        size = path.stat().st_size
        match = re.fullmatch(r'bytes=(\d*)-(\d*)', value.strip())
        start, end = 0, size - 1
        valid = bool(match and any(match.groups()))
        if valid:
            left, right = match.groups()
            if left:
                start = int(left)
                end = min(int(right), end) if right else end
            else:
                suffix = int(right)
                valid = suffix > 0
                start = max(0, size - suffix)
        if not valid or start >= size or end < start:
            self.send_response(416)
            self.send_header('Content-Range', f'bytes */{size}')
            self.send_header('Content-Length', '0')
            self.end_headers()
            return None
        stream = path.open('rb')
        stream.seek(start)
        self._remaining = end - start + 1
        self.send_response(206)
        self.send_header('Content-Type', self.guess_type(str(path)))
        self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
        self.send_header('Content-Length', str(self._remaining))
        self.send_header('Last-Modified', self.date_time_string(path.stat().st_mtime))
        self.end_headers()
        return stream

    def end_headers(self):
        self.send_header('Accept-Ranges', 'bytes')
        super().end_headers()

    def copyfile(self, source, outputfile):
        if self._remaining is None:
            return super().copyfile(source, outputfile)
        remaining = self._remaining
        while remaining:
            chunk = source.read(min(65536, remaining))
            if not chunk:
                break
            outputfile.write(chunk)
            remaining -= len(chunk)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--bind', default='127.0.0.1')
    args = parser.parse_args()
    if not args.directory.is_dir():
        parser.error('Report directory does not exist')
    with ThreadingHTTPServer((args.bind, args.port), partial(ReportHandler, directory=str(args.directory.resolve()))) as server:
        server.serve_forever()


if __name__ == '__main__':
    main()
