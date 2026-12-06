"""Read and write Paint.NET .pdn files (PDN3): layer names and BGRA pixels.

PDN3: 'PDN3', a u24 LE XML length, the XML header, a .NET BinaryFormatter graph
(the document and layer properties, ending 0x0b), then per layer in stack order
(bottom first): a format byte (0 = gzip), a u32 BE chunk size, and the chunks
(u32 BE number, u32 BE size, gzip of that chunk of the layer's BGRA rows).

write_pdn_like() reuses a source file's graph (names, visibility, opacity, blend
modes) and patches its sizes, so the output has the same layers at a new size.
"""
import base64, gzip, io, re, struct
from concurrent.futures import ThreadPoolExecutor
import numpy as np

CHUNK = 262144


def _split(d):
    assert d[:4] == b'PDN3', 'not a PDN3 file'
    n = d[4] | d[5] << 8 | d[6] << 16
    xml = d[7:7 + n].decode('utf-8')
    first = d.find(b'\x1f\x8b\x08', 7 + n)
    end = d.rfind(b'\x0b', 0, first) + 1  # the graph's MessageEnd
    return xml, d[7 + n:end], end


def _names(graph, count):
    skip = {'name', 'userMetadataItems', 'visible', 'isBackground', 'opacity',
            'blendMode', 'value__', 'blendOp', 'length64', 'hasParent', 'deferred',
            'width', 'height', 'stride', 'scan0', 'properties', 'surface'}
    start = graph.find(b'blendMode')
    out = []
    for m in re.finditer(rb'[\x20-\x7e]{3,}', graph[start:]):
        s = m.group().decode()
        if s in skip or 'System' in s or 'PaintDotNet' in s or 'Layer+' in s:
            continue
        if graph[start + m.start() - 1] != len(s):  # a stray length byte in front
            s = s[1:]
        out.append(s)
    return out[:count]


def read_pdn(path):
    d = open(path, 'rb').read()
    xml, graph, p = _split(d)
    w = int(re.search(r'width="(\d+)"', xml).group(1))
    h = int(re.search(r'height="(\d+)"', xml).group(1))
    count = int(re.search(r'layers="(\d+)"', xml).group(1))
    layers = []
    size = w * h * 4
    for li in range(count):
        fmt = d[p]; chunk = struct.unpack('>I', d[p + 1:p + 5])[0]; p += 5
        assert fmt == 0, f'layer {li}: format {fmt}'
        buf = bytearray(size)
        for _ in range((size + chunk - 1) // chunk):
            num, sz = struct.unpack('>II', d[p:p + 8]); p += 8
            data = gzip.decompress(d[p:p + sz]); p += sz
            buf[num * chunk:num * chunk + len(data)] = data
        layers.append(np.frombuffer(bytes(buf), np.uint8).reshape(h, w, 4))
    assert p == len(d), f'{len(d) - p} bytes left over'
    return w, h, _names(graph, count), layers


def _patch(graph, w0, h0, w1, h1):
    g = bytearray(graph)
    pair0, pair1 = struct.pack('<ii', w0, h0), struct.pack('<ii', w1, h1)
    n = 0
    for m in list(re.finditer(re.escape(pair0), graph)):
        g[m.start():m.start() + 8] = pair1; n += 1
    s0, s1 = struct.pack('<i', w0 * 4), struct.pack('<i', w1 * 4)
    for m in list(re.finditer(re.escape(s0), graph)):
        g[m.start():m.start() + 4] = s1
    l0, l1 = struct.pack('<q', w0 * h0 * 4), struct.pack('<q', w1 * h1 * 4)
    for m in list(re.finditer(re.escape(l0), graph)):
        g[m.start():m.start() + 8] = l1
    assert n >= 1, 'size fields not found'
    return bytes(g)


def write_pdn_like(src, path, w, h, layer_fn, thumb_rgb=None, threads=16):
    """layer_fn(i) -> (h, w, 4) uint8 BGRA for each of src's layers, in order."""
    d = open(src, 'rb').read()
    xml, graph, _ = _split(d)
    w0 = int(re.search(r'width="(\d+)"', xml).group(1))
    h0 = int(re.search(r'height="(\d+)"', xml).group(1))
    count = int(re.search(r'layers="(\d+)"', xml).group(1))
    graph = _patch(graph, w0, h0, w, h)
    xml = re.sub(r'width="\d+"', f'width="{w}"', xml, count=1)
    xml = re.sub(r'height="\d+"', f'height="{h}"', xml, count=1)
    if thumb_rgb is not None:
        from PIL import Image
        b = io.BytesIO(); Image.fromarray(thumb_rgb).save(b, 'PNG')
        xml = re.sub(r'png="[^"]*"', 'png="' + base64.b64encode(b.getvalue()).decode() + '"', xml)
    xb = xml.encode('utf-8')
    with open(path, 'wb') as f, ThreadPoolExecutor(threads) as pool:
        f.write(b'PDN3' + bytes([len(xb) & 255, len(xb) >> 8 & 255, len(xb) >> 16 & 255]))
        f.write(xb); f.write(graph)
        for i in range(count):
            px = np.ascontiguousarray(layer_fn(i), np.uint8)
            assert px.shape == (h, w, 4)
            mv = memoryview(px).cast('B')
            chunks = [mv[o:o + CHUNK] for o in range(0, len(mv), CHUNK)]
            f.write(b'\x00' + struct.pack('>I', CHUNK))
            for num, z in enumerate(pool.map(lambda c: gzip.compress(c, 3, mtime=0), chunks)):
                f.write(struct.pack('>II', num, len(z))); f.write(z)
            del px, mv, chunks
