"""
Windows (no admin) MJPEG webcam capture + Get_lumas.

Setup (no admin needed):
    python -m pip install --user opencv-python      # only for the preview/AVI mode
    portable ffmpeg.exe on PATH (or pass its path)  # only for the raw mode

Usage:
    python win_mjpeg_capture.py [camera_index] [width] [height] [seconds]   # OpenCV preview -> out.avi
    python win_mjpeg_capture.py raw "Camera Name" [WxH] [seconds]           # raw JPEG -> Get_lumas

Find your camera name with:  ffmpeg -list_devices true -f dshow -i dummy
"""
import re
import subprocess
import sys
import time

# --------------------------------------------------------------------------
# Get_lumas: read luma straight from the undecoded JPEG entropy stream
# --------------------------------------------------------------------------
# Standard Annex-K Huffman tables. Many UVC webcams omit the DHT segment and
# rely on these, so we fall back to them when the frame has none.
_STD = {
    (0, 0): ([0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0], list(range(12))),
    (0, 1): ([0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0], list(range(12))),
    (1, 0): ([0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7D], [
        0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06,
        0x13, 0x51, 0x61, 0x07, 0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xA1, 0x08,
        0x23, 0x42, 0xB1, 0xC1, 0x15, 0x52, 0xD1, 0xF0, 0x24, 0x33, 0x62, 0x72,
        0x82, 0x09, 0x0A, 0x16, 0x17, 0x18, 0x19, 0x1A, 0x25, 0x26, 0x27, 0x28,
        0x29, 0x2A, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A, 0x43, 0x44, 0x45,
        0x46, 0x47, 0x48, 0x49, 0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59,
        0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6A, 0x73, 0x74, 0x75,
        0x76, 0x77, 0x78, 0x79, 0x7A, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
        0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3,
        0xA4, 0xA5, 0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6,
        0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4, 0xC5, 0xC6, 0xC7, 0xC8, 0xC9,
        0xCA, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xE1, 0xE2,
        0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF1, 0xF2, 0xF3, 0xF4,
        0xF5, 0xF6, 0xF7, 0xF8, 0xF9, 0xFA]),
    (1, 1): ([0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77], [
        0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41,
        0x51, 0x07, 0x61, 0x71, 0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91,
        0xA1, 0xB1, 0xC1, 0x09, 0x23, 0x33, 0x52, 0xF0, 0x15, 0x62, 0x72, 0xD1,
        0x0A, 0x16, 0x24, 0x34, 0xE1, 0x25, 0xF1, 0x17, 0x18, 0x19, 0x1A, 0x26,
        0x27, 0x28, 0x29, 0x2A, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A, 0x43, 0x44,
        0x45, 0x46, 0x47, 0x48, 0x49, 0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58,
        0x59, 0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6A, 0x73, 0x74,
        0x75, 0x76, 0x77, 0x78, 0x79, 0x7A, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
        0x88, 0x89, 0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A,
        0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4,
        0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4, 0xC5, 0xC6, 0xC7,
        0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA,
        0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF2, 0xF3, 0xF4,
        0xF5, 0xF6, 0xF7, 0xF8, 0xF9, 0xFA]),
}

_ENTROPY_END = re.compile(rb"\xff[^\x00\xd0-\xd7]")
_RST = re.compile(rb"\xff[\xd0-\xd7]")
_UNSUPPORTED = {0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}


def _build_huff(bits, vals):
    table, code, k = {}, 0, 0
    for length in range(1, 17):
        for _ in range(bits[length - 1]):
            table[(length, code)] = vals[k]
            k += 1
            code += 1
        code <<= 1
    return table


class _Bits:
    def __init__(self, data):
        self.d, self.pos, self.buf, self.n = data, 0, 0, 0

    def bit(self):
        if self.n == 0:
            if self.pos >= len(self.d):
                raise EOFError
            self.buf, self.pos, self.n = self.d[self.pos], self.pos + 1, 8
        self.n -= 1
        return (self.buf >> self.n) & 1

    def bits(self, k):
        v = 0
        for _ in range(k):
            v = (v << 1) | self.bit()
        return v


def _huff(br, table):
    code = 0
    for length in range(1, 17):
        code = (code << 1) | br.bit()
        s = table.get((length, code))
        if s is not None:
            return s
    raise ValueError("bad Huffman code")


def Get_lumas(jpeg, count=1):
    """
    Average luma (0-255) of the first `count` 8x8 Y blocks of an UNDECODED
    baseline JPEG, taken from each block's DC coefficient:  mean = DC*Q0/8 + 128.

    No IDCT / pixel decode is done. count=1 -> just the first block's luma
    (top-left 8x8). count=None -> every Y block, returned in block-raster
    order (pure Python, so slow on full frames: use for debugging).
    Returns a list of floats.
    """
    jpeg = bytes(jpeg)
    if jpeg[:2] != b"\xff\xd8":
        raise ValueError("not a JPEG (missing SOI)")

    q0, huff_raw, comps, order = {}, {}, {}, []
    ri, width, height, prec, scan = 0, 0, 0, 8, None
    pos = 2

    while pos + 4 <= len(jpeg):
        if jpeg[pos] != 0xFF:
            pos += 1
            continue
        marker = jpeg[pos + 1]
        if marker == 0xFF:
            pos += 1
            continue
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
            pos += 2
            continue
        if marker == 0xD9:
            break
        length = (jpeg[pos + 2] << 8) | jpeg[pos + 3]
        seg = jpeg[pos + 4:pos + 2 + length]
        pos += 2 + length

        if marker == 0xDB:                       # DQT: only DC quant (1st entry) needed
            i = 0
            while i < len(seg):
                pq, tq = seg[i] >> 4, seg[i] & 15
                i += 1
                if pq:
                    q0[tq] = (seg[i] << 8) | seg[i + 1]
                    i += 128
                else:
                    q0[tq] = seg[i]
                    i += 64
        elif marker in _UNSUPPORTED:
            raise NotImplementedError("only baseline/extended sequential Huffman JPEG is supported")
        elif marker in (0xC0, 0xC1):             # SOF
            prec = seg[0]
            height, width = (seg[1] << 8) | seg[2], (seg[3] << 8) | seg[4]
            for i in range(seg[5]):
                cid, hv, tq = seg[6 + 3 * i:9 + 3 * i]
                comps[cid] = (hv >> 4, hv & 15, tq)
                order.append(cid)
        elif marker == 0xC4:                     # DHT
            i = 0
            while i < len(seg):
                tc, th = seg[i] >> 4, seg[i] & 15
                bits = list(seg[i + 1:i + 17])
                n = sum(bits)
                huff_raw[(tc, th)] = (bits, list(seg[i + 17:i + 17 + n]))
                i += 17 + n
        elif marker == 0xDD:
            ri = (seg[0] << 8) | seg[1]
        elif marker == 0xDA:                     # SOS -> entropy data follows
            ns = seg[0]
            scan = [(seg[1 + 2 * i], seg[2 + 2 * i] >> 4, seg[2 + 2 * i] & 15) for i in range(ns)]
            break

    if scan is None or not comps:
        raise ValueError("no SOF/SOS found")

    luma_id = order[0]
    if scan[0][0] != luma_id:
        raise NotImplementedError("first scan isn't the luma component")

    tables = {}
    for key in {(0, t) for _, t, _ in scan} | {(1, t) for _, _, t in scan}:
        tables[key] = _build_huff(*huff_raw.get(key, _STD[key]))

    entropy = jpeg[pos:]
    m = _ENTROPY_END.search(entropy)
    if m:
        entropy = entropy[:m.start()]
    segs = [s.replace(b"\xff\x00", b"\xff") for s in _RST.split(entropy)]

    hmax = max(c[0] for c in comps.values())
    vmax = max(c[1] for c in comps.values())
    if len(scan) == 1:                           # non-interleaved: 1 block per MCU
        cw = -(-width * comps[luma_id][0] // hmax)
        ch = -(-height * comps[luma_id][1] // vmax)
        mcus_x, mcus_y = -(-cw // 8), -(-ch // 8)
    else:
        mcus_x, mcus_y = -(-width // (8 * hmax)), -(-height // (8 * vmax))

    qdc = q0.get(comps[luma_id][2], 1)
    found = []                                   # (block_row, block_col, dc)
    si = 0
    br = _Bits(segs[0])
    pred = {cid: 0 for cid, _, _ in scan}

    try:
        for mcu in range(mcus_x * mcus_y):
            if ri and mcu and mcu % ri == 0:     # restart interval boundary
                si += 1
                br = _Bits(segs[si])
                pred = {cid: 0 for cid in pred}
            mx, my = mcu % mcus_x, mcu // mcus_x
            for cid, td, ta in scan:
                h, v = (comps[cid][0], comps[cid][1]) if len(scan) > 1 else (1, 1)
                dc_t, ac_t = tables[(0, td)], tables[(1, ta)]
                for vv in range(v):
                    for hh in range(h):
                        t = _huff(br, dc_t)
                        if t:
                            raw = br.bits(t)
                            raw = raw if raw >= (1 << (t - 1)) else raw - (1 << t) + 1
                            pred[cid] += raw
                        if cid == luma_id:
                            found.append((my * v + vv, mx * h + hh, pred[cid]))
                            if count is not None and len(found) >= count:
                                raise StopIteration
                        k = 1                    # skip the 63 AC coefficients
                        while k < 64:
                            rs = _huff(br, ac_t)
                            r, s = rs >> 4, rs & 15
                            if s == 0:
                                if r == 15:
                                    k += 16
                                    continue
                                break
                            br.bits(s)
                            k += r + 1
    except (StopIteration, EOFError, IndexError):
        pass                                     # got enough, or truncated frame

    found.sort()
    top = (1 << prec) - 1
    return [min(top, max(0.0, dc * qdc / 8 + (1 << (prec - 1)))) for _, _, dc in found]


# --------------------------------------------------------------------------
# Raw (undecoded) JPEG frames from the camera via portable ffmpeg
# --------------------------------------------------------------------------
def raw_mjpeg_frames(camera_name, size="1280x720", fps=30, ffmpeg="ffmpeg"):
    """Yield each camera frame as untouched JPEG bytes (no re-encode)."""
    cmd = [ffmpeg, "-loglevel", "error", "-f", "dshow", "-vcodec", "mjpeg",
           "-video_size", size, "-framerate", str(fps), "-i", f"video={camera_name}",
           "-c", "copy", "-f", "mjpeg", "pipe:1"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=0)
    buf = bytearray()
    try:
        while True:
            chunk = p.stdout.read(65536)
            if not chunk:
                break
            buf += chunk
            while True:
                s = buf.find(b"\xff\xd8")
                if s < 0:
                    del buf[:-1]
                    break
                e = buf.find(b"\xff\xd9", s + 2)
                if e < 0:
                    del buf[:s]
                    break
                yield bytes(buf[s:e + 2])
                del buf[:e + 2]
    finally:
        p.kill()


def run_raw(camera_name, size="1280x720", seconds=10):
    start, n = time.time(), 0
    for frame in raw_mjpeg_frames(camera_name, size):
        luma = Get_lumas(frame)[0]
        print(f"frame {n:4d}  {len(frame):7d} bytes  first luma = {luma:6.1f}")
        n += 1
        if time.time() - start > seconds:
            break


# --------------------------------------------------------------------------
# OpenCV preview + AVI (decoded frames; original behaviour)
# --------------------------------------------------------------------------
def run_opencv(idx=0, width=1280, height=720, seconds=10):
    import cv2
    cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
    if not cap.isOpened():
        sys.exit("Couldn't open camera. Try a different index, or close apps using it.")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, 30)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fcc = int(cap.get(cv2.CAP_PROP_FOURCC))
    print(f"Got {w}x{h}, fourcc={fcc.to_bytes(4, 'little').decode(errors='replace')}")
    out = cv2.VideoWriter("out.avi", cv2.VideoWriter_fourcc(*"MJPG"), 30, (w, h))
    start, frames = time.time(), 0
    while time.time() - start < seconds:
        ok, frame = cap.read()
        if not ok:
            print("Frame grab failed")
            break
        out.write(frame)
        frames += 1
        cv2.imshow("MJPEG capture (q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    print(f"Captured {frames} frames in {time.time() - start:.1f}s -> out.avi")
    cap.release()
    out.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "raw":
        run_raw(a[1], a[2] if len(a) > 2 else "1280x720", float(a[3]) if len(a) > 3 else 10)
    else:
        run_opencv(int(a[0]) if len(a) > 0 else 0,
                   int(a[1]) if len(a) > 1 else 1280,
                   int(a[2]) if len(a) > 2 else 720,
                   float(a[3]) if len(a) > 3 else 10)