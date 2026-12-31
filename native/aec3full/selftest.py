"""Self-test of libvoxa_aec3full.so without numpy: echo of noise at 50 ms delay, ERLE must exceed 15 dB."""
import array, ctypes, math, random, sys
lib = ctypes.CDLL(sys.argv[1])
lib.vx_aec3_create.restype = ctypes.c_void_p
lib.vx_aec3_create.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.POINTER(ctypes.c_int)]
lib.vx_aec3_process.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
bad = ctypes.c_int()
h = lib.vx_aec3_create(16000, b"dne.enr_threshold=0.1;dne.snr_threshold=10;dne.trigger_threshold=6", ctypes.byref(bad))
assert h and bad.value == 0, (h, bad.value)
random.seed(0)
n = 16000 * 4
ref = [0.2 * random.gauss(0, 1) for _ in range(n)]
mic = [0.0] * 800 + [0.5 * x for x in ref[:-800]]
p_in = p_out = 0.0
out = array.array("f", [0.0] * 160)
for i in range(0, n, 160):
    m = array.array("f", mic[i:i + 160]); r = array.array("f", ref[i:i + 160])
    rc = lib.vx_aec3_process(h, m.buffer_info()[0], r.buffer_info()[0], out.buffer_info()[0])
    assert rc == 0, rc
    if i >= 32000:
        p_in += sum(x * x for x in m); p_out += sum(x * x for x in out)
erle = 10 * math.log10(p_in / max(p_out, 1e-20))
print(f"ERLE {erle:.1f} dB")
sys.exit(0 if erle > 15 else 1)
