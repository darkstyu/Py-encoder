import ast
import hashlib
import marshal
import os
import random
import sys
import textwrap
import py_compile
from typing import Dict, List, Optional, Set
import tempfile
import uuid
import subprocess

PY_VERSION = sys.version_info[:2]


def _xor_bytes(a: bytes, b: bytes) -> bytes:
    return bytes(x ^ y for x, y in zip(a, b))


def _chunk_text(s: str, parts: int):
    if parts <= 1:
        return [s]
    n = len(s)
    step = (n + parts - 1) // parts
    out = [s[i:i+step] for i in range(0, n, step)]
    while len(out) < parts:
        out.append('')
    return out


# ======================================================
# Custom Base91 codec (no stdlib base91)
# ======================================================
_B91_ALPHABET = "".join(chr(i) for i in range(33, 127) if chr(i) not in {'"', "'", '\\'})
_B91_ENC = list(_B91_ALPHABET)
_B91_DEC = {c: i for i, c in enumerate(_B91_ENC)}


def b91encode(data: bytes) -> str:
    b = 0
    n = 0
    out = []
    for byte in data:
        b |= byte << n
        n += 8
        if n > 13:
            v = b & 8191
            if v > 88:
                b >>= 13
                n -= 13
            else:
                v = b & 16383
                b >>= 14
                n -= 14
            out.append(_B91_ENC[v % 91])
            out.append(_B91_ENC[v // 91])
    if n:
        out.append(_B91_ENC[b % 91])
        if n > 7 or b > 90:
            out.append(_B91_ENC[b // 91])
    return "".join(out)


def b91decode(s: str) -> bytes:
    v = -1
    b = 0
    n = 0
    out = bytearray()
    for ch in s:
        if ch not in _B91_DEC:
            continue
        c = _B91_DEC[ch]
        if v < 0:
            v = c
        else:
            v += c * 91
            b |= v << n
            if (v & 8191) > 88:
                n += 13
            else:
                n += 14
            while n >= 8:
                out.append(b & 255)
                b >>= 8
                n -= 8
            v = -1
    if v >= 0:
        out.append((b | (v << n)) & 255)
    return bytes(out)


class VariableCollector(ast.NodeVisitor):
    def __init__(self):
        self.assigned: Set[str] = set()
        self.globals: Set[str] = set()
        self.nonlocals: Set[str] = set()
        self.args: Set[str] = set()

    def visit_Global(self, node: ast.Global):
        self.globals.update(node.names)

    def visit_Nonlocal(self, node: ast.Nonlocal):
        self.nonlocals.update(node.names)

    def visit_FunctionDef(self, node: ast.FunctionDef):
        self.assigned.add(node.name)
        self._collect_args(node.args)
        self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef):
        self.assigned.add(node.name)
        self._collect_args(node.args)
        self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef):
        self.assigned.add(node.name)
        self.generic_visit(node)

    def _collect_args(self, args: ast.arguments):
        for a in getattr(args, 'posonlyargs', []):
            self.args.add(a.arg); self.assigned.add(a.arg)
        for a in args.args:
            self.args.add(a.arg); self.assigned.add(a.arg)
        for a in args.kwonlyargs:
            self.args.add(a.arg); self.assigned.add(a.arg)
        if args.vararg is not None:
            self.args.add(args.vararg.arg); self.assigned.add(args.vararg.arg)
        if args.kwarg is not None:
            self.args.add(args.kwarg.arg); self.assigned.add(args.kwarg.arg)

    def visit_Name(self, node: ast.Name):
        if isinstance(node.ctx, ast.Store):
            self.assigned.add(node.id)


class VariableRenamer(ast.NodeTransformer):
    def __init__(self, assigned: Set[str], args: Set[str], globals_: Set[str], nonlocals: Set[str]):
        self.rename = set(assigned) - set(args) - set(globals_) - set(nonlocals)
        self.map: Dict[str, str] = {}

    def _new(self, name: str) -> str:
        return 'v_' + hashlib.shake_128(name.encode()).hexdigest(8)

    def _maybe(self, name: str) -> str:
        if name in self.rename:
            self.map.setdefault(name, self._new(name))
            return self.map[name]
        return name

    def visit_FunctionDef(self, node: ast.FunctionDef):
        node.name = self._maybe(node.name)
        self.generic_visit(node)
        return node

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef):
        node.name = self._maybe(node.name)
        self.generic_visit(node)
        return node

    def visit_ClassDef(self, node: ast.ClassDef):
        node.name = self._maybe(node.name)
        self.generic_visit(node)
        return node

    def visit_arg(self, node: ast.arg):
        node.arg = self._maybe(node.arg)
        return node

    def visit_Name(self, node: ast.Name):
        if node.id in self.rename:
            self.map.setdefault(node.id, self._new(node.id))
            node.id = self.map[node.id]
        return node


class ControlFlowFlattener(ast.NodeTransformer):
    BLOCKED = (
        ast.Return, ast.Yield, ast.YieldFrom, ast.Try, ast.With,
        ast.Break, ast.Continue, ast.AsyncFunctionDef, ast.Global,
        ast.Nonlocal, ast.Lambda,
    )

    def visit_FunctionDef(self, node: ast.FunctionDef):
        self.generic_visit(node)
        if any(isinstance(n, self.BLOCKED) for n in ast.walk(node)):
            return node
        if any(isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)) for n in node.body):
            return node
        original = list(node.body)
        if not original:
            return node
        state = f'_st_{random.randint(1000,9999)}'
        body = [ast.Assign(targets=[ast.Name(id=state, ctx=ast.Store())], value=ast.Constant(0))]
        while_body = []
        for i, stmt in enumerate(original):
            while_body.append(ast.If(
                test=ast.Compare(left=ast.Name(id=state, ctx=ast.Load()), ops=[ast.Eq()], comparators=[ast.Constant(i)]),
                body=[stmt, ast.AugAssign(target=ast.Name(id=state, ctx=ast.Store()), op=ast.Add(), value=ast.Constant(1))],
                orelse=[]))
        body.append(ast.While(
            test=ast.Compare(left=ast.Name(id=state, ctx=ast.Load()), ops=[ast.Lt()], comparators=[ast.Constant(len(original))]),
            body=while_body,
            orelse=[]))
        body.append(ast.Return(value=ast.Constant(None)))
        node.body = body
        return node


SM4_SBOX = [
    0xd6,0x90,0xe9,0xfe,0xcc,0xe1,0x3d,0xb7,0x16,0xb6,0x14,0xc2,0x28,0xfb,0x2c,0x05,
    0x2b,0x67,0x9a,0x76,0x2a,0xbe,0x04,0xc3,0xaa,0x44,0x13,0x26,0x49,0x86,0x06,0x99,
    0x9c,0x42,0x50,0xf4,0x91,0xef,0x98,0x7a,0x33,0x54,0x0b,0x43,0xed,0xcf,0xac,0x62,
    0xe4,0xb3,0x1c,0xa9,0xc9,0x08,0xe8,0x95,0x80,0xdf,0x94,0xfa,0x75,0x8f,0x3f,0xa6,
    0x47,0x07,0xa7,0xfc,0xf3,0x73,0x17,0xba,0x83,0x59,0x3c,0x19,0xe6,0x85,0x4f,0xa8,
    0x68,0x6b,0x81,0xb2,0x71,0x64,0xda,0x8b,0xf8,0xeb,0x0f,0x4b,0x70,0x56,0x9d,0x35,
    0x1e,0x24,0x0e,0x5e,0x63,0x58,0xd1,0xa2,0x25,0x22,0x7c,0x3b,0x01,0x21,0x78,0x87,
    0xd4,0x00,0x46,0x57,0x9f,0xd3,0x27,0x52,0x4c,0x36,0x02,0xe7,0xa0,0xc4,0xc8,0x9e,
    0xea,0xbf,0x8a,0xd2,0x40,0xc7,0x38,0xb5,0xa3,0xf7,0xf2,0xce,0xf9,0x61,0x15,0xa1,
    0xe0,0xae,0x5d,0xa4,0x9b,0x34,0x1a,0x55,0xad,0x93,0x32,0x30,0xf5,0x8c,0xb1,0xe3,
    0x1d,0xf6,0xe2,0x2e,0x82,0x66,0xca,0x60,0xc0,0x29,0x23,0xab,0x0d,0x53,0x4e,0x6f,
    0xd5,0xdb,0x37,0x45,0xde,0xfd,0x8e,0x2f,0x03,0xff,0x6a,0x72,0x6d,0x6c,0x5b,0x51,
    0x8d,0x1b,0xaf,0x92,0xbb,0xdd,0xbc,0x7f,0x11,0xd9,0x5c,0x41,0x1f,0x10,0x5a,0xd8,
    0x0a,0xc1,0x31,0x88,0xa5,0xcd,0x7b,0xbd,0x2d,0x74,0xd0,0x12,0xb8,0xe5,0xb4,0xb0,
    0x89,0x69,0x97,0x4a,0x0c,0x96,0x77,0x7e,0x65,0xb9,0xf1,0x09,0xc5,0x6e,0xc6,0x84,
    0x18,0xf0,0x7d,0xec,0x3a,0xdc,0x4d,0x20,0x79,0xee,0x5f,0x3e,0xd7,0xcb,0x39,0x48
]
SM4_FK = [0xa3b1bac6, 0x56aa3350, 0x677d9197, 0xb27022dc]
SM4_CK = [
    0x00070e15,0x1c232a31,0x383f464d,0x545b6269,0x70777e85,0x8c939aa1,0xa8afb6bd,0xc4cbd2d9,
    0xe0e7eef5,0xfc030a11,0x181f262d,0x343b4249,0x50575e65,0x6c737a81,0x888f969d,0xa4abb2b9,
    0xc0c7ced5,0xdce3eaf1,0xf8ff060d,0x141b2229,0x30373e45,0x4c535a61,0x686f767d,0x848b9299,
    0xa0a7aeb5,0xbcc3cad1,0xd8dfe6ed,0xf4fb0209,0x10171e25,0x2c333a41,0x484f565d,0x646b7279
]


def _sm4_sbox(b: int) -> int: return SM4_SBOX[b]

def _sm4_lshift(x: int, n: int) -> int: return ((x << n) & 0xFFFFFFFF) | ((x >> (32 - n)) & 0xFFFFFFFF)

def _sm4_rotate_left(x: int, n: int) -> int: return _sm4_lshift(x, n)

def _sm4_t(x: int) -> int:
    b = [_sm4_sbox((x >> 24) & 0xFF), _sm4_sbox((x >> 16) & 0xFF), _sm4_sbox((x >> 8) & 0xFF), _sm4_sbox(x & 0xFF)]
    y = (b[0] << 24) | (b[1] << 16) | (b[2] << 8) | b[3]
    return y ^ _sm4_rotate_left(y, 2) ^ _sm4_rotate_left(y, 10) ^ _sm4_rotate_left(y, 18) ^ _sm4_rotate_left(y, 24)

def _sm4_t_prime(x: int) -> int:
    b = [_sm4_sbox((x >> 24) & 0xFF), _sm4_sbox((x >> 16) & 0xFF), _sm4_sbox((x >> 8) & 0xFF), _sm4_sbox(x & 0xFF)]
    y = (b[0] << 24) | (b[1] << 16) | (b[2] << 8) | b[3]
    return y ^ _sm4_rotate_left(y, 13) ^ _sm4_rotate_left(y, 23)

def _sm4_key_schedule(key: bytes) -> List[int]:
    if len(key) != 16: raise ValueError('SM4 key must be 16 bytes')
    MK = [(key[0]<<24)|(key[1]<<16)|(key[2]<<8)|key[3], (key[4]<<24)|(key[5]<<16)|(key[6]<<8)|key[7], (key[8]<<24)|(key[9]<<16)|(key[10]<<8)|key[11], (key[12]<<24)|(key[13]<<16)|(key[14]<<8)|key[15]]
    K = [MK[i] ^ SM4_FK[i] for i in range(4)]
    rk = []
    for i in range(32):
        K.append(_sm4_t_prime(K[-3] ^ K[-2] ^ K[-1] ^ SM4_CK[i]))
        rk.append(K[-1])
    return rk

def _sm4_encrypt_block(block: bytes, rk: List[int]) -> bytes:
    if len(block) != 16: raise ValueError('SM4 block must be 16 bytes')
    X = [(block[0]<<24)|(block[1]<<16)|(block[2]<<8)|block[3], (block[4]<<24)|(block[5]<<16)|(block[6]<<8)|block[7], (block[8]<<24)|(block[9]<<16)|(block[10]<<8)|block[11], (block[12]<<24)|(block[13]<<16)|(block[14]<<8)|block[15]]
    for i in range(32):
        X.append(X[-4] ^ _sm4_t(X[-3] ^ X[-2] ^ X[-1] ^ rk[i]))
    out = [X[35], X[34], X[33], X[32]]
    res = bytearray()
    for x in out: res.extend(((x >> 24) & 0xFF, (x >> 16) & 0xFF, (x >> 8) & 0xFF, x & 0xFF))
    return bytes(res)

def sm4_encrypt_ecb(key: bytes, plain: bytes) -> bytes:
    rk = _sm4_key_schedule(key)
    if len(plain) % 16 != 0: raise ValueError('ECB input must be a multiple of 16 bytes')
    res = bytearray()
    for i in range(0, len(plain), 16): res.extend(_sm4_encrypt_block(plain[i:i+16], rk))
    return bytes(res)

def sm4_decrypt_ecb(key: bytes, cipher: bytes) -> bytes:
    rk = _sm4_key_schedule(key)[::-1]
    if len(cipher) % 16 != 0: raise ValueError('ECB input must be a multiple of 16 bytes')
    res = bytearray()
    for i in range(0, len(cipher), 16): res.extend(_sm4_encrypt_block(cipher[i:i+16], rk))
    return bytes(res)

def sm4_encrypt_cbc(key: bytes, iv: bytes, plain: bytes) -> bytes:
    if len(iv) != 16: raise ValueError('SM4 IV must be 16 bytes')
    pad = 16 - (len(plain) % 16)
    plain += bytes([pad]) * pad
    prev = iv
    cipher = bytearray()
    for i in range(0, len(plain), 16):
        block = _xor_bytes(plain[i:i+16], prev)
        enc = sm4_encrypt_ecb(key, block)
        cipher.extend(enc)
        prev = enc
    return bytes(cipher)

def sm4_decrypt_cbc(key: bytes, iv: bytes, cipher: bytes) -> bytes:
    if len(iv) != 16: raise ValueError('SM4 IV must be 16 bytes')
    if len(cipher) % 16 != 0: raise ValueError('CBC input must be a multiple of 16 bytes')
    prev = iv
    plain = bytearray()
    for i in range(0, len(cipher), 16):
        enc = cipher[i:i+16]
        dec = sm4_decrypt_ecb(key, enc)
        plain.extend(_xor_bytes(dec, prev))
        prev = enc
    if not plain: return b''
    pad = plain[-1]
    if pad < 1 or pad > 16 or plain[-pad:] != bytes([pad]) * pad: raise ValueError('Invalid padding')
    return bytes(plain[:-pad])


class _HuffmanNode:
    __slots__ = ('freq', 'byte', 'left', 'right')
    def __init__(self, freq, byte=None, left=None, right=None):
        self.freq = freq; self.byte = byte; self.left = left; self.right = right

def _huffman_build_tree(freqs):
    import heapq
    heap = []
    tie = 0
    for b, f in enumerate(freqs):
        if f > 0:
            heapq.heappush(heap, (f, tie, _HuffmanNode(f, b)))
            tie += 1
    if not heap: return None
    while len(heap) > 1:
        f1, _, n1 = heapq.heappop(heap); f2, _, n2 = heapq.heappop(heap)
        merged = _HuffmanNode(f1 + f2, left=n1, right=n2)
        heapq.heappush(heap, (merged.freq, tie, merged)); tie += 1
    return heap[0][2]

def _huffman_generate_codes(node, prefix=0, length=0):
    codes = {}
    if node.byte is not None:
        codes[node.byte] = (prefix, length if length > 0 else 1)
    else:
        if node.left: codes.update(_huffman_generate_codes(node.left, prefix << 1, length + 1))
        if node.right: codes.update(_huffman_generate_codes(node.right, (prefix << 1) | 1, length + 1))
    return codes

def _huffman_serialize_tree(node):
    if node.byte is not None: return b'\x01' + bytes([node.byte])
    return b'\x00' + _huffman_serialize_tree(node.left) + _huffman_serialize_tree(node.right)

def _huffman_deserialize_tree(data, pos=0):
    if pos >= len(data): raise ValueError('Invalid Huffman tree')
    if data[pos] == 1:
        if pos + 1 >= len(data): raise ValueError('Invalid Huffman tree')
        return _HuffmanNode(0, data[pos + 1]), pos + 2
    left, pos = _huffman_deserialize_tree(data, pos + 1)
    right, pos = _huffman_deserialize_tree(data, pos)
    return _HuffmanNode(0, left=left, right=right), pos

def huffman_compress_bytes(data: bytes) -> bytes:
    freqs = [0] * 256
    for b in data: freqs[b] += 1
    root = _huffman_build_tree(freqs)
    if root is None:
        return (0).to_bytes(2, 'big') + (0).to_bytes(4, 'big')
    codes = _huffman_generate_codes(root)
    tree_bytes = _huffman_serialize_tree(root)
    bit_buffer = 0
    bit_count = 0
    compressed = bytearray()
    for b in data:
        code, length = codes[b]
        for i in range(length - 1, -1, -1):
            bit = (code >> i) & 1
            bit_buffer = (bit_buffer << 1) | bit
            bit_count += 1
            if bit_count == 8:
                compressed.append(bit_buffer)
                bit_buffer = 0
                bit_count = 0
    if bit_count > 0:
        compressed.append(bit_buffer << (8 - bit_count))
    return len(tree_bytes).to_bytes(2, 'big') + len(data).to_bytes(4, 'big') + tree_bytes + bytes(compressed)

def huffman_decompress_bytes(compressed: bytes) -> bytes:
    if len(compressed) < 6: raise ValueError('Invalid data')
    tree_len = int.from_bytes(compressed[:2], 'big')
    original_len = int.from_bytes(compressed[2:6], 'big')
    if tree_len == 0 and original_len == 0: return b''
    if len(compressed) < 6 + tree_len: raise ValueError('Invalid data')
    tree_bytes = compressed[6:6 + tree_len]
    data_bytes = compressed[6 + tree_len:]
    root, _ = _huffman_deserialize_tree(tree_bytes, 0)
    if original_len == 0: return b''
    if root.byte is not None: return bytes([root.byte]) * original_len
    result = bytearray(); node = root
    for byte in data_bytes:
        for bit_index in range(7, -1, -1):
            node = node.right if ((byte >> bit_index) & 1) else node.left
            if node is None: raise ValueError('Invalid Huffman stream')
            if node.byte is not None:
                result.append(node.byte)
                if len(result) == original_len: return bytes(result)
                node = root
    if len(result) != original_len: raise ValueError('Truncated Huffman stream')
    return bytes(result)


class StringEncryptor(ast.NodeTransformer):
    def __init__(self, key: bytes):
        self.key = key
        self.in_fstring = False

    def visit_JoinedStr(self, node: ast.JoinedStr):
        old = self.in_fstring
        self.in_fstring = True
        self.generic_visit(node)
        self.in_fstring = old
        return node

    def _encrypt(self, data: bytes) -> bytes:
        iv = os.urandom(16)
        return iv + sm4_encrypt_cbc(self.key, iv, data)

    def visit_Constant(self, node: ast.Constant):
        if self.in_fstring:
            return node
        if isinstance(node.value, str):
            enc = self._encrypt(node.value.encode('utf-8'))
            return ast.Call(func=ast.Name(id='_decrypt_str', ctx=ast.Load()), args=[ast.Constant(enc)], keywords=[])
        if isinstance(node.value, (bytes, bytearray)):
            enc = self._encrypt(bytes(node.value))
            return ast.Call(func=ast.Name(id='_decrypt_bytes', ctx=ast.Load()), args=[ast.Constant(enc)], keywords=[])
        return node


class UltimateObfuscator:
    def __init__(self, filename: str):
        self.filename = filename     
        with open(filename, 'r', encoding='utf-8') as f:
            self.code = f.read()
        self.key = os.urandom(16)
        self.iv = os.urandom(16)

    def _split(self, data: bytes, parts: int) -> List[bytes]:
        if parts < 2:
            return [data]
        out = [os.urandom(len(data)) for _ in range(parts - 1)]
        last = bytearray(data)
        for p in out:
            last = bytearray(a ^ b for a, b in zip(last, p))
        out.append(bytes(last))
        return out

    def transform(self) -> bytes:
        tree = ast.parse(self.code)
        vc = VariableCollector(); vc.visit(tree)
        for transformer in (ControlFlowFlattener(), VariableRenamer(vc.assigned, vc.args, vc.globals, vc.nonlocals), StringEncryptor(self.key)):
            tree = transformer.visit(tree)
            ast.fix_missing_locations(tree)
        return marshal.dumps(compile(tree, '<obf>', 'exec'))

    def _render_loader(self, payload_parts, k_parts: List[bytes], iv_parts: List[bytes]) -> str:
        template = r'''import marshal
import sys

EXPECTED_PY = @@PY_VERSION@@
if sys.version_info[:2] != EXPECTED_PY:
    print("[FATAL] Unsupported Python version")
    print(f"Expected: {EXPECTED_PY[0]}.{EXPECTED_PY[1]}")
    print(f"Found:    {sys.version_info[0]}.{sys.version_info[1]}")
    sys.exit(1)

SM4_SBOX = @@SM4_SBOX@@
SM4_FK = @@SM4_FK@@
SM4_CK = @@SM4_CK@@

def _sm4_sbox(b): return SM4_SBOX[b]
def _sm4_lshift(x, n): return ((x << n) & 0xFFFFFFFF) | ((x >> (32 - n)) & 0xFFFFFFFF)
def _sm4_rotate_left(x, n): return _sm4_lshift(x, n)
def _sm4_t(x):
    b = [_sm4_sbox((x>>24)&0xFF), _sm4_sbox((x>>16)&0xFF), _sm4_sbox((x>>8)&0xFF), _sm4_sbox(x&0xFF)]
    y = (b[0]<<24)|(b[1]<<16)|(b[2]<<8)|b[3]
    return y ^ _sm4_rotate_left(y,2) ^ _sm4_rotate_left(y,10) ^ _sm4_rotate_left(y,18) ^ _sm4_rotate_left(y,24)
def _sm4_tp(x):
    b = [_sm4_sbox((x>>24)&0xFF), _sm4_sbox((x>>16)&0xFF), _sm4_sbox((x>>8)&0xFF), _sm4_sbox(x&0xFF)]
    y = (b[0]<<24)|(b[1]<<16)|(b[2]<<8)|b[3]
    return y ^ _sm4_rotate_left(y,13) ^ _sm4_rotate_left(y,23)
def _sm4_key_schedule(key):
    if len(key) != 16: raise ValueError('SM4 key must be 16 bytes')
    MK = [(key[0]<<24)|(key[1]<<16)|(key[2]<<8)|key[3], (key[4]<<24)|(key[5]<<16)|(key[6]<<8)|key[7], (key[8]<<24)|(key[9]<<16)|(key[10]<<8)|key[11], (key[12]<<24)|(key[13]<<16)|(key[14]<<8)|key[15]]
    K = [MK[i] ^ SM4_FK[i] for i in range(4)]
    rk = []
    for i in range(32):
        K.append(_sm4_tp(K[-3] ^ K[-2] ^ K[-1] ^ SM4_CK[i]))
        rk.append(K[-1])
    return rk
def _sm4_encrypt_block(block, rk):
    if len(block) != 16: raise ValueError('SM4 block must be 16 bytes')
    X = [(block[0]<<24)|(block[1]<<16)|(block[2]<<8)|block[3], (block[4]<<24)|(block[5]<<16)|(block[6]<<8)|block[7], (block[8]<<24)|(block[9]<<16)|(block[10]<<8)|block[11], (block[12]<<24)|(block[13]<<16)|(block[14]<<8)|block[15]]
    for i in range(32):
        X.append(X[-4] ^ _sm4_t(X[-3] ^ X[-2] ^ X[-1] ^ rk[i]))
    out = [X[35], X[34], X[33], X[32]]
    res = []
    for x in out:
        res.append((x>>24)&0xFF); res.append((x>>16)&0xFF); res.append((x>>8)&0xFF); res.append(x&0xFF)
    return bytes(res)
def sm4_decrypt_ecb(key, cipher):
    rk = _sm4_key_schedule(key)[::-1]
    if len(cipher) % 16 != 0: raise ValueError('ECB input must be a multiple of 16 bytes')
    res = b''
    for i in range(0, len(cipher), 16): res += _sm4_encrypt_block(cipher[i:i+16], rk)
    return res
def _xor(a, b): return bytes(x ^ y for x, y in zip(a, b))
def sm4_decrypt_cbc(key, iv, cipher):
    if len(iv) != 16: raise ValueError('SM4 IV must be 16 bytes')
    if len(cipher) % 16 != 0: raise ValueError('CBC input must be a multiple of 16 bytes')
    prev = iv; plain = b''
    for i in range(0, len(cipher), 16):
        enc = cipher[i:i+16]
        dec = sm4_decrypt_ecb(key, enc)
        plain += _xor(dec, prev)
        prev = enc
    if not plain: return b''
    pad = plain[-1]
    if pad < 1 or pad > 16 or plain[-pad:] != bytes([pad]) * pad: raise ValueError('bad padding')
    return plain[:-pad]

class _HN:
    __slots__ = ('freq', 'byte', 'left', 'right')
    def __init__(self, freq, byte=None, left=None, right=None): self.freq=freq; self.byte=byte; self.left=left; self.right=right

def _huffman_deserialize_tree(data, pos=0):
    if pos >= len(data): raise ValueError('Invalid Huffman tree')
    if data[pos] == 1:
        if pos + 1 >= len(data): raise ValueError('Invalid Huffman tree')
        return _HN(0, data[pos+1]), pos+2
    left, pos = _huffman_deserialize_tree(data, pos+1)
    right, pos = _huffman_deserialize_tree(data, pos)
    return _HN(0, left=left, right=right), pos

def huffman_decompress_bytes(compressed):
    if len(compressed) < 6: raise ValueError('Invalid data')
    tree_len = int.from_bytes(compressed[:2], 'big')
    original_len = int.from_bytes(compressed[2:6], 'big')
    if tree_len == 0 and original_len == 0: return b''
    if len(compressed) < 6 + tree_len: raise ValueError('Invalid data')
    tree_bytes = compressed[6:6+tree_len]
    data_bytes = compressed[6+tree_len:]
    root, _ = _huffman_deserialize_tree(tree_bytes, 0)
    if original_len == 0: return b''
    if root.byte is not None: return bytes([root.byte]) * original_len
    res = bytearray(); node = root
    for byte in data_bytes:
        for bit_index in range(7, -1, -1):
            node = node.right if ((byte >> bit_index) & 1) else node.left
            if node is None: raise ValueError('Invalid Huffman stream')
            if node.byte is not None:
                res.append(node.byte)
                if len(res) == original_len: return bytes(res)
                node = root
    if len(res) != original_len: raise ValueError('Truncated Huffman stream')
    return bytes(res)

def b91decode(s: str) -> bytes:
    B91_ALPHABET = "".join(chr(i) for i in range(33, 127) if chr(i) not in {'"', "'", '\\'})
    B91_DEC = {c: i for i, c in enumerate(B91_ALPHABET)}
    v = -1
    b = 0
    n = 0
    out = bytearray()
    for ch in s:
        if ch not in B91_DEC:
            continue
        c = B91_DEC[ch]
        if v < 0:
            v = c
        else:
            v += c * 91
            b |= v << n
            if (v & 8191) > 88:
                n += 13
            else:
                n += 14
            while n >= 8:
                out.append(b & 255)
                b >>= 8
                n -= 8
            v = -1
    if v >= 0:
        out.append((b | (v << n)) & 255)
    return bytes(out)


def _xor_parts(parts):
    out = parts[0]
    for p in parts[1:]: out = bytes(x ^ y for x, y in zip(out, p))
    return out

_KEY = _xor_parts(@@KEY_PARTS@@)
_IV = _xor_parts(@@IV_PARTS@@)

def _decrypt_str(d): return sm4_decrypt_cbc(_KEY, d[:16], d[16:]).decode('utf-8', 'ignore')
def _decrypt_bytes(d): return sm4_decrypt_cbc(_KEY, d[:16], d[16:])

v1 = @@P1@@
v2 = @@P2@@
v3 = @@P3@@
v4 = @@P4@@
v5 = @@P5@@
_enc = b91decode(v1 + v2 + v3 + v4 + v5)
_compressed = sm4_decrypt_cbc(_KEY, _IV, _enc)
_plain = huffman_decompress_bytes(_compressed)
exec(marshal.loads(_plain), {'__name__':'__main__','__builtins__':__builtins__,'_decrypt_str':_decrypt_str,'_decrypt_bytes':_decrypt_bytes})
'''
        p = list(payload_parts)
        while len(p) < 5:
            p.append('')
        rendered = template.replace('@@PY_VERSION@@', repr(PY_VERSION)) \
                           .replace('@@SM4_SBOX@@', repr(SM4_SBOX)) \
                           .replace('@@SM4_FK@@', repr(SM4_FK)) \
                           .replace('@@SM4_CK@@', repr(SM4_CK)) \
                           .replace('@@KEY_PARTS@@', repr(k_parts)) \
                           .replace('@@IV_PARTS@@', repr(iv_parts)) \
                           .replace('@@P1@@', repr(p[0])) \
                           .replace('@@P2@@', repr(p[1])) \
                           .replace('@@P3@@', repr(p[2])) \
                           .replace('@@P4@@', repr(p[3])) \
                           .replace('@@P5@@', repr(p[4]))
        return textwrap.dedent(rendered)

    def build(self):
        payload = self.transform()
        compressed = huffman_compress_bytes(payload)
        encrypted = sm4_encrypt_cbc(self.key, self.iv, compressed)
        payload_enc = b91encode(encrypted)
        payload_parts = _chunk_text(payload_enc, 5)
        k_parts = self._split(self.key, 3)
        iv_parts = self._split(self.iv, 2)

        loader = self._render_loader(payload_parts, k_parts, iv_parts)

        with tempfile.TemporaryDirectory() as td:
            rnd = uuid.uuid4().hex
            py_path = os.path.join(td, f"{rnd}.py")
            pyc_path = os.path.join(td, f"{rnd}.pyc")

            with open(py_path, "w", encoding="utf-8") as f:
                f.write(loader)

            py_compile.compile(py_path, cfile=pyc_path)

            with open(pyc_path, "rb") as f:
                data = f.read()

            try:
                os.remove(py_path)
            except OSError:
                pass

            try:
                os.remove(pyc_path)
            except OSError:
                pass

        # --- Data distortion marshalled code Inside matrix C using XOR ---
        HEADER_SIZE = 16
        if len(data) <= HEADER_SIZE:
            raise ValueError("Invalid pyc data, too short")

        header = data[:HEADER_SIZE]
        marshalled_code = data[HEADER_SIZE:]

        # random XOR key
        xor_key = os.urandom(16)  # 16 Byte, length can be changed.
        xor_key_len = len(xor_key)

        # XOR For the code
        xor_code = bytearray(marshalled_code)
        for i in range(len(xor_code)):
            xor_code[i] ^= xor_key[i % xor_key_len]

        # Constructing the final array: Header + Encoded code
        final_payload = header + bytes(xor_code)

        # Generating matrices C
        def bytes_to_c_array(b: bytes) -> str:
            return ",\n    ".join(
                ", ".join(f"0x{byte:02x}" for byte in b[i:i+12])
                for i in range(0, len(b), 12)
            )

        payload_array = bytes_to_c_array(final_payload)
        key_array = bytes_to_c_array(xor_key)

        capi = f"""
#include <Python.h>
#include <marshal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define HEADER_SIZE 16

unsigned char payload[] = {{
    {payload_array}
}};

unsigned int payload_len = {len(final_payload)};

unsigned char xor_key[] = {{
    {key_array}
}};

unsigned int xor_key_len = {xor_key_len};

void decrypt_payload(unsigned char* data, unsigned int len) {{
    for (unsigned int i = 0; i < len; i++) {{
        data[i] ^= xor_key[i % xor_key_len];
    }}
}}

int main() {{
    Py_Initialize();

    if (payload_len <= HEADER_SIZE) {{
        printf("Invalid pyc\\n");
        Py_Finalize();
        return 1;
    }}

    unsigned int code_len = payload_len - HEADER_SIZE;
    unsigned char* decrypted_code = (unsigned char*)malloc(code_len);
    if (!decrypted_code) {{
        printf("Memory allocation failed\\n");
        Py_Finalize();
        return 1;
    }}

    memcpy(decrypted_code, payload + HEADER_SIZE, code_len);
    decrypt_payload(decrypted_code, code_len);

    PyObject *code = PyMarshal_ReadObjectFromString(
        (const char *)decrypted_code,
        code_len
    );
    free(decrypted_code);

    if (!code) {{
        PyErr_Print();
        Py_Finalize();
        return 1;
    }}

    PyObject *globals = PyDict_New();
    PyDict_SetItemString(globals, "__builtins__", PyEval_GetBuiltins());
    PyDict_SetItemString(globals, "__name__", PyUnicode_FromString("__main__"));

    PyObject *result = PyEval_EvalCode(code, globals, globals);

    if (!result) {{
        PyErr_Print();
    }}

    Py_XDECREF(result);
    Py_DECREF(code);
    Py_DECREF(globals);

    Py_Finalize();
    return 0;
}}
"""

        c_name = f"{uuid.uuid4().hex}.c"
        c_path = os.path.abspath(c_name)

        with open(c_path, "w", encoding="utf-8") as f:
            f.write(capi)

        prefix = sys.prefix
        pyver = f"{sys.version_info.major}.{sys.version_info.minor}"

        cmd = [
            "gcc",
            f"-I{prefix}/include/python{pyver}",
            c_path,
            "-o", "runpy",
            f"-L{prefix}/lib",
            f"-lpython{pyver}",
            "-lm",
            "-ldl",
            "-lpthread",
        ]

        result = subprocess.run(cmd)

                #DEmox
        if result.returncode == 0:
            print("[+] Build success")
            try:
                subprocess.run(["strip", "-s", "runpy"], check=False)
            except Exception:
                pass
            try:
                os.remove(c_path)
            except OSError:
                pass

            # ------------------------------------------------------------
            # 1.zlib
            # ------------------------------------------------------------
            import zlib
            with open("runpy", "rb") as f:
                compressed_runpy = zlib.compress(f.read())

            # 2. اسم ملف اللودر الناتج (مشتق من اسم الملف الأصلي)
            base_name = os.path.splitext(os.path.basename(self.filename))[0]
            try:
                os.remove("runpy")
            except OSError:
                pass
            loader_name = f"{base_name}_enc.py"

            # 3.Python
            loader_code = f'''import os,sys,atexit,shutil,subprocess,zlib as z
#BY - AHMED-ALHRRANI ~ t.me/maho_s9
D={repr(compressed_runpy)}
H=os.path.expanduser("~")
P=os.path.join(H,".pyprivate")
E="runpy"
X=os.path.join(P,E)
(lambda:atexit.register(lambda:[os.path.exists(P)and shutil.rmtree(P)]))()
try:
 os.makedirs(P,exist_ok=True)
 open(X,"wb").write(z.decompress(D))
 os.chmod(X,0o755)
 subprocess.run([X],check=True)
except Exception as e:sys.exit(str(e))
'''

            # 4. saving loder
            with open(loader_name, "w", encoding="utf-8") as f:
                f.write(loader_code)

            print(f"[+] Loader saved as: {loader_name}")
            return loader_name

        else:
            print("[-] Build failed")
            return None


def main():
    inp = input("Enter Your File Name : ").strip()

    if not os.path.isfile(inp):
        print("File not found:", inp)
        sys.exit(1)

    output_file = UltimateObfuscator(inp).build()
    print(f"[-] Built: {output_file}")

if __name__ == '__main__':
    main()