//! Encoder e Decoder PNG RGBA8 em Rust puro (`std`-only) com filtro PNG Sub
//! e compressão Zlib/DEFLATE Fixed-Huffman (RFC 1950 / RFC 1951).

use std::fs::File;
use std::io::{self, Read, Write};
use std::path::Path;

const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

struct BitOut {
    out: Vec<u8>,
    acc: u32,
    nbits: u8,
}

impl BitOut {
    fn new() -> Self {
        Self { out: Vec::new(), acc: 0, nbits: 0 }
    }
    fn write_lsb(&mut self, val: u32, count: u8) {
        self.acc |= val << self.nbits;
        self.nbits += count;
        while self.nbits >= 8 {
            self.out.push((self.acc & 0xFF) as u8);
            self.acc >>= 8;
            self.nbits -= 8;
        }
    }
    fn write_msb(&mut self, val: u32, count: u8) {
        let mut rev = 0u32;
        for i in 0..count {
            if (val >> (count - 1 - i)) & 1 != 0 {
                rev |= 1 << i;
            }
        }
        self.write_lsb(rev, count);
    }
    fn emit_fixed_litlen(&mut self, sym: u16) {
        if sym <= 143 {
            self.write_msb(0x30 + sym as u32, 8);
        } else if sym <= 255 {
            self.write_msb(0x190 + (sym - 144) as u32, 9);
        } else if sym <= 279 {
            self.write_msb((sym - 256) as u32, 7);
        } else {
            self.write_msb(0xC0 + (sym - 280) as u32, 8);
        }
    }
    fn finish(mut self) -> Vec<u8> {
        if self.nbits > 0 {
            self.out.push((self.acc & 0xFF) as u8);
        }
        self.out
    }
}

fn zlib_compress_fixed(data: &[u8]) -> Vec<u8> {
    let mut bw = BitOut::new();
    // BFINAL=1, BTYPE=01 (Fixed Huffman)
    bw.write_lsb(1, 1);
    bw.write_lsb(1, 2);

    let mut head = vec![u32::MAX; 4096];
    let mut i = 0usize;
    while i < data.len() {
        let mut best_len = 0usize;
        let mut best_dist = 0usize;
        if i + 3 <= data.len() {
            let h = (((data[i] as usize) << 8) ^ ((data[i + 1] as usize) << 4) ^ (data[i + 2] as usize))
                & 4095;
            let prev = head[h];
            head[h] = i as u32;
            if prev != u32::MAX {
                let p = prev as usize;
                let dist = i - p;
                if dist <= 32768 {
                    let max_l = (data.len() - i).min(258);
                    let mut l = 0;
                    while l < max_l && data[p + l] == data[i + l] {
                        l += 1;
                    }
                    if l >= 3 {
                        best_len = l;
                        best_dist = dist;
                    }
                }
            }
        }
        if best_len >= 3 {
            let li = LEN_BASE
                .iter()
                .rposition(|&b| (b as usize) <= best_len)
                .unwrap_or(0);
            bw.emit_fixed_litlen(257 + li as u16);
            if LEN_EXTRA[li] > 0 {
                bw.write_lsb((best_len - LEN_BASE[li] as usize) as u32, LEN_EXTRA[li]);
            }
            let di = DIST_BASE
                .iter()
                .rposition(|&b| (b as usize) <= best_dist)
                .unwrap_or(0);
            bw.write_msb(di as u32, 5);
            if DIST_EXTRA[di] > 0 {
                bw.write_lsb((best_dist - DIST_BASE[di] as usize) as u32, DIST_EXTRA[di]);
            }
            i += best_len;
        } else {
            bw.emit_fixed_litlen(data[i] as u16);
            i += 1;
        }
    }
    bw.emit_fixed_litlen(256); // End of block
    let compressed = bw.finish();

    let mut out = Vec::with_capacity(2 + compressed.len() + 4);
    out.extend_from_slice(&[0x78, 0x01]);
    out.extend_from_slice(&compressed);
    out.extend_from_slice(&adler32(data).to_be_bytes());
    out
}

pub fn encode_rgba_png(width: u32, height: u32, rgba: &[u8]) -> io::Result<Vec<u8>> {
    let expected = (width as usize) * (height as usize) * 4;
    if rgba.len() != expected {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "bad rgba len"));
    }
    let mut out = Vec::new();
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
    write_chunk(&mut out, b"IHDR", &ihdr)?;

    let stride = width as usize * 4;
    let mut filtered = Vec::with_capacity(height as usize * (1 + stride));
    for y in 0..height as usize {
        // Filtro PNG Sub (tipo 1): melhora drasticamente a compressão DEFLATE em gradientes/sprites.
        filtered.push(1);
        let row = &rgba[y * stride..(y + 1) * stride];
        for x in 0..stride {
            let left = if x >= 4 { row[x - 4] } else { 0 };
            filtered.push(row[x].wrapping_sub(left));
        }
    }
    write_chunk(&mut out, b"IDAT", &zlib_compress_fixed(&filtered))?;
    write_chunk(&mut out, b"IEND", &[])?;
    Ok(out)
}

pub fn write_rgba_png(path: &Path, width: u32, height: u32, rgba: &[u8]) -> io::Result<()> {
    let bytes = encode_rgba_png(width, height, rgba)?;
    let mut file = File::create(path)?;
    file.write_all(&bytes)
}

// ---------- Decoder PNG RGBA8 (Stored + Fixed-Huffman DEFLATE, filtros None/Sub) ----------

struct BitIn<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_pos: u8,
}

impl<'a> BitIn<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, byte_pos: 0, bit_pos: 0 }
    }
    fn read_bit(&mut self) -> io::Result<u32> {
        let b = *self
            .data
            .get(self.byte_pos)
            .ok_or_else(|| io::Error::new(io::ErrorKind::UnexpectedEof, "eof"))?;
        let bit = ((b >> self.bit_pos) & 1) as u32;
        self.bit_pos += 1;
        if self.bit_pos == 8 {
            self.bit_pos = 0;
            self.byte_pos += 1;
        }
        Ok(bit)
    }
    fn read_lsb(&mut self, n: u8) -> io::Result<u32> {
        let mut v = 0u32;
        for i in 0..n {
            v |= self.read_bit()? << i;
        }
        Ok(v)
    }
    fn read_msb(&mut self, n: u8) -> io::Result<u32> {
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | self.read_bit()?;
        }
        Ok(v)
    }
    fn align_byte(&mut self) {
        if self.bit_pos != 0 {
            self.bit_pos = 0;
            self.byte_pos += 1;
        }
    }
    fn read_fixed_litlen(&mut self) -> io::Result<u16> {
        let mut code = self.read_msb(7)?;
        if code <= 23 {
            return Ok(256 + code as u16);
        }
        code = (code << 1) | self.read_bit()?;
        if (0x30..=0xBF).contains(&code) {
            return Ok((code - 0x30) as u16);
        }
        if (0xC0..=0xC7).contains(&code) {
            return Ok(280 + (code - 0xC0) as u16);
        }
        code = (code << 1) | self.read_bit()?;
        if (0x190..=0x1FF).contains(&code) {
            return Ok(144 + (code - 0x190) as u16);
        }
        Err(io::Error::new(io::ErrorKind::InvalidData, "bad fixed huffman"))
    }
}

fn zlib_decompress(z: &[u8]) -> io::Result<Vec<u8>> {
    if z.len() < 6 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "short zlib"));
    }
    let payload = z
        .get(2..z.len() - 4)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "short zlib payload"))?;
    let mut br = BitIn::new(payload);
    let mut out = Vec::new();
    loop {
        let bfinal = br.read_bit()?;
        let btype = br.read_lsb(2)?;
        match btype {
            0 => {
                br.align_byte();
                let len = br.read_lsb(16)? as usize;
                let _nlen = br.read_lsb(16)?;
                let end = br
                    .byte_pos
                    .checked_add(len)
                    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "stored overflow"))?;
                let slice = br
                    .data
                    .get(br.byte_pos..end)
                    .ok_or_else(|| io::Error::new(io::ErrorKind::UnexpectedEof, "stored eof"))?;
                out.extend_from_slice(slice);
                br.byte_pos = end;
            }
            1 => loop {
                let sym = br.read_fixed_litlen()?;
                if sym < 256 {
                    out.push(sym as u8);
                } else if sym == 256 {
                    break;
                } else {
                    if sym >= 286 {
                        return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid length symbol"));
                    }
                    let li = (sym - 257) as usize;
                    let base_len = *LEN_BASE
                        .get(li)
                        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "invalid length index"))?
                        as usize;
                    let extra_len = *LEN_EXTRA
                        .get(li)
                        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "invalid length extra"))?;
                    let len = base_len + br.read_lsb(extra_len)? as usize;
                    let di = br.read_msb(5)? as usize;
                    if di >= 30 {
                        return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid distance symbol"));
                    }
                    let base_dist = *DIST_BASE
                        .get(di)
                        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "invalid distance index"))?
                        as usize;
                    let extra_dist = *DIST_EXTRA
                        .get(di)
                        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "invalid distance extra"))?;
                    let dist = base_dist + br.read_lsb(extra_dist)? as usize;
                    if dist == 0 || dist > out.len() {
                        return Err(io::Error::new(io::ErrorKind::InvalidData, "bad dist"));
                    }
                    for _ in 0..len {
                        let b = *out
                            .get(out.len() - dist)
                            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "bad dist copy"))?;
                        out.push(b);
                    }
                }
            },
            _ => return Err(io::Error::new(io::ErrorKind::Unsupported, "unsupported deflate block")),
        }
        if bfinal == 1 {
            break;
        }
    }
    let tail: [u8; 4] = z
        .get(z.len() - 4..)
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "missing adler32"))?;
    let expected = u32::from_be_bytes(tail);
    if adler32(&out) != expected {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "adler32 mismatch"));
    }
    Ok(out)
}

/// Decodifica PNG RGBA8 (produzido por `encode_rgba_png` ou stored/fixed DEFLATE).
pub fn decode_rgba_png(bytes: &[u8]) -> io::Result<(u32, u32, Vec<u8>)> {
    if bytes.get(..8) != Some(b"\x89PNG\r\n\x1a\n") {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "bad png sig"));
    }
    let mut pos = 8usize;
    let (mut w, mut h) = (0u32, 0u32);
    let mut idat = Vec::new();
    while let Some(hdr) = bytes.get(pos..pos.saturating_add(8)) {
        if hdr.len() < 8 {
            break;
        }
        let len_bytes: [u8; 4] = hdr
            .get(0..4)
            .and_then(|s| s.try_into().ok())
            .ok_or_else(|| io::Error::new(io::ErrorKind::UnexpectedEof, "chunk len eof"))?;
        let len = u32::from_be_bytes(len_bytes) as usize;
        let ctype = hdr
            .get(4..8)
            .ok_or_else(|| io::Error::new(io::ErrorKind::UnexpectedEof, "chunk type eof"))?;
        let data_start = pos
            .checked_add(8)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "chunk offset overflow"))?;
        let data_end = data_start
            .checked_add(len)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "chunk len overflow"))?;
        let next_pos = data_end
            .checked_add(4)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "chunk crc overflow"))?;
        let data = bytes
            .get(data_start..data_end)
            .ok_or_else(|| io::Error::new(io::ErrorKind::UnexpectedEof, "chunk eof"))?;
        let _crc = bytes
            .get(data_end..next_pos)
            .ok_or_else(|| io::Error::new(io::ErrorKind::UnexpectedEof, "chunk crc eof"))?;
        if ctype == b"IHDR" {
            let wb: [u8; 4] = data
                .get(0..4)
                .and_then(|s| s.try_into().ok())
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "short IHDR"))?;
            let hb: [u8; 4] = data
                .get(4..8)
                .and_then(|s| s.try_into().ok())
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "short IHDR"))?;
            let _ihdr_rest = data
                .get(8..13)
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "short IHDR"))?;
            w = u32::from_be_bytes(wb);
            h = u32::from_be_bytes(hb);
        } else if ctype == b"IDAT" {
            idat.extend_from_slice(data);
        } else if ctype == b"IEND" {
            break;
        }
        pos = next_pos;
    }
    let raw = zlib_decompress(&idat)?;
    let stride = (w as usize)
        .checked_mul(4)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "png width overflow"))?;
    let row_bytes = stride
        .checked_add(1)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "png stride overflow"))?;
    let expected_raw = (h as usize)
        .checked_mul(row_bytes)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "png size overflow"))?;
    if raw.len() != expected_raw {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "bad scanline size"));
    }
    let rgba_len = (h as usize)
        .checked_mul(stride)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "png rgba overflow"))?;
    let mut rgba = vec![0u8; rgba_len];
    for y in 0..h as usize {
        let row_raw = raw
            .get(y * row_bytes..(y + 1) * row_bytes)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "scanline out of bounds"))?;
        let (&filter, src) = row_raw
            .split_first()
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "empty scanline"))?;
        let dst = rgba
            .get_mut(y * stride..(y + 1) * stride)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "dst scanline out of bounds"))?;
        match filter {
            0 => dst.copy_from_slice(src),
            1 => {
                for x in 0..stride {
                    let left = if x >= 4 { dst[x - 4] } else { 0 };
                    dst[x] = src[x].wrapping_add(left);
                }
            }
            _ => return Err(io::Error::new(io::ErrorKind::Unsupported, "unsupported png filter")),
        }
    }
    Ok((w, h, rgba))
}

pub fn read_rgba_png(path: &Path) -> io::Result<(u32, u32, Vec<u8>)> {
    let mut f = File::open(path)?;
    let mut buf = Vec::new();
    f.read_to_end(&mut buf)?;
    decode_rgba_png(&buf)
}

fn write_chunk(w: &mut impl Write, ctype: &[u8; 4], data: &[u8]) -> io::Result<()> {
    w.write_all(&(data.len() as u32).to_be_bytes())?;
    w.write_all(ctype)?;
    w.write_all(data)?;
    let mut crc_data = Vec::with_capacity(4 + data.len());
    crc_data.extend_from_slice(ctype);
    crc_data.extend_from_slice(data);
    w.write_all(&crc32(&crc_data).to_be_bytes())?;
    Ok(())
}

fn adler32(data: &[u8]) -> u32 {
    let mut a: u32 = 1;
    let mut b: u32 = 0;
    for &byte in data {
        a = (a + byte as u32) % 65521;
        b = (b + a) % 65521;
    }
    (b << 16) | a
}

fn crc32(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xffff_ffff;
    for &byte in data {
        crc ^= byte as u32;
        for _ in 0..8 {
            let mask = (!(crc & 1)).wrapping_add(1);
            crc = (crc >> 1) ^ (0xEDB88320 & mask);
        }
    }
    !crc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn png_deflate_roundtrip_and_compression() {
        let (w, h) = (32, 32);
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let i = ((y * w + x) * 4) as usize;
                rgba[i] = (x * 8) as u8;
                rgba[i + 1] = (y * 8) as u8;
                rgba[i + 2] = 180;
                rgba[i + 3] = 255;
            }
        }
        let encoded = encode_rgba_png(w, h, &rgba).unwrap();
        assert!(encoded.len() < rgba.len(), "esperava compressao: {} vs {}", encoded.len(), rgba.len());
        let (dw, dh, decoded) = decode_rgba_png(&encoded).unwrap();
        assert_eq!((dw, dh), (w, h));
        assert_eq!(decoded, rgba);
    }

    #[test]
    fn corrupt_png_returns_err_without_panic() {
        // Empty and invalid headers
        assert!(decode_rgba_png(&[]).is_err());
        assert!(decode_rgba_png(b"not a png").is_err());

        // Craft Fixed-Huffman zlib stream with invalid litlen symbol 286 (code 0xC6, 8 bits MSB)
        let mut bw = BitOut::new();
        bw.write_lsb(1, 1); // BFINAL = 1
        bw.write_lsb(1, 2); // BTYPE = 01 (Fixed Huffman)
        bw.emit_fixed_litlen(286); // reserved invalid symbol >= 286
        let bad_sym_payload = bw.finish();
        let mut bad_sym_zlib = vec![0x78, 0x01];
        bad_sym_zlib.extend_from_slice(&bad_sym_payload);
        bad_sym_zlib.extend_from_slice(&[0, 0, 0, 1]);
        let err_sym = zlib_decompress(&bad_sym_zlib).unwrap_err();
        assert_eq!(err_sym.kind(), io::ErrorKind::InvalidData);

        // Craft Fixed-Huffman zlib stream with valid length symbol 257 and invalid dist symbol 30
        let mut bw2 = BitOut::new();
        bw2.write_lsb(1, 1); // BFINAL = 1
        bw2.write_lsb(1, 2); // BTYPE = 01
        bw2.emit_fixed_litlen(65); // literal 'A' so out is non-empty
        bw2.emit_fixed_litlen(257); // length 3 (0 extra bits)
        bw2.write_msb(30, 5); // invalid distance code >= 30
        let bad_dist_payload = bw2.finish();
        let mut bad_dist_zlib = vec![0x78, 0x01];
        bad_dist_zlib.extend_from_slice(&bad_dist_payload);
        bad_dist_zlib.extend_from_slice(&[0, 0, 0, 1]);
        let err_dist = zlib_decompress(&bad_dist_zlib).unwrap_err();
        assert_eq!(err_dist.kind(), io::ErrorKind::InvalidData);

        // Huge chunk length overflow in PNG header
        let mut huge_chunk = b"\x89PNG\r\n\x1a\n".to_vec();
        huge_chunk.extend_from_slice(&u32::MAX.to_be_bytes());
        huge_chunk.extend_from_slice(b"IHDR");
        huge_chunk.extend_from_slice(&[0u8; 16]);
        assert!(decode_rgba_png(&huge_chunk).is_err());

        // Every prefix truncation of a valid PNG
        let valid = encode_rgba_png(4, 4, &[128u8; 64]).unwrap();
        for cut in 0..valid.len() {
            let _ = decode_rgba_png(&valid[..cut]);
        }
    }
}
