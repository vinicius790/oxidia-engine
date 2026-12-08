//! Arquivo PAK (v5, só std): empacota assets com tabela de conteúdo e checksum FNV-1a por arquivo.
//! Layout (little-endian): "OPAK" | versão u32 | n u32 | n × (nome_len u16, nome, offset u64, len u64, fnv u64) | dados.
use std::collections::BTreeMap;

pub fn fnv1a64(data: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

#[derive(Debug, PartialEq, Eq)]
pub enum PakError {
    BadMagic,
    Truncated,
    BadName,
    Checksum(String),
}

#[derive(Default)]
pub struct PakBuilder {
    files: BTreeMap<String, Vec<u8>>,
}
impl PakBuilder {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn add(&mut self, name: &str, data: Vec<u8>) {
        self.files.insert(name.to_string(), data);
    }
    pub fn build(&self) -> Vec<u8> {
        let mut table_size = 12usize;
        for name in self.files.keys() {
            table_size += 2 + name.len() + 24;
        }
        let mut out = Vec::new();
        out.extend_from_slice(b"OPAK");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&(self.files.len() as u32).to_le_bytes());
        let mut off = table_size as u64;
        for (name, data) in &self.files {
            out.extend_from_slice(&(name.len() as u16).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&off.to_le_bytes());
            out.extend_from_slice(&(data.len() as u64).to_le_bytes());
            out.extend_from_slice(&fnv1a64(data).to_le_bytes());
            off += data.len() as u64;
        }
        for data in self.files.values() {
            out.extend_from_slice(data);
        }
        out
    }
}

fn take<'a>(d: &'a [u8], pos: &mut usize, n: usize) -> Result<&'a [u8], PakError> {
    let end = pos.checked_add(n).ok_or(PakError::Truncated)?;
    let s = d.get(*pos..end).ok_or(PakError::Truncated)?;
    *pos = end;
    Ok(s)
}

pub struct Pak {
    data: Vec<u8>,
    /// nome -> (offset, len, checksum)
    entries: BTreeMap<String, (usize, usize, u64)>,
}
impl Pak {
    pub fn parse(data: Vec<u8>) -> Result<Self, PakError> {
        let mut entries = BTreeMap::new();
        {
            let mut pos = 0usize;
            if take(&data, &mut pos, 4)? != &b"OPAK"[..] {
                return Err(PakError::BadMagic);
            }
            let _version = u32::from_le_bytes(take(&data, &mut pos, 4)?.try_into().unwrap());
            let count = u32::from_le_bytes(take(&data, &mut pos, 4)?.try_into().unwrap());
            for _ in 0..count {
                let nlen = u16::from_le_bytes(take(&data, &mut pos, 2)?.try_into().unwrap()) as usize;
                let name = String::from_utf8(take(&data, &mut pos, nlen)?.to_vec())
                    .map_err(|_| PakError::BadName)?;
                let off = u64::from_le_bytes(take(&data, &mut pos, 8)?.try_into().unwrap());
                let len = u64::from_le_bytes(take(&data, &mut pos, 8)?.try_into().unwrap());
                let sum = u64::from_le_bytes(take(&data, &mut pos, 8)?.try_into().unwrap());
                let (off, len) = (off as usize, len as usize);
                let end = off.checked_add(len).ok_or(PakError::Truncated)?;
                if end > data.len() {
                    return Err(PakError::Truncated);
                }
                entries.insert(name, (off, len, sum));
            }
        }
        Ok(Self { data, entries })
    }
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.entries.keys().map(|s| s.as_str())
    }
    pub fn get(&self, name: &str) -> Option<&[u8]> {
        let &(off, len, _) = self.entries.get(name)?;
        Some(&self.data[off..off + len])
    }
    /// Confere o checksum de todos os arquivos.
    pub fn verify_all(&self) -> Result<(), PakError> {
        for (name, &(off, len, sum)) in &self.entries {
            if fnv1a64(&self.data[off..off + len]) != sum {
                return Err(PakError::Checksum(name.clone()));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Vec<u8> {
        let mut b = PakBuilder::new();
        b.add("tex/a.png", vec![1, 2, 3, 4]);
        b.add("audio/b.wav", vec![9; 10]);
        b.add("empty", vec![]);
        b.build()
    }

    #[test]
    fn roundtrip() {
        let pak = Pak::parse(sample()).unwrap();
        assert_eq!(pak.get("tex/a.png"), Some(&[1u8, 2, 3, 4][..]));
        assert_eq!(pak.get("audio/b.wav").unwrap().len(), 10);
        assert_eq!(pak.get("empty"), Some(&[][..]));
        assert!(pak.get("nope").is_none());
        assert_eq!(pak.names().count(), 3);
        assert!(pak.verify_all().is_ok());
    }

    #[test]
    fn corruption_and_truncation_detected() {
        let mut bytes = sample();
        let last = bytes.len() - 1;
        let _ = last;
        let idx = bytes.len() - 5; // dentro dos dados de "tex/a.png"/"audio"
        bytes[idx] ^= 0xFF;
        let pak = Pak::parse(bytes).unwrap();
        assert!(matches!(pak.verify_all(), Err(PakError::Checksum(_))));

        let mut short = sample();
        short.truncate(short.len() - 3);
        assert_eq!(Pak::parse(short).err(), Some(PakError::Truncated));
        assert_eq!(Pak::parse(b"XXXX0000".to_vec()).err(), Some(PakError::BadMagic));
    }
}
